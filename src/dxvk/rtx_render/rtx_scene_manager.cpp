/*
* Copyright (c) 2021-2026, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#include <limits>
#include <mutex>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <iterator>
#include <sstream>

#include "rtx_asset_replacer.h"
#include "rtx_scene_manager.h"
#include "rtx_sky_compositor.h"
#include "rtx_opacity_micromap_manager.h"
#include "dxvk_device.h"
#include "dxvk_context.h"
#include "dxvk_buffer.h"
#include "rtx_context.h"
#include "rtx_debug_view.h"
#include "rtx_water_sim.h"
#include "rtx_options.h"
#include "rtx_preserved_object_picking.h"
#include "rtx_raster_particles.h"
#include "rtx_terrain_baker.h"
#include "rtx_texture_manager.h"
#include "rtx_texture.h"
#include "rtx_ue3_composite.h"
#include "rtx_glass_panels.h"
#include "rtx_xess.h"
#include "rtx_geometry_initializer.h"

#include <assert.h>

#include "../d3d9/d3d9_state.h"
#include "vulkan/vulkan_core.h"

#include "rtx_game_capturer.h"
#include "rtx_matrix_helpers.h"
#include "rtx_skipping_writer.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_lights_data.h"
#include "rtx_light_utils.h"

#include "../util/util_global_time.h"
#include "../util/util_struct_hash.h"

#include "rtx/pass/particles/particle_system_common.h"

namespace {
  // helper function to ensure generating spatialMapHash for external draws is done the same way in multiple places.
  XXH64_hash_t spatialMapHashForExternalDrawMesh(remixapi_MeshHandle mesh) {
    const uintptr_t meshId = reinterpret_cast<uintptr_t>(mesh);
    return XXH3_64bits(&meshId, sizeof(meshId));
  }
} // namespace

namespace dxvk {

  // Compute a hash that can be used to check if an external draw is identical to the previous frame's draw.
  XXH64_hash_t ExternalDrawState::computeExternalDrawIdentityHash() const {
    struct ExternalDrawIdentityHashData {
      uintptr_t meshId;
      XXH64_hash_t materialHash;
      XXH64_hash_t boneHash;
      CameraType::Enum cameraType;
      uint32_t categoriesRaw;
      XXH64_hash_t particleDescHash;
      XXH64_hash_t gpuInstancingHash;
      TexGenMode texgenMode;
      uint8_t usesVertexShader;
      uint8_t usesPixelShader;
      uint8_t zWriteEnable;
      uint8_t zEnable;
      uint8_t skyAutoDetected;
      uint8_t _pad0;
      uint8_t _pad1;
      Matrix4 objectToWorld;
      Matrix4 textureTransform;
    };

    ExternalDrawIdentityHashData data{};

    const DrawCallTransforms& transforms = drawCall.getTransformData();
    data.meshId = reinterpret_cast<uintptr_t>(mesh);
    data.materialHash = drawCall.getMaterialData().getHash();
    data.boneHash = drawCall.getSkinningState().boneHash;
    data.cameraType = cameraType;
    data.categoriesRaw = categories.raw();

    if (optionalParticleDesc.has_value()) {
      data.particleDescHash = optionalParticleDesc->calcHash();
    }

    if (!gpuInstancingTransforms.empty()) {
      data.gpuInstancingHash = XXH3_64bits(
          gpuInstancingTransforms.data(),
          gpuInstancingTransforms.size() * sizeof(Matrix4));
    }

    data.texgenMode = transforms.texgenMode;
    data.usesVertexShader = drawCall.usesVertexShader ? 1u : 0u;
    data.usesPixelShader = drawCall.usesPixelShader ? 1u : 0u;
    data.zWriteEnable = drawCall.zWriteEnable ? 1u : 0u;
    data.zEnable = drawCall.zEnable ? 1u : 0u;
    data.skyAutoDetected = drawCall.skyAutoDetected ? 1u : 0u;
    data.objectToWorld = transforms.objectToWorld;
    data.textureTransform = transforms.textureTransform;

    return hashStructByMemory<ExternalDrawIdentityHashData,
        &ExternalDrawIdentityHashData::meshId,
        &ExternalDrawIdentityHashData::materialHash,
        &ExternalDrawIdentityHashData::boneHash,
        &ExternalDrawIdentityHashData::cameraType,
        &ExternalDrawIdentityHashData::categoriesRaw,
        &ExternalDrawIdentityHashData::particleDescHash,
        &ExternalDrawIdentityHashData::gpuInstancingHash,
        &ExternalDrawIdentityHashData::texgenMode,
        &ExternalDrawIdentityHashData::usesVertexShader,
        &ExternalDrawIdentityHashData::usesPixelShader,
        &ExternalDrawIdentityHashData::zWriteEnable,
        &ExternalDrawIdentityHashData::zEnable,
        &ExternalDrawIdentityHashData::skyAutoDetected,
        &ExternalDrawIdentityHashData::_pad0,
        &ExternalDrawIdentityHashData::_pad1,
        &ExternalDrawIdentityHashData::objectToWorld,
        &ExternalDrawIdentityHashData::textureTransform>(data);
  }

  SceneManager::SceneManager(DxvkDevice* device)
    : CommonDeviceObject(device)
    , m_instanceManager(device, this)
    , m_accelManager(device)
    , m_lightManager(device)
    , m_graphManager()
    , m_rayPortalManager(device, this)
    , m_drawCallCache(device)
    , m_drawCallTracker(device)
    , m_bindlessResourceManager(device)
    , m_pReplacer(new AssetReplacer())
    , m_terrainBaker(new TerrainBaker())
    , m_skyCompositor(new RtxSkyCompositor(device))
    , m_gpuResidentScene(gpuResidentScene() ? std::make_unique<GpuResidentScene>(device) : nullptr)
    , m_ue3CompositeBaker(new Ue3CompositeBaker())
    , m_glassPanels(new GlassPanels())
    , m_cameraManager(device)
    , m_uniqueObjectSearchDistance(RtxOptions::uniqueObjectDistance()) {
    InstanceEventHandler instanceEvents(this);
    instanceEvents.onInstanceAddedCallback = [this](RtInstance& instance) { onInstanceAdded(instance); };
    instanceEvents.onInstanceUpdatedCallback = [this](RtInstance& instance, const DrawCallState& drawCall, const MaterialData* material, bool hasTransformChanged, bool hasVerticesChanged, bool isFirstUpdateThisFrame) { onInstanceUpdated(instance, drawCall, material, hasTransformChanged, hasVerticesChanged, isFirstUpdateThisFrame); };
    instanceEvents.onInstanceDestroyedCallback = [this](RtInstance& instance) { onInstanceDestroyed(instance); };
    m_instanceManager.addEventHandler(instanceEvents);
  }

  SceneManager::~SceneManager() {
  }

  bool SceneManager::hasAnyMods() const {
    return m_pReplacer->hasAnyMods();
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceMaterialBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetMaterialBuffer(*m_gpuResidentScene)
      : m_surfaceMaterialBuffer;
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceMaterialExtensionBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetMaterialExtensionBuffer(*m_gpuResidentScene)
      : m_surfaceMaterialExtensionBuffer;
  }

  Rc<DxvkBuffer> SceneManager::getVolumeMaterialBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetEmptyBuffer(*m_gpuResidentScene)
      : m_volumeMaterialBuffer;
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetSurfaceBuffer(*m_gpuResidentScene)
      : m_accelManager.getSurfaceBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceMappingBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetSurfaceMappingBuffer(*m_gpuResidentScene)
      : m_accelManager.getSurfaceMappingBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getEyeDataBuffer() const {
    // GPU-resident scene surfaces are never eyes.
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetEmptyBuffer(*m_gpuResidentScene)
      : m_accelManager.getEyeDataBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getCurrentFramePrimitiveIDPrefixSumBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetCurrentPrimitiveIDPrefixSumBuffer(*m_gpuResidentScene)
      : m_accelManager.getCurrentFramePrimitiveIDPrefixSumBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getLastFramePrimitiveIDPrefixSumBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetPreviousPrimitiveIDPrefixSumBuffer(*m_gpuResidentScene)
      : m_accelManager.getLastFramePrimitiveIDPrefixSumBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getBillboardsBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetEmptyBuffer(*m_gpuResidentScene)
      : m_accelManager.getBillboardsBuffer();
  }

  uint32_t SceneManager::getSurfaceCount() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetSurfaceCount(*m_gpuResidentScene)
      : m_accelManager.getSurfaceCount();
  }

  bool SceneManager::hasRenderableScene() const {
    if (m_gpuResidentScene != nullptr) {
      return gpuResidentSceneHasRenderableSurfaces(*m_gpuResidentScene);
    }

    // Surfaces with a zero instance mask can exist without any TLAS instances, which leaves the TLAS unbuilt.
    return m_accelManager.getSurfaceBuffer() != nullptr &&
           m_device->getCommon()->getResources().getTLAS(Tlas::Opaque).accelStructure != nullptr;
  }

  bool SceneManager::isPreviousFrameSceneAvailable() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneHasPreviousScene(*m_gpuResidentScene)
      : m_previousFrameSceneAvailable && getSurfaceMappingBuffer().ptr() != nullptr;
  }

  uint32_t SceneManager::getStartInMediumMaterialIndex() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetCameraMediumMaterialIndex(*m_gpuResidentScene)
      : m_startInMediumMaterialIndex;
  }

  // The GPU-resident scene does not count POM materials, so it keeps POM enabled.
  uint32_t SceneManager::getActivePOMCount() const {
    return m_gpuResidentScene != nullptr ? 1 : m_activePOMCount;
  }

  // The GPU-resident scene bypasses the material table, so keep the general resolver for it.
  bool SceneManager::hasRayPortalMaterials() const {
    return m_gpuResidentScene != nullptr || m_hasRayPortalMaterials;
  }

  // The GPU-resident scene does not count thin-opaque materials, so their resources are always allocated.
  bool SceneManager::isThinOpaqueMaterialExist() const {
    return m_gpuResidentScene != nullptr || m_thinOpaqueCount > 0;
  }

  // The GPU-resident scene does not count SSS materials, so their resources are always allocated.
  bool SceneManager::isSssMaterialExist() const {
    return m_gpuResidentScene != nullptr || m_sssCount > 0;
  }

  bool SceneManager::prepareRemixApiGeometry(DxvkContext* ctx, RasterGeometry&& input, RaytraceGeometry& output) {
    if (m_bufferCache.getTotalCount() >= kBufferCacheLimit && m_bufferCache.getActiveCount() >= kBufferCacheLimit) {
      ONCE(Logger::warn("[RTX] GPU-resident scene exceeded the bindless buffer capacity. Some meshes will not be ray traced."));
      return false;
    }

    DrawCallState drawCall;
    drawCall.modifyGeometryData() = std::move(input);
    BlasEntry blas(drawCall);
    if (processGeometryInfo<true>(Rc<DxvkContext>(ctx), drawCall, &blas) == ObjectCacheState::kInvalid) {
      unregisterGeometryBuffers(blas.modifiedGeometryData);
      return false;
    }
    output = std::move(blas.modifiedGeometryData);
    return true;
  }

  void SceneManager::releaseRemixApiGeometry(RaytraceGeometry& geometry) {
    unregisterGeometryBuffers(geometry);
    geometry = RaytraceGeometry {};
  }

  RtSurfaceMaterial SceneManager::createRemixApiSurfaceMaterial(const MaterialData& material,
                                                                uint32_t subsurfaceMaterialIndex,
                                                                std::optional<RtSubsurfaceMaterial>& subsurfaceMaterial) {
    const DrawCallState drawCall;
    return createSurfaceMaterial(material, drawCall, nullptr, false, true, subsurfaceMaterialIndex, &subsurfaceMaterial);
  }

  std::vector<Mod::State> SceneManager::getReplacementStates() const {
    return m_pReplacer->getReplacementStates();
  }

  void SceneManager::initialize(Rc<DxvkContext> ctx) {
    ScopedCpuProfileZone();
    m_pReplacer->initialize(ctx);
  }

  void SceneManager::logStatistics() {
    if (m_opacityMicromapManager.get()) {
      m_opacityMicromapManager->logStatistics();
    }
  }

  Vector3 SceneManager::getSceneUp() {
    return RtxOptions::zUp() ? Vector3(0.f, 0.f, 1.f) : Vector3(0.f, 1.f, 0.f);
  }

  Vector3 SceneManager::getSceneForward() {
    return RtxOptions::zUp() ? Vector3(0.f, 1.f, 0.f) : Vector3(0.f, 0.f, 1.f);
  }

  Vector3 SceneManager::calculateSceneRight() {
    const Vector3 up = SceneManager::getSceneUp();
    const Vector3 forward = SceneManager::getSceneForward();
    return RtxOptions::leftHandedCoordinateSystem() ? cross(up, forward) : cross(forward, up);
  }

  Vector3 SceneManager::worldToSceneOrientedVector(const Vector3& worldVector) {
    return RtxOptions::zUp() ? worldVector : Vector3(worldVector.x, worldVector.z, worldVector.y);
  }

  Vector3 SceneManager::sceneToWorldOrientedVector(const Vector3& sceneVector) {
    // Same transform applies to and from
    return worldToSceneOrientedVector(sceneVector);
  }

  float SceneManager::getTotalMipBias() {
    auto& resourceManager = m_device->getCommon()->getResources();
  
    const bool temporalUpscaling = RtxOptions::isDLSSOrRayReconstructionEnabled() || RtxOptions::isXeSSEnabled() || RtxOptions::isTAAEnabled();
    
    float totalUpscaleMipBias = 0.0f;
    
    if (temporalUpscaling) {
      if (RtxOptions::isXeSSEnabled()) {
        // XeSS uses the new formula from the XeSS developer guide
        totalUpscaleMipBias = -log2(resourceManager.getUpscaleRatio());
        
        // Add XeSS-specific mip bias when XeSS is active
        DxvkXeSS& xess = m_device->getCommon()->metaXeSS();
        if (xess.isActive()) {
          float xessMipBias = xess.calcRecommendedMipBias();
          totalUpscaleMipBias += xessMipBias;
        }
      } else {
        // Restore original behavior for DLSS, TAA, and other upscalers
        totalUpscaleMipBias = log2(resourceManager.getUpscaleRatio()) + RtxOptions::upscalingMipBias();
      }
    }
    
    return totalUpscaleMipBias + RtxOptions::nativeMipBias();
  }

  float SceneManager::getCalculatedUpscalingMipBias() {
    auto& resourceManager = m_device->getCommon()->getResources();
    
    const bool temporalUpscaling = RtxOptions::isXeSSEnabled();
    if (!temporalUpscaling) {
      return 0.0f;
    }
    
    float calculatedUpscalingBias = -log2(resourceManager.getUpscaleRatio());
    return calculatedUpscalingBias;
  }

  void SceneManager::clear(Rc<DxvkContext> ctx, bool needWfi) {
    ScopedCpuProfileZone();

    // The GPU-resident scene's resources live until the API destroys them,
    // so a missing camera or an asset change must not invalidate its buffer and texture indices.
    if (m_gpuResidentScene != nullptr) {
      return;
    }

    auto& textureManager = m_device->getCommon()->getTextureManager();

    // Only clear once after the scene disappears, to avoid adding a WFI on every frame through clear().
    if (needWfi) {
      if (ctx.ptr())
        ctx->flushCommandList();
      m_device->waitForIdle();
    }

    // unregister all geometry buffers and verify that nothing has leaked.
    // (this function could be debug only, but this isn't a hot path.) 
    verifyAndReleaseBufferCache();

    m_geo2replacement.clear();
    m_blasBuildBudget.onSceneCleared();

    // We still need to clear caches even if the scene wasn't rendered
    m_bindlessResourceManager.releaseBufferDescriptors(ctx, needWfi);
    m_bufferCache.clear();
    m_preCreationSurfaceMaterialMap.clear();
    m_volumeMaterialCache.clear();

    // Clear ReplacementInstances first: their destructors call clear() which
    // accesses prims[] to mark entities for GC and clear back-pointers.
    // Entities must still be alive at this point.
    m_drawCallTracker.clear();

    // Called before instance manager's clear, so that it resets all tracked instances in Opacity Micromap manager at once
    if (m_opacityMicromapManager.get())
      m_opacityMicromapManager->clear();

    // Invalidate AccelManager's bucket cache before InstanceManager::clear() deletes
    // every RtInstance. The cache holds raw RtInstance* in m_cachedBuckets[].instances /
    // .surfaces and m_instanceBucketIndex, and the next frame's mergeInstancesIntoBlas
    // dirty check would dereference those (now-freed) pointers. The per-instance
    // onInstanceDestroyed -> removeInstanceFromBucketCache hook only patches the index
    // map, not the vectors, so a bulk reset must drop the cache wholesale.
    m_accelManager.clear(ctx.ptr());

    // Instance destruction fires onInstanceDestroyed -> releaseSurfaceMaterial for every
    // game-submitted instance, decrementing texture ref counts and feature counts.
    // The surface material cache must still be valid here so those releases are not
    // silently skipped by the bounds check in releaseSurfaceMaterial.
    m_instanceManager.clear(/* cameraCut = */ m_enqueueDelayedClear);

    // After all instances are destroyed their retain/release pairs must be balanced.
    // If any count is non-zero here there is a retain/release mismatch.
    if (m_activePOMCount != 0) {
      Logger::err(str::format("[RTX] SceneManager::clear: POM count is ", m_activePOMCount, " after instance destruction (retain/release mismatch)"));
      assert(false && "SceneManager::clear: POM count non-zero after instance destruction");
      m_activePOMCount = 0;
    }
    if (m_sssCount != 0) {
      Logger::err(str::format("[RTX] SceneManager::clear: SSS count is ", m_sssCount, " after instance destruction (retain/release mismatch)"));
      assert(false && "SceneManager::clear: SSS count non-zero after instance destruction");
      m_sssCount = 0;
    }
    if (m_thinOpaqueCount != 0) {
      Logger::err(str::format("[RTX] SceneManager::clear: thin-opaque count is ", m_thinOpaqueCount, " after instance destruction (retain/release mismatch)"));
      assert(false && "SceneManager::clear: thin-opaque count non-zero after instance destruction");
      m_thinOpaqueCount = 0;
    }
    textureManager.assertAllRefCountsZero();

    // Now safe to clear material caches; all ref counts have been released.
    m_surfaceMaterialCache.clear();
    m_hasRayPortalMaterials = false;
    m_surfaceMaterialExtensionCache.clear();
    m_lightManager.clear();
    m_graphManager.clear();
    m_rayPortalManager.clear();
    m_drawCallCache.clear();
    textureManager.clear();
    m_textureCacheGenerationValidForPreserve = textureManager.getTextureCacheGeneration();
    m_glassPanels->clear(m_device->getCurrentFrameId());

    m_previousFrameSceneAvailable = false;
    m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
    m_fogStartInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_externalStartInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_startInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_lastResolvedStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
    m_lastUploadedStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
    m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
    m_sludgeWaterMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_lastUploadedSludgeWaterMaterialIndexInCache = kInvalidMaterialCacheIndex;

    // The scene's meshes can be released after a clear, and new meshes can reuse their index buffer addresses.
    m_playerModelMeshClassifier.clear();
    m_viewModelTopologyHashes.clear();
  }

  void SceneManager::invalidateChangedReplacements(const AssetChanges& changes) {
    ScopedCpuProfileZone();
    if (changes.empty()) {
      return;
    }

    for (const auto& pReplacementInstance : m_drawCallTracker.getReplacementInstances()) {
      ReplacementInstance* pInstance = pReplacementInstance.get();
      if (pInstance == nullptr) {
        continue;
      }
      const auto& bucket = pInstance->activeReplacements;
      if (bucket && bucket->stale.load(std::memory_order_acquire)) {
        pInstance->clear();
        continue;
      }
      if (!changes.dirtyMatHashes.empty()) {
        bool materialChanged = changes.dirtyMatHashes.count(pInstance->materialHash) != 0;
        for (const auto& prim : pInstance->prims) {
          if (materialChanged) {
            break;
          }
          const auto* pRtInstance = prim.getInstance();
          if (pRtInstance == nullptr || pRtInstance->getBlas() == nullptr) {
            continue;
          }
          const auto& drawCall = pRtInstance->getBlas()->input;
          materialChanged = drawCall.isCameraMaterialDirty(changes.dirtyMatHashes);
        }
        if (materialChanged) {
          pInstance->clear();
        }
      }
    }
  }

  void SceneManager::garbageCollection(const Rc<DxvkContext>& ctx) {
    ScopedCpuProfileZone();

    // BlasEntry GC: remove entries not touched recently.
    // Only GC entries with no linked instances -- instances still reference the BlasEntry
    // for TLAS build, and destroying it would cause a one-frame visibility gap.
    if (m_device->getCurrentFrameId() > RtxOptions::numFramesToKeepGeometryData()) {
      const size_t oldestFrame = m_device->getCurrentFrameId() - RtxOptions::numFramesToKeepGeometryData();
      auto& entries = m_drawCallCache.getEntries();
      for (auto iter = entries.begin(); iter != entries.end(); ) {
        if (iter->second.frameLastTouched < oldestFrame &&
            iter->second.getLinkedInstances().empty()) {
          unregisterGeometryBuffers(iter->second.modifiedGeometryData);
          m_accelManager.retireDynamicBlas(ctx, iter->second);
          iter = m_drawCallCache.erase(iter);
        } else {
          ++iter;
        }
      }
    }

    // ReplacementInstance GC: marks owned instances/lights for GC
    // and clears their back-pointers while they are still alive.
    m_drawCallTracker.garbageCollectReplacementInstances(
        getCamera(), m_isAntiCullingSupported);

    // Instance/light GC: removes entities marked for GC by ReplacementInstance::clear()
    // or marked on creation (ephemeral copies). Back-pointers are already null.
    m_instanceManager.garbageCollection();
    m_accelManager.garbageCollection();
    m_lightManager.garbageCollection(getCamera());
    m_rayPortalManager.garbageCollection();

    m_pReplacer->garbageCollect(m_device->getCurrentFrameId());
  }

  void SceneManager::onDestroy() {
    if (m_gpuResidentScene != nullptr) {
      gpuResidentSceneOnDestroy(*m_gpuResidentScene);
    }

    // First, because the mods' rebuild workers read through RtxInitializer and the
    // texture manager, and DxvkObjects destroys both before it destroys us. This is
    // the only point on the teardown path where everything they touch is still alive.
    m_pReplacer->onDestroy();

    m_accelManager.onDestroy();
    if (m_opacityMicromapManager) {
      m_opacityMicromapManager->onDestroy();
    }
  }

  template<bool isNew>
  SceneManager::ObjectCacheState SceneManager::processGeometryInfo(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas) {
    ScopedCpuProfileZone();
    ObjectCacheState result = ObjectCacheState::KBuildBVH;
    const RasterGeometry& input = drawCallState.getGeometryData();
    RaytraceGeometry& inOutGeometry = pBlas->modifiedGeometryData;

    // Need to call updateBufferCache() on *every* exit path.  This needs to run after changes
    // have been made, but before we actually exit the function.
    struct BufferCacheGuard {
      SceneManager& sceneManager;
      BlasEntry* pBlas;
      ~BufferCacheGuard() { sceneManager.updateBufferCache(pBlas); }
    } bufferCacheGuard { *this, pBlas };

    // Determine the optimal object state for this geometry
    if (!isNew) {
      // This is a geometry we've seen before, that requires updating
      //  'inOutGeometry' has valid historical data
      if (input.hashes[HashComponents::Indices] == inOutGeometry.hashes[HashComponents::Indices]) {
        // Both UV sets share the cached vertex buffer with positions. A change to either needs a fresh copy.
        if (input.hashes[HashComponents::VertexPosition] == inOutGeometry.hashes[HashComponents::VertexPosition]
         && input.hashes[HashComponents::VertexTexcoord] == inOutGeometry.hashes[HashComponents::VertexTexcoord]
         && (!input.hasSecondaryTexcoords() || input.hashes.secondaryTexcoords == inOutGeometry.hashes.secondaryTexcoords)
         && input.hashes[HashComponents::VertexShader] == inOutGeometry.hashes[HashComponents::VertexShader]
         && drawCallState.getSkinningState().boneHash == inOutGeometry.lastBoneHash) {
          result = ObjectCacheState::kUpdateInstance;
        } else {
          result = ObjectCacheState::kUpdateBVH;
        }
      }
    }

    // These checks run before any write to the cached output, so a rejected draw leaves an existing entry intact.
    if (!input.positionBuffer.defined()) {
      ONCE(Logger::err("processGeometryInfo: no position data on input detected"));
      return ObjectCacheState::kInvalid;
    }

    if (input.vertexCount == 0) {
      ONCE(Logger::err("processGeometryInfo: input data is violating some assumptions"));
      return ObjectCacheState::kInvalid;
    }

    RaytraceGeometry& output = inOutGeometry;

    output.particlePickingBuffer = input.particlePickingBuffer.defined()
      ? RaytraceBuffer(input.particlePickingBuffer, 0, sizeof(uint32_t), VK_FORMAT_R32_UINT)
      : RaytraceBuffer();
    output.particlePickingPrimitivesPerParticle = input.particlePickingPrimitivesPerParticle;

    output.lastBoneHash = drawCallState.getSkinningState().boneHash;

    // Update draw parameters
    output.cullMode = drawCallState.getCullMode();
    output.frontFace = input.frontFace;

    // Copy the hashes over
    output.hashes = input.hashes;

    // Set to 1 if inspection of the GeometryData structures contents on CPU is desired
    #define DEBUG_GEOMETRY_MEMORY 0
    constexpr VkMemoryPropertyFlags memoryProperty = DEBUG_GEOMETRY_MEMORY ? (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    // Assume we won't need this, and update the value if required
    output.previousPositionBuffer = RaytraceBuffer();

    // When the SmoothNormals category is set and the input has no normals, force the interleaved
    // vertex layout to include space for normals. The smooth normals compute pass will fill them in later.
    const bool needsSmoothNormals = drawCallState.getCategoryFlags().test(InstanceCategories::SmoothNormals);
    const bool forceNormals = needsSmoothNormals && !input.normalBuffer.defined();

    // When smooth normals state changes (added or removed), promote to kUpdateBVH so the vertex
    // data is re-interleaved and the smooth normals dispatch runs (or original normals are restored).
    if (needsSmoothNormals != output.smoothNormalsApplied && result == ObjectCacheState::kUpdateInstance) {
      result = ObjectCacheState::kUpdateBVH;
    }
    if (!needsSmoothNormals) {
      output.smoothNormalsApplied = false;
    }

    // Vertices cached without a color are rebuilt to take one when a draw brings a color buffer,
    // since their layout can differ from the draw's.
    if (input.color0Buffer.defined() && !output.color0Buffer.defined() && !output.hiddenColor0Buffer.defined() &&
        result == ObjectCacheState::kUpdateInstance) {
      result = ObjectCacheState::kUpdateBVH;
    }

    const bool copiesVertices = result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH;
    const std::shared_ptr<const RasterGeometry> vramGeometry = copiesVertices ? promoteReplacement(ctx, drawCallState) : nullptr;
    const RasterGeometry& vertexSource = vramGeometry != nullptr ? *vramGeometry : input;
    const bool isSkinned = output.lastBoneHash != 0;
    // Shared with the BLAS build budget's estimate of a first build's memory.
    const RtxGeometryUtils::BlasInputLayout layout = RtxGeometryUtils::getBlasInputLayout(input, vertexSource, forceNormals);
    const size_t vertexStride = layout.vertexStride;

    auto memoryCategory = drawCallState.isGeometryOverriden()
      ? DxvkMemoryStats::Category::RTXReplacementGeometry
      : DxvkMemoryStats::Category::RTXAccelerationStructure;

    // NV-DXVK start: batched geometry interleaving
    // The GPU interleave can be deferred to scene preparation unless something consumes the output
    // earlier in the frame: the skinning dispatch (recorded right after this on its own context) reads it.
    const bool deferGpuInterleave =
      !(drawCallState.getSkinningState().numBones > 0 && input.numBonesPerVertex > 0);
    // NV-DXVK end

    switch (result) {
      case ObjectCacheState::KBuildBVH: {
        // Set up the ideal vertex params, if input vertices are interleaved, it's safe to assume the positionBuffer stride is the vertex stride
        output.vertexCount = input.vertexCount;

        const size_t vertexBufferSize = output.vertexCount * vertexStride;

        // Set up the ideal index params
        output.indexCount = RtxGeometryUtils::getBlasIndexCount(input, layout);
        const VkIndexType indexBufferType = RtxGeometryUtils::getBlasIndexType(input, layout);
        const size_t indexStride = (indexBufferType == VK_INDEX_TYPE_UINT16) ? 2 : 4;

        // Make sure we're not stomping something else...
        assert(output.indexCacheBuffer == nullptr && output.historyBuffer[0] == nullptr);

        DxvkBufferCreateInfo info = {};
        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
        info.access = VK_ACCESS_TRANSFER_WRITE_BIT;

        if (!RtxGeometryUtils::firstBuildCopiesIndices(layout, vramGeometry != nullptr)) {
          // The BLAS reads the promoted indices directly.
          const RasterBuffer& indices = vramGeometry->indexBuffer;
          output.indexCacheBuffer = indices.buffer();
          output.indexBuffer = RaytraceBuffer(DxvkBufferSlice(indices), indices.offsetFromSlice(), indices.stride(), indices.indexType());
        } else {
          auto indexInfo = info;
          indexInfo.size = align(output.indexCount * indexStride, CACHE_LINE_SIZE);
          if (layout.indicesReadableInPlace) {
            // The init barrier must make copied indices visible to the smooth normals pass and BLAS builds.
            indexInfo.stages |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            indexInfo.access |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
          }
          output.indexCacheBuffer = m_device->createBuffer(
            indexInfo, memoryProperty, memoryCategory, "Index Cache Buffer");

          if (!RtxGeometryUtils::cacheIndexDataOnGPU(ctx, input, output)) {
            ONCE(Logger::err("processGeometryInfo: failed to cache index data on GPU"));
            return ObjectCacheState::kInvalid;
          }

          output.indexBuffer = RaytraceBuffer(DxvkBufferSlice(output.indexCacheBuffer), 0, indexStride, indexBufferType);
        }

        if (!RtxGeometryUtils::firstBuildCopiesVertices(layout, vramGeometry != nullptr, isSkinned)) {
          // The BLAS reads the promoted vertices directly.
          output.historyBuffer[0] = vramGeometry->positionBuffer.buffer();
          RtxGeometryUtils::processGeometryBuffers(*vramGeometry, output);
        } else {
          info.size = align(vertexBufferSize, CACHE_LINE_SIZE);
          output.historyBuffer[0] = m_device->createBuffer(info, memoryProperty, memoryCategory, "Geometry Buffer");

          RtxGeometryUtils::cacheVertexDataOnGPU(ctx, vertexSource, output, forceNormals, deferGpuInterleave);
        }
        break;
      }
      case ObjectCacheState::kUpdateBVH: {
        bool invalidateHistory = false;

        // Stride changed, so we must recreate the previous buffer and use identical data
        if (output.historyBuffer[0]->info().size != align(vertexStride * input.vertexCount, CACHE_LINE_SIZE)) {
          auto desc = output.historyBuffer[0]->info();
          desc.size = align(vertexStride * input.vertexCount, CACHE_LINE_SIZE);
          output.historyBuffer[0] = m_device->createBuffer(desc, memoryProperty, memoryCategory, "Geometry Buffer");

          // Invalidate the current buffer
          output.historyBuffer[1] = nullptr;

          // Mark this object for realignment
          invalidateHistory = true;
        }

        // Use the previous updates vertex data for previous position lookup
        std::swap(output.historyBuffer[0], output.historyBuffer[1]);

        if (output.historyBuffer[0].ptr() == nullptr) {
          // First frame this object has been dynamic need to allocate a 2nd frame of data to preserve history.
          output.historyBuffer[0] = m_device->createBuffer(output.historyBuffer[1]->info(), memoryProperty, memoryCategory, "Geometry Buffer");
        } 

        // The history invalidation below copies the freshly written buffer, so it cannot be deferred then.
        RtxGeometryUtils::cacheVertexDataOnGPU(ctx, vertexSource, output, forceNormals, deferGpuInterleave && !invalidateHistory);

        // Sometimes, we need to invalidate history, do that here by copying the current buffer to the previous..
        if (invalidateHistory) {
          ctx->copyBuffer(output.historyBuffer[1], 0, output.historyBuffer[0], 0, output.historyBuffer[1]->info().size);
        }

        // Assign the previous buffer using the last slice (copy most params from the position, just change buffer)
        output.previousPositionBuffer = RaytraceBuffer(DxvkBufferSlice(output.historyBuffer[1], 0, output.positionBuffer.length()), output.positionBuffer.offsetFromSlice(), output.positionBuffer.stride(), output.positionBuffer.vertexFormat());
        break;
      }
      default:
        break;
    }

    // A draw can drop its color buffer, as rtx.ignoreBakedLightingTextures does, and a later draw can bring it back.
    // Vertices that are not rebuilt keep the color meanwhile, so it is only hidden from the geometry's surfaces.
    const bool rebuilt = result != ObjectCacheState::kUpdateInstance;
    if (rebuilt) {
      output.hiddenColor0Buffer = RaytraceBuffer();
    }
    if (output.color0Buffer.defined() && !input.color0Buffer.defined()) {
      if (!rebuilt) {
        output.hiddenColor0Buffer = output.color0Buffer;
      }
      output.color0Buffer = RaytraceBuffer();
    } else if (output.hiddenColor0Buffer.defined() && input.color0Buffer.defined()) {
      output.color0Buffer = output.hiddenColor0Buffer;
      output.hiddenColor0Buffer = RaytraceBuffer();
    }

    return result;
  }


  void SceneManager::onFrameEnd(Rc<DxvkContext> ctx, bool raytracedThisFrame) {
    ScopedCpuProfileZone();

    // NV-DXVK start: batched smooth normals
    // Normally drained by prepareSceneData; frames that skipped scene preparation (no valid camera,
    // shaders still compiling) must not leave a geometry with its normals never smoothed.
    m_device->getCommon()->metaGeometryUtils().flushSmoothNormals(ctx);
    // NV-DXVK end

    // Light conversions use replacements and rtx options, which change at frame end
    m_convertedD3DLights.clear();

    if (m_gpuResidentScene != nullptr) {
      manageTextureVram();
      m_geo2replacement.clear();

      gpuResidentSceneEndFrame(*m_gpuResidentScene, *this);
      m_cameraManager.onFrameEnd();
      if (raytracedThisFrame) {
        m_graphManager.update(ctx);
      }
      return;
    }

    // Commit this frame's texture registrations for preserve next frame. Must run before
    // manageTextureVram(), which may clear the cache and bump the generation so the
    // following frame takes the dynamic path for every draw call.
    m_textureCacheGenerationValidForPreserve =
        m_device->getCommon()->getTextureManager().getTextureCacheGeneration();

    manageTextureVram();

    m_geo2replacement.clear();

    // Update graphs before applying any hot-reload: invalidateChangedReplacements runs
    // below and marks GraphInstances for GC in the same frame-end, but garbageCollection
    // only runs at the start of the next frame (in prepareSceneData). Running update here
    // ensures it always operates on fully valid instances with live backing data.
    // RtxOptions will still be pending, so any changes to them will apply next frame.
    if (raytracedThisFrame) {
      m_graphManager.update(ctx);
    }

    AssetChanges changes;
    const bool changedSync = m_pReplacer->checkForChanges(ctx);
    const bool appliedRebuild = m_pReplacer->applyPendingRebuilds(ctx, changes);
    const bool sceneCleared = m_enqueueDelayedClear || changedSync;
    if (sceneCleared) {
      clear(ctx, true);
      m_enqueueDelayedClear = false;
    } else if (appliedRebuild) {
      invalidateChangedReplacements(changes);
    }

    // After the clear above, so that a cleared scene plans from scratch.
    // Only a ray-traced frame builds BLASes. Planning on other frames would grant work that the next scene pass builds all at once.
    if (raytracedThisFrame) {
      m_blasBuildBudget.planNextFrame(*m_device, m_accelManager, m_device->getCurrentFrameId(), m_cameraManager.getLastCameraCutFrameId());
    }

    m_cameraManager.onFrameEnd();
    // The exporter is skipped on a cleared frame, because clear() emptied the instance table
    // and an empty snapshot would look like a camera that sees nothing.
    // A request left queued gets a real answer on the next frame.
    // It runs before InstanceManager::onFrameEnd, which resets the surface indices it reports.
    if (raytracedThisFrame && !sceneCleared) {
      m_visibleSetExporter.onFrameEnd(m_cameraManager, m_instanceManager.getInstanceTable(), m_accelManager.getOrderedInstances(),
                                      *getAssetReplacer(), m_device->getCommon()->metaDebugView().ObjectPicking,
                                      m_device->getCurrentFrameId());
    }
    m_instanceManager.onFrameEnd();
    m_previousFrameSceneAvailable = raytracedThisFrame && !sceneCleared && RtxOptions::enablePreviousTLAS();

    if (raytracedThisFrame) {
      std::lock_guard lock { m_drawCallMeta.mutex };
      const uint8_t curTick = m_drawCallMeta.ticker;
      const uint8_t nextTick = (m_drawCallMeta.ticker + 1) % m_drawCallMeta.MaxTicks;

      m_drawCallMeta.ready[curTick] = true;

      m_drawCallMeta.infos[nextTick].clear();
      m_drawCallMeta.ready[nextTick] = false;
      m_drawCallMeta.ticker = nextTick;
    }

    m_terrainBaker->onFrameEnd(ctx);
    m_ue3CompositeBaker->onFrameEnd(ctx, m_device->getCurrentFrameId());
    m_glassPanels->onFrameEnd(ctx, m_device->getCurrentFrameId());

    if (m_opacityMicromapManager) {
      m_opacityMicromapManager->onFrameEnd();
    }

    m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
    m_fogStartInMediumMaterialIndex_inCache = UINT32_MAX;
    m_startInMediumMaterialIndex_inCache = UINT32_MAX;
    m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
    m_sludgeWaterMaterialIndex_inCache = kInvalidMaterialCacheIndex;

    if (m_uniqueObjectSearchDistance != RtxOptions::uniqueObjectDistance()) {
      m_uniqueObjectSearchDistance = RtxOptions::uniqueObjectDistance();
      m_drawCallTracker.rebuildSpatialMaps(m_uniqueObjectSearchDistance * 2.f);
    }

    // Not currently safe to cache these across frames (due to texture indices and rtx options potentially changing)
    m_preCreationSurfaceMaterialMap.clear();

    // Clear replacement material hashes before the next frame.  These are used by components, so must clear after graphManager updates.
    clearFrameReplacementMaterialHashes();
    
    // Clear mesh hashes before the next frame.  These are used by components, so must clear after graphManager updates.
    clearFrameMeshHashes();

    // Keep recording across short gaps while the D3D9 thread runs ahead of the graph update.
    constexpr uint32_t kHashUsageGraceFrames = 2;
    if (m_hashUsageConsumerSeen.exchange(false, std::memory_order_relaxed)) {
      m_framesSinceHashUsageConsumer = 0;
    } else if (m_framesSinceHashUsageConsumer <= kHashUsageGraceFrames) {
      ++m_framesSinceHashUsageConsumer;
    }
    m_trackHashUsage.store(!RtxOptions::trackHashUsageOnlyWhenNeeded() || m_framesSinceHashUsageConsumer <= kHashUsageGraceFrames,
                           std::memory_order_relaxed);

    // Reset the fog state to get it re-discovered on the next frame
    ImGUI::SetFogStates(m_fogStates, m_fog.getHash());
    m_fog = FogState();
    m_fogStates.clear();
    
    // Any drawcall translation invalidation has been consumed by this point. Clear the flag before new dirty options are processed.
    RtxOptionManager::clearDrawcallTranslationInvalid();
  }

  std::unordered_set<XXH64_hash_t> uniqueHashes;

  // [RTX-ReplacementResolve] and [RTX-ReplacementFlap] (rtx.logReplacementResolution,
  // rtx.replacementDebugHashes): the last resolution per material family and per mesh, so a change can
  // be logged with the hashes that attribute it to an identity tier.
  namespace replacement_diag {
    // Per-family log caps: without them an identity oscillating between two hashes would
    // emit a flap warning on every draw. Tracked families get a higher budget.
    constexpr uint32_t kMaxLogsPerFamily = 16;
    constexpr uint32_t kMaxLogsPerTrackedFamily = 64;

    struct MaterialResolutionRecord {
      XXH64_hash_t materialHash = kEmptyHash;
      XXH64_hash_t textureSetShaderHash = kEmptyHash;
      bool found = false;
      bool valid = false;
      uint32_t logsEmitted = 0;
    };

    struct MeshResolutionRecord {
      XXH64_hash_t materialHash = kEmptyHash;
      XXH64_hash_t meshKey = kEmptyHash;
      bool found = false;
      bool valid = false;
      uint32_t logsEmitted = 0;
    };

    struct MeshGeometryRecord {
      XXH64_hash_t geometryHash = kEmptyHash;
      XXH64_hash_t positionsHash = kEmptyHash;
      bool valid = false;
      uint32_t logsEmitted = 0;
    };

    static fast_unordered_cache<MaterialResolutionRecord> s_materialResolutionByFamily;
    static fast_unordered_cache<MeshResolutionRecord> s_meshResolutionByGeometry;
    static fast_unordered_cache<MeshGeometryRecord> s_meshGeometryByTopology;

    static bool isTracked(std::initializer_list<XXH64_hash_t> hashes) {
      const fast_unordered_set& dbg = RtxOptions::replacementDebugHashes();
      if (dbg.empty()) {
        return false;
      }
      for (const XXH64_hash_t h : hashes) {
        if (h != kEmptyHash && lookupHash(dbg, h)) {
          return true;
        }
      }
      return false;
    }

    static void logMaterialResolution(const XXH64_hash_t materialHash,
                                      const XXH64_hash_t textureSetShaderHash,
                                      const XXH64_hash_t textureHash,
                                      const XXH64_hash_t materialShaderSeed,
                                      const bool found,
                                      const char* matchedTier) {
      const bool logAll = RtxOptions::logReplacementResolution();
      if (!logAll && RtxOptions::replacementDebugHashes().empty()) {
        return;
      }
      const bool tracked = isTracked({ materialHash, textureSetShaderHash, textureHash });
      if (!logAll && !tracked) {
        return;
      }
      // Family = (texture, MIC shader seed): distinct materials legitimately sharing a
      // texture (e.g. a plain and a two-texture-blend variant of the same surface) must
      // not alias into one family, or their alternation reads as false identity drift.
      XXH64_hash_t familyKey = textureHash != kEmptyHash ? textureHash
                             : textureSetShaderHash != kEmptyHash ? textureSetShaderHash
                             : materialHash;
      if (materialShaderSeed != kEmptyHash) {
        familyKey = XXH3_64bits_withSeed(&familyKey, sizeof(familyKey), materialShaderSeed);
      }
      MaterialResolutionRecord& rec = s_materialResolutionByFamily[familyKey];
      const bool changed = !rec.valid || rec.found != found || rec.materialHash != materialHash;
      if (changed && rec.logsEmitted < (tracked ? kMaxLogsPerTrackedFamily : kMaxLogsPerFamily)) {
        ++rec.logsEmitted;
        const std::string state = found ? str::format("matched tier '", matchedTier, "'") : std::string("NO MATCH");
        if (!rec.valid) {
          Logger::info(str::format(
            "[RTX-ReplacementResolve] material tex=0x", std::hex, textureHash,
            " materialHash=0x", materialHash,
            " textureSetShader=0x", textureSetShaderHash, std::dec,
            " -> ", state));
        } else {
          Logger::warn(str::format(
            "[RTX-ReplacementFlap] material tex=0x", std::hex, textureHash,
            ": materialHash 0x", rec.materialHash, " -> 0x", materialHash,
            ", textureSetShader 0x", rec.textureSetShaderHash, " -> 0x", textureSetShaderHash, std::dec,
            ", resolution ", rec.found ? "matched" : "NO MATCH", " -> ", state,
            (rec.found && !found)
              ? " - an authored replacement stopped matching this material (identity drift)."
              : "."));
        }
      }
      rec.materialHash = materialHash;
      rec.textureSetShaderHash = textureSetShaderHash;
      rec.found = found;
      rec.valid = true;
    }

    static void logMeshResolution(const DrawCallState& input,
                                  const XXH64_hash_t meshReplacementKey,
                                  const bool found) {
      const bool logAll = RtxOptions::logReplacementResolution();
      if (!logAll && RtxOptions::replacementDebugHashes().empty()) {
        return;
      }
      const RasterGeometry& geometry = input.getGeometryData();
      const XXH64_hash_t geometryHash = geometry.getHashForRule(RtxOptions::geometryAssetHashRule());
      const XXH64_hash_t materialHash = input.getMaterialData().getHash();
      const XXH64_hash_t textureHash = input.getMaterialData().getColorTexture().getImageHash();
      const bool tracked = isTracked({ geometryHash, meshReplacementKey, materialHash, textureHash,
                                       input.getMaterialData().getTextureSetAndShaderHash() });
      if (!logAll && !tracked) {
        return;
      }

      // Same geometry, different material part -> the mesh key moved because material
      // identity drifted (mesh key = geometry hash XOR material hash).
      MeshResolutionRecord& rec = s_meshResolutionByGeometry[geometryHash];
      const bool changed = !rec.valid || rec.found != found || rec.meshKey != meshReplacementKey;
      if (changed && rec.logsEmitted < (tracked ? kMaxLogsPerTrackedFamily : kMaxLogsPerFamily)) {
        ++rec.logsEmitted;
        if (!rec.valid) {
          // Only log first sightings that resolve (or are tracked): most draws have no
          // mesh anchor and would flood the log otherwise.
          if (found || tracked) {
            Logger::info(str::format(
              "[RTX-ReplacementResolve] mesh key=0x", std::hex, meshReplacementKey,
              " (geometry 0x", geometryHash, " XOR material 0x", materialHash,
              ", tex=0x", textureHash, ")", std::dec,
              " -> ", found ? "replacement found" : "no replacement"));
          }
        } else {
          Logger::warn(str::format(
            "[RTX-MeshAnchorDrift] geometry 0x", std::hex, geometryHash,
            " (tex=0x", textureHash, "): material part changed 0x", rec.materialHash, " -> 0x", materialHash,
            ", mesh key 0x", rec.meshKey, " -> 0x", meshReplacementKey, std::dec,
            ", resolution ", rec.found ? "found" : "none", " -> ", found ? "found" : "none",
            (rec.found && !found)
              ? " - an authored mesh/light anchor stopped matching (material identity drift)."
              : "."));
        }
      }
      rec.materialHash = materialHash;
      rec.meshKey = meshReplacementKey;
      rec.found = found;
      rec.valid = true;

      // Same material and index/descriptor topology, different positions hash -> the
      // geometry part itself is unstable (dynamic/CPU-morphed vertex data on skinned
      // meshes), which makes mesh anchors on this mesh unmatchable across sessions.
      const XXH64_hash_t indicesHash = geometry.hashes[HashComponents::Indices];
      const XXH64_hash_t descriptorHash = geometry.hashes[HashComponents::GeometryDescriptor];
      const XXH64_hash_t positionsHash = geometry.hashes[HashComponents::VertexPosition];
      XXH64_hash_t topologyKey = XXH3_64bits_withSeed(&indicesHash, sizeof(indicesHash), materialHash);
      topologyKey = XXH3_64bits_withSeed(&descriptorHash, sizeof(descriptorHash), topologyKey);
      MeshGeometryRecord& geoRec = s_meshGeometryByTopology[topologyKey];
      if (geoRec.valid && geoRec.geometryHash != geometryHash &&
          geoRec.logsEmitted < (tracked ? kMaxLogsPerTrackedFamily : kMaxLogsPerFamily)) {
        ++geoRec.logsEmitted;
        Logger::warn(str::format(
          "[RTX-MeshAnchorDrift] geometry positions drift for tex=0x", std::hex, textureHash,
          " (material 0x", materialHash, ", indices 0x", indicesHash, " stable):",
          " positions 0x", geoRec.positionsHash, " -> 0x", positionsHash,
          ", geometry asset hash 0x", geoRec.geometryHash, " -> 0x", geometryHash, std::dec,
          " - vertex data is not stable, so mesh anchors on this mesh change per pose/session."));
      }
      geoRec.geometryHash = geometryHash;
      geoRec.positionsHash = positionsHash;
      geoRec.valid = true;
    }
  }

  // See "First person and the player model" in UE3Compatibility.md.
  void SceneManager::classifyPlayerModelMeshSection(DrawCallState& drawCallState) {
    const void* pMesh = drawCallState.getGeometryData().ue3MeshIndexBuffer;

    // Foreground sections use depth priority and held-equipment pairing instead of the body vote.
    if (pMesh == nullptr || drawCallState.isUe3ForegroundDpg || !RtxOptions::PlayerModel::autoDetectMeshSections()) {
      return;
    }

    const PlayerModelMeshClassifier::Change change = m_playerModelMeshClassifier.classifySection(
      pMesh,
      drawCallState.getGeometryData().getHashForRule<rules::TopologicalHash>(),
      drawCallState.getMaterialData().getHash(),
      drawCallState.testCategoryFlags(InstanceCategories::ThirdPersonPlayerModel));

    CategoryFlags& categories = drawCallState.modifyCategoryFlags();
    if (change == PlayerModelMeshClassifier::Change::AddPlayerModel) {
      // ViewModel is cleared for the same reason as for a geometry tag (see setupCategoriesForGeometry).
      categories.set(InstanceCategories::ThirdPersonPlayerModel);
      categories.clr(InstanceCategories::ViewModel);
    } else if (change == PlayerModelMeshClassifier::Change::RemovePlayerModel) {
      categories.clr(InstanceCategories::ThirdPersonPlayerModel, InstanceCategories::ThirdPersonPlayerBody);
    }
  }

  void SceneManager::submitDrawState(Rc<DxvkContext> ctx, const DrawCallState& input, const MaterialData* overrideMaterialData) {
    ScopedCpuProfileZone();
    if (m_gpuResidentScene != nullptr) {
      ONCE(Logger::warn("[RTX] D3D9 geometry is not ray traced while rtx.gpuResidentScene is enabled."));
      return;
    }
    if (m_bufferCache.getTotalCount() >= kBufferCacheLimit && m_bufferCache.getActiveCount() >= kBufferCacheLimit) {
      ONCE(Logger::info("[RTX-Compatibility-Info] This application is pushing more unique buffers than is currently supported - some objects may not raytrace."));
      return;
    }

    if (input.getFogState().mode != D3DFOG_NONE) {
      XXH64_hash_t fogHash = input.getFogState().getHash();
      if (m_fogStates.find(fogHash) == m_fogStates.end()) {
        // Only do anything if we haven't seen this fog before.
        m_fogStates[fogHash] = input.getFogState();

        std::shared_ptr<MaterialData> pFogReplacement = m_pReplacer->getReplacementMaterial(fogHash);
        if (pFogReplacement) {
          // Track this replacement material hash for hash checking
          trackReplacementMaterialHash(fogHash);
          // Fog has been replaced by a translucent material to start the camera in,
          // meaning that it was being used to indicate 'underwater' or something similar.
          if (pFogReplacement->getType() != MaterialDataType::Translucent) {
            Logger::warn(str::format("Fog replacement materials must be translucent.  Ignoring material for ", std::hex, m_fog.getHash()));
          } else {
            uint32_t id = UINT32_MAX;
            createSurfaceMaterial(*pFogReplacement, input, &id);
            assert(id != UINT32_MAX);
            m_fogStartInMediumMaterialIndex_inCache = id;
          }
        } else if (m_fog.mode == D3DFOG_NONE) {
          // render the first unreplaced fog.
          m_fog = input.getFogState();
        }
      }
    }

    // Include foreground equipment whose camera depends on the rest of the scene.
    if ((input.cameraType == CameraType::ViewModel && input.canPairHeldEquipment()) || input.isUe3ForegroundEquipment()) {
      m_viewModelTopologyHashes.insert(input.getOriginalGeometryData().getHashForRule<rules::TopologicalHash>());
    }

    const XXH64_hash_t activeReplacementHash = input.getHash(RtxOptions::geometryAssetHashRule());
    
    // Track this mesh hash for mesh hash checking
    trackMeshHash(activeReplacementHash);

    std::shared_ptr<const ReplacementBucket> pReplacements = m_pReplacer->getReplacementsForMesh(activeReplacementHash);

    // TODO (REMIX-656): Remove this once we can transition content to new hash
    if ((RtxOptions::geometryHashGenerationRule() & rules::LegacyAssetHash0) == rules::LegacyAssetHash0) {
      if (!pReplacements) {
        const XXH64_hash_t legacyHash = input.getHashLegacy(rules::LegacyAssetHash0);
        trackMeshHash(legacyHash);
        pReplacements = m_pReplacer->getReplacementsForMesh(legacyHash);
        if (RtxOptions::logLegacyHashReplacementMatches() && pReplacements && uniqueHashes.find(legacyHash) == uniqueHashes.end()) {
          uniqueHashes.insert(legacyHash);
          Logger::info(str::format("[Legacy-Hash-Replacement] Found a mesh referenced from legacyHash0: ", std::hex, legacyHash, ", new hash: ", std::hex, activeReplacementHash));
        }
      }
    }

    if ((RtxOptions::geometryHashGenerationRule() & rules::LegacyAssetHash1) == rules::LegacyAssetHash1) {
      if (!pReplacements) {
        const XXH64_hash_t legacyHash = input.getHashLegacy(rules::LegacyAssetHash1);
        trackMeshHash(legacyHash);
        pReplacements = m_pReplacer->getReplacementsForMesh(legacyHash);
        if (RtxOptions::logLegacyHashReplacementMatches() && pReplacements && uniqueHashes.find(legacyHash) == uniqueHashes.end()) {
          uniqueHashes.insert(legacyHash);
          Logger::info(str::format("[Legacy-Hash-Replacement] Found a mesh referenced from legacyHash1: ", std::hex, legacyHash, ", new hash: ", std::hex, activeReplacementHash));
        }
      }
    }

    replacement_diag::logMeshResolution(input, activeReplacementHash, pReplacements != nullptr);

    // A rigid part is moved by its bone in its own instance transform (RasterGeometry::rigidBone).
    // Its motion vectors come from that instance's previous transform, so each draw must keep its own instance.
    // Instances of a skinned mesh can share one objectToWorld and differ only in their bones, so the bones decide between them.
    const std::vector<uint32_t>* pRigidBones = pReplacements != nullptr && !pReplacements->rigidBones.empty() ? &pReplacements->rigidBones : nullptr;
    ReplacementInstance* replacementInstance = m_drawCallTracker.findOrCreateReplacementInstance(
        input, m_rayPortalManager, overrideMaterialData, pRigidBones);

    const uint32_t currentFrameId = m_device->getCurrentFrameId();
    const bool secondSubmissionThisFrame = (replacementInstance->frameLastSeen == currentFrameId);

    if (pReplacements && !pReplacements->stale) {
      auto& geometryInitializer = m_device->getCommon()->getGeometryInitializer();

      // Check if replacement geometries are ready
      for (auto& replacement : pReplacements->replacements) {
        if (!replacement.geometry) {
          continue;
        }

        GeometryInitializer::setLastUsedFrame(replacement.geometry, currentFrameId);

        if (!geometryInitializer.isReady(replacement.geometry)) {
          // Not ready yet - schedule replacement geometry initialization
          geometryInitializer.scheduleInitialize(replacement.geometry);
          pReplacements = nullptr;
        }
      }
    }

    // A ready replacement keeps drawing its original mesh until the BLAS build budget admits it.
    // Skinned draws, such as view models and characters, are not budgeted: they build or refit their BLASes every frame anyway.
    // Only meshes that draw with a material that is not ignored build a BLAS, with the materials drawReplacements gives them.
    // A mesh that this replacement still has an instance of, for example one kept alive by anti-culling, keeps its BLAS.
    if (pReplacements && !pReplacements->stale && input.getSkinningState().boneHash == 0 &&
        m_blasBuildBudget.needsAdmission(*pReplacements, currentFrameId)) {
      const MaterialData drawMaterial = determineMaterialData(overrideMaterialData, input);
      const MaterialData* pMaterial = &drawMaterial;
      const bool active = replacementInstance->activeReplacements == pReplacements;
      std::vector<bool> buildsGeometry(pReplacements->replacements.size());
      for (size_t i = 0; i < buildsGeometry.size(); ++i) {
        const AssetReplacement& replacement = pReplacements->replacements[i];
        if (const MaterialData* pReplacementMaterial = getReplacementMeshMaterial(replacement)) {
          pMaterial = pReplacementMaterial;
        }
        const bool instanced = active && i < replacementInstance->prims.size() && replacementInstance->prims[i].getInstance() != nullptr;
        buildsGeometry[i] = replacement.geometry != nullptr && !pMaterial->getIgnored() && !instanced;
      }
      if (!m_blasBuildBudget.admit(pReplacements, buildsGeometry, input, currentFrameId)) {
        pReplacements = nullptr;
      }
    }

    // Preserve path: L1 means this draw still matches the same ReplacementInstance by identity; replacer reload is
    // expected to clear the draw-call tracker (see SceneManager::clear), so we do not re-verify mesh prims or
    // activeReplacements pointers every frame. If a path exists where replacements bind without a clear, use dynamic
    // (drawReplacements) for that transition -- drawReplacements already reconciles activeReplacements and prims.
    //
    // Static path reuses BlasEntry::modifiedGeometryData as-is, valid only if no other draw this
    // frame rebuilt it (kUpdateBVH); frameLastUpdated tracks that, while frameLastTouched also
    // fires for exact-match sibling draws that share a BlasEntry without rebuilding it.
    auto blasAlreadyTouchedByOtherDraw = [replacementInstance, currentFrameId]() -> bool {
      for (const auto& prim : replacementInstance->prims) {
        RtInstance* inst = prim.getInstance();
        if (inst == nullptr) {
          continue;
        }
        BlasEntry* pBlas = inst->getBlas();
        if (pBlas == nullptr) {
          continue;
        }
        if (pBlas->frameLastUpdated == currentFrameId) {
          return true;
        }
      }
      return false;
    };

    // Per-frame override materials (terrain bake, etc.) can introduce particle systems
    // without a prior dynamic update on this RI.
    const bool overrideMaterialHasParticles = overrideMaterialData != nullptr
        && overrideMaterialData->getParticleSystemDesc() != nullptr;

    // Preserve can only reuse prims from the current bucket. The dynamic path
    // installs the new bucket before processing any of its children.
    const bool activeReplacementsMatch =
        replacementInstance->activeReplacements.get() == pReplacements.get();

    // Terrain draws share a per-frame override OpaqueMaterialData built from the
    // TerrainBaker cascade set. Cascade images don't carry a stable identity hash,
    // so MaterialData::getHash() doesn't change when the cascade set grows or shrinks
    // (e.g. when the normal cascade is first added on top of an albedo-only set on
    // an earlier frame). The preserve path would then reuse the surfaceMaterialIndex
    // computed before the new cascade textures existed, leaving the secondary
    // texture slots invalid. Force the dynamic path on any frame in which a cascade
    // image was created or resized; subsequent stable frames take the preserve path
    // with the freshly built RtSurfaceMaterial.
    const bool terrainCascadesJustChanged =
        input.getCategoryFlags().test(InstanceCategories::Terrain) &&
        m_terrainBaker->cascadeCompositionChangedThisFrame();

    const bool cachedTexturesValidForPreserve =
        m_device->getCommon()->getTextureManager().getTextureCacheGeneration() ==
        m_textureCacheGenerationValidForPreserve;

    const XXH64_hash_t legacyMaterialIdentityHash = input.getMaterialData().computeIdentityHash();
    const bool legacyMaterialIdentityHashMatch =
        replacementInstance->legacyMaterialIdentityHash == legacyMaterialIdentityHash;

    const bool usePreservePath =
        RtxOptions::enablePreservePath() &&
        replacementInstance->root.getInstance() != nullptr &&
        replacementInstance->dirtyFlags.isClear() &&
        !RtxOptionManager::isDrawcallTranslationInvalid() &&
        !secondSubmissionThisFrame &&
        !input.getCategoryFlags().test(InstanceCategories::ParticleEmitter) &&
        !RtxOptions::shouldConvertToLight(input.getMaterialData().getHash()) &&
        !blasAlreadyTouchedByOtherDraw() &&
        !overrideMaterialHasParticles&&
        activeReplacementsMatch &&
        legacyMaterialIdentityHashMatch &&
        !terrainCascadesJustChanged &&
        cachedTexturesValidForPreserve;

    if (RtxOptions::logDynamicGeometryStats()) {
      using Path = SubmissionPath;
      using Dirty = ReplacementInstance::DirtyFlag;
      const auto& dirty = replacementInstance->dirtyFlags;
      Path path = Path::Preserve;
      if (!usePreservePath) {
        if (!RtxOptions::enablePreservePath()) {
          path = Path::PreserveDisabled;
        } else if (replacementInstance->prims.empty()) {
          path = Path::NewInstance;
        } else if (dirty.test(Dirty::Transform)) {
          path = Path::TransformChanged;
        } else if (dirty.test(Dirty::VertexPosHash)) {
          path = Path::VertexPositionsChanged;
        } else if (dirty.test(Dirty::MaterialHash)) {
          path = Path::MaterialHashChanged;
        } else if (dirty.test(Dirty::Other)) {
          path = Path::OtherLookupDrift;
        } else if (dirty.test(Dirty::ParticleSystem)) {
          path = Path::ParticleSystem;
        } else if (RtxOptionManager::isDrawcallTranslationInvalid()) {
          path = Path::OptionChanged;
        } else if (secondSubmissionThisFrame) {
          path = Path::SecondSubmission;
        } else if (input.getCategoryFlags().test(InstanceCategories::ParticleEmitter)) {
          path = Path::ParticleEmitter;
        } else if (RtxOptions::shouldConvertToLight(input.getMaterialData().getHash())) {
          path = Path::ConvertToLight;
        } else if (blasAlreadyTouchedByOtherDraw()) {
          path = Path::SharedBlasUpdated;
        } else if (overrideMaterialHasParticles) {
          path = Path::OverrideParticles;
        } else if (!activeReplacementsMatch) {
          path = Path::ReplacementsChanged;
        } else if (!legacyMaterialIdentityHashMatch) {
          path = Path::MaterialIdentityChanged;
        } else if (terrainCascadesJustChanged) {
          path = Path::TerrainCascades;
        } else {
          path = Path::TextureCacheGeneration;
        }
      }
      ++m_submissionPathCounts[static_cast<size_t>(path)];
    }


    if (usePreservePath) {
      preserveReplacementInstance(ctx, input, pReplacements, replacementInstance);
    } else {
      // Any RtxOption read inside the dynamic update should force a full update when changed.
      RTX_OPTION_INVALIDATION_SCOPE(RtxOptionFlags::InvalidatesDrawcallTranslation);
      MaterialData renderMaterialData = determineMaterialData(overrideMaterialData, input);
      if (!activeReplacementsMatch) {
        replacementInstance->setup({}, pReplacements ? pReplacements->replacements.size() : 0, pReplacements);
      }

      // Recompute dynamic-feature bits on each dynamic update.
      replacementInstance->dirtyFlags.clr(ReplacementInstance::kDynamicFeatureMask);

      // Create / process: full geometry cache and instance update.
      if (pReplacements != nullptr) {
        drawReplacements(ctx, &input, pReplacements, renderMaterialData, replacementInstance);
      } else {
        RtInstance* existingInstance = (replacementInstance->prims.size() > 0)
            ? replacementInstance->prims[0].getInstance() : nullptr;

        RtInstance* instance = processDrawCallState(ctx, input, renderMaterialData,
            *replacementInstance, existingInstance, nullptr);
        if (instance != nullptr) {
          if (replacementInstance->root.getUntyped() == nullptr) {
            replacementInstance->setup(PrimInstance(instance, PrimInstance::Type::Instance), 1, nullptr);
          }
          if (replacementInstance->prims[0].getUntyped() != instance) {
            instance->getPrimInstanceOwner().setReplacementInstance(replacementInstance, 0, instance,
                PrimInstance::Type::Instance);
          }
        }
      }
      replacementInstance->legacyMaterialIdentityHash = legacyMaterialIdentityHash;
    }

    replacementInstance->frameLastSeen = currentFrameId;
    replacementInstance->categoryFlags = input.getCategoryFlags().raw();
    // UE3 vertex shaders provide a bone position without setting the fixed-function bone count.
    replacementInstance->isSkinned = input.getSkinningState().numBones > 0 || input.hasSkinnedWorldAnchor();

    // On the first submission of a new frame, refresh the cached source buffer from this draw. Only
    // the first submission updates it, so the identity is deterministic (the first pass's buffer).
    if (!secondSubmissionThisFrame) {
      replacementInstance->sourceVertexBufferAddress = input.getGeometryData().sourceVertexBufferAddress;
    }

    // Cache this submission's texture-coordinate projection so that next frame's
    // computeDirtyFlags can detect drift. Writing here (after either path has run)
    // mirrors how objectToWorld is updated downstream of the dirty-flag check.
    replacementInstance->textureTransform = input.getTransformData().textureTransform;
    replacementInstance->texgenMode = input.getTransformData().texgenMode;

    // For standalone draw calls, store the object-space bounding box for anti-culling.
    // For replacement draw calls, the aggregate AABB is computed inside drawReplacements.
    if (pReplacements == nullptr) {
      const auto& geoBBox = input.getGeometryData().boundingBox;
      if (geoBBox.isValid()) {
        replacementInstance->geometryBoundingBox = geoBBox;
        replacementInstance->objectToWorld = input.getTransformData().objectToWorld;
      }
    }
  }

  MaterialData SceneManager::determineMaterialData(const MaterialData* overrideMaterialData, const DrawCallState& input) {
    ScopedCpuProfileZone();
    // First see if we have an explicit override
    if (overrideMaterialData != nullptr) {
      MaterialData renderMaterialData = *overrideMaterialData;
      renderMaterialData.m_isReplacement = true;
      return renderMaterialData;
    } 

    // test if any direct material replacements exist
    //
    // UE3 materials look up their materialHash (shader, texture set and constants), then their
    // textureSetShaderHash (every sibling, constants ignored), then the colour texture hash, so the most
    // specific anchor wins. Every tier is a pure function of the draw.
    // A raytraced camera draw also looks up its render target right after the materialHash.
    const LegacyMaterialData& inputMaterial = input.getMaterialData();
    const XXH64_hash_t materialHash = inputMaterial.getHash();
    const XXH64_hash_t textureHash = inputMaterial.getColorTexture().getImageHash();
    const XXH64_hash_t textureSetShaderHash = inputMaterial.getTextureSetAndShaderHash();

    const char* matchedTier = "material";
    std::shared_ptr<MaterialData> pReplacementMaterial = input.findMaterialReplacement(
      [this, materialHash, &matchedTier](XXH64_hash_t hash) {
        matchedTier = hash == materialHash ? "material" : "camera";
        return m_pReplacer->getReplacementMaterial(hash);
      });

    if (pReplacementMaterial == nullptr &&
        textureSetShaderHash != kEmptyHash && textureSetShaderHash != materialHash) {
      pReplacementMaterial = m_pReplacer->getReplacementMaterial(textureSetShaderHash);
      matchedTier = "textureSet+shader";
    }

    if (pReplacementMaterial == nullptr &&
        textureHash != kEmptyHash && textureHash != materialHash && textureHash != textureSetShaderHash) {
      pReplacementMaterial = m_pReplacer->getReplacementMaterial(textureHash);
      matchedTier = "texture";
    }

    replacement_diag::logMaterialResolution(materialHash, textureSetShaderHash, textureHash,
                                            inputMaterial.m_pixelShaderHashForMaterialInstance,
                                            pReplacementMaterial != nullptr, matchedTier);

    if (pReplacementMaterial != nullptr) {
      if (Logger::logLevel() <= LogLevel::Debug && materialHash != textureHash) {
        static fast_unordered_set s_loggedReplacementTierMaterials;
        if (s_loggedReplacementTierMaterials.insert(materialHash).second) {
          Logger::debug(str::format(
            "[RTX-Compatibility][UE3-MIC] Replacement matched at tier '", matchedTier,
            "' for materialHash=0x", std::hex, materialHash,
            " (textureSetShader=0x", textureSetShaderHash, ", texture=0x", textureHash, ")", std::dec));
        }
      }

      // Make a copy - dont modify the replacement data.
      MaterialData renderMaterialData = *pReplacementMaterial;
      // merge in the input material from game
      renderMaterialData.mergeLegacyMaterial(input.getMaterialData());
      renderMaterialData.m_isReplacement = true;
      return renderMaterialData;
    }

    // Check if a Ray Portal override is needed
    size_t rayPortalTextureIndex;
    if (RtxOptions::getRayPortalTextureIndex(input.getMaterialData().getHash(), rayPortalTextureIndex)) {
      assert(rayPortalTextureIndex < maxRayPortalCount);
      assert(rayPortalTextureIndex < (std::numeric_limits<uint8_t>::max)());

      MaterialData renderMaterialData = input.getMaterialData().as<RayPortalMaterialData>();
      renderMaterialData.getRayPortalMaterialData().setRayPortalIndex(rayPortalTextureIndex);
      return renderMaterialData;
    }

    // Standard legacy material conversion
    return input.getMaterialData().as<OpaqueMaterialData>();
  }

  std::shared_ptr<const LegacyMaterialData> SceneManager::resolveRasterParticleMaterial(const DrawCallState& input, float& metallic) {
    if (RtxOptions::useWhiteMaterialMode()) {
      return nullptr;
    }

    // Use the same material, shader-family and texture anchors as the ray-traced draw.
    const MaterialData resolved = determineMaterialData(nullptr, input);

    // A material can spawn particles or hide its emitter even without a Particle Emitter tag.
    if (resolved.getIgnored() || resolved.getType() != MaterialDataType::Opaque || resolved.getParticleSystemDesc()) {
      return nullptr;
    }
    const auto& mat = resolved.getOpaqueMaterialData();
    metallic = mat.getMetallicConstant();
    auto draw = std::make_shared<LegacyMaterialData>(input.getMaterialData());
    if (!resolved.m_isReplacement) {
      return draw;
    }

    // The particle shader samples a single albedo and opacity map with the game's UVs.
    const TextureRef& albedo = mat.getAlbedoOpacityTexture();
    if (!albedo.isValid() || mat.getEnableEmission() || mat.getEnableThinFilm() ||
        mat.getIgnoreAlphaChannel() || mat.getSpriteSheetRows() > 1 || mat.getSpriteSheetCols() > 1 ||
        mat.getHeightTexture().isValid() || mat.getFlowNormalTexture().isValid() || mat.getNormalTexture().isValid() ||
        mat.getTangentTexture().isValid() || mat.getRoughnessTexture().isValid() ||
        mat.getSubsurfaceMeasurementDistance() > 0.f || mat.getSubsurfaceDiffusionProfile() ||
        mat.getMetallicTexture().isValid() || mat.getTextureScrollRate() != 0.f ||
        mat.getTextureScale() != Vector2(1.f) || mat.getTextureOffset() != Vector2(0.f) || mat.getTextureRotation() != 0.f) {
      return nullptr;
    }
    if (!mat.getUseLegacyAlphaState()) {
      if (!mat.getBlendEnabled() || mat.getBlendType() != BlendType::kAlpha) {
        return nullptr;
      }
      draw->blendMode.enableBlending = true;
      draw->blendMode.colorBlendOp = VK_BLEND_OP_ADD;
      draw->blendMode.colorSrcFactor = mat.getInvertedBlend() ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_SRC_ALPHA;
      draw->blendMode.colorDstFactor = mat.getInvertedBlend() ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      draw->alphaTestEnabled = mat.getAlphaTestType() != AlphaTestType::kAlways;
      draw->alphaTestCompareOp = static_cast<VkCompareOp>(mat.getAlphaTestType());
      draw->alphaTestReferenceValue = mat.getAlphaTestReferenceValue();
    }

    // Raster draws lack sampler feedback. Request residency and hold the view until submission.
    uint32_t textureIndex = 0;
    trackTexture(albedo, textureIndex, true, false);
    Rc<DxvkImageView> view(albedo.getImageView());
    if (view == nullptr) {
      return nullptr;
    }
    draw->colorTextures[0] = TextureRef(view, albedo.getUniqueKey());
    draw->colorTextureIsSrgb = imageFormatInfo(view->info().format)->flags.test(DxvkFormatFlag::ColorSpaceSrgb);
    if (resolved.getSamplerOverride() != nullptr) {
      draw->samplers[0] = resolved.getSamplerOverride();
    } else if (draw->getSampler() != nullptr) {
      DxvkSamplerCreateInfo info = draw->getSampler()->info();
      resolved.populateSamplerInfo(info);
      draw->samplers[0] = patchSampler(info.magFilter, info.addressModeU, info.addressModeV, info.addressModeW, info.borderColor);
    }
    return draw;
  }

  void SceneManager::createEffectLight(Rc<DxvkContext> ctx, const DrawCallState& input, const RtInstance* instance) {
    const float effectLightIntensity = RtxOptions::effectLightIntensity();
    if (effectLightIntensity <= 0.f)
      return;

    const RasterGeometry& geometryData = input.getGeometryData();

    const GeometryBufferData bufferData(geometryData);
    
    if (!bufferData.indexData && geometryData.indexCount > 0 || !bufferData.positionData)
      return;

    // Find centroid of point cloud.
    Vector3 centroid = Vector3();
    uint32_t counter = 0;
    if (geometryData.indexCount > 0) {
      for (uint32_t i = 0; i < geometryData.indexCount; i++) {
        const uint16_t index = bufferData.getIndex(i);
        centroid += bufferData.getPosition(index);
        ++counter;
      }
    } else {
      for (uint32_t i = 0; i < geometryData.vertexCount; i++) {
        centroid += bufferData.getPosition(i);
        ++counter;
      }
    }
    centroid /= (float) counter;
    
    const Vector4 renderingPos = input.getTransformData().objectToView * Vector4(centroid.x, centroid.y, centroid.z, 1.0f);
    // Note: False used in getViewToWorld since the renderingPos of the object is defined with respect to the game's object to view
    // matrix, not our freecam's, and as such we want to convert it back to world space using the matching matrix.
    const Vector4 worldPos{ getCamera().getViewToWorld(false) * Vector4d{ renderingPos } };

    RtLightShaping shaping{};

    float lightRadius = std::max(RtxOptions::effectLightRadius(), 1e-3f);
    const Vector3 lightPosition { worldPos.x, worldPos.y, worldPos.z };
    Vector3 lightRadiance;
    if (RtxOptions::effectLightPlasmaBall()) {
      // Todo: Make these options more configurable via config options.
      const double timeMilliseconds = static_cast<double>(GlobalTime::get().absoluteTimeMs());
      const double animationPhase = sin(timeMilliseconds * 0.006) * 0.5 + 0.5;
      lightRadiance = lerp(Vector3(1.f, 0.921f, 0.738f), Vector3(1.f, 0.521f, 0.238f), animationPhase);
    } else {
      const D3DCOLORVALUE originalColor = input.getMaterialData().getLegacyMaterial().Diffuse;
      lightRadiance = Vector3(originalColor.r, originalColor.g, originalColor.b) * RtxOptions::effectLightColor();
    }
    const float surfaceArea = 4.f * kPi * lightRadius * lightRadius;
    const float radianceFactor = 1e5f * effectLightIntensity / surfaceArea;
    lightRadiance *= radianceFactor;

    RtLight rtLight(RtSphereLight(lightPosition, lightRadiance, lightRadius, shaping));
    rtLight.isDynamic = true;

    m_lightManager.addLight(rtLight, input, RtLightAntiCullingType::MeshReplacement);
  }

  std::optional<DrawCallState> SceneManager::buildReplacementMeshDrawCallState(
      const DrawCallState& input,
      const AssetReplacement& replacement) {
    if (replacement.includeOriginal) {
      auto newDrawCallState = std::make_optional<DrawCallState>(input);
      newDrawCallState->modifyCategoryFlags() = replacement.categories.applyCategoryFlags(newDrawCallState->getCategoryFlags());
      return newDrawCallState;
    }

    if (replacement.type == AssetReplacement::eMesh) {
      auto newDrawCallState = std::make_optional<DrawCallState>(input);

      DrawCallTransforms& transforms = newDrawCallState->modifyTransformData();
      transforms.objectToWorld = transforms.objectToWorld * replacement.replacementToObject;
      transforms.objectToView = transforms.objectToView * replacement.replacementToObject;
      if (replacement.instancesToObject && !replacement.instancesToObject->empty()) {
        transforms.instancesToObject = replacement.instancesToObject;
      } else {
        transforms.instancesToObject = nullptr;
      }
      // Mesh replacements don't support these.
      transforms.textureTransform = Matrix4();
      transforms.texgenMode = TexGenMode::None;

      // RasterGeometry is a value member of MeshReplacement, not separately allocated.
      // The aliasing ctor makes a shared_ptr<RasterGeometry> that shares the ref-count
      // of the MeshReplacement, keeping it alive for the BlasEntry's lifetime.
      newDrawCallState->overrideGeometryData(
        std::shared_ptr<const RasterGeometry>(replacement.geometry, &replacement.geometry->data));
      newDrawCallState->modifyCategoryFlags() = replacement.categories.applyCategoryFlags(newDrawCallState->getCategoryFlags());
      newDrawCallState->isReplacementMesh = true;

      // rtx.bakeRigidReplacementSkinning: static geometry that follows one bone of a skinned draw is moved by that bone.
      // A draw without bones already has its one bone in objectToWorld (see finalizeSkinningData).
      // A bone the draw lacks has a zero matrix, and a bone that collapses some axes keeps the others.
      // A bone that stays singular, such as a rank-two matrix with no short axis, is nudged to an invertible matrix that keeps its other dimensions.
      // Skinning would flatten the part onto a plane, which a rigid transform cannot do, so the part is squeezed almost flat instead.
      // Only a bone with non-finite axes shrinks the part to a point.
      SkinningData& skinning = newDrawCallState->getSkinningStateMutable();
      const int32_t rigidBone = replacement.geometry->data.rigidBone;
      if (rigidBone >= 0 && skinning.numBones > 0) {
        const uint32_t boneCount = std::min(skinning.numBones, uint32_t(skinning.pBoneMatrices.size()));
        Matrix4 bone = uint32_t(rigidBone) < boneCount ? skinning.pBoneMatrices[rigidBone] : Matrix4(0.f);

        // Skinning writes only the position's xyz, so the next transform sees a point with w = 1: the bone is affine, whatever its homogeneous row holds.
        // A bone the draw lacks, or with a non-finite translation, has no translation.
        bone[0].w = bone[1].w = bone[2].w = 0.f;
        bone[3].w = 1.f;
        if (!std::isfinite(bone[3].x) || !std::isfinite(bone[3].y) || !std::isfinite(bone[3].z)) {
          bone[3] = Vector4(0.f, 0.f, 0.f, 1.f);
        }

        // A bone needs repair only when both it and the placed part fail the test.
        // So a nearly singular bone that the placement makes up for is kept, and so is a sound bone under a thin placement.
        // The determinant is compared to the product of the axis lengths, so a large scale of one axis does not read as a collapse.
        const Matrix3 placement3(transforms.objectToWorld);
        const auto isInvertible = [](const Matrix3& m) {
          const float axisVolume = length(m[0]) * length(m[1]) * length(m[2]);
          return std::abs(dot(cross(m[0], m[1]), m[2])) > 1e-6f * axisVolume;
        };
        const auto needsRepair = [&](const Matrix4& b) {
          return !isInvertible(Matrix3(b)) && !isInvertible(placement3 * Matrix3(b));
        };
        const auto isFinite = [](const Matrix3& m) {
          for (uint32_t axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(m[axis].x) || !std::isfinite(m[axis].y) || !std::isfinite(m[axis].z)) {
              return false;
            }
          }
          return true;
        };

        constexpr float kCollapsed = 1e-4f;
        if (!isFinite(Matrix3(bone))) {
          bone[0] = Vector4(kCollapsed, 0.f, 0.f, 0.f);
          bone[1] = Vector4(0.f, kCollapsed, 0.f, 0.f);
          bone[2] = Vector4(0.f, 0.f, kCollapsed, 0.f);
        }

        // Only the bone is repaired, as only it can be at fault when the placement is invertible.
        // A singular placement, such as one that scales an object to nothing to hide it, is drawn as it is, like any draw with that placement.
        if (needsRepair(bone) && isInvertible(placement3)) {
          // Only the axes the bone collapses are shrunk, so the dimensions it keeps survive
          const float maxBoneAxis = std::max({ length(bone[0].xyz()), length(bone[1].xyz()), length(bone[2].xyz()) });
          for (uint32_t axis = 0; axis < 3; ++axis) {
            if (length(bone[axis].xyz()) <= 1e-6f * maxBoneAxis) {
              bone[axis] = Vector4(axis == 0 ? kCollapsed : 0.f, axis == 1 ? kCollapsed : 0.f, axis == 2 ? kCollapsed : 0.f, 0.f);
            }
          }

          if (needsRepair(bone)) {
            // Adding a small multiple of the identity leaves the bone's other axes almost unchanged and makes it invertible
            const Matrix4 singularBone = bone;
            const float singularMaxBoneAxis = std::max({ length(bone[0].xyz()), length(bone[1].xyz()), length(bone[2].xyz()) });
            for (float nudge = kCollapsed; nudge <= 1.f && needsRepair(bone); nudge *= 4.f) {
              bone = singularBone;
              for (uint32_t axis = 0; axis < 3; ++axis) {
                bone[axis][axis] += nudge * singularMaxBoneAxis;
              }
            }
          }

          if (needsRepair(bone)) {
            bone[0] = Vector4(kCollapsed, 0.f, 0.f, 0.f);
            bone[1] = Vector4(0.f, kCollapsed, 0.f, 0.f);
            bone[2] = Vector4(0.f, 0.f, kCollapsed, 0.f);
          }
        }

        // Normals are turned as skinning turns them: by the bone, then by the inverse transpose of the placement.
        // That needs no inverse of the bone, which can be nearly singular.
        // A singular placement has no inverse, so its cofactor matrix turns the normals instead.
        // That is the inverse transpose scaled by the determinant, and it keeps the normal of a placement that flattens the object.
        Matrix3 normalPlacement = transpose(inverse(placement3));
        if (!isFinite(normalPlacement)) {
          const float determinant = dot(cross(placement3[0], placement3[1]), placement3[2]);
          normalPlacement = Matrix3(cross(placement3[1], placement3[2]), cross(placement3[2], placement3[0]), cross(placement3[0], placement3[1]));
          normalPlacement = determinant < 0.f ? normalPlacement * -1.f : normalPlacement;
        }
        const Matrix3 normalObjectToWorld = normalPlacement * Matrix3(bone);

        transforms.objectToWorld = transforms.objectToWorld * bone;
        transforms.objectToView = transforms.objectToView * bone;
        // Only a placement with non-finite axes, which no normal matrix can turn, keeps the default.
        if (isFinite(normalObjectToWorld)) {
          transforms.normalObjectToWorld = normalObjectToWorld;
        }
        skinning = SkinningData();
      }
      return newDrawCallState;
    }

    return std::nullopt;
  }

  void SceneManager::registerReplacement(const DrawCallState& state, const std::shared_ptr<MeshReplacement>& replacement) {
    if (replacement == nullptr) {
      return;
    }

    m_geo2replacement.try_emplace(&state.getGeometryData(), replacement);
  }

  std::shared_ptr<const RasterGeometry> SceneManager::promoteReplacement(const Rc<DxvkContext>& ctx, const DrawCallState& state) {
    auto it = m_geo2replacement.find(&state.getGeometryData());
    if (it == m_geo2replacement.end()) {
      return nullptr;
    }

    return m_device->getCommon()->getGeometryInitializer().promoteToDeviceLocal(ctx, it->second);
  }

  void SceneManager::drawReplacements(Rc<DxvkContext> ctx, const DrawCallState* input, const std::shared_ptr<const ReplacementBucket>& pReplacements, MaterialData& renderMaterialData, ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    if (pReplacements == nullptr) {
      assert(false && "pReplacements should never be nullptr here");
      ONCE(Logger::err("pReplacements should never be nullptr in SceneManager::drawReplacements"));
      return;
    }

    const std::vector<AssetReplacement>& replacements = pReplacements->replacements;
    if (replacementInstance->prims.size() != replacements.size()) {
      ONCE(Logger::err(str::format(
        "SceneManager::drawReplacements: Expected ", replacements.size(),
        " replacement slots, found ", replacementInstance->prims.size(),
        " for mesh hash 0x", std::hex, input->getHash(RtxOptions::geometryAssetHashRule()), ".")));
      assert(false && "Replacement slot count does not match the replacement bucket");
      return;
    }

    for (size_t i = 0; i < replacements.size(); i++) {
      auto& replacement = replacements[i];
      RtInstance* instance = nullptr;

      std::optional<DrawCallState> newDrawCallState = SceneManager::buildReplacementMeshDrawCallState(*input, replacement);
      if (newDrawCallState.has_value()) {
        if (!replacement.includeOriginal) {
          registerReplacement(*newDrawCallState, replacement.geometry);
        }

        // Note: Material Data replaced if a replacement is specified in the Mesh Replacement.
        // Only meaningful when geometry is replaced (eMesh); the includeOriginal branch keeps the
        // game's original material data.
        if (const MaterialData* pReplacementMaterial = getReplacementMeshMaterial(replacement)) {
          renderMaterialData = *pReplacementMaterial;
        }

        const RtxParticleSystemDesc* pParticleSystemDesc = replacement.particleSystem.has_value() ? &replacement.particleSystem.value() : nullptr;
        RtInstance* existingInstance = replacementInstance->prims[i].getInstance();
        instance = processDrawCallState(ctx, *newDrawCallState, renderMaterialData, *replacementInstance, existingInstance, pParticleSystemDesc);
      }

      if (instance != nullptr) {
        if (replacementInstance->prims[i].getUntyped() != instance) {
          instance->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, instance, PrimInstance::Type::Instance);
        }
        replacementInstance->promoteMeshRoot(i);
        markReplacementGeometryResident(*instance);
      }
    }

    processReplacementLights(input, pReplacements.get(), replacementInstance);
    processReplacementGraphs(ctx, input, pReplacements.get(), replacementInstance);

    replacementInstance->recalculateBoundingBox(
        input->getTransformData().objectToWorld,
        &input->getGeometryData().boundingBox);
  }
  
  void SceneManager::processReplacementLights(
      const DrawCallState* input, const ReplacementBucket* pReplacements,
      ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
      auto&& replacement = pReplacements->replacements[i];
      if (replacement.type == AssetReplacement::eLight) {
        if (replacementInstance->root.getUntyped() == nullptr) {
          Logger::err(str::format(
              "Light prims anchored to a mesh replacement must also include actual meshes.  mesh hash: ",
              std::hex, input->getHash(RtxOptions::geometryAssetHashRule())
          ));
          break;
        }
        if (replacement.lightData.has_value()) {
          RtLight objectSpaceLight = replacement.lightData->toRtLight();

          // Transform to world space for the actual light creation
          RtLight localLight = objectSpaceLight;
          localLight.applyTransform(input->getTransformData().objectToWorld);

          RtLight* existingLight = (replacementInstance->prims.size() > i)
              ? replacementInstance->prims[i].getLight() : nullptr;
          if (existingLight != nullptr) {
            if (existingLight->getPrimInstanceOwner().getReplacementInstance() != replacementInstance) {
              ONCE(assert(false && "light in a replacementInstance believes it is owned by a different replacementInstance."));
            }
            m_lightManager.updateExternallyTrackedLight(existingLight, localLight);
          } else {
            RtLight* newLight = m_lightManager.createExternallyTrackedLight(localLight);
            newLight->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, newLight, PrimInstance::Type::Light);
          }
        }
      }
    }
  }

  void SceneManager::processReplacementGraphs(
      Rc<DxvkContext> ctx, const DrawCallState* input, const ReplacementBucket* pReplacements,
      ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
      auto&& replacement = pReplacements->replacements[i];
      if (replacement.type == AssetReplacement::eGraph) {
        bool hasGraph = (replacementInstance->prims.size() > i) &&
                        (replacementInstance->prims[i].getGraph() != nullptr);
        if (!hasGraph) {
          if (!replacement.graphState) {
            Logger::err(str::format(
                "Graph prims missing graph state in mesh replacement.  mesh hash: ",
                std::hex, input->getHash(RtxOptions::geometryAssetHashRule())
            ));
            break;
          }
          GraphInstance* graphInstance = m_graphManager.addInstance(ctx, replacement.graphState);
          if (graphInstance) {
            graphInstance->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, graphInstance, PrimInstance::Type::Graph);
          }
        }
      }
    }
  }

  void SceneManager::updateBufferCache(BlasEntry* pBlas) {
    ScopedCpuProfileZone();

    // Acquire or re-acquire a stable buffer-cache slot. If the buffer matches the
    // currently registered slot, this is a no-op (fast path for static geometry).
    // If any slot changed, propagate updated indices to all currently-linked instances
    // immediately so they are never stale.
    bool changed = false;
    auto updateSlot = [&](const RaytraceBuffer& buf, uint32_t& idx) {
      if (!buf.defined()) {
        if (idx != kSurfaceInvalidBufferIndex) {
          m_bufferCache.release(idx);
          idx = kSurfaceInvalidBufferIndex;
          changed = true;
        }
        return;
      }
      if (m_bufferCache.isRegistered(idx, buf)) {
        return;
      }
      if (idx != kSurfaceInvalidBufferIndex) {
        m_bufferCache.release(idx);
      }
      idx = m_bufferCache.acquire(buf);
      changed = true;
    };

    RaytraceGeometry& geo = pBlas->modifiedGeometryData;
    updateSlot(geo.indexBuffer,            geo.indexBufferIndex);
    updateSlot(geo.normalBuffer,           geo.normalBufferIndex);
    updateSlot(geo.color0Buffer,           geo.color0BufferIndex);
    updateSlot(geo.texcoordBuffer,         geo.texcoordBufferIndex);
    updateSlot(geo.texcoordBoundsBuffer,   geo.texcoordBoundsBufferIndex);
    updateSlot(geo.positionBuffer,         geo.positionBufferIndex);
    updateSlot(geo.previousPositionBuffer, geo.previousPositionBufferIndex);
    updateSlot(geo.particlePickingBuffer,  geo.particlePickingBufferIndex);

    if (changed) {
      syncLinkedInstances(pBlas);
    }
  }

  void SceneManager::syncLinkedInstances(BlasEntry* pBlas) {
    for (RtInstance* inst : pBlas->getLinkedInstances()) {
      inst->syncBufferIndicesFromBlas();
    }
  }

  void SceneManager::unregisterGeometryBuffers(RaytraceGeometry& geo) {
    auto releaseSlot = [&](uint32_t& idx) {
      if (idx != kSurfaceInvalidBufferIndex) {
        m_bufferCache.release(idx);
        idx = kSurfaceInvalidBufferIndex;
      }
    };
    releaseSlot(geo.indexBufferIndex);
    releaseSlot(geo.normalBufferIndex);
    releaseSlot(geo.color0BufferIndex);
    releaseSlot(geo.texcoordBufferIndex);
    releaseSlot(geo.texcoordBoundsBufferIndex);
    releaseSlot(geo.positionBufferIndex);
    releaseSlot(geo.previousPositionBufferIndex);
    releaseSlot(geo.particlePickingBufferIndex);
  }

  void SceneManager::verifyAndReleaseBufferCache() {
    for (auto& [hash, entry] : m_drawCallCache.getEntries()) {
      unregisterGeometryBuffers(entry.modifiedGeometryData);
    }
    if (m_bufferCache.getActiveCount() != 0) {
      ONCE(Logger::err(str::format("RetainedBufferTable: ", m_bufferCache.getActiveCount(),
                                   " buffer slot(s) still registered after scene clear — registration/release imbalance")));
      ONCE(assert(false && "RetainedBufferTable: detected possible buffer leak."));
    }
  }

  const MaterialData* SceneManager::getReplacementMeshMaterial(const AssetReplacement& replacement) {
    return !replacement.includeOriginal && replacement.type == AssetReplacement::eMesh ? replacement.materialData.get() : nullptr;
  }

  void SceneManager::markReplacementGeometryResident(RtInstance& instance) {
    const PrimInstanceOwner& owner = instance.getPrimInstanceOwner();
    const ReplacementInstance* pReplacementInstance = owner.getReplacementInstance();
    if (pReplacementInstance == nullptr || pReplacementInstance->activeReplacements == nullptr) {
      return;
    }
    const std::vector<AssetReplacement>& replacements = pReplacementInstance->activeReplacements->replacements;
    const size_t index = owner.getReplacementIndex();
    if (index < replacements.size() && replacements[index].geometry != nullptr) {
      m_blasBuildBudget.markResident(*replacements[index].geometry, m_device->getCurrentFrameId());
    }
  }

  void SceneManager::preserveInstance(
      RtInstance& instance,
      const DrawCallState* pInput) {
    ScopedCpuProfileZone();
    BlasEntry* pBlas = instance.getBlas();
    if (pBlas == nullptr) {
      return;
    }

    instance.setFrameLastUpdated(m_device->getCurrentFrameId(), /* hasDraw = */ pInput != nullptr);

    // One-shot cleanup for the first preserve frame after a dynamic update; isPreservePath is
    // false on the dynamic path, so flipping it here doubles as the "first frame" signal.
    if (!instance.surface.isPreservePath) {
      instance.surface.isPreservePath = true;

      // The last dynamic update may have left hasMaterialChanged == true.
      instance.surface.hasMaterialChanged = false;

      // The last dynamic update may have left prevObjectToWorld != objectToWorld and
      // isStatic == false (e.g. after a transform-changing move()). Re-sync once.
      if (!instance.surface.isStatic) {
        instance.surface.prevObjectToWorld = instance.surface.objectToWorld;
        instance.surface.isStatic = true;
      }
    }

    // On the first preserve encounter per frame, release the previousPositionBuffer slot
    // so instances don't carry a stale previous-position index forward. Subsequent preserve
    // draws on the same BLAS this frame skip this (frameLastTouched already == current).
    if (pBlas->frameLastTouched != m_device->getCurrentFrameId()
        && pBlas->modifiedGeometryData.previousPositionBuffer.defined()) {
      pBlas->modifiedGeometryData.previousPositionBuffer = RaytraceBuffer();
      updateBufferCache(pBlas);
    }

    pBlas->frameLastTouched = m_device->getCurrentFrameId();
    markReplacementGeometryResident(instance);

    const uint32_t surfaceMatIdx = instance.surface.surfaceMaterialIndex;

    // Ray Portal refresh on the preserve path. RayPortalManager::clear() wipes m_rayPortalInfos
    // every frame in endFrame, so processRayPortalData must repopulate the slot for any portal
    // instance still present. The cached RtSurfaceMaterial supplies the RayPortalIndex and the
    // resource-cache key processRayPortalData needs.
    if (instance.getMaterialType() == MaterialDataType::RayPortal &&
        surfaceMatIdx < m_surfaceMaterialCache.getTotalCount()) {
      const RtSurfaceMaterial& surfaceMaterial = m_surfaceMaterialCache.getObjectTable()[surfaceMatIdx];
      if (surfaceMaterial.getType() == RtSurfaceMaterialType::RayPortal) {
        // The masks decide where the portal is and have no sampler feedback: track them every frame it is drawn
        const RtRayPortalSurfaceMaterial& portal = surfaceMaterial.getRayPortalSurfaceMaterial();
        const std::vector<TextureRef>& textures = m_device->getCommon()->getTextureManager().getTextureTable();
        for (uint32_t maskIndex : { portal.getMaskTextureIndex(), portal.getMaskTextureIndex2() }) {
          if (maskIndex < textures.size()) {
            const TextureRef mask = textures[maskIndex];
            trackTexture(mask, maskIndex, true, false);
          }
        }
        m_rayPortalManager.processRayPortalData(instance, surfaceMaterial);
      }
    }

    // m_billboards is cleared every frame in InstanceManager::onFrameEnd, so re-run the
    // billboard step to repopulate it and refresh m_firstBillboard / m_billboardCount for
    // this frame's unordered TLAS. pInput is null on the anti-culling preserve path;
    // those instances are off-screen and don't need portal-space billboards.
    if (pInput != nullptr && m_cameraManager.isCameraValid(CameraType::Main)) {
      m_instanceManager.refreshBillboardsForCurrentFrame(
          instance,
          pInput->cameraType,
          m_cameraManager.getMainCamera().getDirection(false));
    }
  }

  void SceneManager::syncPreservedReplacementMeshesState(
      const DrawCallState& input,
      const ReplacementBucket* pReplacements,
      ReplacementInstance* replacementInstance) {
    if (pReplacements == nullptr) {
      return;
    }
    // Push this frame's per-replacement DrawCallState into each prim's BlasEntry::input.
    // Preserve path: RtInstance state is unchanged from the last dynamic update; only BLAS
    // input tracks remix state. The construction matches drawReplacements() (both share
    // buildReplacementMeshDrawCallState) so dynamic and preserve paths feed identical
    // DrawCallStates into the BlasEntry.
    for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
      if (replacementInstance->prims.size() <= i) {
        break;
      }
      RtInstance* instance = replacementInstance->prims[i].getInstance();
      if (instance == nullptr) {
        continue;
      }
      BlasEntry* pBlas = instance->getBlas();
      if (pBlas == nullptr) {
        continue;
      }
      std::optional<DrawCallState> newDrawCallState =
          SceneManager::buildReplacementMeshDrawCallState(input, pReplacements->replacements[i]);
      if (newDrawCallState.has_value()) {
        pBlas->input = *newDrawCallState;
      }
    }
  }

  void SceneManager::preserveReplacementInstance(
      Rc<DxvkContext> ctx,
      const DrawCallState& input,
      const std::shared_ptr<const ReplacementBucket>& pReplacements,
      ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    // Refresh BlasEntry::input with this frame's draw state BEFORE dispatching preserveInstance.
    // refreshBillboardsForCurrentFrame -> createBeams / createBillboards consult
    // pBlas->input.getGeometryData() and call mapPtr() on its RasterBuffer slices to read
    // CPU-side positions/texcoords. If pBlas->input is left over from a previous frame, those
    // slices may reference vertex memory that has been recycled (notably with useSharedHeap=off
    // in the bridge), giving zero-fill positions and tripping the normalize() assert in
    // createBeams. Refreshing here keeps the dynamic and preserve paths feeding the same
    // frame's geometry into billboard / beam creation.
    if (pReplacements != nullptr) {
      syncPreservedReplacementMeshesState(input, pReplacements.get(), replacementInstance);
    } else if (replacementInstance->prims.size() > 0) {
      RtInstance* inst = replacementInstance->prims[0].getInstance();
      if (inst != nullptr && inst->getBlas() != nullptr) {
        inst->getBlas()->input = input;
      }
    }

    // Re-register per-frame buffer cache indices (same order as dynamic path: buffers resolved first).
    // No MaterialData is threaded through: SceneManager::preserveInstance reads the cached
    // RtSurfaceMaterial via surfaceMaterialIndex (Ray Portals included), and InstanceManager
    // event handlers contract for a null material on the preserve path.
    preserveInstancesWithObjectPicking(
      replacementInstance->prims,
      input.drawCallID,
      [&](RtInstance& instance) {
        preserveInstance(instance, &input);
        m_instanceManager.preserveInstance(instance, input, nullptr);
      },
      [&] {
        trackObjectPickingMeta(input, input.drawCallID);
      });

    replacementInstance->recalculateBoundingBox(
        input.getTransformData().objectToWorld, &input.getGeometryData().boundingBox);
  }

  SceneManager::ObjectCacheState SceneManager::onSceneObjectAdded(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas) {
    // This is a new object.
    ObjectCacheState result = processGeometryInfo<true>(ctx, drawCallState, pBlas);
    if (result == ObjectCacheState::kInvalid) {
      return result;
    }
    
    assert(result == ObjectCacheState::KBuildBVH);

    pBlas->markUpdated(m_device->getCurrentFrameId());
    m_instanceManager.notifySceneChanged();

    return result;
  }
  
  SceneManager::ObjectCacheState SceneManager::onSceneObjectUpdated(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas) {
    if (pBlas->frameLastTouched == m_device->getCurrentFrameId()) {
      pBlas->cacheMaterial(drawCallState.getMaterialData());
      // Refresh the cached bone matrices for a mesh drawn repeatedly in one frame.
      // An entry is only reused here when boneHash matches, and that hash covers just
      // [minBoneIndex, numBones), so this updates the matrices below that range.
      if (pBlas->input.getSkinningStateMutable().numBones > 0 &&
          drawCallState.getSkinningState().numBones == pBlas->input.getSkinningState().numBones) {
        pBlas->input.getSkinningStateMutable().pBoneMatrices = drawCallState.getSkinningState().pBoneMatrices;
      }
      return SceneManager::ObjectCacheState::kUpdateInstance;
    }

    // TODO: If mesh is static, no need to do any of the below, just use the existing modifiedGeometryData and set result to kInstanceUpdate.
    ObjectCacheState result = processGeometryInfo<false>(ctx, drawCallState, pBlas);
    if (result == ObjectCacheState::kInvalid) {
      return result;
    }

    // We dont expect to hit the rebuild path here - since this would indicate an index buffer or other topological change, and that *should* trigger a new scene object (since the hash would change)
    assert(result != ObjectCacheState::KBuildBVH);

    if (result == ObjectCacheState::kUpdateBVH) {
      pBlas->markUpdated(m_device->getCurrentFrameId());
      m_instanceManager.notifySceneChanged();
    }
    
    pBlas->clearMaterialCache();
    pBlas->input = drawCallState; // cache the draw state for the next time.
    return result;
  }
  
  void SceneManager::onInstanceAdded(RtInstance& instance) {
    BlasEntry* pBlas = instance.getBlas();
    if (pBlas != nullptr) {
      pBlas->linkInstance(&instance);
    }
  }

  void SceneManager::onInstanceUpdated(RtInstance& instance, const DrawCallState& drawCall, const MaterialData* material, const bool hasTransformChanged, const bool hasVerticesChanged, const bool isFirstUpdateThisFrame) {
    // The preserve path passes a null material and reuses RtSurfaceMaterial via
    // RtInstance::surface.surfaceMaterialIndex; the dynamic path always provides a material.
    if (instance.surface.isPreservePath) {
      assert(material == nullptr);
      return;
    }
    assert(material != nullptr);
    auto capturer = m_device->getCommon()->capturer();
    if (hasTransformChanged) {
      capturer->setInstanceUpdateFlag(instance, GameCapturer::InstFlag::XformUpdate);
    }

    if (hasVerticesChanged) {
      capturer->setInstanceUpdateFlag(instance, GameCapturer::InstFlag::PositionsUpdate);
      capturer->setInstanceUpdateFlag(instance, GameCapturer::InstFlag::NormalsUpdate);
    }
    
    // Create and bind the RT material
    uint32_t newMatIdx = kInvalidMaterialCacheIndex;
    const RtSurfaceMaterial& surfaceMaterial = createSurfaceMaterial(*material, drawCall, &newMatIdx);

    if(isFirstUpdateThisFrame) {
      const uint32_t oldMatIdx = instance.surface.surfaceMaterialIndex;
      m_instanceManager.bindMaterial(instance, surfaceMaterial);
      if (newMatIdx != oldMatIdx) {
        retainSurfaceMaterial(newMatIdx);
        releaseSurfaceMaterial(oldMatIdx);
      }
    }

    // Update portal
    if (surfaceMaterial.getType() == RtSurfaceMaterialType::RayPortal) {
      m_rayPortalManager.processRayPortalData(instance, surfaceMaterial);
    }
  }

  void SceneManager::retainSurfaceMaterial(uint32_t matIdx) {
    // Retain is always called with newMatIdx from createSurfaceMaterial, which must return
    // a valid in-bounds index. An out-of-bounds index here indicates a logic error upstream.
    if (matIdx >= m_surfaceMaterialCache.getTotalCount()) {
      Logger::err(str::format("[RTX] retainSurfaceMaterial: matIdx ", matIdx,
        " out of bounds (cache size ", m_surfaceMaterialCache.getTotalCount(),
        "; createSurfaceMaterial returned invalid index"));
      assert(false && "retainSurfaceMaterial: matIdx out of bounds");
      return;
    }
    auto& textureManager = m_device->getCommon()->getTextureManager();
    const RtSurfaceMaterial& mat = m_surfaceMaterialCache.getObjectTable()[matIdx];
    mat.forEachTextureIndex([&](uint32_t texIdx) {
      textureManager.retainTexture(texIdx);
    });
    if (mat.getType() == RtSurfaceMaterialType::Opaque) {
      const RtOpaqueSurfaceMaterial& opaque = mat.getOpaqueSurfaceMaterial();
      if (opaque.hasValidDisplacement()) {
        ++m_activePOMCount;
      }
      const uint32_t subsurfaceIdx = opaque.getSubsurfaceMaterialIndex();
      if (subsurfaceIdx != SURFACE_INDEX_INVALID &&
          subsurfaceIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        const RtSurfaceMaterial& extMat = m_surfaceMaterialExtensionCache.getObjectTable()[subsurfaceIdx];
        extMat.forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.retainTexture(texIdx);
        });
        if (extMat.getType() == RtSurfaceMaterialType::Subsurface) {
          const float radiusScale = extMat.getSubsurfaceMaterial().getSubsurfaceRadiusScale();
          if (radiusScale > 0.0f)      ++m_sssCount;
          else if (radiusScale < 0.0f) ++m_thinOpaqueCount;
        }
      }
      const uint32_t maskLayerIdx = opaque.getMaskLayerIndex();
      if (maskLayerIdx != SURFACE_INDEX_INVALID && maskLayerIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        m_surfaceMaterialExtensionCache.getObjectTable()[maskLayerIdx].forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.retainTexture(texIdx);
        });
      }
      const uint32_t flowLayerIdx = opaque.getFlowLayerIndex();
      if (flowLayerIdx != SURFACE_INDEX_INVALID && flowLayerIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        m_surfaceMaterialExtensionCache.getObjectTable()[flowLayerIdx].forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.retainTexture(texIdx);
        });
      }
    }
  }

  void SceneManager::releaseSurfaceMaterial(uint32_t matIdx) {
    // Out-of-bounds covers instances that were never bound (surfaceMaterialIndex ==
    // kSurfaceInvalidSurfaceMaterialIndex). Renderer-created instances skip
    // onInstanceDestroyedCallback entirely so they never reach here.
    if (matIdx >= m_surfaceMaterialCache.getTotalCount()) {
      return;
    }
    auto& textureManager = m_device->getCommon()->getTextureManager();
    const RtSurfaceMaterial& mat = m_surfaceMaterialCache.getObjectTable()[matIdx];
    mat.forEachTextureIndex([&](uint32_t texIdx) {
      textureManager.releaseTexture(texIdx);
    });
    if (mat.getType() == RtSurfaceMaterialType::Opaque) {
      const RtOpaqueSurfaceMaterial& opaque = mat.getOpaqueSurfaceMaterial();
      if (opaque.hasValidDisplacement()) {
        if (m_activePOMCount == 0) {
          Logger::err("[RTX] releaseSurfaceMaterial: POM count underflow (mismatched retain/release)");
          assert(false && "releaseSurfaceMaterial: POM count underflow");
        } else {
          --m_activePOMCount;
        }
      }
      const uint32_t subsurfaceIdx = opaque.getSubsurfaceMaterialIndex();
      if (subsurfaceIdx != SURFACE_INDEX_INVALID &&
          subsurfaceIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        const RtSurfaceMaterial& extMat = m_surfaceMaterialExtensionCache.getObjectTable()[subsurfaceIdx];
        extMat.forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.releaseTexture(texIdx);
        });
        if (extMat.getType() == RtSurfaceMaterialType::Subsurface) {
          const float radiusScale = extMat.getSubsurfaceMaterial().getSubsurfaceRadiusScale();
          if (radiusScale > 0.0f) {
            if (m_sssCount == 0) {
              Logger::err("[RTX] releaseSurfaceMaterial: SSS count underflow (mismatched retain/release)");
              assert(false && "releaseSurfaceMaterial: SSS count underflow");
            } else {
              --m_sssCount;
            }
          } else if (radiusScale < 0.0f) {
            if (m_thinOpaqueCount == 0) {
              Logger::err("[RTX] releaseSurfaceMaterial: thin-opaque count underflow (mismatched retain/release)");
              assert(false && "releaseSurfaceMaterial: thin-opaque count underflow");
            } else {
              --m_thinOpaqueCount;
            }
          }
        }
      }
      const uint32_t maskLayerIdx = opaque.getMaskLayerIndex();
      if (maskLayerIdx != SURFACE_INDEX_INVALID && maskLayerIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        m_surfaceMaterialExtensionCache.getObjectTable()[maskLayerIdx].forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.releaseTexture(texIdx);
        });
      }
      const uint32_t flowLayerIdx = opaque.getFlowLayerIndex();
      if (flowLayerIdx != SURFACE_INDEX_INVALID && flowLayerIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        m_surfaceMaterialExtensionCache.getObjectTable()[flowLayerIdx].forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.releaseTexture(texIdx);
        });
      }
    }
  }

  void SceneManager::onInstanceDestroyed(RtInstance& instance) {
    releaseSurfaceMaterial(instance.surface.surfaceMaterialIndex);

    // Evict from the AccelManager bucket cache to prevent stale pointer ABA issues.
    m_accelManager.removeInstanceFromBucketCache(&instance);

    BlasEntry* pBlas = instance.getBlas();
    if (pBlas != nullptr) {
      pBlas->unlinkInstance(&instance);
    }
  }

  // Helper to populate the texture cache with this resource (and patch sampler if required for texture)
  // If 'inout_samplerFeedbackStamp' is non-null and still INVALID, it is seeded from the
  // first present texture; that stamp is then reused so subsequent textures in the same
  // material are grouped together for sampler-feedback streaming.
  void SceneManager::trackTexture(const TextureRef& inputTexture,
                                  uint32_t& textureIndex,
                                  bool hasTexcoords,
                                  bool withFeedback,
                                  uint16_t* inout_samplerFeedbackStamp) {
    if (!hasTexcoords) {
      ONCE(Logger::info(str::format("[RTX-Compatibility-Info] Trying to bind a texture to a mesh without UVs.  Was this intended?")));
      return;
    }

    if (inout_samplerFeedbackStamp != nullptr && *inout_samplerFeedbackStamp == SAMPLER_FEEDBACK_INVALID && inputTexture.getManagedTexture() != nullptr) {
      *inout_samplerFeedbackStamp = inputTexture.getManagedTexture()->m_samplerFeedbackStamp;
    }

    const uint16_t stamp = inout_samplerFeedbackStamp != nullptr ? *inout_samplerFeedbackStamp : SAMPLER_FEEDBACK_INVALID;
    auto& textureManager = m_device->getCommon()->getTextureManager();
    textureManager.addTexture(inputTexture, stamp, withFeedback, textureIndex);
  }

  // NV-DXVK start: dynamic geometry diagnostics
  void SceneManager::recordDynamicGeometry(const DrawCallState& drawCallState, const BlasEntry* pBlas, ObjectCacheState result,
                                           const GeometryHashes& previousHashes, XXH64_hash_t previousBoneHash, bool isNew) {
    const uint32_t frameId = m_device->getCurrentFrameId();
    if (m_dynamicGeometryStats.empty() && m_dynamicGeometryStatsTotalBuilds == 0 && m_dynamicGeometryStatsTotalUpdates == 0) {
      m_dynamicGeometryStatsFirstFrame = frameId;
    }

    if (result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH) {
      const RasterGeometry& geometry = drawCallState.getGeometryData();
      DynamicGeometryStat& stat = m_dynamicGeometryStats[pBlas];
      stat.vertexCount = geometry.vertexCount;
      stat.indexCount = geometry.indexCount;
      stat.numBones = drawCallState.getSkinningState().numBones;
      stat.smoothNormals = drawCallState.getCategoryFlags().test(InstanceCategories::SmoothNormals);
      stat.decomposedInstance = drawCallState.decomposedInstanceId != kEmptyHash;
      stat.passDescription = drawCallState.ue3PassDescription != nullptr ? drawCallState.ue3PassDescription : "";
      stat.materialHash = drawCallState.getMaterialData().getHash();
      stat.vertexShaderHash = drawCallState.programmableVertexShaderBytecodeHash;
      stat.indexHash = geometry.hashes[HashComponents::Indices];
      stat.categories = drawCallState.getCategoryFlags();

      if (result == ObjectCacheState::KBuildBVH) {
        ++stat.builds;
        ++m_dynamicGeometryStatsTotalBuilds;
      } else {
        ++stat.updates;
        ++m_dynamicGeometryStatsTotalUpdates;
      }

      if (!isNew) {
        if (previousHashes[HashComponents::VertexPosition] != geometry.hashes[HashComponents::VertexPosition]) {
          ++stat.positionChanges;
        }
        if (previousHashes[HashComponents::VertexTexcoord] != geometry.hashes[HashComponents::VertexTexcoord]) {
          ++stat.texcoordChanges;
        }
        if (previousHashes[HashComponents::VertexShader] != geometry.hashes[HashComponents::VertexShader]) {
          ++stat.vertexShaderChanges;
        }
        if (previousHashes[HashComponents::Indices] != geometry.hashes[HashComponents::Indices]) {
          ++stat.indexChanges;
        }
        if (previousBoneHash != drawCallState.getSkinningState().boneHash) {
          ++stat.boneChanges;
        }
      }
    }

    constexpr uint32_t kReportIntervalFrames = 300;
    if (frameId - m_dynamicGeometryStatsFirstFrame >= kReportIntervalFrames) {
      reportDynamicGeometryStats();
      m_dynamicGeometryStatsFirstFrame = frameId;
    }
  }

  void SceneManager::reportDynamicGeometryStats() {
    const uint32_t frames = std::max(m_device->getCurrentFrameId() - m_dynamicGeometryStatsFirstFrame, 1u);

    std::vector<std::pair<const BlasEntry*, const DynamicGeometryStat*>> ordered;
    ordered.reserve(m_dynamicGeometryStats.size());
    for (const auto& entry : m_dynamicGeometryStats) {
      ordered.emplace_back(entry.first, &entry.second);
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
      const uint32_t ea = a.second->builds + a.second->updates;
      const uint32_t eb = b.second->builds + b.second->updates;
      if (ea != eb) {
        return ea > eb;
      }
      return a.second->vertexCount > b.second->vertexCount;
    });

    std::ostringstream out;
    out << "[RTX-DynamicGeometry] " << frames << " frames: " << m_dynamicGeometryStatsTotalBuilds << " BLAS builds, "
        << m_dynamicGeometryStatsTotalUpdates << " BLAS refits ("
        << std::fixed << std::setprecision(1)
        << (static_cast<float>(m_dynamicGeometryStatsTotalBuilds + m_dynamicGeometryStatsTotalUpdates) / static_cast<float>(frames))
        << " per frame) across " << ordered.size() << " geometries. Top entries (events per frame):\n";
    out << "  per-frm  bld  upd |  pos   uv   vs bone  idx |    vtx    idx bones smth dcmp  pass                   vs hash            material           indices\n";

    constexpr size_t kMaxRows = 40;
    for (size_t i = 0; i < std::min(ordered.size(), kMaxRows); ++i) {
      const DynamicGeometryStat& s = *ordered[i].second;
      out << "  " << std::setw(7) << std::setprecision(2) << (static_cast<float>(s.builds + s.updates) / static_cast<float>(frames))
          << ' ' << std::setw(4) << s.builds << ' ' << std::setw(4) << s.updates
          << " | " << std::setw(4) << s.positionChanges << ' ' << std::setw(4) << s.texcoordChanges
          << ' ' << std::setw(4) << s.vertexShaderChanges
          << ' ' << std::setw(4) << s.boneChanges << ' ' << std::setw(4) << s.indexChanges
          << " | " << std::setw(6) << s.vertexCount << ' ' << std::setw(6) << s.indexCount
          << ' ' << std::setw(5) << s.numBones << ' ' << std::setw(4) << (s.smoothNormals ? 'y' : '.')
          << ' ' << std::setw(4) << (s.decomposedInstance ? 'y' : '.')
          << "  " << std::left << std::setw(22) << s.passDescription << std::right
          << " 0x" << std::hex << std::setw(16) << std::setfill('0') << s.vertexShaderHash
          << " 0x" << std::setw(16) << s.materialHash
          << " 0x" << std::setw(16) << s.indexHash << std::dec << std::setfill(' ');

      // Note the categories that usually explain per-frame motion.
      constexpr size_t kFlagCount = 9;
      const char* flagNames[kFlagCount] = { "Particle", "ViewModel", "PlayerModel", "PlayerBody", "Decal", "Sky", "Hidden", "Beam", "Terrain" };
      const bool flags[kFlagCount] = {
        s.categories.test(InstanceCategories::Particle),
        s.categories.test(InstanceCategories::ViewModel),
        s.categories.test(InstanceCategories::ThirdPersonPlayerModel),
        s.categories.test(InstanceCategories::ThirdPersonPlayerBody),
        s.categories.any(DECAL_CATEGORY_FLAGS),
        s.categories.test(InstanceCategories::Sky),
        s.categories.test(InstanceCategories::Hidden),
        s.categories.test(InstanceCategories::Beam),
        s.categories.test(InstanceCategories::Terrain),
      };
      bool first = true;
      for (size_t f = 0; f < kFlagCount; ++f) {
        if (flags[f]) {
          out << (first ? "  [" : ",") << flagNames[f];
          first = false;
        }
      }
      if (!first) {
        out << ']';
      }
      out << '\n';
    }

    static constexpr const char* kPathNames[] = {
      "preserve", "preserve disabled", "new instance", "transform", "vertex positions", "material hash",
      "other lookup drift", "particle system", "option changed", "second submission", "particle emitter",
      "convert to light", "shared BLAS updated", "override particles", "replacements changed",
      "material identity", "terrain cascades", "texture cache generation"
    };
    static_assert(std::size(kPathNames) == static_cast<size_t>(SubmissionPath::Count));
    out << "  submissions per frame by update path (dynamic: first failing preserve condition):";
    for (size_t i = 0; i < m_submissionPathCounts.size(); ++i) {
      if (m_submissionPathCounts[i] != 0) {
        out << ' ' << kPathNames[i] << '=' << std::setprecision(1)
            << (static_cast<float>(m_submissionPathCounts[i]) / static_cast<float>(frames));
      }
    }
    out << '\n';

    Logger::info(out.str());

    m_dynamicGeometryStats.clear();
    m_dynamicGeometryStatsTotalBuilds = 0;
    m_dynamicGeometryStatsTotalUpdates = 0;
    m_submissionPathCounts.fill(0);
  }
  // NV-DXVK end

  RtInstance* SceneManager::processDrawCallState(const Rc<DxvkContext>& ctx, const DrawCallState& drawCallState, const MaterialData& renderMaterialData, ReplacementInstance& replacementInstance, RtInstance* existingInstance, const RtxParticleSystemDesc* pParticleSystemDesc) {
    ScopedCpuProfileZone();

    if (renderMaterialData.getIgnored()) {
      return nullptr;
    }

    // Clear the preserve-path flag at the start of a dynamic update.
    if (existingInstance != nullptr) {
      existingInstance->surface.isPreservePath = false;
    }

    ObjectCacheState result = ObjectCacheState::kInvalid;
    BlasEntry* pBlas = nullptr;
    // NV-DXVK start: dynamic geometry diagnostics
    const bool logDynamicGeometry = RtxOptions::logDynamicGeometryStats();
    GeometryHashes previousHashes;
    XXH64_hash_t previousBoneHash = kEmptyHash;
    bool isNewObject = false;
    // NV-DXVK end
    const DrawCallCache::CacheState cacheState = m_drawCallCache.get(drawCallState, &pBlas);
    if (cacheState == DrawCallCache::CacheState::kExisted) {
      // NV-DXVK start: dynamic geometry diagnostics
      if (logDynamicGeometry) {
        previousHashes = pBlas->modifiedGeometryData.hashes;
        previousBoneHash = pBlas->modifiedGeometryData.lastBoneHash;
      }
      // NV-DXVK end
      result = onSceneObjectUpdated(ctx, drawCallState, pBlas);
    } else {
      isNewObject = true;
      result = onSceneObjectAdded(ctx, drawCallState, pBlas);
    }
    
    assert(pBlas != nullptr);

    if (result == ObjectCacheState::kInvalid) {
      ONCE(Logger::err("[RTX] processDrawCallState: dropped a draw call with geometry that cannot be ray traced."));

      // Garbage collection never removes an entry that was never touched, so a new entry is erased here.
      if (cacheState == DrawCallCache::CacheState::kNew) {
        auto& entries = m_drawCallCache.getEntries();
        auto range = entries.equal_range(drawCallState.getGeometryData().getHashForRule<rules::TopologicalHash>());
        for (auto iter = range.first; iter != range.second; ++iter) {
          if (&iter->second == pBlas) {
            unregisterGeometryBuffers(iter->second.modifiedGeometryData);
            m_drawCallCache.erase(iter);
            break;
          }
        }
      }
      return nullptr;
    }

    // NV-DXVK start: dynamic geometry diagnostics
    if (logDynamicGeometry) {
      recordDynamicGeometry(drawCallState, pBlas, result, previousHashes, previousBoneHash, isNewObject);
    }
    // NV-DXVK end

    // Update the input state, so we always have a reference to the original draw call state
    pBlas->frameLastTouched = m_device->getCurrentFrameId();

    // Generate smooth normals for geometry that is flagged via the SmoothNormals texture category.
    // This is useful for older D3D9 games where geometry may lack smooth normals, especially
    // when using the VertexShader Capture mechanism. The smooth normals are computed on the GPU
    // from the triangle mesh (area-weighted) and written into the normal buffer.
    // Only dispatch on BVH build/update - for static geometry, positions don't change so
    // the normals computed on the first pass remain valid for subsequent frames.
    if (drawCallState.getCategoryFlags().test(InstanceCategories::SmoothNormals) &&
        (result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH)) {
      m_device->getCommon()->metaGeometryUtils().dispatchSmoothNormals(ctx, drawCallState.getGeometryData(), pBlas->modifiedGeometryData);
      pBlas->modifiedGeometryData.smoothNormalsApplied = true;
      // dispatchSmoothNormals() changes the vertex buffers, which need to be re-synced.
      syncLinkedInstances(pBlas);
      pBlas->markUpdated(pBlas->frameLastTouched);
      m_instanceManager.notifySceneChanged();
    }

    // A non-zero bone count does not imply the weight buffer is defined.
    // processSkinning derives the count from D3DRS_VERTEXBLEND and the vertex
    // declaration, while the buffer is populated only when the stream had a
    // valid mapped slice. A fixed-function indexed-blend draw may legally
    // leave the weight stream unbound while still reporting a bone count.
    if (drawCallState.getSkinningState().numBones > 0 &&
        drawCallState.getGeometryData().numBonesPerVertex > 0 &&
        drawCallState.getGeometryData().blendWeightBuffer.defined() &&
        (result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH)) {
      // Skinned replacement uses its device memory copy and the cached draw state keeps its host verts
      const std::shared_ptr<const RasterGeometry> vramGeometry = promoteReplacement(ctx, drawCallState);
      if (vramGeometry != nullptr) {
        DrawCallState skinningState = drawCallState;
        skinningState.overrideGeometryData(vramGeometry);
        m_device->getCommon()->metaGeometryUtils().dispatchSkinning(skinningState, pBlas->modifiedGeometryData);
      } else {
        m_device->getCommon()->metaGeometryUtils().dispatchSkinning(drawCallState, pBlas->modifiedGeometryData);
      }
      pBlas->markUpdated(pBlas->frameLastTouched);
      m_instanceManager.notifySceneChanged();
    }

    // Note: The material data can be modified in instance manager
    RtInstance* instance = m_instanceManager.processSceneObject(m_cameraManager, m_rayPortalManager, *pBlas, drawCallState, renderMaterialData, existingInstance);

    // Check if a light should be created for this Material
    if (instance && RtxOptions::shouldConvertToLight(drawCallState.getMaterialData().getHash())) {
      createEffectLight(ctx, drawCallState, instance);
    }

    if (instance) {
      trackObjectPickingMeta(drawCallState, instance->surface.objectPickingValue);
    }

    // Priority ordering for particle system descriptors is: Mesh, Material, Texture.  This matches the implementation in toolkit.
    // By this point, pParticleSystemDesc will contain the information from a mesh replacement (if one exists), so we just handle
    // materials replacements, and texture taggin categories below.
    RtxParticleSystemDesc globalParticleDesc; // Storage for global desc if needed
    if (!pParticleSystemDesc) {
      pParticleSystemDesc = renderMaterialData.getParticleSystemDesc();
    }
    if (!pParticleSystemDesc && drawCallState.getCategoryFlags().test(InstanceCategories::ParticleEmitter)) {
      globalParticleDesc = RtxParticleSystemManager::createGlobalParticleSystemDesc();
      pParticleSystemDesc = &globalParticleDesc;
    }
    if (instance && pParticleSystemDesc) {
      RtxParticleSystemManager& particleSystem = device()->getCommon()->metaParticleSystem();
      particleSystem.spawnParticles(ctx.ptr(), *pParticleSystemDesc, *instance, drawCallState, renderMaterialData);

      if (pParticleSystemDesc->hideEmitter) {
        instance->setHidden(true);
      }

      replacementInstance.dirtyFlags.set(ReplacementInstance::DirtyFlag::ParticleSystem);
    }

    return instance; 
  }

  // Maps objectPickingValue to its draw's texture hashes for the texture UI. The map clears every frame,
  // so both the dynamic path (processDrawCallState) and the preserve path must insert every instance.
  void SceneManager::trackObjectPickingMeta(
      const DrawCallState& drawCallState,
      ObjectPickingValue objectPickingValue) {
    const bool objectPickingActive = m_device->getCommon()->getResources().getRaytracingOutput()
      .m_downscaled.primaryObjectPicking.isValid();
    if (!objectPickingActive || !g_allowMappingLegacyHashToObjectPickingValue) {
      return;
    }

    auto meta = DrawCallMetaInfo {};
    XXH64_hash_t h = drawCallState.getMaterialData().getColorTexture().getImageHash();
    // texture-less (constant-color) materials have no albedo texture; fall back to
    // the material hash so clicking the surface resolves to its texture-UI entry
    if (h == kEmptyHash) {
      h = drawCallState.getMaterialData().getHash();
    }
    if (h != kEmptyHash) {
      meta.legacyTextureHash = h;
    }
    h = drawCallState.getMaterialData().getColorTexture2().getImageHash();
    if (h != kEmptyHash) {
      meta.legacyTextureHash2 = h;
    }
    meta.geometryHash = drawCallState.getGeometryData().getHashForRule(HashRule(rules::TopologicalHash));
    if (meta.geometryHash == kEmptyHash) {
      meta.geometryHash = drawCallState.getGeometryData().getHashForRule(RtxOptions::geometryAssetHashRule());
    }

    std::lock_guard lock { m_drawCallMeta.mutex };
    auto [iter, isNew] = m_drawCallMeta.infos[m_drawCallMeta.ticker].emplace(objectPickingValue, meta);
    ONCE_IF_FALSE(isNew, Logger::warn(
      "Found multiple draw calls with the same \'objectPickingValue\'. "
      "Ignoring further MetaInfo-s, some objects might be not be available through object picking"));
  }

  RtSurfaceMaterial SceneManager::createSurfaceMaterial(const MaterialData& renderMaterialData,
                                                        const DrawCallState& drawCallState,
                                                        uint32_t* out_indexInCache,
                                                        bool cacheResult,
                                                        bool hasTexcoordsOverride,
                                                        uint32_t subsurfaceMaterialIndexOverride,
                                                        std::optional<RtSubsurfaceMaterial>* pOutSubsurfaceMaterial) {
    ScopedCpuProfileZone();
    if (pOutSubsurfaceMaterial != nullptr) {
      pOutSubsurfaceMaterial->reset();
    }
    const bool hasTexcoords = hasTexcoordsOverride || drawCallState.hasTextureCoordinates();
    const auto renderMaterialDataType = renderMaterialData.getType();

    // We're going to use this to create a modified sampler for replacement textures.
    // Legacy and replacement materials should follow same filtering but due to lack of override capability per texture
    // legacy textures use original sampler to stay true to the original intent while replacements use more advanced filtering
    // for better quality by default.
    const Rc<DxvkSampler>& samplerOverride = renderMaterialData.getSamplerOverride();
    Rc<DxvkSampler> sampler = samplerOverride;
    // If the original sampler if valid and there isnt an override sampler
    // go ahead with patching and maybe merging the sampler states
    if (samplerOverride == nullptr && drawCallState.getMaterialData().getSampler().ptr() != nullptr) {
      DxvkSamplerCreateInfo samplerInfo = drawCallState.getMaterialData().getSampler()->info(); // Use sampler create info struct as convenience
      renderMaterialData.populateSamplerInfo(samplerInfo);

      sampler = patchSampler(samplerInfo.magFilter,
                             samplerInfo.addressModeU, samplerInfo.addressModeV, samplerInfo.addressModeW,
                             samplerInfo.borderColor);
    }
    if (drawCallState.isEye()) {
      // force eye whites and iris to not repeat
      sampler = patchSampler(
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        {}
      );
    }
    uint32_t samplerIndex = trackSampler(sampler);
    uint32_t samplerIndex2 = UINT32_MAX;
    if (renderMaterialDataType == MaterialDataType::RayPortal) {
      samplerIndex2 = trackSampler(drawCallState.getMaterialData().getSampler2());
    }

    XXH64_hash_t preCreationHash = renderMaterialData.getHash();
    preCreationHash = XXH64(&samplerIndex, sizeof(samplerIndex), preCreationHash);
    preCreationHash = XXH64(&samplerIndex2, sizeof(samplerIndex2), preCreationHash);
    preCreationHash = XXH64(&hasTexcoords, sizeof(hasTexcoords), preCreationHash);
    preCreationHash = XXH64(&drawCallState.isUsingRaytracedRenderTarget, sizeof(drawCallState.isUsingRaytracedRenderTarget), preCreationHash);
    const bool albedoOpacityIsRenderTarget = renderMaterialDataType == MaterialDataType::Opaque &&
      drawCallState.isRaytracedRenderTargetTexture(renderMaterialData.getOpaqueMaterialData().getAlbedoOpacityTexture());
    preCreationHash = XXH64(&albedoOpacityIsRenderTarget, sizeof(albedoOpacityIsRenderTarget), preCreationHash);
    const bool isHairCard = drawCallState.testCategoryFlags(InstanceCategories::HairCards);
    preCreationHash = XXH64(&isHairCard, sizeof(isHairCard), preCreationHash);
    // A glass panel's material holds the pane map baked from its roughness texture (see GlassPanels.md).
    const bool isGlassPanel = renderMaterialDataType == MaterialDataType::Opaque &&
      drawCallState.testCategoryFlags(InstanceCategories::GlassPanels) && GlassPanels::enable();
    TextureRef glassPaneMap;
    if (isGlassPanel) {
      glassPaneMap = m_glassPanels->getPaneMap(renderMaterialData.getOpaqueMaterialData().getRoughnessTexture(),
                                               m_device->getCurrentFrameId());
    }
    const XXH64_hash_t glassPaneMapHash = glassPaneMap.getImageHash();
    preCreationHash = XXH64(&isGlassPanel, sizeof(isGlassPanel), preCreationHash);
    preCreationHash = XXH64(&glassPaneMapHash, sizeof(glassPaneMapHash), preCreationHash);

    const LegacyMaterialData& legacyMaterial = drawCallState.getMaterialData();
    Ue3CompositeMapping mapping;

    // For Opaque materials, fold in a bitmask of which texture slots are populated. MaterialData::getHash()
    // sums TextureRef::getImageHash() across slots, but render-target-backed TextureRefs (notably
    // TerrainBaker cascades) have a zero image hash, so two materials that differ only in cascade
    // composition (e.g. "albedo only" vs "albedo + normal + roughness") collide on getHash() and the
    // per-frame cache would serve the earlier "albedo only" entry to later draws that have valid
    // secondary cascades.
    if (renderMaterialDataType == MaterialDataType::Opaque) {
      const auto& opaqueMaterialData = renderMaterialData.getOpaqueMaterialData();
      uint32_t texturePresenceMask = 0;
      texturePresenceMask |= opaqueMaterialData.getAlbedoOpacityTexture().isImageEmpty()             ? 0u : (1u << 0);
      texturePresenceMask |= opaqueMaterialData.getSecondaryTexture().isImageEmpty()                 ? 0u : (1u << 1);
      texturePresenceMask |= opaqueMaterialData.getNormalTexture().isImageEmpty()                    ? 0u : (1u << 2);
      texturePresenceMask |= opaqueMaterialData.getTangentTexture().isImageEmpty()                   ? 0u : (1u << 3);
      texturePresenceMask |= opaqueMaterialData.getHeightTexture().isImageEmpty()                    ? 0u : (1u << 4);
      texturePresenceMask |= opaqueMaterialData.getRoughnessTexture().isImageEmpty()                 ? 0u : (1u << 5);
      texturePresenceMask |= opaqueMaterialData.getMetallicTexture().isImageEmpty()                  ? 0u : (1u << 6);
      texturePresenceMask |= opaqueMaterialData.getEmissiveColorTexture().isImageEmpty()             ? 0u : (1u << 7);
      texturePresenceMask |= opaqueMaterialData.getSubsurfaceTransmittanceTexture().isImageEmpty()   ? 0u : (1u << 8);
      texturePresenceMask |= opaqueMaterialData.getSubsurfaceThicknessTexture().isImageEmpty()       ? 0u : (1u << 9);
      texturePresenceMask |= opaqueMaterialData.getSubsurfaceSingleScatteringAlbedoTexture().isImageEmpty() ? 0u : (1u << 10);
      texturePresenceMask |= opaqueMaterialData.getSubsurfaceRadiusTexture().isImageEmpty()          ? 0u : (1u << 11);
      preCreationHash = XXH64(&texturePresenceMask, sizeof(texturePresenceMask), preCreationHash);

      mapping = legacyMaterial.computeUe3CompositeMapping(opaqueMaterialData, drawCallState.getGeometryData().hasSecondaryTexcoords());
      if (mapping.requestedTextures) {
        m_ue3CompositeBaker->logGameTiling(drawCallState, mapping.requestedTextures);
      }

      // The same replacement may draw with different bakes, repeats or mesh UV sets.
      const XXH64_hash_t compositeIdentity = legacyMaterial.computeUe3CompositeIdentity();
      if (compositeIdentity != kEmptyHash) {
        preCreationHash = XXH64(&compositeIdentity, sizeof(compositeIdentity), preCreationHash);
        if (legacyMaterial.ue3CompositeSecondaryUv) {
          preCreationHash = XXH64(&mapping.secondaryUv, sizeof(mapping.secondaryUv), preCreationHash);
        }
      }

      // The game's flow layer is kept out of the material hash, and a replacement keeps its own roughness under it.
      // A replacement mesh lacks the second UV set the game's draw carries.
      const Ue3FlowLayer& gameFlowLayer = legacyMaterial.ue3FlowLayer;
      if (gameFlowLayer.isValid()) {
        preCreationHash = XXH64(&gameFlowLayer.identity, sizeof(gameFlowLayer.identity), preCreationHash);
        preCreationHash = XXH64(&renderMaterialData.m_isReplacement, sizeof(renderMaterialData.m_isReplacement), preCreationHash);
        const bool carriesSecondaryUv = drawCallState.getGeometryData().hasSecondaryTexcoords();
        preCreationHash = XXH64(&carriesSecondaryUv, sizeof(carriesSecondaryUv), preCreationHash);
      }
    }

    auto iter = m_preCreationSurfaceMaterialMap.find(preCreationHash);
    if (cacheResult && iter != m_preCreationSurfaceMaterialMap.end()) {
      if (out_indexInCache) {
        *out_indexInCache = iter->second;
      }
      return m_surfaceMaterialCache.at(iter->second);
    }

    std::optional<RtSurfaceMaterial> surfaceMaterial;

    if (renderMaterialDataType == MaterialDataType::Opaque) {
      uint32_t albedoOpacityTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t secondaryTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t normalTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t tangentTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t heightTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t roughnessTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t metallicTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t emissiveColorTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t subsurfaceMaterialIndex = SURFACE_INDEX_INVALID;
      uint32_t subsurfaceTransmittanceTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t subsurfaceThicknessTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t subsurfaceSingleScatteringAlbedoTextureIndex = kSurfaceMaterialInvalidTextureIndex;

      float anisotropy;
      float emissiveIntensity;
      Vector4 albedoOpacityConstant;
      float roughnessConstant;
      float metallicConstant;
      Vector3 emissiveColorConstant;
      bool enableEmissive;
      bool thinFilmEnable = false;
      bool alphaIsThinFilmThickness = false;
      float thinFilmThicknessConstant = 0.0f;
      float displaceIn = 0.0f;
      float displaceOut = 0.0f;
      bool isUsingRaytracedRenderTarget = drawCallState.isUsingRaytracedRenderTarget;
      uint16_t samplerFeedbackStamp = SAMPLER_FEEDBACK_INVALID;

      Vector3 subsurfaceTransmittanceColor(0.0f, 0.0f, 0.0f);
      float subsurfaceMeasurementDistance = 0.0f;
      Vector3 subsurfaceSingleScatteringAlbedo(0.0f, 0.0f, 0.0f);
      float subsurfaceVolumetricAnisotropy = 0.0f;

      float subsurfaceRadiusScale = 0.0f;
      float subsurfaceMaxSampleRadius = 0.0f;

      bool ignoreAlphaChannel = false;

      constexpr Vector4 kWhiteModeAlbedo = Vector4(0.7f, 0.7f, 0.7f, 1.0f);

      const auto& opaqueMaterialData = renderMaterialData.getOpaqueMaterialData();

      if (RtxOptions::useWhiteMaterialMode()) {
        albedoOpacityConstant = kWhiteModeAlbedo;
        metallicConstant = 0.f;
        roughnessConstant = 1.f;
      } else {
        trackTexture(opaqueMaterialData.getAlbedoOpacityTexture(), albedoOpacityTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
        trackTexture(opaqueMaterialData.getRoughnessTexture(), roughnessTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
        trackTexture(opaqueMaterialData.getMetallicTexture(), metallicTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
        trackTexture(opaqueMaterialData.getSecondaryTexture(), secondaryTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

        albedoOpacityConstant.xyz() = opaqueMaterialData.getAlbedoConstant();
        albedoOpacityConstant.w = opaqueMaterialData.getOpacityConstant();
        metallicConstant = opaqueMaterialData.getMetallicConstant();
        roughnessConstant = opaqueMaterialData.getRoughnessConstant();
      }

      trackTexture(opaqueMaterialData.getNormalTexture(), normalTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getTangentTexture(), tangentTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getHeightTexture(), heightTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getEmissiveColorTexture(), emissiveColorTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

      emissiveIntensity = opaqueMaterialData.getEmissiveIntensity() * RtxOptions::emissiveIntensity();
      emissiveColorConstant = opaqueMaterialData.getEmissiveColorConstant();
      enableEmissive = opaqueMaterialData.getEnableEmission();
      anisotropy = opaqueMaterialData.getAnisotropyConstant();
        
      thinFilmEnable = opaqueMaterialData.getEnableThinFilm();
      alphaIsThinFilmThickness = opaqueMaterialData.getAlphaIsThinFilmThickness();
      thinFilmThicknessConstant = opaqueMaterialData.getThinFilmThicknessConstant();
      displaceIn = opaqueMaterialData.getDisplaceIn();
      displaceOut = opaqueMaterialData.getDisplaceOut();

      ignoreAlphaChannel = opaqueMaterialData.getIgnoreAlphaChannel();

      subsurfaceMeasurementDistance = opaqueMaterialData.getSubsurfaceMeasurementDistance() * RtxOptions::SubsurfaceScattering::surfaceThicknessScale();

      const bool isSubsurfaceScatteringDiffusionProfile = opaqueMaterialData.getSubsurfaceDiffusionProfile();

      if ((cacheResult || pOutSubsurfaceMaterial != nullptr) &&
          ((RtxOptions::SubsurfaceScattering::enableThinOpaque()       && subsurfaceMeasurementDistance > 0.0f) ||
           (RtxOptions::SubsurfaceScattering::enableDiffusionProfile() && isSubsurfaceScatteringDiffusionProfile))) {

        subsurfaceTransmittanceColor = opaqueMaterialData.getSubsurfaceTransmittanceColor();
        subsurfaceVolumetricAnisotropy = opaqueMaterialData.getSubsurfaceVolumetricAnisotropy();

        if (isSubsurfaceScatteringDiffusionProfile) {
          // NOTE: reuse of the variable!
          subsurfaceSingleScatteringAlbedo = opaqueMaterialData.getSubsurfaceRadius(); 
          subsurfaceMaxSampleRadius = std::max(0.F, opaqueMaterialData.getSubsurfaceMaxSampleRadius());
          subsurfaceRadiusScale = std::max(opaqueMaterialData.getSubsurfaceRadiusScale(), 1e-5f);
          assert(subsurfaceRadiusScale > 0);
        } else /* if thin opaque */ {
          assert(subsurfaceMeasurementDistance > 0);

          subsurfaceSingleScatteringAlbedo = opaqueMaterialData.getSubsurfaceSingleScatteringAlbedo();
          subsurfaceMaxSampleRadius = 0;
          subsurfaceRadiusScale = -1;
          assert(subsurfaceRadiusScale < 0);  // if < 0, then shaders assume that
                                              // this material is not SubsurfaceScatter, but just SingleScatter
                                              // same here, but <0.F
        }

        if (RtxOptions::SubsurfaceScattering::enableTextureMaps()) {
          trackTexture(opaqueMaterialData.getSubsurfaceTransmittanceTexture(), subsurfaceTransmittanceTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

          if (isSubsurfaceScatteringDiffusionProfile) {
            // NOTE: reuse of 'subsurfaceSingleScatteringAlbedoTextureIndex' variable!
            trackTexture(opaqueMaterialData.getSubsurfaceRadiusTexture(), subsurfaceSingleScatteringAlbedoTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
          } else {
            trackTexture(opaqueMaterialData.getSubsurfaceSingleScatteringAlbedoTexture(), subsurfaceSingleScatteringAlbedoTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
            trackTexture(opaqueMaterialData.getSubsurfaceThicknessTexture(), subsurfaceThicknessTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
          }
        }

        auto subsurfaceMaterial = RtSubsurfaceMaterial{
          subsurfaceTransmittanceTextureIndex,
          subsurfaceThicknessTextureIndex,
          subsurfaceSingleScatteringAlbedoTextureIndex,
          subsurfaceTransmittanceColor,
          subsurfaceMeasurementDistance,
          subsurfaceSingleScatteringAlbedo,
          subsurfaceVolumetricAnisotropy,
          subsurfaceRadiusScale,
          subsurfaceMaxSampleRadius,
        };
        if (pOutSubsurfaceMaterial == nullptr) {
          subsurfaceMaterialIndex = m_surfaceMaterialExtensionCache.track(subsurfaceMaterial);
        } else if (subsurfaceMaterialIndexOverride < SURFACE_INDEX_INVALID) {
          subsurfaceMaterialIndex = subsurfaceMaterialIndexOverride;
          pOutSubsurfaceMaterial->emplace(std::move(subsurfaceMaterial));
        } else {
          assert(false);
        }
      }

      uint32_t maskLayerIndex = SURFACE_INDEX_INVALID;
      if (mapping.maskedTextures && RtxOptions::useWhiteMaterialMode()) {
        mapping.maskedTextures &= ~MASK_LAYER_MATERIAL_BAKE_ALBEDO;
      }
      if (mapping.maskedTextures || mapping.bakeTextures) {
        uint32_t maskedAlbedoTextureIndex = kSurfaceMaterialInvalidTextureIndex;
        uint32_t maskedHalfAlbedoTextureIndex = kSurfaceMaterialInvalidTextureIndex;
        uint32_t maskTextureIndex = kSurfaceMaterialInvalidTextureIndex;
        if (mapping.maskedTextures) {
          trackTexture(legacyMaterial.ue3CompositeMaskedAlbedo, maskedAlbedoTextureIndex, hasTexcoords, true);
          if (legacyMaterial.ue3CompositeMaskedHalfAlbedo.isValid()) {
            trackTexture(legacyMaterial.ue3CompositeMaskedHalfAlbedo, maskedHalfAlbedoTextureIndex, hasTexcoords, true);
          }
          trackTexture(legacyMaterial.ue3CompositeMask, maskTextureIndex, hasTexcoords, true);
        }
        const RtMaskLayerMaterial maskLayerMaterial {
          maskedAlbedoTextureIndex,
          maskedHalfAlbedoTextureIndex,
          maskTextureIndex,
          legacyMaterial.ue3CompositeMaskTransform,
          legacyMaterial.ue3CompositeMaskChannel,
          legacyMaterial.ue3CompositeMaskIsSrgb,
          legacyMaterial.getUe3CompositeSurfaceRepeats(),
          mapping.bakeTextures,
          mapping.maskedTextures,
          mapping.secondaryUv,
        };
        if (maskLayerMaterial.validate()) {
          maskLayerIndex = m_surfaceMaterialExtensionCache.track(maskLayerMaterial);
        }
      }

      uint32_t flowLayerIndex = SURFACE_INDEX_INVALID;
      if (const std::optional<RtFlowLayerMaterial> flowLayerMaterial = createFlowLayerMaterial(renderMaterialData, drawCallState, hasTexcoords, samplerFeedbackStamp);
          flowLayerMaterial.has_value() && flowLayerMaterial->validate()) {
        flowLayerIndex = m_surfaceMaterialExtensionCache.track(*flowLayerMaterial);
      }

      uint32_t glassPaneMapTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      if (glassPaneMap.isValid()) {
        trackTexture(glassPaneMap, glassPaneMapTextureIndex, hasTexcoords, false);
      }

      const RtOpaqueSurfaceMaterial opaqueSurfaceMaterial{
        albedoOpacityTextureIndex, normalTextureIndex,
        tangentTextureIndex, heightTextureIndex, roughnessTextureIndex,
        metallicTextureIndex, emissiveColorTextureIndex,
        anisotropy, emissiveIntensity,
        albedoOpacityConstant,
        roughnessConstant, metallicConstant,
        emissiveColorConstant, enableEmissive,
        ignoreAlphaChannel, thinFilmEnable, alphaIsThinFilmThickness,
        thinFilmThicknessConstant, samplerIndex, displaceIn, displaceOut,
        opaqueMaterialData.getEnableDLSSControlMask(),
        opaqueMaterialData.getDLSSControlMaskIntensity(),
        opaqueMaterialData.getDLSSControlMaskToneStrength(),
        opaqueMaterialData.getDLSSControlMaskStructuralStrength(),
        subsurfaceMaterialIndex, isUsingRaytracedRenderTarget, isHairCard,
        samplerFeedbackStamp,
        secondaryTextureIndex, albedoOpacityIsRenderTarget,
        maskLayerIndex, flowLayerIndex,
        isGlassPanel, glassPaneMapTextureIndex
      };

      surfaceMaterial.emplace(opaqueSurfaceMaterial);
    } else if (renderMaterialDataType == MaterialDataType::Translucent) {
      surfaceMaterial.emplace(createTranslucentSurfaceMaterial(renderMaterialData.getTranslucentMaterialData(), samplerIndex, hasTexcoords));
    } else if (renderMaterialDataType == MaterialDataType::RayPortal) {
      const auto& rayPortalMaterialData = renderMaterialData.getRayPortalMaterialData();

      uint32_t maskTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      trackTexture(rayPortalMaterialData.getMaskTexture(), maskTextureIndex, hasTexcoords, false);
      uint32_t maskTextureIndex2 = kSurfaceMaterialInvalidTextureIndex;
      trackTexture(rayPortalMaterialData.getMaskTexture2(), maskTextureIndex2, hasTexcoords, false);

      uint8_t rayPortalIndex = rayPortalMaterialData.getRayPortalIndex();
      float rotationSpeed = rayPortalMaterialData.getRotationSpeed();
      bool enableEmissive = rayPortalMaterialData.getEnableEmission();
      float emissiveIntensity = rayPortalMaterialData.getEmissiveIntensity() * RtxOptions::emissiveIntensity();

      const RtRayPortalSurfaceMaterial rayPortalSurfaceMaterial{
        maskTextureIndex, maskTextureIndex2, rayPortalIndex,
        rotationSpeed, enableEmissive, emissiveIntensity, samplerIndex, samplerIndex2
      };

      surfaceMaterial.emplace(rayPortalSurfaceMaterial);
    }

    assert(surfaceMaterial.has_value());
    assert(surfaceMaterial->validate());

    if (!cacheResult) {
      return *surfaceMaterial;
    }

    // Cache this
    const uint32_t index = m_surfaceMaterialCache.track(*surfaceMaterial);
    m_preCreationSurfaceMaterialMap[preCreationHash] = index;
    if (out_indexInCache) {
      *out_indexInCache = index;
    }
    return m_surfaceMaterialCache.at(index);
  }

  std::optional<RtFlowLayerMaterial> SceneManager::createFlowLayerMaterial(const MaterialData& renderMaterialData,
                                                                           const DrawCallState& drawCallState,
                                                                           const bool hasTexcoords,
                                                                           uint16_t& samplerFeedbackStamp) {
    const OpaqueMaterialData& material = renderMaterialData.getOpaqueMaterialData();
    const Ue3FlowLayer& gameLayer = drawCallState.getMaterialData().ue3FlowLayer;
    const bool authored = material.getFlowNormalTexture().isValid();
    if (!material.getEnableFlowLayer() || (!authored && (!gameLayer.isValid() || gameLayer.sampler == nullptr))) {
      return std::nullopt;
    }

    std::array<RtFlowLayerMaterial::Sample, RtFlowLayerMaterial::kMaxSamples> samples;
    uint32_t sampleCount = 0;
    VkFilter filter = VK_FILTER_LINEAR;
    uint32_t maskTextureIndex = kSurfaceMaterialInvalidTextureIndex;
    Vector4 maskTransform(1.f, 1.f, 0.f, 0.f);
    uint32_t maskChannel = 0;
    bool maskIsSrgb = false;
    bool maskSecondaryUv = false;
    float maskScale = 1.f;
    float maskBias = 0.f;
    float strength = material.getFlowNormalStrength();
    float roughness = material.getFlowRoughness();
    bool blend = false;
    bool blendIsSrgb = false;

    if (authored) {
      RtFlowLayerMaterial::Sample& sample = samples[0];
      trackTexture(material.getFlowNormalTexture(), sample.textureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      sample.transform = uvAffineFromTextureTransform(material.getFlowTextureScale(), material.getFlowTextureOffset(),
                                                      material.getFlowTextureRotation());
      const float rate = material.getFlowTextureScrollRate();
      sample.velocity = rate == 0.f
        ? Vector2(0.f)
        : rate * calcScrollDirection(material.getFlowTextureScrollAngle());
      sample.octahedral = material.getFlowNormalEncoding() == lss::Mdl::NormalEncoding::Octahedral;
      sample.negateY = material.getFlowNormalEncoding() == lss::Mdl::NormalEncoding::TangentSpaceOgl;
      // An RGB normal map may be stored in two channels, so z is rebuilt from x and y.
      sample.components = { 0, 1, Ue3FlowLayer::kNoComponent };
      sampleCount = 1;
      filter = lss::Mdl::Filter::mdlToVk(material.getFilterMode());
    } else {
      if (gameLayer.readsSecondaryUv() && !drawCallState.getGeometryData().hasSecondaryTexcoords()) {
        return std::nullopt;
      }
      // The game layer's transforms are relative to the draw's texture coordinates, which a replacement's own texture
      // transform then scales, rotates and offsets. The second UV set takes no texture transform.
      UvAffine materialInverse;
      if (!invertUvAffine(uvAffineFromTextureTransform(material.getTextureScale(), material.getTextureOffset(), material.getTextureRotation()),
                          materialInverse)) {
        return std::nullopt;
      }
      for (uint32_t i = 0; i < gameLayer.sampleCount; i++) {
        const Ue3FlowLayer::Sample& in = gameLayer.samples[i];
        RtFlowLayerMaterial::Sample& out = samples[i];
        trackTexture(in.texture, out.textureIndex, hasTexcoords, true, &samplerFeedbackStamp);
        out.transform = in.secondaryUv ? in.transform : composeUvAffine(in.transform, materialInverse);
        out.velocity = in.velocity;
        out.weight = in.weight;
        out.components = in.components;
        out.secondaryUv = in.secondaryUv;
      }
      sampleCount = gameLayer.sampleCount;
      filter = gameLayer.sampler->info().magFilter;
      blend = gameLayer.blend;
      blendIsSrgb = gameLayer.blendIsSrgb;

      if (gameLayer.mask.isValid() && !material.getFlowMaskTexture().isValid()) {
        const UvAffine gameMask = { gameLayer.maskTransform.x, 0.f, 0.f, gameLayer.maskTransform.y,
                                    gameLayer.maskTransform.z, gameLayer.maskTransform.w };
        const UvAffine mask = gameLayer.maskSecondaryUv ? gameMask : composeUvAffine(gameMask, materialInverse);
        const float diagonal = std::abs(mask[0]) + std::abs(mask[3]);
        if (std::abs(mask[1]) > 1.0e-4f * diagonal || std::abs(mask[2]) > 1.0e-4f * diagonal) {
          ONCE(Logger::warn("[RTX] A replacement material rotates its textures against the game's flow layer mask, which a "
                            "mask cannot follow, so the flow layer is not rendered. Author a flow_mask_texture on it instead."));
          return std::nullopt;
        }
        trackTexture(gameLayer.mask, maskTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
        maskTransform = Vector4(mask[0], mask[3], mask[4], mask[5]);
        maskChannel = gameLayer.maskChannel;
        maskIsSrgb = gameLayer.maskIsSrgb;
        maskSecondaryUv = gameLayer.maskSecondaryUv;
        maskScale = gameLayer.maskScale;
        maskBias = gameLayer.maskBias;
      }

      // A material scales the game layer's strength. The layer's roughness stands in for the game material's specular,
      // so a material a replacement authored keeps its own roughness unless it authors flow_roughness.
      strength *= gameLayer.strength;
      if (!renderMaterialData.m_isReplacement) {
        roughness = gameLayer.roughness;
      }
    }

    if (material.getFlowMaskTexture().isValid()) {
      trackTexture(material.getFlowMaskTexture(), maskTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      maskTransform = Vector4(material.getFlowMaskScale().x, material.getFlowMaskScale().y,
                              material.getFlowMaskOffset().x, material.getFlowMaskOffset().y);
      maskChannel = material.getFlowMaskChannel();
      maskSecondaryUv = false;
    }
    if (RtxOptions::useWhiteMaterialMode()) {
      roughness = -1.f;
    }

    // The record keeps the samples' offsets and phase within one repeat, so they repeat whatever the material's addressing.
    const uint32_t samplerIndex = trackSampler(patchSampler(filter, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                                            VK_SAMPLER_ADDRESS_MODE_REPEAT, {}));
    return RtFlowLayerMaterial {
      samplerIndex, samples, sampleCount,
      maskTextureIndex, maskTransform, maskChannel, maskIsSrgb, maskScale, maskBias,
      strength, roughness, maskSecondaryUv, blend, blendIsSrgb
    };
  }

  RtTranslucentSurfaceMaterial SceneManager::createTranslucentSurfaceMaterial(const TranslucentMaterialData& translucentMaterialData,
                                                                              uint32_t samplerIndex,
                                                                              bool hasTexcoords) {
    uint32_t normalTextureIndex = kSurfaceMaterialInvalidTextureIndex;
    uint32_t transmittanceTextureIndex = kSurfaceMaterialInvalidTextureIndex;
    uint32_t emissiveColorTextureIndex = kSurfaceMaterialInvalidTextureIndex;
    uint16_t samplerFeedbackStamp = SAMPLER_FEEDBACK_INVALID;

    trackTexture(translucentMaterialData.getNormalTexture(), normalTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
    trackTexture(translucentMaterialData.getTransmittanceTexture(), transmittanceTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
    trackTexture(translucentMaterialData.getEmissiveColorTexture(), emissiveColorTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

    return RtTranslucentSurfaceMaterial{
      normalTextureIndex,
      transmittanceTextureIndex,
      emissiveColorTextureIndex,
      translucentMaterialData.getRefractiveIndex() * std::clamp(TranslucentMaterialOptions::refractiveIndexScale(), 0.0f, 3.0f),
      translucentMaterialData.getTransmittanceMeasurementDistance(),
      translucentMaterialData.getTransmittanceColor(),
      translucentMaterialData.getEnableEmission(),
      translucentMaterialData.getEmissiveIntensity() * RtxOptions::emissiveIntensity(),
      translucentMaterialData.getEmissiveColorConstant(),
      translucentMaterialData.getEnableThinWalled(),
      translucentMaterialData.getThinWallThickness(),
      translucentMaterialData.getEnableDiffuseLayer(),
      samplerIndex,
      samplerFeedbackStamp
    };
  }

  Rc<DxvkSampler> SceneManager::getOrCreateExternalSampler() {
    if (m_externalSampler == nullptr) {
      auto s = DxvkSamplerCreateInfo {};
      {
        s.magFilter = VK_FILTER_LINEAR;
        s.minFilter = VK_FILTER_LINEAR;
        s.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s.mipmapLodBias = 0.f;
        s.mipmapLodMin = 0.f;
        s.mipmapLodMax = 0.f;
        s.useAnisotropy = VK_FALSE;
        s.maxAnisotropy = 1.f;
        s.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s.compareToDepth = VK_FALSE;
        s.compareOp = VK_COMPARE_OP_NEVER;
        s.borderColor = VkClearColorValue {};
        s.usePixelCoord = VK_FALSE;
      }
      m_externalSampler = m_device->createSampler(s);
    }

    return m_externalSampler;
  }

  void SceneManager::setExternalStartInMediumMaterial(const MaterialData& translucentMaterial) {
    assert(translucentMaterial.getType() == MaterialDataType::Translucent);

    const auto samplerIndex = trackSampler(getOrCreateExternalSampler());
    const auto surfaceMaterial = RtSurfaceMaterial(
      createTranslucentSurfaceMaterial(translucentMaterial.getTranslucentMaterialData(), samplerIndex, true));

    m_externalStartInMediumMaterialIndex_inCache = m_surfaceMaterialCache.track(surfaceMaterial);
  }

  void SceneManager::clearExternalStartInMediumMaterial() {
    m_externalStartInMediumMaterialIndex_inCache = UINT32_MAX;
  }

  void SceneManager::setStartInMediumMaterial(const MaterialData& translucentMaterial) {
    assert(translucentMaterial.getType() == MaterialDataType::Translucent);
    std::lock_guard lock { m_startInMediumMaterialMutex };
    m_pendingClearStartInMediumMaterial = false;
    m_pendingStartInMediumMaterial = translucentMaterial;
  }

  void SceneManager::clearStartInMediumMaterial() {
    std::lock_guard lock { m_startInMediumMaterialMutex };
    m_pendingStartInMediumMaterial.reset();
    m_pendingClearStartInMediumMaterial = true;
  }

  std::optional<XXH64_hash_t> SceneManager::findLegacyTextureHashByObjectPickingValue(uint32_t objectPickingValue) {
    std::lock_guard lock { m_drawCallMeta.mutex };

    auto tryFindIn = [](const std::unordered_map<ObjectPickingValue, DrawCallMetaInfo>& table, ObjectPickingValue toFind)
      -> std::optional<XXH64_hash_t> {
      auto found = table.find(toFind);
      if (found != table.end()) {
        const DrawCallMetaInfo& meta = found->second;
        if (meta.legacyTextureHash != kEmptyHash) {
          return meta.legacyTextureHash;
        }
      }
      return std::nullopt;
    };

    const int ticksToCheck[] = {
      m_drawCallMeta.ticker, // current tick
      (m_drawCallMeta.ticker + m_drawCallMeta.MaxTicks - 1) % m_drawCallMeta.MaxTicks, // prev tick
    };
    for (int tick : ticksToCheck) {
      if (m_drawCallMeta.ready[tick]) {
        if (auto h = tryFindIn(m_drawCallMeta.infos[tick], objectPickingValue)) {
          return h;
        }
      }
    }
    return std::nullopt;
  }

  std::optional<XXH64_hash_t> SceneManager::findGeometryHashByObjectPickingValue(uint32_t objectPickingValue) {
    std::lock_guard lock { m_drawCallMeta.mutex };

    auto tryFindIn = [](const std::unordered_map<ObjectPickingValue, DrawCallMetaInfo>& table, ObjectPickingValue toFind)
      -> std::optional<XXH64_hash_t> {
      auto found = table.find(toFind);
      if (found != table.end()) {
        const DrawCallMetaInfo& meta = found->second;
        if (meta.geometryHash != kEmptyHash) {
          return meta.geometryHash;
        }
      }
      return std::nullopt;
    };

    const int ticksToCheck[] = {
      m_drawCallMeta.ticker,
      (m_drawCallMeta.ticker + m_drawCallMeta.MaxTicks - 1) % m_drawCallMeta.MaxTicks,
    };
    for (int tick : ticksToCheck) {
      if (m_drawCallMeta.ready[tick]) {
        if (auto h = tryFindIn(m_drawCallMeta.infos[tick], objectPickingValue)) {
          return h;
        }
      }
    }
    return std::nullopt;
  }

  std::vector<ObjectPickingValue> SceneManager::gatherObjectPickingValuesByTextureHash(XXH64_hash_t texHash) {
    std::lock_guard lock { m_drawCallMeta.mutex };
    assert(texHash != kEmptyHash);

    const int ticksToCheck[] = {
      m_drawCallMeta.ticker, // current tick
      (m_drawCallMeta.ticker + m_drawCallMeta.MaxTicks - 1) % m_drawCallMeta.MaxTicks, // prev tick
    };

    auto correspondingValues = std::vector<ObjectPickingValue> {};
    for (int tick : ticksToCheck) {
      if (m_drawCallMeta.ready[tick]) {
        for (const auto& [pickingValue, meta] : m_drawCallMeta.infos[tick]) {
          if (texHash == meta.legacyTextureHash) {
            correspondingValues.push_back(pickingValue);
          } else if (texHash == meta.legacyTextureHash2) {
            correspondingValues.push_back(pickingValue);
          }
        }
        break;
      }
    }
    return correspondingValues;
  }

  SceneManager::SamplerIndex SceneManager::trackSampler(Rc<DxvkSampler> sampler) {
    if (sampler == nullptr) {
      ONCE(Logger::warn("Found a null sampler. Fallback to linear-repeat"));
      sampler = patchSampler(
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        VkClearColorValue {});
    }
    return m_samplerCache.track(sampler);
  }

  Rc<DxvkSampler> SceneManager::patchSampler( const VkFilter filterMode,
                                              const VkSamplerAddressMode addressModeU,
                                              const VkSamplerAddressMode addressModeV,
                                              const VkSamplerAddressMode addressModeW,
                                              const VkClearColorValue borderColor) {
    auto& resourceManager = m_device->getCommon()->getResources();
    // Create a sampler to account for DLSS lod bias and any custom filtering overrides the user has set
    return resourceManager.getSampler(
      filterMode,
      VK_SAMPLER_MIPMAP_MODE_LINEAR,
      addressModeU,
      addressModeV,
      addressModeW,
      borderColor,
      getTotalMipBias(),
      RtxOptions::useAnisotropicFiltering());
  }

  void SceneManager::addLight(const D3DLIGHT9& light) {
    ScopedCpuProfileZone();

    // Games set the same lights again for every model draw, so each light is converted once per frame
    const XXH64_hash_t lightHash = hashStructByMemory<D3DLIGHT9,
        &D3DLIGHT9::Type,
        &D3DLIGHT9::Diffuse,
        &D3DLIGHT9::Specular,
        &D3DLIGHT9::Ambient,
        &D3DLIGHT9::Position,
        &D3DLIGHT9::Direction,
        &D3DLIGHT9::Range,
        &D3DLIGHT9::Falloff,
        &D3DLIGHT9::Attenuation0,
        &D3DLIGHT9::Attenuation1,
        &D3DLIGHT9::Attenuation2,
        &D3DLIGHT9::Theta,
        &D3DLIGHT9::Phi>(light);
    const auto [it, isNew] = m_convertedD3DLights.try_emplace(lightHash);

    ConvertedD3DLight& converted = it->second;
    if (isNew) {
      // Attempt to convert the D3D9 light to RT
      std::optional<LightData> lightData = LightData::tryCreate(light);
      if (lightData.has_value()) {
        converted.rtLight = lightData->toRtLight();
        converted.pReplacements = m_pReplacer->getReplacementsForLight(converted.rtLight->getInitialHash());
      }
      if (converted.pReplacements) {
        const Matrix4 lightTransform = LightUtils::getLightTransform(light);
        AxisAlignedBoundingBox& litBBox = converted.replacementBoundingBox;
        for (const auto& replacement : converted.pReplacements->replacements) {
          if (replacement.type != AssetReplacement::eLight || !replacement.lightData.has_value()) {
            converted.replacementLights.emplace_back();
            continue;
          }
          LightData replacementLight = replacement.lightData.value();

          // Merge the d3d9 light into replacements based on overrides.
          // Must happen before AABB extraction: some entries (e.g. the translated
          // original game light) have Unknown lightType and zero position/radius
          // until merged with the d3d9 light.
          replacementLight.merge(light);

          // Convert to runtime light
          RtLight rtReplacementLight = replacementLight.toRtLight();

          const Vector3 pos = rtReplacementLight.getPosition();
          float lightRadius = 0.f;
          if (rtReplacementLight.getType() == RtLightType::Sphere) {
            lightRadius = rtReplacementLight.getSphereLight().getRadius();
          }
          for (uint32_t j = 0; j < 3; j++) {
            litBBox.minPos[j] = std::min(litBBox.minPos[j], pos[j] - lightRadius);
            litBBox.maxPos[j] = std::max(litBBox.maxPos[j], pos[j] + lightRadius);
          }

          // Transform the replacement light by the legacy light
          if (replacementLight.relativeTransform()) {
            rtReplacementLight.applyTransform(lightTransform);
          }
          converted.replacementLights.emplace_back(rtReplacementLight);
        }
      }
    }

    // Note: Skip adding this light if it is somehow malformed such that it could not be created.
    if (!converted.rtLight.has_value()) {
      return;
    }

    const RtLight& rtLight = *converted.rtLight;
    const std::shared_ptr<const ReplacementBucket>& pReplacements = converted.pReplacements;

    // Build identity hash from the light's stable hash + position. Used by
    // both the replacement and the toggle-off cleanup paths below; must stay
    // in sync between them so they target the same RI.
    const XXH64_hash_t lightAssetHash = rtLight.getInitialHash();
    const Vector3 lightPos = rtLight.getPosition();
    const XXH64_hash_t lightIdHash = XXH64(&lightPos, sizeof(Vector3), lightAssetHash);

    if (pReplacements) {
      const Matrix4 lightTransform = LightUtils::getLightTransform(light);

      // Build identity hash from the light's stable hash + position
      const XXH64_hash_t lightAssetHash = rtLight.getInitialHash();
      const Vector3 lightPos = rtLight.getPosition();
      XXH64_hash_t lightIdHash = lightAssetHash;
      lightIdHash = XXH64(&lightPos, sizeof(Vector3), lightIdHash);

      const ReplacementInstance::LookupKey lightKey { lightIdHash, lightAssetHash, kEmptyHash, kEmptyHash, lightPos, lightTransform };
      ReplacementInstance* replacementInstance = m_drawCallTracker.findOrCreateReplacementInstance(lightKey);

      // Reinitialize if the bucket changed. Unchanged buckets keep the same address
      // (in-place updates), so pointer inequality is sufficient. clear() re-dirties
      // the bounding box that lightBoundingBox below depends on.
      if (replacementInstance->root.getUntyped() != nullptr &&
          replacementInstance->activeReplacements.get() != pReplacements.get()) {
        replacementInstance->clear();
      }

      // All lights in a light replacement are externally tracked, with their
      // lifecycle managed by the ReplacementInstance. This unifies root and sub-light
      // handling: create on first frame, update on subsequent frames.
      // TODO(TREX-1091) to implement meshes as light replacements, replace the below loop with a call to drawReplacements.
      const bool needsBBoxUpdate = replacementInstance->boundingBoxDirty;
      const AxisAlignedBoundingBox& litBBox = converted.replacementBoundingBox;
      for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
        const auto& replacement = pReplacements->replacements[i];
        if (replacement.type == AssetReplacement::eLight && replacement.lightData.has_value()) {
          const RtLight& rtReplacementLight = *converted.replacementLights[i];

          RtLight* existingLight = (replacementInstance->prims.size() > i)
              ? replacementInstance->prims[i].getLight() : nullptr;
          if (existingLight != nullptr) {
            m_lightManager.updateExternallyTrackedLight(existingLight, rtReplacementLight);
          } else {
            RtLight* newLight = m_lightManager.createExternallyTrackedLight(rtReplacementLight);
            if (newLight != nullptr) {
              if (replacementInstance->prims.empty()) {
                replacementInstance->setup(PrimInstance(newLight, PrimInstance::Type::Light), pReplacements->replacements.size(), pReplacements);
              }
              newLight->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, newLight, PrimInstance::Type::Light);
              if (replacementInstance->root.getUntyped() == nullptr) {
                replacementInstance->root = PrimInstance(newLight, PrimInstance::Type::Light);
              }
            }
          }
        } else {
          assert(false); // We don't support meshes as children of lights yet.
        }
      }

      replacementInstance->frameLastSeen = m_device->getCurrentFrameId();
      replacementInstance->objectToWorld = lightTransform;
      if (needsBBoxUpdate) {
        if (litBBox.isValid()) {
          replacementInstance->lightBoundingBox = litBBox;
        }
        replacementInstance->boundingBoxDirty = false;
      }
    } else {
      // If this light previously had a replacement (e.g. enableReplacementLights
      // was just toggled off), the externally-tracked replacement lights are
      // still alive in LightManager -- they have no frame-age GC; their
      // lifecycle is owned by the RI. Tear down the RI so its prims get marked
      // for GC; otherwise the user sees the replacement lights and the original
      // game light rendering simultaneously until DrawCallTracker collects the
      // RI ~numFramesToKeepInstances frames later.
      if (ReplacementInstance* stale = m_drawCallTracker.findReplacementInstanceByIdentity(lightIdHash)) {
        if (stale->activeReplacements != nullptr) {
          stale->clear();
        }
      }

      // This is a light coming from the game directly, so use the appropriate API for filter rules
      m_lightManager.addGameLight(light.Type, rtLight);
    }
  }

  void SceneManager::prepareSceneResources() {
    if (m_gpuResidentScene != nullptr) {
      gpuResidentScenePrepareResources(*m_gpuResidentScene, *this);
    }
  }

  void SceneManager::prepareSceneData(Rc<RtxContext> ctx, DxvkBarrierSet& execBarriers) {
    ScopedGpuProfileZone(ctx, "Build Scene");

    // NV-DXVK start: batched smooth normals
    // All draw calls of the frame have been processed; record their smooth-normal passes in one batch.
    m_device->getCommon()->metaGeometryUtils().flushSmoothNormals(ctx);
    // NV-DXVK end

    if (m_gpuResidentScene != nullptr) {
      {
        ScopedCpuProfileZoneN("GPU Resident Scene Graph Overrides");
        m_graphManager.applySceneOverrides(ctx);
      }
      {
        ScopedCpuProfileZoneN("GPU Resident Scene Bindless Resources");
        auto& textureManager = m_device->getCommon()->getTextureManager();
        if (m_bindlessResourceManager.prepareSceneData(
              ctx, textureManager.getTextureTable(), getBufferTable(),
              m_bufferCache.getUpdatedSlots(), getSamplerTable())) {
          m_bufferCache.clearUpdatedSlots();
        }
      }
      {
        ScopedCpuProfileZoneN("GPU Resident Scene Light Buffers");
        // Erases removed retained lights and releases the light debug UI lock.
        m_lightManager.garbageCollection(getCamera());
        m_lightManager.prepareSceneData(ctx, m_cameraManager);
      }
      gpuResidentScenePrepare(*m_gpuResidentScene, ctx, execBarriers);
      return;
    }

  #ifdef REMIX_DEVELOPMENT
    if (m_device->getCurrentFrameId() == RtxOptions::dumpAllInstancesOnFrame()) {
      // Print all RtInstances for debugging
      printAllRtInstances();
    }
  #endif

    // Needs to happen before garbageCollection to avoid destroying dynamic lights
    m_lightManager.dynamicLightMatching();

    garbageCollection(ctx);

    // Correct instance identification within clusters of interchangeable
    // instances now that every draw call for the frame has been submitted.
    m_drawCallTracker.repairClusteredInstanceHistory(m_device->getCurrentFrameId());

    // Re-register buffers, textures, and materials for anti-culled instances.
    // These instances survived GC but the game didn't submit draw calls for them
    // this frame, so their per-frame table indices (buffer cache, material cache)
    // are stale. Without this, they would render with wrong geometry or textures.
    {
      const uint32_t currentFrameId = m_device->getCurrentFrameId();
      for (auto& ri : m_drawCallTracker.getReplacementInstances()) {
        if (ri->frameLastSeen == currentFrameId) {
          continue;
        }
        for (auto& prim : ri->prims) {
          RtInstance* instance = prim.getInstance();
          if (instance != nullptr) {
            preserveInstance(*instance);
          }
        }
      }
    }

    m_graphManager.applySceneOverrides(ctx);

    m_terrainBaker->prepareSceneData(ctx);
    m_device->getCommon()->metaWaterSim().prepareSceneData(ctx.ptr());

    auto& textureManager = m_device->getCommon()->getTextureManager();
    if (m_bindlessResourceManager.prepareSceneData(
          ctx, textureManager.getTextureTable(), getBufferTable(),
          m_bufferCache.getUpdatedSlots(), getSamplerTable())) {
      m_bufferCache.clearUpdatedSlots();
    }

    // If there are no instances, we should do nothing!
    if (m_instanceManager.getActiveCount() == 0) {
      m_device->getCommon()->capturer()->reportPendingCaptureBlocked("there are no active instances in the scene");

      // Clear the ray portal data before the next frame
      m_rayPortalManager.clear();

      // No TLAS build tracks the pooled BLASes this frame, so track them here before they are released.
      m_accelManager.trackBlases(ctx);
      // Cached BLASes are released in the merge but if there are no instances then the merge won't be run
      m_accelManager.clear(ctx.ptr());
      return;
    }

    m_rayPortalManager.prepareSceneData(ctx);
    // Note: only main camera needs to be teleportation corrected as only that one is used for ray tracing & denoising
    m_rayPortalManager.fixCameraInBetweenPortals(m_cameraManager.getCamera(CameraType::Main));
    m_rayPortalManager.fixCameraInBetweenPortals(m_cameraManager.getCamera(CameraType::ViewModel));
    m_rayPortalManager.createVirtualCameras(m_cameraManager);
    const bool didTeleport = m_rayPortalManager.detectTeleportationAndCorrectCameraHistory(
      m_cameraManager.getCamera(CameraType::Main),
      m_cameraManager.isCameraValid(CameraType::ViewModel) ? &m_cameraManager.getCamera(CameraType::ViewModel) : nullptr);

    {
      const uint32_t previousStartInMediumMaterialIndexInCache = m_lastResolvedStartInMediumMaterialIndexInCache;
      std::optional<MaterialData> pendingStartInMediumMaterial;
      uint32_t persistentStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
      bool clearStartInMediumMaterial = false;
      {
        std::lock_guard lock { m_startInMediumMaterialMutex };
        clearStartInMediumMaterial = m_pendingClearStartInMediumMaterial;
        m_pendingClearStartInMediumMaterial = false;
        if (m_pendingStartInMediumMaterial.has_value()) {
          pendingStartInMediumMaterial = std::move(m_pendingStartInMediumMaterial);
          m_pendingStartInMediumMaterial.reset();
        }
      }

      if (clearStartInMediumMaterial) {
        m_persistentStartInMediumMaterial.reset();
      }

      if (pendingStartInMediumMaterial.has_value()) {
        m_persistentStartInMediumMaterial = std::move(pendingStartInMediumMaterial);
      }

      if (m_persistentStartInMediumMaterial.has_value()) {
        assert(m_persistentStartInMediumMaterial->getType() == MaterialDataType::Translucent);
        const auto samplerIndex = trackSampler(getOrCreateExternalSampler());
        const auto surfaceMaterial = RtSurfaceMaterial(
          createTranslucentSurfaceMaterial(m_persistentStartInMediumMaterial->getTranslucentMaterialData(), samplerIndex, true));
        persistentStartInMediumMaterialIndexInCache = m_surfaceMaterialCache.track(surfaceMaterial);
      }

      m_startInMediumMaterialIndex_inCache = m_externalStartInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex
        ? m_externalStartInMediumMaterialIndex_inCache
        : persistentStartInMediumMaterialIndexInCache != kInvalidMaterialCacheIndex
          ? persistentStartInMediumMaterialIndexInCache
          : m_fogStartInMediumMaterialIndex_inCache;

      if (m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex &&
          m_startInMediumMaterialIndex_inCache >= m_surfaceMaterialCache.getObjectTable().size()) {
        Logger::debug(str::format(
          "[RTX] Ignoring stale camera medium material cache index ", m_startInMediumMaterialIndex_inCache,
          " on frame ", m_device->getCurrentFrameId(),
          "; surfaceMaterialCacheSize=", m_surfaceMaterialCache.getObjectTable().size()));
        m_startInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
      }

      if (m_startInMediumMaterialIndex_inCache != previousStartInMediumMaterialIndexInCache) {
        Logger::debug(str::format(
          "[RTX] View history invalidated due to camera medium change on frame ", m_device->getCurrentFrameId(),
          ": previousStartInMediumInCache=", previousStartInMediumMaterialIndexInCache,
          ", currentStartInMediumInCache=", m_startInMediumMaterialIndex_inCache,
          ", cleared=", clearStartInMediumMaterial ? "true" : "false",
          ", pendingSet=", pendingStartInMediumMaterial.has_value() ? "true" : "false"));
        m_cameraManager.getMainCamera().invalidateViewHistory(m_device->getCurrentFrameId());
      }
      m_lastResolvedStartInMediumMaterialIndexInCache = m_startInMediumMaterialIndex_inCache;
    }

    // The water that sludge opens into is a translucent material of its own, uploaded after the camera medium.
    m_sludgeWaterMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    if (RtxWaterSim::Sludge::enable()) {
      const TranslucentMaterialData sludgeWater {
        {},
        {},
        {},
        RtxWaterSim::Sludge::kWaterRefractiveIndex,
        RtxWaterSim::Sludge::waterTransmittance(),
        RtxWaterSim::Sludge::waterMeasurementDistanceMeters() * RtxOptions::getMeterToWorldUnitScale(),
        false, // EnableEmission
        0.f, // EmissiveIntensity
        Vector3(0.f), // EmissiveColorConstant
        0, // SpriteSheetRows
        0, // SpriteSheetCols
        0, // SpriteSheetFPS
        false, // EnableThinWalled
        0.001f, // ThinWallThickness
        false, // EnableDiffuseLayer
        lss::Mdl::Filter::Linear,
        lss::Mdl::WrapMode::Repeat, // U
        lss::Mdl::WrapMode::Repeat, // V
        0.f, // TextureScrollRate
        0.f, // TextureScrollAngle
        Vector2(1.f), // TextureScale
        Vector2(0.f), // TextureOffset
        0.f, // TextureRotation
      };
      const auto samplerIndex = trackSampler(getOrCreateExternalSampler());
      m_sludgeWaterMaterialIndex_inCache = m_surfaceMaterialCache.track(
        RtSurfaceMaterial(createTranslucentSurfaceMaterial(sludgeWater, samplerIndex, true)));
    }

    if (m_cameraManager.isCameraCutThisFrame()) {
      // Ignore camera cut events on teleportation so we don't flush the caches
      if (!didTeleport) {
        Logger::info(str::format("Camera cut detected on frame ", m_device->getCurrentFrameId()));
        m_enqueueDelayedClear = true;
      }
    }

    // Initialize/remove opacity micromap manager
    if (RtxOptions::getEnableOpacityMicromap()) {
      if (!m_opacityMicromapManager.get() || 
          // Reset the manager on camera cuts
          m_enqueueDelayedClear) {
        if (m_opacityMicromapManager.get())
          m_instanceManager.removeEventHandler(m_opacityMicromapManager.get());

        m_opacityMicromapManager = std::make_unique<OpacityMicromapManager>(m_device);
        m_instanceManager.addEventHandler(m_opacityMicromapManager->getInstanceEventHandler());
        // Seed candidates with instances that were added before the event handler was registered
        m_opacityMicromapManager->seedCandidates(m_instanceManager.getInstanceTable());
        Logger::info("[RTX] Opacity Micromap: enabled");
      }
    } else if (m_opacityMicromapManager.get()) {
      invalidateOpacityMicromapBindings();
      m_instanceManager.removeEventHandler(m_opacityMicromapManager.get());
      m_opacityMicromapManager = nullptr;
      Logger::info("[RTX] Opacity Micromap: disabled");
    }

    RtxParticleSystemManager& particles = m_device->getCommon()->metaParticleSystem();
    particles.simulate(ctx.ptr());
    m_device->getCommon()->metaWaterSim().update(ctx.ptr());

    m_instanceManager.findPortalForVirtualInstances(m_cameraManager, m_rayPortalManager);
    m_instanceManager.updatePlayerModelBodyCameraDistance(m_cameraManager);

    // One camera-regime decision per frame, read by the ray tracing constants, view model instances,
    // held-equipment detection and the UE3 foreground draws.
    {
      const bool viewModelCameraValid = m_cameraManager.isCameraValid(CameraType::ViewModel);
      const float playerDistance = m_instanceManager.getPlayerModelBodyCameraDistance();
      const float maxDistance = RtxOptions::PlayerModel::autoEnableInPrimarySpaceBodyDistance();
      const bool distanceExternal = maxDistance > 0.f && playerDistance > maxDistance;
      // The no-ViewModel rule must not read back the regime's own effect: demoting foreground draws
      // invalidates the ViewModel camera, so the rule is off while any were demoted since the last prep.
      const bool demotedForeground = m_ue3ForegroundDemotedDrawCount > 0;
      m_ue3ForegroundDemotedDrawCount = 0;
      const bool noViewModelExternal = RtxOptions::PlayerModel::autoEnableInPrimarySpaceWhenNoViewModel() &&
                                       !viewModelCameraValid && !demotedForeground;

      // A single frame of agreement is not enough to move the player model into primary space:
      // a camera cut can cost a frame of overlay geometry, and the player's own draws can leave
      // the tagged set briefly. Engaging waits for consecutive agreement, leaving is immediate so
      // returning to first person never leaves the body standing in the camera.
      const bool autoExternal = distanceExternal || noViewModelExternal;
      m_autoExternalCameraFrames = autoExternal ? m_autoExternalCameraFrames + 1 : 0;
      const bool autoExternalEngaged =
        autoExternal && m_autoExternalCameraFrames > RtxOptions::PlayerModel::autoEnableInPrimarySpaceDelayFrames();

      const bool externalCameraRegime = RtxOptions::PlayerModel::enableInPrimarySpace() || autoExternalEngaged;
      m_instanceManager.setExternalCameraRegime(externalCameraRegime);

      // Scoped-zoom view-model hiding (see rtx.viewModel.hideBelowFovDegrees / maxNearPlane).
      // Computed here so held-equipment detection can freeze its classification while the
      // game force-hides the view model and twins are expected to be absent.
      bool viewModelHidden = false;
      float viewModelFovDegrees = -1.f;
      if (viewModelCameraValid) {
        const RtCamera& viewModelCamera = m_cameraManager.getCamera(CameraType::ViewModel);
        const float maxNearPlane = RtxOptions::ViewModel::maxNearPlane();
        const float hideBelowFovDegrees = RtxOptions::ViewModel::hideBelowFovDegrees();
        viewModelFovDegrees = viewModelCamera.getFov() * 180.f / 3.14159265f;
        viewModelHidden = (maxNearPlane > 0.f && viewModelCamera.getNearPlane() > maxNearPlane) ||
                          (hideBelowFovDegrees > 0.f && viewModelFovDegrees < hideBelowFovDegrees);
      }
      m_instanceManager.setViewModelHidden(viewModelHidden);
    }

    // Needs the camera regime, and runs before held-equipment detection and virtual-instance
    // creation so dropped instances cannot seed either.
    m_instanceManager.hideDistantPlayerModelInstances(m_cameraManager);

    // Pair held equipment before creating view-model instances so the weapon gets the same projection as the hands.
    m_instanceManager.detectHeldEquipmentInstances(m_viewModelTopologyHashes, m_cameraManager);
    m_instanceManager.createViewModelInstances(ctx, m_cameraManager, m_rayPortalManager);
    // Consume-and-clear rather than clearing at frame end: view-model draws (e.g. UE3's
    // foreground DPG) are often submitted after RTX injection and accumulate for the next
    // injection's scene - a frame-end clear would wipe them before they are ever consumed.
    m_viewModelTopologyHashes.clear();

    // Meshes are forgotten while the option is off, so turning it back on cannot apply stale decisions.
    if (RtxOptions::PlayerModel::autoDetectMeshSections()) {
      m_playerModelMeshClassifier.endScene();
    } else {
      m_playerModelMeshClassifier.clear();
    }

    m_instanceManager.createPlayerModelVirtualInstances(ctx, m_cameraManager, m_rayPortalManager);

    m_accelManager.mergeInstancesIntoBlas(ctx, execBarriers, textureManager.getTextureTable(), m_cameraManager, m_instanceManager, m_opacityMicromapManager.get());

    // Call on the other managers to prepare their GPU data for the current scene
    m_accelManager.prepareSceneData(ctx, execBarriers, m_instanceManager);
    m_lightManager.prepareSceneData(ctx, m_cameraManager);

    // PointInstancer duplicate material entries are unused because their copied
    // surfaces reference the template material slot.
    //
    // When the scene is unchanged (fast-skip path in mergeInstancesIntoBlas),
    // the surface order and material data are normally identical to last frame.
    // Baked terrain materials are updated independently of acceleration-structure
    // scene generation, so keep their surface-material upload live.
    const bool startInMediumStateChanged = m_startInMediumMaterialIndex_inCache != m_lastUploadedStartInMediumMaterialIndexInCache;
    const bool sludgeWaterStateChanged = m_sludgeWaterMaterialIndex_inCache != m_lastUploadedSludgeWaterMaterialIndexInCache;
    const bool updateSurfaceMaterials =
      !m_accelManager.wasSceneUnchangedThisFrame() ||
      TerrainBaker::needsTerrainBaking() ||
      startInMediumStateChanged ||
      sludgeWaterStateChanged;
    if (updateSurfaceMaterials) {
      // Frames that reuse the uploaded table also reuse its portal flag.
      m_hasRayPortalMaterials = false;

      DxvkBufferCreateInfo matInfo;
      matInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
        | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
        | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      matInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
        | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      matInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT;

      if (m_surfaceMaterialCache.getTotalCount() > 0) {
        ScopedGpuProfileZone(ctx, "updateSurfaceMaterials");
        // Note: We duplicate the materials in the buffer so we don't have to do pointer chasing on the GPU
        size_t surfaceMaterialsGPUSize = m_accelManager.getSurfaceCount() * kSurfaceMaterialGPUSize;
        const uint32_t expectedSurfaceMaterialEntries = m_accelManager.getSurfaceCount()
          + (m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex ? 1u : 0u)
          + (m_sludgeWaterMaterialIndex_inCache != kInvalidMaterialCacheIndex ? 1u : 0u);
        if (m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex) {
          surfaceMaterialsGPUSize += kSurfaceMaterialGPUSize;
        }
        if (m_sludgeWaterMaterialIndex_inCache != kInvalidMaterialCacheIndex) {
          surfaceMaterialsGPUSize += kSurfaceMaterialGPUSize;
        }

        matInfo.size = align(surfaceMaterialsGPUSize, kBufferAlignment);
        // Hidden emitters can populate the material cache before any particle surfaces exist.
        if (matInfo.size > 0 && (m_surfaceMaterialBuffer == nullptr || matInfo.size > m_surfaceMaterialBuffer->info().size)) {
          m_surfaceMaterialBuffer = m_device->createBuffer(matInfo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Surface Material Buffer");
        }

        std::size_t dataOffset = 0;
        uint32_t surfaceIndex = 0;
        std::vector<unsigned char>& surfaceMaterialsGPUData = m_scratchSurfaceMaterialsGPUData;
        surfaceMaterialsGPUData.resize(surfaceMaterialsGPUSize);
        for (auto&& pInstance : m_accelManager.getOrderedInstances()) {
          // PointInstancer duplicates reference the template material slot.
          const auto& surf = pInstance->surface;
          if (surf.instancesToObject != nullptr &&
              surf.surfaceIndexOfFirstInstance != SIZE_MAX &&
              surfaceIndex > surf.surfaceIndexOfFirstInstance) {
            dataOffset += kSurfaceMaterialGPUSize;
          } else {
            assert(surf.surfaceMaterialIndex < m_surfaceMaterialCache.getObjectTable().size());
            auto&& surfaceMaterial = m_surfaceMaterialCache.getObjectTable()[surf.surfaceMaterialIndex];
            m_hasRayPortalMaterials |= surfaceMaterial.getType() == RtSurfaceMaterialType::RayPortal;
            surfaceMaterial.writeGPUData(surfaceMaterialsGPUData.data(), dataOffset, surfaceIndex);
          }
          surfaceIndex++;
        }

        if (m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex) {
          auto&& surfaceMaterial = m_surfaceMaterialCache.getObjectTable()[m_startInMediumMaterialIndex_inCache];
          surfaceMaterial.writeGPUData(surfaceMaterialsGPUData.data(), dataOffset, surfaceIndex);
          m_startInMediumMaterialIndex = surfaceIndex;
          surfaceIndex++;
        } else {
          m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
        }

        if (m_sludgeWaterMaterialIndex_inCache != kInvalidMaterialCacheIndex) {
          auto&& surfaceMaterial = m_surfaceMaterialCache.getObjectTable()[m_sludgeWaterMaterialIndex_inCache];
          surfaceMaterial.writeGPUData(surfaceMaterialsGPUData.data(), dataOffset, surfaceIndex);
          m_sludgeWaterMaterialIndex = surfaceIndex;
          surfaceIndex++;
        } else {
          m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
        }

        assert(surfaceIndex == expectedSurfaceMaterialEntries);
        assert(dataOffset == surfaceMaterialsGPUSize);
        assert(surfaceMaterialsGPUData.size() == surfaceMaterialsGPUSize);
        m_lastUploadedStartInMediumMaterialIndexInCache = m_startInMediumMaterialIndex_inCache;
        m_lastUploadedSludgeWaterMaterialIndexInCache = m_sludgeWaterMaterialIndex_inCache;

        // PointInstancer copies use the template material slot, so leave theirs out
        if (!surfaceMaterialsGPUData.empty()) {
          SkippingWriter writer = SkippingWriter(*ctx, m_surfaceMaterialBuffer, surfaceMaterialsGPUData.data());
          for (const PointInstancerBatch& batch : m_accelManager.getPointInstancerBatches()) {
            writer.writeThenSkipGap((batch.baseSurfaceIndex + 1) * kSurfaceMaterialGPUSize, (batch.baseSurfaceIndex + batch.instanceCount) * kSurfaceMaterialGPUSize);
          }
          writer.writeUntil(surfaceMaterialsGPUData.size());
        }
      }
    } else {
      m_startInMediumMaterialIndex = m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex
        ? m_accelManager.getSurfaceCount()
        : SURFACE_INDEX_INVALID;
      // The upload that this frame skips put the sludge water after the camera medium, as it would now.
      const uint32_t sludgeWaterIndex = m_accelManager.getSurfaceCount() +
        (m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex ? 1u : 0u);
      m_sludgeWaterMaterialIndex = m_sludgeWaterMaterialIndex_inCache != kInvalidMaterialCacheIndex
        ? sludgeWaterIndex
        : SURFACE_INDEX_INVALID;
    }

    // GPU-driven PointInstancer culling: overwrites visible instance placeholders
    // in m_vkInstanceBuffer with proper transforms and masks, and copies per-instance
    // surface data from templates. Must run after prepareSceneData
    // (which uploads placeholders) and before buildTlas.
    m_accelManager.dispatchPointInstancerCulling(ctx, m_cameraManager);

    // Build the TLAS
    m_accelManager.buildTlas(ctx);

    // Todo: These updates require a lot of temporary buffer allocations and memcopies, ideally we should memcpy directly into a mapped pointer provided by Vulkan,
    // but we have to create a buffer to pass to DXVK's updateBuffer for now.
    // Skip when scene is unchanged - buffers from last frame are still valid.
    if (!m_accelManager.wasSceneUnchangedThisFrame()) {
      // Allocate the instance buffer and copy its contents from host to device memory
      DxvkBufferCreateInfo info;
      info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
      info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
      info.access = VK_ACCESS_TRANSFER_WRITE_BIT;

      // Surface Material Extension Buffer
      if (m_surfaceMaterialExtensionCache.getTotalCount() > 0) {
        ScopedGpuProfileZone(ctx, "updateSurfaceMaterialExtensions");
        const auto surfaceMaterialExtensionsGPUSize = m_surfaceMaterialExtensionCache.getTotalCount() * kSurfaceMaterialGPUSize;

        info.size = align(surfaceMaterialExtensionsGPUSize, kBufferAlignment);
        info.usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        if (m_surfaceMaterialExtensionBuffer == nullptr || info.size > m_surfaceMaterialExtensionBuffer->info().size) {
          m_surfaceMaterialExtensionBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Surface Material Extension Buffer");
        }

        std::size_t dataOffset = 0;
        std::vector<unsigned char>& surfaceMaterialExtensionsGPUData = m_scratchSurfaceMaterialExtensionsGPUData;
        surfaceMaterialExtensionsGPUData.resize(surfaceMaterialExtensionsGPUSize);

        uint32_t surfaceIndex = 0;
        for (auto&& surfaceMaterialExtension : m_surfaceMaterialExtensionCache.getObjectTable()) {
          surfaceMaterialExtension.writeGPUData(surfaceMaterialExtensionsGPUData.data(), dataOffset, surfaceIndex);
          surfaceIndex++;
        }

        assert(dataOffset == surfaceMaterialExtensionsGPUSize);
        assert(surfaceMaterialExtensionsGPUData.size() == surfaceMaterialExtensionsGPUSize);

        ctx->writeToBuffer(m_surfaceMaterialExtensionBuffer, 0, surfaceMaterialExtensionsGPUData.size(), surfaceMaterialExtensionsGPUData.data());
      }

      // Volume Material buffer
      if (m_volumeMaterialCache.getTotalCount() > 0) {
        ScopedGpuProfileZone(ctx, "updateVolumeMaterials");
        const auto volumeMaterialsGPUSize = m_volumeMaterialCache.getTotalCount() * kVolumeMaterialGPUSize;

        info.size = align(volumeMaterialsGPUSize, kBufferAlignment);
        info.usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        if (m_volumeMaterialBuffer == nullptr || info.size > m_volumeMaterialBuffer->info().size) {
          m_volumeMaterialBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Volume Material Buffer");
        }

        std::size_t dataOffset = 0;
        std::vector<unsigned char>& volumeMaterialsGPUData = m_scratchVolumeMaterialsGPUData;
        volumeMaterialsGPUData.resize(volumeMaterialsGPUSize);

        for (auto&& volumeMaterial : m_volumeMaterialCache.getObjectTable()) {
          volumeMaterial.writeGPUData(volumeMaterialsGPUData.data(), dataOffset);
        }

        assert(dataOffset == volumeMaterialsGPUSize);
        assert(volumeMaterialsGPUData.size() == volumeMaterialsGPUSize);

        ctx->writeToBuffer(m_volumeMaterialBuffer, 0, volumeMaterialsGPUData.size(), volumeMaterialsGPUData.data());
      }
    }

    ctx->emitMemoryBarrier(0,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
      VK_ACCESS_SHADER_READ_BIT);

    // Update stats
    m_device->statCounters().setCtr(DxvkStatCounter::RtxBlasCount, AccelManager::getBlasCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxBufferCount, m_bufferCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxTextureCount, textureManager.getTextureTable().size());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxReplacementTextureCount, textureManager.getActiveReplacementTextures());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxInstanceCount, m_instanceManager.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxSurfaceMaterialCount, m_surfaceMaterialCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxSurfaceMaterialExtensionCount, m_surfaceMaterialExtensionCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxVolumeMaterialCount, m_volumeMaterialCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxLightCount, m_lightManager.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxSamplers, m_samplerCache.getActiveCount());

    // Defer late requests until the next frame can submit every particle to the scene.
    if (!m_device->getCommon()->metaRasterParticles().hasDraws()) {
      m_device->getCommon()->capturer()->step(ctx, ctx->getCommonObjects()->getLastKnownWindowHandle());
    }

    // Clear the ray portal data before the next frame
    m_rayPortalManager.clear();

    // Check Anti-Culling Support:
    // When the game doesn't set up the View Matrix, we must disable Anti-Culling to prevent visual corruption.
    m_isAntiCullingSupported = (getCamera().getViewToWorld() != Matrix4d());
  }

  static_assert(std::is_same_v< decltype(RtSurface::objectPickingValue), ObjectPickingValue>);

  void SceneManager::submitExternalDraw(const Rc<DxvkContext>& ctx, std::unique_ptr<ExternalDrawState> pstate) {
    ScopedCpuProfileZone();

    Rc<DxvkSampler> externalSampler = getOrCreateExternalSampler();

    auto& state = *pstate;
    state.drawCall.isExternalDraw = true;

    {
      state.drawCall.modifyMaterialData().samplers[0] = externalSampler;
      state.drawCall.modifyMaterialData().samplers[1] = externalSampler;
    }
    {
      const RtCamera& rtCamera = ctx->getCommonObjects()->getSceneManager().getCameraManager()
        .getCamera(state.cameraType);
      state.drawCall.modifyTransformData().worldToView = rtCamera.getWorldToViewf();
      state.drawCall.modifyTransformData().viewToProjection = rtCamera.getViewToProjectionf();
      state.drawCall.modifyTransformData().objectToView = state.drawCall.getTransformData().worldToView * state.drawCall.getTransformData().objectToWorld;
    }

    if (!state.gpuInstancingTransforms.empty()) {
      state.drawCall.modifyTransformData().instancesToObject =
        std::make_shared<const std::vector<Matrix4>>(std::move(state.gpuInstancingTransforms));
    }

    if (state.categories.test(InstanceCategories::Sky)) {
      static_cast<RtxContext*>(ctx.ptr())->queueExternalSkyDraw(std::move(state));
      return;
    }

    const auto submeshesRef = m_pReplacer->accessExternalMesh(state.mesh);
    const auto& submeshes = *submeshesRef;

    const XXH64_hash_t identityHash = state.computeExternalDrawIdentityHash();
    const XXH64_hash_t spatialMapHash = spatialMapHashForExternalDrawMesh(state.mesh);
    const Matrix4& xform = state.drawCall.getTransformData().objectToWorld;
    const XXH64_hash_t matHash = state.drawCall.getMaterialData().getHash();
    const Vector3 worldPos = xform[3].xyz();

    const ReplacementInstance::LookupKey externalKey { identityHash, spatialMapHash, matHash, kEmptyHash, worldPos, xform };
    ReplacementInstance* replacementInstance = m_drawCallTracker.findOrCreateReplacementInstance(externalKey);
    replacementInstance->dirtyFlags.clr(ReplacementInstance::kDynamicFeatureMask);

    AxisAlignedBoundingBox geometryBBox;

    for (size_t i = 0; i < submeshes.size(); i++) {
      // submeshes[i] is an element of the vector owned by submeshesRef, not separately
      // allocated. The aliasing ctor shares submeshesRef's ref-count while pointing at
      // the element, keeping the vector alive if destroyExternalMesh erases the entry
      // while a BlasEntry still holds this pointer.
      state.drawCall.overrideGeometryData(
        std::shared_ptr<const RasterGeometry>(submeshesRef, &submeshes[i]));
      state.drawCall.overrideCullMode(state.doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);

      const MaterialData* material = m_pReplacer->accessExternalMaterial(submeshes[i].externalMaterial);
      if (material != nullptr) {
        state.drawCall.modifyMaterialData().setHashOverride(material->getHash());
      } 

      const RtxParticleSystemDesc* pParticles = nullptr;
      if (state.optionalParticleDesc.has_value()) {
        pParticles = &state.optionalParticleDesc.value();
      }

      RtInstance* existingInstance = (replacementInstance->prims.size() > i)
          ? replacementInstance->prims[i].getInstance() : nullptr;

      static MaterialData defaultMaterialData(LegacyMaterialData::createDefault());
      auto& materialData = material != nullptr ? *material : defaultMaterialData;

      RtInstance* instance = processDrawCallState(ctx, state.drawCall, materialData, *replacementInstance, existingInstance, pParticles);

      if (instance != nullptr) {
        if (replacementInstance->root.getUntyped() == nullptr) {
          replacementInstance->setup(PrimInstance(instance, PrimInstance::Type::Instance), submeshes.size(), nullptr);
        }
        if (replacementInstance->prims.size() > i &&
            replacementInstance->prims[i].getUntyped() != instance) {
          instance->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, instance,
              PrimInstance::Type::Instance);
        }
      }

      geometryBBox.unionWith(submeshes[i].boundingBox);
    }

    replacementInstance->frameLastSeen = m_device->getCurrentFrameId();

    if (geometryBBox.isValid()) {
      replacementInstance->geometryBoundingBox = geometryBBox;
      replacementInstance->objectToWorld = xform;
    }
  }

  // Set from remixapi_dxvk_CreateD3D9() when the client is an editor/DCC host (HdRemix).
  bool g_remixApiEditorModeEnabled = false;

  void SceneManager::destroyExternalMesh(const Rc<DxvkContext>& ctx, remixapi_MeshHandle handle) {
    if (!handle) {
      return;
    }

    m_drawCallTracker.removeReplacementInstancesWithSpatialMapHash(
        spatialMapHashForExternalDrawMesh(handle));
    m_pReplacer->destroyExternalMesh(handle);

    // An API-driven client (HdRemix) stops presenting the moment its scene becomes empty, so
    // injectRTX() - and with it garbageCollection(), the sceneKeepAliveFrames-based clear() and
    // onFrameEnd()/manageTextureVram() - never runs again, and the DXVK frame id stops advancing.
    // The whole scene would stay committed and the next scene would be allocated on top of it
    // (DXVK memory is a high water mark), leaking a full scene worth of VRAM per open/close
    // cycle. The last DestroyMesh is the authoritative teardown signal and it already runs on the
    // dxvk-cs thread with a live context, so do the teardown here.
    if (ctx.ptr() != nullptr &&
        g_remixApiEditorModeEnabled &&
        RtxOptions::clearSceneOnLastExternalMeshDestroyed() &&
        !m_pReplacer->hasExternalMeshes()) {
      clear(ctx, /* needWfi = */ true);
      // DXVK doesnt free chunks for us by default (its high water mark), so hand the geometry,
      // BLAS, OMM and buffer-cache memory freed above back to the system.
      m_device->getCommon()->memoryManager().freeUnusedChunks();
    }
  }

  namespace {
    bool ifTrue_andThenSetFalse(std::atomic_bool& atomicBool) {
      bool expected = true;
      if (atomicBool.compare_exchange_strong(expected, false)) {
        return true;
      }
      return false;
    }
  } // unnamed

  void SceneManager::requestTextureVramFree() {
    m_forceFreeTextureMemory.store(true);
  }

  void SceneManager::requestVramCompaction() {
    m_forceFreeUnusedDxvkAllocatorChunks.store(true);
  }

  void SceneManager::requestClear() {
    m_clearRequested.store(true);
  }

  void SceneManager::clearIfRequested(const Rc<DxvkContext>& ctx) {
    if (ifTrue_andThenSetFalse(m_clearRequested)) {
      clear(ctx, /* needWfi = */ ctx != nullptr);
    }
  }

  void SceneManager::manageTextureVram() {
    bool freeUnused = false;
    bool freeTextures = false;
    {
      if (ifTrue_andThenSetFalse(m_forceFreeTextureMemory)) {
        freeTextures = true;
        freeUnused = true;
      }
      if (ifTrue_andThenSetFalse(m_forceFreeUnusedDxvkAllocatorChunks)) {
        freeUnused = true;
      }
    }

    if (freeTextures) {
      if (m_gpuResidentScene != nullptr) {
        gpuResidentScenePrepareTextureCacheClear(*m_gpuResidentScene);
      }
      m_device->getCommon()->getTextureManager().clear();

      if (m_opacityMicromapManager) {
        m_opacityMicromapManager->clear();
      }
    }

    if (freeUnused) {
      // DXVK doesnt free chunks for us by default (its high water mark) so force release some memory back to the system here.
      m_device->getCommon()->memoryManager().freeUnusedChunks();
    }
  }

  void SceneManager::printAllRtInstances() {
  #ifdef REMIX_DEVELOPMENT
    
    const auto& instances = m_instanceManager.getInstanceTable();
    Logger::info(str::format("=== Printing all RtInstances (", instances.size(), " total) ==="));
    
    for (size_t i = 0; i < instances.size(); ++i) {
      const RtInstance* instance = instances[i];
      if (instance != nullptr) {
        Logger::info(str::format("Instance ", i, ":"));
        instance->printDebugInfo(m_pReplacer.get(), static_cast<InstanceDetailLevel>(VisibleSetExporter::detailLevel()));
      } else {
        Logger::warn(str::format("Instance ", i, ": nullptr"));
      }
    }
    
    Logger::info("=== End RtInstances Print ===");
  #endif
  }

  void SceneManager::trackReplacementMaterialHash(XXH64_hash_t materialHash) {
    if (isHashUsageTrackingEnabled() && materialHash != kEmptyHash) {
      m_currentFrameReplacementMaterialHashes[materialHash]++;
    }
  }

  bool SceneManager::isReplacementMaterialHashUsedThisFrame(XXH64_hash_t materialHash) const {
    return m_currentFrameReplacementMaterialHashes.find(materialHash) != m_currentFrameReplacementMaterialHashes.end();
  }

  uint32_t SceneManager::getReplacementMaterialHashUsageCount(XXH64_hash_t materialHash) const {
    auto it = m_currentFrameReplacementMaterialHashes.find(materialHash);
    return (it != m_currentFrameReplacementMaterialHashes.end()) ? it->second : 0;
  }

  void SceneManager::clearFrameReplacementMaterialHashes() {
    m_currentFrameReplacementMaterialHashes.clear();
  }

  void SceneManager::trackMeshHash(XXH64_hash_t meshHash) {
    if (isHashUsageTrackingEnabled() && meshHash != kEmptyHash) {
      m_currentFrameMeshHashes[meshHash]++;
    }
  }

  bool SceneManager::isMeshHashUsedThisFrame(XXH64_hash_t meshHash) const {
    return m_currentFrameMeshHashes.find(meshHash) != m_currentFrameMeshHashes.end();
  }

  uint32_t SceneManager::getMeshHashUsageCount(XXH64_hash_t meshHash) const {
    auto it = m_currentFrameMeshHashes.find(meshHash);
    return (it != m_currentFrameMeshHashes.end()) ? it->second : 0;
  }

  void SceneManager::clearFrameMeshHashes() {
    m_currentFrameMeshHashes.clear();
  }

}  // namespace dxvk
