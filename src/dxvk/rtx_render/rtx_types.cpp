/*
* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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
#include <algorithm>

#include "rtx_types.h"
#include "rtx_asset_replacer.h"
#include "rtx_options.h"
#include "rtx_terrain_baker.h"
#include "rtx_instance_manager.h"
#include "rtx_light_manager.h"
#include "graph/rtx_graph_instance.h"
#include "dxvk_scoped_annotation.h"

namespace dxvk {

  // Instance constructor, getter, and assignment operator
  PrimInstance::PrimInstance(RtInstance* instance) : m_type(Type::Instance) {
    m_ptr.instance = instance;
  }
  RtInstance* PrimInstance::getInstance() const {
    if (m_type != Type::Instance) {
      return nullptr;
    }
    return m_ptr.instance;
  }

  // Light constructor, getter, and assignment operator
  PrimInstance::PrimInstance(RtLight* light) : m_type(Type::Light) {
    m_ptr.light = light;
  }
  RtLight* PrimInstance::getLight() const {
    if (m_type != Type::Light) {
      return nullptr;
    }
    return m_ptr.light;
  }

  // Graph constructor, getter, and assignment operator
  PrimInstance::PrimInstance(GraphInstance* graph) : m_type(Type::Graph) {
    m_ptr.graph = graph;
  }
  GraphInstance* PrimInstance::getGraph() const {
    if (m_type != Type::Graph) {
      return nullptr;
    }
    return m_ptr.graph;
  }

  PrimInstance::Type PrimInstance::getType() const {
    if (m_ptr.untyped == nullptr) {
      return Type::None;
    }
    return m_type;
  }

  PrimInstance::PrimInstance(void* owner, Type type) : m_type(type) {
    m_ptr.untyped = owner;
  }

  void* PrimInstance::getUntyped() const {
    return m_ptr.untyped;
  }

  void PrimInstance::setReplacementInstance(ReplacementInstance* replacementInstance, size_t replacementIndex) {
    PrimInstanceOwner* prim = nullptr;
    if (m_type == Type::Instance) {
      prim = &m_ptr.instance->getPrimInstanceOwner();
    } else if (m_type == Type::Light) {
      prim = &m_ptr.light->getPrimInstanceOwner();
    } else if (m_type == Type::Graph) {
      prim = &m_ptr.graph->getPrimInstanceOwner();
    }

    if (prim) {
      prim->setReplacementInstance(replacementInstance, replacementIndex, m_ptr.untyped, m_type);
    }
  }

  std::ostream& operator << (std::ostream& os, PrimInstance::Type type) {
    switch (type) {
      ENUM_NAME(PrimInstance::Type::Instance);
      ENUM_NAME(PrimInstance::Type::Light);
      ENUM_NAME(PrimInstance::Type::Graph);
      ENUM_NAME(PrimInstance::Type::None);
    }
    return os << static_cast<uint8_t>(type);
  }

  ReplacementInstance::~ReplacementInstance() {
    clear();
  }

  void ReplacementInstance::clear() {
    // Mark all prim entities for GC and detach their back-pointers, then drop
    // the prim/root slots, the active-replacements tracking pointer, and the
    // cached aggregate bounding boxes so the RI is in a clean "no replacement
    // attached" state. setup() is the matching re-init.
    for (size_t i = 0; i < prims.size(); i++) {
      RtInstance* subInstance = prims[i].getInstance();
      if (subInstance) {
        subInstance->markForGarbageCollection();
      }
      GraphInstance* graphInstance = prims[i].getGraph();
      if (graphInstance) {
        graphInstance->removeInstance();
      }
      RtLight* light = prims[i].getLight();
      if (light) {
        light->markForGarbageCollection();
      }
      prims[i].setReplacementInstance(nullptr, kInvalidReplacementIndex);
    }
    prims.clear();
    root = PrimInstance();
    activeReplacements.reset();
    legacyMaterialIdentityHash = kEmptyHash;
    geometryBoundingBox.invalidate();
    lightBoundingBox.invalidate();
    boundingBoxDirty = true;
    dirtyFlags = kAllDirtyFlags;
  }

  ReplacementInstance::ReplacementInstance(const LookupKey& key, uint32_t newId, uint32_t frameId)
      : id(newId)
      , identityHash(key.identityHash)
      , spatialMapHash(key.spatialMapHash)
      , materialHash(key.materialHash)
      , originalMeshHash(key.originalMeshHash)
      , vertexPositionHash(key.vertexPositionHash)
      , centroid(key.worldPos)
      , prevCentroid(key.worldPos)
      , pose(key.pose.value_or(Pose { key.worldPos }))
      , frameCreated(frameId)
      , textureTransform(key.textureTransform)
      , texgenMode(key.texgenMode)
      , isViewModelDraw(key.isViewModelDraw) {
    // No prior data to diff against; every field is effectively new. Set all
    // dirty bits so downstream update logic that gates individual steps on
    // specific bits runs the full update on the RI's first submission.
    dirtyFlags = kAllDirtyFlags;
  }

  void ReplacementInstance::setup(PrimInstance newRoot, size_t numPrims,
                                  std::shared_ptr<const ReplacementBucket> replacements) {
    clear();
    prims.resize(numPrims);
    root = newRoot;
    activeReplacements = std::move(replacements);
  }

  void ReplacementInstance::recalculateBoundingBox(
      const Matrix4& newObjectToWorld,
      const AxisAlignedBoundingBox* originalGeometryBBox) {
    objectToWorld = newObjectToWorld;

    if (!boundingBoxDirty) {
      return;
    }

    AxisAlignedBoundingBox geoBBox;
    AxisAlignedBoundingBox litBBox;

    if (activeReplacements == nullptr) {
      geoBBox = *originalGeometryBBox;
    } else {
      for (const auto& replacement : activeReplacements->replacements) {
        if (replacement.includeOriginal && originalGeometryBBox != nullptr) {
          geoBBox.unionWith(*originalGeometryBBox);
        } else if (replacement.type == AssetReplacement::eMesh && replacement.geometry != nullptr) {
          const AxisAlignedBoundingBox& srcBBox = replacement.geometry->data.boundingBox;
          if (srcBBox.isValid()) {
            const Vector3& mn = srcBBox.minPos;
            const Vector3& mx = srcBBox.maxPos;
            const Vector3 corners[8] = {
              Vector3(mn.x, mn.y, mn.z), Vector3(mx.x, mn.y, mn.z),
              Vector3(mn.x, mx.y, mn.z), Vector3(mn.x, mn.y, mx.z),
              Vector3(mx.x, mx.y, mn.z), Vector3(mn.x, mx.y, mx.z),
              Vector3(mx.x, mn.y, mx.z), Vector3(mx.x, mx.y, mx.z)
            };
            for (const Vector3& corner : corners) {
              const Vector3 transformed = (replacement.replacementToObject * Vector4(corner, 1.0f)).xyz();
              for (uint32_t j = 0; j < 3; j++) {
                geoBBox.minPos[j] = std::min(geoBBox.minPos[j], transformed[j]);
                geoBBox.maxPos[j] = std::max(geoBBox.maxPos[j], transformed[j]);
              }
            }
          }
        } else if (replacement.type == AssetReplacement::eLight && replacement.lightData.has_value()) {
          RtLight objectSpaceLight = replacement.lightData->toRtLight();
          const Vector3 pos = objectSpaceLight.getPosition();
          float lightRadius = 0.f;
          if (objectSpaceLight.getType() == RtLightType::Sphere) {
            lightRadius = objectSpaceLight.getSphereLight().getRadius();
          }
          for (uint32_t j = 0; j < 3; j++) {
            litBBox.minPos[j] = std::min(litBBox.minPos[j], pos[j] - lightRadius);
            litBBox.maxPos[j] = std::max(litBBox.maxPos[j], pos[j] + lightRadius);
          }
        }
      }
    }

    if (geoBBox.isValid()) {
      geometryBoundingBox = geoBBox;
    }
    if (litBBox.isValid()) {
      lightBoundingBox = litBBox;
    }
    boundingBoxDirty = false;
  }

  bool PrimInstanceOwner::isRoot(const void* owner) const {
    return m_replacementInstance != nullptr
      && m_replacementIndex != ReplacementInstance::kInvalidReplacementIndex
      && m_replacementInstance->root.getUntyped() == owner;
  }

  void PrimInstanceOwner::setReplacementInstance(ReplacementInstance* replacementInstance, size_t replacementIndex, void* owner, PrimInstance::Type type) {
    // No-op if already linked to the same slot
    if (m_replacementInstance == replacementInstance && m_replacementIndex == replacementIndex) {
      return;
    }

    // Unlink from current ReplacementInstance
    if (m_replacementInstance != nullptr &&
        m_replacementIndex < m_replacementInstance->prims.size()) {
      PrimInstance& currentSlot = m_replacementInstance->prims[m_replacementIndex];
      if (currentSlot.getUntyped() == owner) {
        currentSlot = PrimInstance();
      }
      if (m_replacementInstance->root.getUntyped() == owner) {
        m_replacementInstance->root = PrimInstance();
      }
    }

    // Link to new ReplacementInstance
    m_replacementInstance = replacementInstance;
    m_replacementIndex = replacementIndex;

    if (m_replacementInstance != nullptr &&
        m_replacementIndex < m_replacementInstance->prims.size()) {
      PrimInstance& targetSlot = m_replacementInstance->prims[m_replacementIndex];
      if (targetSlot.getUntyped() != nullptr && targetSlot.getUntyped() != owner) {
        targetSlot.setReplacementInstance(nullptr, ReplacementInstance::kInvalidReplacementIndex);
      }
      targetSlot = PrimInstance(owner, type);
    }
  }

  uint32_t RasterGeometry::calculatePrimitiveCount() const {
    const uint32_t elementCount = usesIndices() ? indexCount : vertexCount;
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return elementCount / 3;

    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return elementCount >= 3
        ? elementCount - 2
        : 0;

    default:
      assert(!"Unsupported primitive topology");
      return UINT32_MAX;
    }
  }

  bool DrawCallState::finalizePendingFutures(const RtCamera* pLastCamera) {
    ScopedCpuProfileZone();
    // Geometry hashes are vital, and cannot be disabled, so its important we get valid data (hence the return type)
    const bool valid = finalizeGeometryHashes();
    if (valid) {
      // Bounding boxes (if enabled) will be finalized here, default is FLT_MAX bounds
      finalizeGeometryBoundingBox();

      // Skinning processing will be finalized here, if object requires skinning
      finalizeSkinningData(pLastCamera);

      // Update any categories that require geometry hash
      setupCategoriesForGeometry();

      return true;
    }

    return false;
  }

  bool DrawCallState::applyUe3ForegroundDpg(const bool externalCameraRegime) {
    if (!isUe3ForegroundDpg) {
      return false;
    }
    if (externalCameraRegime) {
      return true;
    }
    setCategory(InstanceCategories::ViewModel, true);
    removeCategory(InstanceCategories::ThirdPersonPlayerModel);
    removeCategory(InstanceCategories::ThirdPersonPlayerBody);
    return false;
  }

  bool DrawCallState::isEye() const {
    if (RtxOptions::Eye::enable() && RtxOptions::Eye::assumeViewTexgenModeAsEye()) {
      return getTransformData().texgenMode == TexGenMode::ViewPositions;
    }
    return false;
  }

  bool DrawCallState::finalizeGeometryHashes() {
    if (!geometryData.futureGeometryHashes.valid()) {
      // NV-DXVK start: hashes may have been served directly from the static geometry
      // hash memoization cache (D3D9Rtx), in which case there is no future to resolve.
      return geometryData.hashes[HashComponents::VertexPosition] != kEmptyHash;
      // NV-DXVK end
    }

    geometryData.hashes = geometryData.futureGeometryHashes.get();

    if (geometryData.hashes[HashComponents::VertexPosition] == kEmptyHash) {
      throw DxvkError("Position hash should never be empty");
    }

    return true;
  }

  void DrawCallState::finalizeGeometryBoundingBox() {
    if (geometryData.futureBoundingBox.valid())
      geometryData.boundingBox = geometryData.futureBoundingBox.get();
  }

  void DrawCallState::finalizeSkinningData(const RtCamera* pLastCamera) {
    if (futureSkinningData.valid()) {
      skinningData = futureSkinningData.get();

      assert(geometryData.blendWeightBuffer.defined());
      assert(skinningData.numBonesPerVertex <= 4);

      const auto fusedMode = RtxOptions::fusedWorldViewMode();
      if (RtxOptions::assumeWorldSpaceSkinnedBones()) {
        // Bones already carry world placement, so objectToWorld collapses to identity.
        if (likely(fusedMode == FusedWorldViewMode::None)) {
          transformData.objectToView = transformData.worldToView;
          transformData.objectToWorld = Matrix4();
        } else {
          transformData.objectToWorld = transformData.objectToView;
        }
      } else if (pLastCamera != nullptr) {
        if (likely(fusedMode == FusedWorldViewMode::None)) {
          transformData.objectToView = transformData.worldToView;
          // Do not bother when transform is fused. Camera matrices are identity and so is worldToView.
        }
        transformData.objectToWorld = pLastCamera->getViewToWorld(false) * transformData.objectToView;
        transformData.worldToView = pLastCamera->getWorldToView(false);
      } else {
        ONCE(Logger::warn("[RTX-Compatibility-Warn] Cannot decompose the matrices for a skinned mesh because the camera is not set."));
      }

      // In rare cases when the mesh is skinned but has only one active bone, skip the skinning pass
      // and bake that single bone into the objectToWorld/View matrices.
      if (skinningData.minBoneIndex + 1 == skinningData.numBones) {
        const Matrix4& skinningMatrix = skinningData.pBoneMatrices[skinningData.minBoneIndex];

        transformData.objectToWorld = transformData.objectToWorld * skinningMatrix;
        transformData.objectToView = transformData.objectToView * skinningMatrix;

        // boneHash stays stable across frames so DrawCallCache keeps pairing a draw with its own entry.
        // FullGeometryHash still separates submeshes, so a zero hash shares no BVH.
        skinningData.boneHash = 0;
        skinningData.numBones = 0;
        skinningData.numBonesPerVertex = 0;
      }

      // Store the numBonesPerVertex in the RasterGeometry as well to allow it to be overridden
      geometryData.numBonesPerVertex = skinningData.numBonesPerVertex;
    }
  }

  void DrawCallState::setCategory(InstanceCategories category, bool doSet) {
    if (doSet) {
      categories.set(category);
    }
  }

  void DrawCallState::removeCategory(InstanceCategories category) {
    categories.clr(category);
  }

  // REMIX-231: merged category lookup table. Maps a tagged hash to a bitmask of the
  // categories whose option sets contain it, so per-draw categorization is 2-3 table
  // probes instead of ~23 option accesses (each takes the global option mutex) times
  // 3 hash tiers of set probes. Rebuilt whenever any option's resolved value changed since
  // the last build (g_rtxOptionResolveGeneration); refreshed once per frame from
  // D3D9Rtx::EndFrame and lazily on first use.
  // Accessed only from the app thread that submits draw calls.
  namespace {
    constexpr uint64_t kCategoryLookupTableNeverBuilt = ~0ull;

    struct CategoryLookupTable {
      uint64_t generation = kCategoryLookupTableNeverBuilt;
      fast_unordered_cache<uint32_t> bits;

      uint32_t lookup(const XXH64_hash_t h) const {
        if (h == kEmptyHash) {
          return 0u;
        }
        const auto it = bits.find(h);
        return it != bits.end() ? it->second : 0u;
      }
    };
    CategoryLookupTable s_categoryLookupTable;

    constexpr uint32_t categoryBit(const InstanceCategories category) {
      return 1u << static_cast<uint32_t>(category);
    }
  }

  void DrawCallState::refreshCategoryLookupTable() {
    static_assert(static_cast<uint32_t>(InstanceCategories::Count) <= 32, "Category bits must fit in uint32_t");

    const uint64_t generation = g_rtxOptionResolveGeneration.load(std::memory_order_acquire);
    if (generation == s_categoryLookupTable.generation) {
      return;
    }

    // The accessors take the option mutex themselves, so gather the (stable) set addresses
    // before holding it below.
    const std::pair<InstanceCategories, const fast_unordered_set*> categorySets[] = {
      { InstanceCategories::WorldUI, &RtxOptions::worldSpaceUiTextures() },
      { InstanceCategories::WorldMatte, &RtxOptions::worldSpaceUiBackgroundTextures() },
      { InstanceCategories::Ignore, &RtxOptions::ignoreTextures() },
      { InstanceCategories::IgnoreLights, &RtxOptions::ignoreLights() },
      { InstanceCategories::IgnoreAntiCulling, &RtxOptions::antiCullingTextures() },
      { InstanceCategories::IgnoreMotionBlur, &RtxOptions::motionBlurMaskOutTextures() },
      { InstanceCategories::IgnoreOpacityMicromap, &RtxOptions::opacityMicromapIgnoreTextures() },
      { InstanceCategories::IgnoreAlphaChannel, &RtxOptions::ignoreAlphaOnTextures() },
      { InstanceCategories::IgnoreBakedLighting, &RtxOptions::ignoreBakedLightingTextures() },
      { InstanceCategories::Hidden, &RtxOptions::hideInstanceTextures() },
      { InstanceCategories::Particle, &RtxOptions::particleTextures() },
      { InstanceCategories::Beam, &RtxOptions::beamTextures() },
      { InstanceCategories::DecalStatic, &RtxOptions::decalTextures() },
      { InstanceCategories::DecalDynamic, &RtxOptions::dynamicDecalTextures() },
      { InstanceCategories::DecalSingleOffset, &RtxOptions::singleOffsetDecalTextures() },
      { InstanceCategories::DecalNoOffset, &RtxOptions::nonOffsetDecalTextures() },
      { InstanceCategories::AnimatedWater, &RtxOptions::animatedWaterTextures() },
      { InstanceCategories::Sludge, &RtxOptions::sludgeTextures() },
      { InstanceCategories::ThirdPersonPlayerModel, &RtxOptions::playerModelTextures() },
      { InstanceCategories::ThirdPersonPlayerBody, &RtxOptions::playerModelBodyTextures() },
      { InstanceCategories::Terrain, &RtxOptions::terrainTextures() },
      { InstanceCategories::Sky, &RtxOptions::skyBoxTextures() },
      { InstanceCategories::ParticleEmitter, &RtxOptions::particleEmitterTextures() },
      { InstanceCategories::HairCards, &RtxOptions::hairCardTextures() },
      { InstanceCategories::ViewModel, &RtxOptions::viewModelTextures() },
      { InstanceCategories::CullBackfacesInShadows, &RtxOptions::cullBackfacesInShadowTextures() },
      { InstanceCategories::SmoothNormals, &RtxOptions::smoothNormalsTextures() },
      { InstanceCategories::GlassPanels, &RtxOptions::glassPanelTextures() },
    };

    // Under the option mutex: the CS thread assigns whole sets (RtxOptionImpl::copyValue) under it
    // when it resolves pending option changes.
    {
      std::lock_guard<std::mutex> lock(RtxOptionImpl::getUpdateMutex());
      s_categoryLookupTable.bits.clear();
      for (const auto& [category, set] : categorySets) {
        const uint32_t bit = categoryBit(category);
        for (const XXH64_hash_t hash : *set) {
          s_categoryLookupTable.bits[hash] |= bit;
        }
      }
    }
    // A change resolved between the load above and the build is picked up by the next refresh.
    s_categoryLookupTable.generation = generation;
  }

  void DrawCallState::setupCategoriesForTexture() {
    // lazy first-frame initialization; steady-state refreshes happen once per frame
    if (unlikely(s_categoryLookupTable.generation == kCategoryLookupTableNeverBuilt)) {
      refreshCategoryLookupTable();
    }

    // support tagging at every UE3 MaterialInstanceConstant identity tier:
    //   child (materialHash), shader+texture-set group (textureSetShaderHash), parent (textureHash)
    const XXH64_hash_t textureHash = materialData.getColorTexture().getImageHash();
    const XXH64_hash_t materialHash = materialData.getHash();
    const XXH64_hash_t textureSetShaderHash = materialData.getTextureSetAndShaderHash();

    uint32_t matchedBits = s_categoryLookupTable.lookup(materialHash) | s_categoryLookupTable.lookup(textureHash);
    if (textureSetShaderHash != kEmptyHash && textureSetShaderHash != materialHash) {
      matchedBits |= s_categoryLookupTable.lookup(textureSetShaderHash);
    }

    auto matched = [matchedBits](const InstanceCategories category) {
      return (matchedBits & categoryBit(category)) != 0;
    };

    setCategory(InstanceCategories::WorldUI, matched(InstanceCategories::WorldUI));
    setCategory(InstanceCategories::WorldMatte, matched(InstanceCategories::WorldMatte));

    setCategory(InstanceCategories::Ignore, matched(InstanceCategories::Ignore));
    setCategory(InstanceCategories::IgnoreLights, matched(InstanceCategories::IgnoreLights));
    setCategory(InstanceCategories::IgnoreAntiCulling, matched(InstanceCategories::IgnoreAntiCulling));
    setCategory(InstanceCategories::IgnoreMotionBlur, matched(InstanceCategories::IgnoreMotionBlur));
    setCategory(InstanceCategories::IgnoreOpacityMicromap, matched(InstanceCategories::IgnoreOpacityMicromap) || isUsingRaytracedRenderTarget);
    setCategory(InstanceCategories::IgnoreAlphaChannel, matched(InstanceCategories::IgnoreAlphaChannel));
    setCategory(InstanceCategories::IgnoreBakedLighting, matched(InstanceCategories::IgnoreBakedLighting));

    setCategory(InstanceCategories::Hidden, matched(InstanceCategories::Hidden));

    setCategory(InstanceCategories::Particle, matched(InstanceCategories::Particle));
    setCategory(InstanceCategories::Beam, matched(InstanceCategories::Beam));

    setCategory(InstanceCategories::DecalStatic, matched(InstanceCategories::DecalStatic));
    setCategory(InstanceCategories::DecalDynamic, matched(InstanceCategories::DecalDynamic));
    setCategory(InstanceCategories::DecalSingleOffset, matched(InstanceCategories::DecalSingleOffset));
    setCategory(InstanceCategories::DecalNoOffset, matched(InstanceCategories::DecalNoOffset));

    setCategory(InstanceCategories::AnimatedWater, matched(InstanceCategories::AnimatedWater));
    setCategory(InstanceCategories::Sludge, matched(InstanceCategories::Sludge));

    setCategory(InstanceCategories::ThirdPersonPlayerModel, matched(InstanceCategories::ThirdPersonPlayerModel));
    setCategory(InstanceCategories::ThirdPersonPlayerBody, matched(InstanceCategories::ThirdPersonPlayerBody));

    setCategory(InstanceCategories::Terrain, matched(InstanceCategories::Terrain));
    setCategory(InstanceCategories::Sky, matched(InstanceCategories::Sky));

    setCategory(InstanceCategories::ParticleEmitter, matched(InstanceCategories::ParticleEmitter));
    setCategory(InstanceCategories::HairCards, matched(InstanceCategories::HairCards));
    setCategory(InstanceCategories::ViewModel, matched(InstanceCategories::ViewModel));
    setCategory(InstanceCategories::CullBackfacesInShadows, matched(InstanceCategories::CullBackfacesInShadows));
    setCategory(InstanceCategories::SmoothNormals, matched(InstanceCategories::SmoothNormals));
    setCategory(InstanceCategories::GlassPanels, matched(InstanceCategories::GlassPanels));
  }

  void DrawCallState::setupCategoriesForGeometry() {
    const XXH64_hash_t assetReplacementHash = getHash(RtxOptions::geometryAssetHashRule());
    setCategory(InstanceCategories::Sky, lookupHash(RtxOptions::skyBoxGeometries(), assetReplacementHash));

    // Topology-stable (indices + descriptor) so CPU-skinned meshes keep a stable tag across poses.
    const XXH64_hash_t topologyHash =
      getGeometryData().getHashForRule(HashRule(rules::TopologicalHash));

    // Geometry tags OR with texture categories. Player-model geometry clears ViewModel so a
    // shared material in viewModelTextures cannot pull the third-person mesh onto the view-model camera.
    // Body geometry implies player-model: the body-anchor lookup only scans player-model instances.
    const bool playerModelBodyGeometry = lookupHash(RtxOptions::playerModelBodyGeometries(), topologyHash);
    if (playerModelBodyGeometry || lookupHash(RtxOptions::playerModelGeometries(), topologyHash)) {
      setCategory(InstanceCategories::ThirdPersonPlayerModel, true);
      setCategory(InstanceCategories::ThirdPersonPlayerBody, playerModelBodyGeometry);
      removeCategory(InstanceCategories::ViewModel);
    } else if (lookupHash(RtxOptions::viewModelGeometries(), topologyHash)) {
      setCategory(InstanceCategories::ViewModel, true);
    }

    if (lookupHash(RtxOptions::cullBackfacesInShadowGeometries(), topologyHash)) {
      setCategory(InstanceCategories::CullBackfacesInShadows, true);
    }
  }

  static std::optional<Vector3> makeCameraPosition(const Matrix4& worldToView,
                                                   bool zWrite,
                                                   bool alphaBlend,
                                                   bool hasSkinning) {
    if (hasSkinning) {
      return std::nullopt;
    }
    // particles
    if (!zWrite && alphaBlend) {
      return std::nullopt;
    }
    // identity matrix
    if (isIdentityExact(worldToView)) {
      return std::nullopt;
    }

#define USE_TRUE_CAMERA_POSITION_FOR_COMPARISON 0

#if USE_TRUE_CAMERA_POSITION_FOR_COMPARISON
    return (inverse(worldToView))[3].xyz();
#else
    // as we compare the cameras relatively and don't need precise camera position:
    // just return a position-like vector, to avoid calculating heavy matrix inverse operation
    return worldToView[3].xyz();
#endif
  }

  static bool areCamerasClose(const Vector3& a, const Vector3& b) {
    const float distanceThreshold = RtxOptions::skyAutoDetectUniqueCameraDistance();
    return lengthSqr(a - b) < distanceThreshold * distanceThreshold;
  }

  bool checkSkyAutoDetect(bool depthTestEnable,
                          const std::optional<Vector3>& newCameraPos,
                          uint32_t prevFrameSeenCamerasCount,
                          const std::vector<Vector3>& seenCameraPositions) {

    if (RtxOptions::skyAutoDetect() != SkyAutoDetectMode::CameraPositionAndDepthFlags &&
        RtxOptions::skyAutoDetect() != SkyAutoDetectMode::CameraPosition) {
      return false;
    }
    const bool withDepthFlags = (RtxOptions::skyAutoDetect() == SkyAutoDetectMode::CameraPositionAndDepthFlags);


    const bool searchingForSkyCamera             = (seenCameraPositions.size() == 0);
    const bool skyFoundAndSearchingForMainCamera = (seenCameraPositions.size() == 1);
    const bool skyAndMainCameraFound             = (seenCameraPositions.size() >= 2);

    if (skyAndMainCameraFound) {
      // assume that subsequent draw calls can not be sky
      return false;
    }

    if (searchingForSkyCamera) {
      if (withDepthFlags) {
        // no depth test: frame starts with a sky
        // depth test: frame starts with a world, not a sky
        return !depthTestEnable;
      }
      // assume the first camera to be sky
      return true;
    }

    {
      // corner case: if there was no sky camera at all, fallback, but this would also
      // involve a one-frame (preceding to the current one) being rasterized (like a flicker)
      if (prevFrameSeenCamerasCount < 2) {
        if (withDepthFlags) {
          // no depth test: sky
          // depth test: world
          return !depthTestEnable;
        }
        // assume no sky
        return false;
      }
    }

    if (skyFoundAndSearchingForMainCamera) {
      // if draw call doesn't have a camera position
      if (!newCameraPos) {
        // it can't contain main camera, so assume that it's still a sky
        return true;
      }

      // if same as the existing sky camera
      if (areCamerasClose(seenCameraPositions[0], *newCameraPos)) {
        // still sky
        return true;
      }

      // found a new unique camera, which should be a main camera
      return false;
    }

    assert(0);
    return false;
  }

  enum class SkyDetectionSource {
    None,
    Explicit,   // minZ, texHash, geoHash, dcIdThreshold
    AutoDetect  // checkSkyAutoDetect
  };

  SkyDetectionSource shouldBakeSky(const DrawCallState& drawCallState,
                     bool hasSkinning,
                     uint32_t prevFrameSeenCamerasCount,
                     std::vector<Vector3>& seenCameraPositions) {           
    const auto drawCallCameraPos =
      drawCallState.isDrawingToRaytracedRenderTarget
        ? std::optional<Vector3>{}
        : makeCameraPosition(
            drawCallState.getTransformData().worldToView,
            drawCallState.zWriteEnable,
            drawCallState.getMaterialData().blendMode.enableBlending,
            hasSkinning);

    auto l_addIfUnique = [&seenCameraPositions](const std::optional<Vector3>& newCameraPos) {
      if (!newCameraPos) {
        return;
      }
      for (const Vector3& seen : seenCameraPositions) {
        if (areCamerasClose(seen, *newCameraPos)) {
          return;
        }
      }
      seenCameraPositions.push_back(*newCameraPos);
    };
    l_addIfUnique(drawCallCameraPos);


    if (drawCallState.minZ >= RtxOptions::skyMinZThreshold()) {
      return SkyDetectionSource::Explicit;
    }

    if (drawCallState.getMaterialData().usesTexture()) {
      if (lookupHash(RtxOptions::skyBoxTextures(), drawCallState.getMaterialData().getHash())) {
        return SkyDetectionSource::Explicit;
      }
    } else {
      if (drawCallState.drawCallID < RtxOptions::skyDrawcallIdThreshold()) {
        return SkyDetectionSource::Explicit;
      }
    }

    // don't track camera positions for Raytraced Render Targets, as they are a different camera position from main view
    const static auto renderTargetCameraPositions = std::vector<Vector3>{};

    if (checkSkyAutoDetect(drawCallState.zEnable,
                           drawCallCameraPos,
                           prevFrameSeenCamerasCount,
                           drawCallState.isDrawingToRaytracedRenderTarget ? renderTargetCameraPositions : seenCameraPositions)) {
      return SkyDetectionSource::AutoDetect;
    }

    return SkyDetectionSource::None;
  }

  bool shouldBakeTerrain(const DrawCallState& drawCallState) {
    if (!TerrainBaker::needsTerrainBaking())
      return false;

    return lookupHash(RtxOptions::terrainTextures(), drawCallState.getMaterialData().getHash());
  }

  void DrawCallState::setupCategoriesForHeuristics(uint32_t prevFrameSeenCamerasCount,
                                                   std::vector<Vector3>& seenCameraPositions) {
    ScopedCpuProfileZone();
    const SkyDetectionSource skySource = shouldBakeSky(*this,
                                                       futureSkinningData.valid(),
                                                       prevFrameSeenCamerasCount,
                                                       seenCameraPositions);
    setCategory(InstanceCategories::Sky, skySource != SkyDetectionSource::None);
    skyAutoDetected = (skySource == SkyDetectionSource::AutoDetect);

    setCategory(InstanceCategories::Terrain, shouldBakeTerrain(*this));
  }

  BlasEntry::BlasEntry(const DrawCallState& input_)
    : input(input_) {
    }

  void BlasEntry::unlinkInstance(RtInstance* instance) {
    if (m_linkedInstances.erase(instance) == 0) {
      ONCE(Logger::err("Tried to unlink an instance, which was never linked!"));
    }
  }

} // namespace dxvk
