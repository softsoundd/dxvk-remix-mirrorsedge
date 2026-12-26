/*
* Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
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

#include "rtx_game_capturer.h"

#include "rtx_context.h"
#include "rtx_image_utils.h"
#include "rtx_types.h"
#include "rtx_camera.h"
#include "rtx_options.h"
#include "rtx_utils.h"
#include "rtx_instance_manager.h"
#include "rtx_scene_manager.h"
#include "rtx_materials.h"

#include "../dxvk_device.h"

#include "../../util/log/log.h"
#include "../../util/config/config.h"
#include "../../util/util_filesys.h"
#include "../../util/util_vector.h"
#include "../../util/util_window.h"

#include "../../lssusd/game_exporter.h"
#include "../../lssusd/game_exporter_paths.h"
#include "../../lssusd/game_exporter_types.h"
#include "../../lssusd/usd_common.h"
#include "../../lssusd/usd_include_begin.h"
#include <pxr/base/gf/rotation.h>
#include "../../lssusd/usd_include_end.h"

#include "rtx_matrix_helpers.h"
#include "rtx_lights.h"

#include "../util/util_global_time.h"

#include <algorithm>
#include <cstring>
#include <filesystem>

#define BASE_DIR (util::RtxFileSys::path(util::RtxFileSys::Captures).string())

namespace dxvk {
  namespace {
    static inline pxr::GfMatrix4d matrix4ToGfMatrix4d(const Matrix4& mat4) {
      const auto& float4x4 = reinterpret_cast<const float(&)[4][4]>(mat4);
      return pxr::GfMatrix4d{pxr::GfMatrix4f(float4x4)};
    }
    static inline pxr::VtMatrix4dArray matrix4VecToGfMatrix4dVec(const std::vector<Matrix4>& mat4s) {
      pxr::VtMatrix4dArray result(mat4s.size());
      for (int i = 0; i < mat4s.size(); ++i) {
        const auto& float4x4 = reinterpret_cast<const float(&)[4][4]>(mat4s[i]);
        result[i] = pxr::GfMatrix4d { pxr::GfMatrix4f(float4x4) };
      }
      return result;
    }
    static inline std::string buildStagePath(const std::string& stageName) {
      std::stringstream stagePathSS;
      stagePathSS << BASE_DIR << "/" << stageName;
      const auto stagePath =
        std::filesystem::absolute(std::filesystem::path(stagePathSS.str()));
      return stagePath.string();
    }
    static lss::RenderingMetaData createDrawCallMetadata(const RtInstance& rtInstance) {
      lss::RenderingMetaData meta;
      meta.alphaTestEnabled = rtInstance.surface.alphaState.alphaTestType != AlphaTestType::kAlways;
      meta.alphaTestReferenceValue = rtInstance.surface.alphaState.alphaTestReferenceValue;
      meta.alphaTestCompareOp = (uint32_t) rtInstance.surface.alphaState.alphaTestType;
      meta.alphaBlendEnabled = !rtInstance.surface.alphaState.isBlendingDisabled;
      meta.srcColorBlendFactor = (uint32_t) rtInstance.surface.blendModeState.colorSrcFactor;
      meta.dstColorBlendFactor = (uint32_t) rtInstance.surface.blendModeState.colorDstFactor;
      meta.colorBlendOp = (uint32_t) rtInstance.surface.blendModeState.colorBlendOp;
      meta.srcAlphaBlendFactor = (uint32_t) rtInstance.surface.blendModeState.alphaSrcFactor;
      meta.dstAlphaBlendFactor = (uint32_t) rtInstance.surface.blendModeState.alphaDstFactor;
      meta.alphaBlendOp = (uint32_t) rtInstance.surface.blendModeState.alphaBlendOp;
      meta.writeMask = (uint32_t) rtInstance.surface.blendModeState.writeMask;
      meta.textureColorArg1Source = (uint32_t) rtInstance.surface.textureColorArg1Source;
      meta.textureColorArg2Source = (uint32_t) rtInstance.surface.textureColorArg2Source;
      meta.textureColorOperation = (uint32_t) rtInstance.surface.textureColorOperation;
      meta.textureAlphaArg1Source = (uint32_t) rtInstance.surface.textureAlphaArg1Source;
      meta.textureAlphaArg2Source = (uint32_t) rtInstance.surface.textureAlphaArg2Source;
      meta.textureAlphaOperation = (uint32_t) rtInstance.surface.textureAlphaOperation;
      meta.tFactor = rtInstance.surface.tFactor;
      meta.isTextureFactorBlend = rtInstance.surface.isTextureFactorBlend;
      meta.isVertexColorBakedLighting = rtInstance.surface.isVertexColorBakedLighting;
      return meta;
    }

    static std::string getBakedSkyProbeName(const std::string& captureName) {
      const std::string bakedSkyProbeSuffix("_T_SkyProbe" + lss::ext::dds);
      return captureName + bakedSkyProbeSuffix;
    }

    // Ranks the draws of one material for its capture, which takes the first draw of the highest rank.
    // Returns 2 for a draw whose composite bake (rtx.ue3CompositeMaterialTextures) keeps a clip()'s coverage in its alpha.
    // Returns 1 for a draw that renders any other bake.
    // Returns 0 for a draw that renders its pick.
    static int capturePreference(const LegacyMaterialData& material) {
      if (material.ue3CompositeAlbedo.getImageView() == nullptr || material.ue3CompositeSampler.ptr() == nullptr) {
        return 0;
      }
      return material.ue3CompositeCoverage ? 2 : 1;
    }

    // Returns the image a texture's view presents to shaders, which is what a capture exports.
    static Rc<DxvkImage> sampledImage(const Rc<DxvkContext>& ctx, DxvkImageView* view) {
      Rc<DxvkContext> context = ctx;
      return context->getCommonObjects()->metaImageUtils().copyAsSampled(context, Rc<DxvkImageView>(view));
    }

    // Splits a flow sample's transform into the flow_texture_* parameters, T(offset) * R(rotation) * S(scale).
    // Returns false for a shear they cannot express.
    static bool splitFlowTransform(const UvAffine& m, pxr::GfVec2f& scale, pxr::GfVec2f& offset, float& rotationDegrees) {
      const float scaleU = std::hypot(m[0], m[2]);
      if (!(scaleU > 1.0e-8f)) {
        return false;
      }
      const float cosine = m[0] / scaleU;
      const float sine = m[2] / scaleU;
      // The second column is scaleV * (-sine, cosine), with nothing along the first.
      const float scaleV = cosine * m[3] - sine * m[1];
      const float shear = cosine * m[1] + sine * m[3];
      if (std::abs(shear) > 1.0e-3f * std::max(scaleU, std::abs(scaleV))) {
        return false;
      }
      scale = pxr::GfVec2f(scaleU, scaleV);
      // The samples repeat, so the offset is kept within one repeat.
      offset = pxr::GfVec2f(m[4] - std::floor(m[4]), m[5] - std::floor(m[5]));
      rotationDegrees = std::atan2(sine, cosine) * (180.f / kPi);
      return true;
    }
  }

  // For capture tests, we cannot include the config data because it may contain paths/settings which are respective to the users PC.
  static const bool s_captureRemixConfigs = env::getEnvVar("RTX_CAPTURE_REMIX_CONFIGS", true);

  size_t GameCapturer::Capture::nextId = 0;

  GameCapturer::GameCapturer(DxvkDevice* const pDevice,
                             SceneManager& sceneManager,
                             AssetExporter& exporter)
    : m_pDevice(pDevice)
    , m_sceneManager(sceneManager)
    , m_exporter(exporter)
    , m_options{ getOptions() } {

    const std::string captureOnFrame = env::getEnvVar("DXVK_RTX_CAPTURE_ENABLE_ON_FRAME");
    if (!captureOnFrame.empty()) {
      Logger::info(str::format("[GameCapturer] DXVK_RTX_CAPTURE_ENABLE_ON_FRAME: ", captureOnFrame));
      m_scheduledCaptureFrameId = static_cast<uint32_t>(std::stoul(captureOnFrame));
    }
    env::createDirectory(BASE_DIR);
    env::createDirectory(BASE_DIR + lss::commonDirName::texDir);
    env::createDirectory(BASE_DIR + lss::commonDirName::matDir);
    m_captureDirWritable = util::isDirWritable(BASE_DIR);
    if (!m_captureDirWritable) {
      Logger::err(str::format("[GameCapturer] Capture is disabled because the capture folder is not writable: ", BASE_DIR));
    }
    lss::GameExporter::setMultiThreadSafety(true);
  }

  GameCapturer::~GameCapturer() {
  }

  void GameCapturer::step(const Rc<DxvkContext> ctx, const HWND hwnd) {
    trigger(ctx);
    if(m_state.has<State::Initializing>()) {
      initCapture(ctx, hwnd);
    }
    if (m_state.has<State::Capturing>()) {
      capture(ctx, GlobalTime::get().deltaTimeMs());
    }
    if (m_state.has<State::BeginExport>()) {
      exportUsd(ctx);
    }
  }

  void GameCapturer::setInstanceUpdateFlag(const RtInstance& rtInstance, const InstFlag flag) {
    if (!m_state.has<State::Capturing>()) {
      return;
    }
    m_pCap->instanceFlags[rtInstance.getId()] |= (1 << uint8_t(flag));
  }

  void GameCapturer::triggerNewCapture() {
    if (RtxOptions::getEnableAnyReplacements()) {
      Logger::warn("[GameCapturer] Cannot begin capture while replacement assets are enabled.");
      return;
    }
    if (!m_bTriggerCapture.exchange(true)) {
      Logger::info("[GameCapturer] Capture requested.");
    }
  }

  void GameCapturer::triggerScheduledCapture(const uint32_t frameId) {
    if (m_scheduledCaptureFrameId.has_value() && frameId >= *m_scheduledCaptureFrameId) {
      m_scheduledCaptureFrameId.reset();
      triggerNewCapture();
    }
  }

  void GameCapturer::reportPendingCaptureBlocked(const char* reason) {
    if (!m_bTriggerCapture) {
      return;
    }
    for (const char* loggedReason : m_loggedCaptureBlockedReasons) {
      if (std::strcmp(loggedReason, reason) == 0) {
        return;
      }
    }
    m_loggedCaptureBlockedReasons.push_back(reason);
    Logger::warn(str::format("[GameCapturer] Capture request is pending and cannot start yet: ", reason, "."));
  }

  void GameCapturer::cancelPendingCapture(const std::string& cause) {
    if (!m_bTriggerCapture.exchange(false)) {
      return;
    }
    std::string blockedReasons;
    for (const char* loggedReason : m_loggedCaptureBlockedReasons) {
      blockedReasons += blockedReasons.empty() ? loggedReason : str::format("; ", loggedReason);
    }
    m_loggedCaptureBlockedReasons.clear();
    Logger::warn(str::format("[GameCapturer] Pending capture request cancelled: ", cause, ". Blocking reasons: ",
                             blockedReasons.empty() ? "none reported" : blockedReasons, "."));
  }

  void GameCapturer::trigger(const Rc<DxvkContext> ctx) {
    if (!m_bTriggerCapture.exchange(false)) {
      return;
    }
    m_loggedCaptureBlockedReasons.clear();

    if (!isIdle()) {
      Logger::warn("[GameCapturer] Cannot begin new capture, one currently in progress.");
    } else if (RtxOptions::getEnableAnyReplacements()) {
      Logger::warn("[GameCapturer] Cannot begin capture while replacement assets are enabled.");
    } else if (!m_captureDirWritable) {
      Logger::warn("[GameCapturer] Cannot begin capture because the capture folder is not writable.");
    } else {
      m_state.set<State::Initializing, true>();
    }
  }

  void GameCapturer::initCapture(const Rc<DxvkContext> ctx, const HWND hwnd) {
    assert(m_state.has<State::Initializing>());
    assert(!m_state.has<State::Capturing>());
    
    m_options = getOptions();
    
    m_pCap = std::make_unique<Capture>();
    m_pCap->idStr = hashToString(Capture::nextId++).substr(4, 4);
    m_pCap->bCaptureInstances = m_options.bCaptureInstances;
    m_pCap->bSkyProbeBaked = false;
    if (m_pCap->bCaptureInstances) {
      prepareInstanceStage(ctx);
    }
    Logger::info("[GameCapturer][" + m_pCap->idStr + "] New capture");
    m_pCap->instanceFlags.clear();

    m_pCap->hwnd = hwnd;

    m_state.set<State::Capturing, true>();
    m_state.set<State::Initializing, false>();
    m_state.set<State::Complete, false>();
    m_state.set<State::Failed, false>();
  }
  
  void GameCapturer::prepareInstanceStage(const Rc<DxvkContext> ctx) {
    const auto ogStagePathStr = buildStagePath(m_options.instanceStageName);
    std::string stagePathStr;
    if (RtxOptions::captureOverwriteExistingCapture()) {
      if (std::filesystem::exists(ogStagePathStr)) {
        std::filesystem::remove(ogStagePathStr);
      }
      stagePathStr = ogStagePathStr;
    } else {
      stagePathStr = env::dedupeFilename(ogStagePathStr);
    }
    const auto resolvedFileName = std::filesystem::path(stagePathStr).stem().string();
    m_pCap->instance.stageName = resolvedFileName;
    m_pCap->instance.stagePath = stagePathStr;
    m_exporter.generateSceneThumbnail(ctx, BASE_DIR + lss::commonDirName::thumbDir, resolvedFileName);
  }

  void GameCapturer::capture(const Rc<DxvkContext> ctx, const float frameTimeMilliseconds) {
    assert(m_state.has<State::Capturing>());

    m_pCap->currentFrameNum += (frameTimeMilliseconds * 0.001f) * static_cast<float>(m_options.fps);
    captureFrame(ctx);

    if (m_pCap->numFramesCaptured >= m_options.numFrames) {
      m_state.set<State::BeginExport, true>();
      m_state.set<State::Capturing, false>();
    }
  }

  void GameCapturer::captureFrame(const Rc<DxvkContext> ctx) {
    Logger::debug("[GameCapturer][" + m_pCap->idStr + "] Begin frame capture");
    if (m_pCap->bCaptureInstances) {
      captureCamera();
      captureLights(ctx);
    }
    captureInstances(ctx);
    ++m_pCap->numFramesCaptured;
    Logger::debug("[GameCapturer][" + m_pCap->idStr + "] End frame capture");
  }

  void GameCapturer::captureCamera() {
    auto& sceneCamera = m_sceneManager.getCamera();
    auto& capCamera = m_pCap->camera; // Convenience for captured camera
    if (isnan(capCamera.firstTime)) {
      Logger::debug("[GameCapturer][" + m_pCap->idStr + "][Camera] New");

      // Step 1: Extract easy-to-determine properties from helper function
      float shearX, shearY;
      const auto& viewToProj = sceneCamera.getViewToProjection();
      bool bIsProjLhs = false;
      decomposeProjection(viewToProj,
                          capCamera.aspectRatio,
                          capCamera.fov,
                          capCamera.nearPlane,
                          capCamera.farPlane,
                          shearX,
                          shearY,
                          bIsProjLhs,
                          capCamera.isReverseZ, true);
      // Infinite projection is legit, but USD doesnt take kindly to it
      constexpr float kMaxFarPlane = 100000000;
      capCamera.farPlane = clampHigh(capCamera.farPlane, kMaxFarPlane);

      // Step 2: Handedness, Orientation, Inversion correction
      capCamera.proj.coord = bIsProjLhs ? lss::LHS : lss::RHS;
      capCamera.proj.bInv = (viewToProj[0][0] * viewToProj[1][1] < 0.0f);
      // Use viewToWorld here instead of view matrix b/c it's easier to extract the camera vectors and matches isMirrorTransform
      const auto viewToWorld = sceneCamera.getViewToWorld();
      if (capCamera.proj.bInv) {
        // Check if the up vector in view matrix is upside down
        const auto& up = viewToWorld[1].xyz();
        if ((!RtxOptions::zUp() && dot(up, Vector3d(0.0, 1.0, 0.0)) < 0.0) ||
            (RtxOptions::zUp() && dot(up, Vector3d(0.0, 0.0, 1.0)) < 0.0)) {
          capCamera.view.bInv = true;
        }
      }
      capCamera.view.coord = isMirrorTransform(viewToWorld) ? lss::LHS : lss::RHS;
      Logger::debug(str::format("Is Camera Left Handed: ", capCamera.isLHS()));
      
      // Set first frame time (should be 0.f)
      capCamera.firstTime = m_pCap->currentFrameNum;
    }
    assert(!isnan(capCamera.fov));
    assert(!isnan(capCamera.aspectRatio));
    assert(!isnan(capCamera.nearPlane));
    assert(!isnan(capCamera.farPlane));
    capCamera.finalTime = m_pCap->currentFrameNum;

    // Step 3: Construct capture Camera
    pxr::GfVec3d position = pxr::GfVec3d(sceneCamera.getPosition().x, sceneCamera.getPosition().y, sceneCamera.getPosition().z);
    pxr::GfVec3d direction = pxr::GfVec3d(sceneCamera.getDirection().x, sceneCamera.getDirection().y, sceneCamera.getDirection().z);
    pxr::GfVec3d up = pxr::GfVec3d(sceneCamera.getUp().x, sceneCamera.getUp().y, sceneCamera.getUp().z);

    // Flip the up vector of camera if the game flips this vector in the view matrix
    up = capCamera.view.bInv ? -up : up;

    // Transform camera to match the world space corrections (flipping or mirror) in GameExporter::exportInstances
    if (capCamera.proj.bInv && !capCamera.view.bInv) {
      position[0] *= -1.0;
      position[1] *= -1.0;
      direction[0] *= -1.0;
      direction[1] *= -1.0;
      up[0] *= -1.0;
    } else {
      if (capCamera.isLHS() && !capCamera.view.bInv) {
        position[0] *= -1.0;
        direction[0] *= -1.0;
      }
    }

    pxr::GfMatrix4d worldToView;
    worldToView.SetLookAt(position, position + direction, up);
    worldToView.Orthonormalize();
    capCamera.xforms.push_back({ m_pCap->currentFrameNum, worldToView.GetInverse() });
  }

  void GameCapturer::captureLights(const Rc<DxvkContext> ctx) {
    auto captureLight = [&](const RtLight& rtLight) {
      assert(rtLight.getInitialHash() != 0);
      switch (rtLight.getType()) {
      default:
      case RtLightType::Sphere:
        captureSphereLight(rtLight.getSphereLight());
        break;
      case RtLightType::Rect:
        // Todo: Handle Rect lights
        Logger::err("[GameCapturer][" + m_pCap->idStr + "] RectLight not implemented");
        assert(false);
        break;
      case RtLightType::Disk:
        // Todo: Handle Disk lights
        Logger::err("[GameCapturer][" + m_pCap->idStr + "] DiskLight not implemented");
        assert(false);
        break;
      case RtLightType::Cylinder:
        // Todo: Handle Cylinder lights
        Logger::err("[GameCapturer][" + m_pCap->idStr + "] CylinderLight not implemented");
        assert(false);
        break;
      case RtLightType::Distant:
        captureDistantLight(rtLight.getDistantLight());
        break;
      }
    };

    for (auto&& pair : m_sceneManager.getLightManager().getLightTable()) {
      captureLight(pair.second);
    }
    for (auto&& pair : m_sceneManager.getLightManager().getExternallyTrackedLightTable()) {
      // Lights without a replacement instance are retained Remix API lights, which are not captured, like Remix API draws.
      if (pair.second.getPrimInstanceOwner().getReplacementInstance() != nullptr) {
        captureLight(pair.second);
      }
    }

    // The fallback light lives outside the game and replacement tables, so capture it separately when it is lighting the scene.
    if (const RtLight* fallbackLight = m_sceneManager.getLightManager().getFallbackLight()) {
      captureLight(*fallbackLight);
    }

    // The atmosphere sun is externally tracked without a replacement instance, so the loop above skips it.
    if (RtxOptions::skyMode() == SkyMode::PhysicalAtmosphere) {
      RtxContext* const rtxContext = static_cast<RtxContext*>(ctx.ptr());
      if (RtxAtmosphere* atmosphere = rtxContext->getAtmosphere()) {
        if (RtLight* sunLight = atmosphere->getSunDistantLight()) {
          if (!sunLight->isMarkedForGarbageCollection()) {
            captureLight(*sunLight);
          }
        }
      }
    }
  }

  void GameCapturer::captureSphereLight(const dxvk::RtSphereLight& rtLight) {
    const auto hash = rtLight.getHash();
    pxr::GfRotation  rotation;
    rotation.SetIdentity();
    if (m_pCap->sphereLights.count(hash) == 0) {
      const std::string name = dxvk::hashToString(hash);
      lss::SphereLight& sphereLight = m_pCap->sphereLights[hash];
      sphereLight.lightName = name;
      const auto colorAndIntensity = rtLight.getColorAndIntensity();
      sphereLight.color[0] = colorAndIntensity.r;
      sphereLight.color[1] = colorAndIntensity.g;
      sphereLight.color[2] = colorAndIntensity.b;
      sphereLight.intensity = colorAndIntensity.w;
      sphereLight.radius = rtLight.getRadius();
      sphereLight.xforms.reserve(m_options.numFrames - m_pCap->numFramesCaptured);
      sphereLight.firstTime = m_pCap->currentFrameNum;
      const dxvk::RtLightShaping& shaping = rtLight.getShaping();
      if (shaping.getEnabled()) {
        sphereLight.shapingEnabled = true;
        sphereLight.coneAngleDegrees = std::acos(shaping.getCosConeAngle()) * kRadiansToDegrees;
        sphereLight.coneSoftness = shaping.getConeSoftness();
        sphereLight.focusExponent = shaping.getFocusExponent();
        rotation = pxr::GfRotation(-pxr::GfVec3d::ZAxis(), pxr::GfVec3f(&shaping.getDirection()[0]));
      }
      Logger::debug("[GameCapturer][" + m_pCap->idStr + "][SphereLight:" + name + "] New");
    }

    lss::SphereLight& sphereLight = m_pCap->sphereLights[hash];
    const auto position = rtLight.getPosition();
    pxr::GfMatrix4d usdXform(rotation, pxr::GfVec3f(&position[0]));
    sphereLight.xforms.push_back({ m_pCap->currentFrameNum, usdXform });
    sphereLight.finalTime = m_pCap->currentFrameNum;
  }

  void GameCapturer::captureDistantLight(const RtDistantLight& rtLight) {
    const auto hash = rtLight.getHash();
    if (m_pCap->distantLights.count(hash) == 0) {
      const std::string name = dxvk::hashToString(hash);
      lss::DistantLight& distantLight = m_pCap->distantLights[hash];
      distantLight.lightName = name;
      const auto colorAndIntensity = rtLight.getColorAndIntensity();
      distantLight.color[0] = colorAndIntensity.r;
      distantLight.color[1] = colorAndIntensity.g;
      distantLight.color[2] = colorAndIntensity.b;
      distantLight.intensity = colorAndIntensity.w;
      distantLight.angleDegrees = rtLight.getHalfAngle() * 2.0 * kRadiansToDegrees;
      distantLight.direction = pxr::GfVec3f(rtLight.getDirection().data);
      distantLight.firstTime = m_pCap->currentFrameNum;
      Logger::debug("[GameCapturer][" + m_pCap->idStr + "][DistantLight:" + name + "] New");
    }
    lss::DistantLight& distantLight = m_pCap->distantLights[hash];
    distantLight.finalTime = m_pCap->currentFrameNum;
  }

  void GameCapturer::captureAtmosphereSkyProbe(const Rc<DxvkContext> ctx) {
    // Physical Atmosphere skips sky draws, so the raster sky probe stays empty and cannot seed the dome light.
    if (!m_pCap->bCaptureInstances || m_pCap->bSkyProbeBaked) {
      return;
    }
    if (RtxOptions::skyMode() != SkyMode::PhysicalAtmosphere) {
      return;
    }

    RtxContext* const rtxContext = static_cast<RtxContext*>(ctx.ptr());
    if (rtxContext->getAtmosphereSkyViewLutView() == nullptr) {
      return;
    }

    const std::string skyProbeFilename = getBakedSkyProbeName(m_pCap->instance.stageName);
    m_exporter.bakeAtmosphereSkyProbe(ctx, BASE_DIR + lss::commonDirName::texDir, skyProbeFilename);
    m_pCap->bSkyProbeBaked = true;
    Logger::debug("[GameCapturer][" + m_pCap->idStr + "][SkyProbe] Atmosphere bake scheduled to " + skyProbeFilename);
  }

  void GameCapturer::captureInstances(const Rc<DxvkContext> ctx) {
    captureAtmosphereSkyProbe(ctx);

    for (const RtInstance* pRtInstance : m_sceneManager.getInstanceTable()) {
      assert(pRtInstance->getBlas() != nullptr);

      const XXH64_hash_t instanceId = pRtInstance->getId();
      if (instanceId == UINT64_MAX) {
        // Ignore "virtual" instances, as they are used primarily for special render
        // passes, rather than representing real entities that we want captured
        continue;
      }
      assert(instanceId != UINT64_MAX);

      // Remix API draws are mod content with per-session geometry hashes and no legacy game material, so they are not captured.
      if (pRtInstance->getBlas()->input.isExternalDraw) {
        continue;
      }

      if (pRtInstance->getBlas()->input.cameraType == CameraType::Sky) {
        if (!m_pCap->bSkyProbeBaked) {
          const std::string skyProbeFilename = getBakedSkyProbeName(m_pCap->instance.stageName);
          m_exporter.bakeSkyProbe(ctx, BASE_DIR + lss::commonDirName::texDir, skyProbeFilename);
          m_pCap->bSkyProbeBaked = true;
          Logger::debug("[GameCapturer][" + m_pCap->idStr + "][SkyProbe] Bake scheduled to " + skyProbeFilename);
        }
      }

      const uint8_t instanceFlags = m_pCap->instanceFlags[instanceId];
      const bool bIsNew = m_pCap->instances.count(instanceId) == 0;
      const bool bPointsUpdate = checkInstanceUpdateFlag(instanceFlags, InstFlag::PositionsUpdate);
      const bool bNormalsUpdate = checkInstanceUpdateFlag(instanceFlags, InstFlag::NormalsUpdate);
      const bool bIndexUpdate = checkInstanceUpdateFlag(instanceFlags, InstFlag::IndexUpdate);
      const bool bXformUpdate = checkInstanceUpdateFlag(instanceFlags, InstFlag::XformUpdate);
      Instance& instance = m_pCap->instances[instanceId];
      if (bIsNew) {
        newInstance(ctx, *pRtInstance);
      }
      if (m_pCap->bCaptureInstances && !bIsNew && (bPointsUpdate || bNormalsUpdate || bIndexUpdate)) {
        const BlasEntry* pBlas = pRtInstance->getBlas();
        assert(pBlas != nullptr);

        captureMesh(ctx, instance.meshHash, *pBlas, pRtInstance->getCategoryFlags(), false, bPointsUpdate, bNormalsUpdate, bIndexUpdate, pRtInstance->isFrontFaceFlipped,
                    pRtInstance->surface.textureTransform);
      }
      if (m_pCap->bCaptureInstances && (bIsNew || bXformUpdate)) {
        pxr::GfMatrix4d xform { 1.0 };
        if (m_pCap->camera.proj.bInv && !m_pCap->camera.view.bInv) {
          // Add flip transformation for games that render world upside down
          xform[0][0] = xform[1][1] = -1.0;
        } else {
          // Add mirror transformation for games that need additional basis changing because view and projection transformation have different handedness.
          // Note1: Don't do this transformation if the view and projection have same handedness, they will automatically cancel out.
          // Note2: Don't do this transformation if the game also flip the up vector in view matrix.
          //        Because it will automatically cancel out the basis changing and we only need to send an identity matrix here.
          if (m_pCap->camera.isLHS() && !m_pCap->camera.view.bInv) {
            xform[0][0] = -1.0;
          }
        }
        instance.lssData.xforms.push_back({ m_pCap->currentFrameNum, matrix4ToGfMatrix4d(pRtInstance->getTransform()) * xform });
        const SkinningData& skinData = pRtInstance->getBlas()->input.getSkinningState();
        if (skinData.numBones > 0) {
          instance.lssData.boneXForms.push_back({ m_pCap->currentFrameNum, matrix4VecToGfMatrix4dVec(skinData.pBoneMatrices) });
        }
      }
      instance.lssData.finalTime = m_pCap->currentFrameNum;
      instance.lssData.isSky = (pRtInstance->getBlas()->input.cameraType == CameraType::Sky);
      instance.lssData.metadata = createDrawCallMetadata(*pRtInstance);
    }

    for (const auto& [matHash, pending] : m_pendingMaterials) {
      captureMaterial(ctx, *pending.material, matHash, pending.bEnableOpacity);
    }
    m_pendingMaterials.clear();
  }

  void GameCapturer::newInstance(const Rc<DxvkContext> ctx, const RtInstance& rtInstance) {
    const BlasEntry* pBlas = rtInstance.getBlas();
    assert(pBlas != nullptr);
    const XXH64_hash_t meshHash = pBlas->input.getHash(RtxOptions::geometryAssetHashRule());
    assert(meshHash != 0);

    // Instances kept alive without being re-drawn (e.g. anti-culling) can hold a material hash
    // their shared BlasEntry no longer knows (see BlasEntry::tryGetMaterialData). Fall back to
    // the BlasEntry's current material, keyed by its own hash so the exported binding stays
    // consistent.
    XXH64_hash_t legacyMatHash = rtInstance.getMaterialDataHash();
    const LegacyMaterialData* pMaterial = pBlas->tryGetMaterialData(legacyMatHash);
    if (pMaterial == nullptr) {
      pMaterial = &pBlas->input.getMaterialData();
      Logger::warn(str::format(
        "[GameCapturer][", m_pCap->idStr, "] Instance material 0x", std::hex, legacyMatHash,
        " is no longer resident on its BlasEntry - capturing with the BlasEntry's current material 0x",
        pMaterial->getHash(), std::dec, " instead."));
      legacyMatHash = pMaterial->getHash();
    }
    const LegacyMaterialData& material = *pMaterial;
    const XXH64_hash_t matHash = pBlas->input.getCapturedMaterialHash(legacyMatHash);

    const bool bIsNewMat = (matHash != 0x0) && (m_pCap->materials.count(matHash) == 0);
    if (bIsNewMat) {
      // Every material a captured mesh binds has to reach the stage, including those with nothing
      // to export - a render-target-only or evicted texture, or a UE3 draw whose whole sampler set
      // was lightmaps. Skipping one leaves the mesh bound to a prim the stage never declares, which
      // the Toolkit can neither select nor author.
      PendingMaterial& pending = m_pendingMaterials[matHash];
      if (pending.material == nullptr || capturePreference(material) > capturePreference(*pending.material)) {
        pending.material = &material;
        pending.bEnableOpacity = !rtInstance.surface.alphaState.isFullyOpaque;
      }
    }

    bool bIsNewMesh = false;
    size_t instanceNum = 0;
    XXH64_hash_t effectiveMeshHash = meshHash;
    {
      std::lock_guard lock(m_meshMutex);
      const bool bIsNewPrimaryMesh = m_pCap->meshes.count(meshHash) == 0;
      if (bIsNewPrimaryMesh) {
        auto pNewMesh = std::make_shared<Mesh>();
        pNewMesh->matHash = matHash;
        pNewMesh->capturedTextureTransform = rtInstance.surface.textureTransform;
        m_pCap->meshes[meshHash] = std::move(pNewMesh);
        bIsNewMesh = true;
      } else if (perInstanceUvTransformMeshVariants()) {
        // exported texcoords bake the first-seen instance's texture transform
        // (captureMeshTexCoords); a shared mesh drawn by instances with a different
        // transform (texture-atlas tile selection) would show the wrong tile in the
        // captured stage - give such instances their own mesh variant
        const std::shared_ptr<Mesh>& pPrimaryMesh = m_pCap->meshes[meshHash];
        const Matrix4& instanceTransform = rtInstance.surface.textureTransform;
        if (std::memcmp(&pPrimaryMesh->capturedTextureTransform, &instanceTransform, sizeof(Matrix4)) != 0) {
          const XXH64_hash_t variantHash =
            XXH3_64bits_withSeed(&instanceTransform, sizeof(Matrix4), meshHash);
          if (m_pCap->meshes.count(variantHash) != 0) {
            effectiveMeshHash = variantHash;
          } else if (pPrimaryMesh->uvVariantCount < perInstanceUvTransformMeshVariantsLimit()) {
            pPrimaryMesh->uvVariantCount++;
            auto pVariantMesh = std::make_shared<Mesh>();
            pVariantMesh->matHash = matHash;
            pVariantMesh->capturedTextureTransform = instanceTransform;
            // named after the primary mesh so the variant is attributable in the stage;
            // replacements should still target the primary (runtime-hash-named) mesh
            pVariantMesh->lssData.meshName =
              hashToString(meshHash) + "_uv" + hashToString(variantHash);
            m_pCap->meshes[variantHash] = std::move(pVariantMesh);
            effectiveMeshHash = variantHash;
            bIsNewMesh = true;
            Logger::debug(str::format(
              "[GameCapturer][", m_pCap->idStr, "][Mesh:", hashToString(meshHash),
              "] UV-transform variant ", hashToString(variantHash)));
          }
          // over the variant cap: fall back to the primary mesh's baked transform
        }
      }
      instanceNum = m_pCap->meshes[effectiveMeshHash]->instanceCount++;
    }
    if (bIsNewMesh) {
      captureMesh(ctx, effectiveMeshHash, *pBlas, rtInstance.getCategoryFlags(), true, true, true, true, rtInstance.isFrontFaceFlipped,
                  rtInstance.surface.textureTransform);
    }

    const XXH64_hash_t instanceId = rtInstance.getId();
    Instance& instance = m_pCap->instances[instanceId];
    instance.meshHash = effectiveMeshHash;
    instance.matHash = matHash;
    instance.meshInstNum = instanceNum;
    instance.lssData.firstTime = m_pCap->currentFrameNum;

    Logger::debug("[GameCapturer][" + m_pCap->idStr + "][Inst:" + hashToString(instanceId) + "] New");
  }

  void GameCapturer::captureMaterial(const Rc<DxvkContext> ctx, const LegacyMaterialData& materialData,
                                   const XXH64_hash_t materialHash, const bool bEnableOpacity) {
    lss::Material lssMat; // to be populated

    // Resolve material name
    const std::string matName = dxvk::hashToString(materialHash);
    lssMat.matName = matName;
    const std::string logPrefix = "[GameCapturer][" + m_pCap->idStr + "][Mat:" + matName + "] ";
    // A UE3 composite bake (rtx.ue3CompositeMaterialTextures) is what the surface renders, and the
    // captured UVs already span its repeat, so it is what the stage shows.
    const bool composite =
      materialData.ue3CompositeAlbedo.getImageView() != nullptr && materialData.ue3CompositeSampler.ptr() != nullptr;
    const TextureRef& albedoTexture = composite ? materialData.ue3CompositeAlbedo : materialData.getColorTexture();
    const Rc<DxvkSampler>& albedoSampler = composite ? materialData.ue3CompositeSampler : materialData.getSampler();
    // Export Textures
    const bool hasColorTexture = albedoTexture.getImageView() != nullptr && albedoSampler.ptr() != nullptr;
    if (hasColorTexture) {
      Rc<DxvkImage> albedoImage = sampledImage(ctx, albedoTexture.getImageView());
      Rc<DxvkImage> emissiveImage;
      if (composite && materialData.ue3CompositeEmissive.getImageView() != nullptr) {
        emissiveImage = materialData.ue3CompositeEmissive.getImageView()->image();
      }
      // The stage's material has one albedo and no mask layer. The surface's texture coordinates span as many of the
      // bake's repeats as the mask takes to repeat a whole number of times, and the mask is blended in over them.
      if (composite && materialData.ue3CompositeSecondaryUv && materialData.ue3CompositeMaskedAlbedo.isValid()) {
        Logger::info(logPrefix + "The composite detail uses a second UV set, so the captured albedo keeps its average.");
      } else if (composite && materialData.ue3CompositeMaskedAlbedo.getImageView() != nullptr) {
        RtxContext* const rtxContext = static_cast<RtxContext*>(ctx.ptr());
        const Rc<DxvkImage> flattenedAlbedo = rtxContext->flattenUe3CompositeForCapture(materialData, false);
        if (flattenedAlbedo != nullptr) {
          albedoImage = flattenedAlbedo;
          // A uniform emission is one texel, which lines up with any albedo.
          if (emissiveImage != nullptr && (emissiveImage->info().extent.width > 1 || emissiveImage->info().extent.height > 1)) {
            emissiveImage = rtxContext->flattenUe3CompositeForCapture(materialData, true);
          }
          const Vector2i& repeat = materialData.ue3CompositeMaskCaptureRepeat;
          Logger::info(str::format(logPrefix, "The UE3 composite bake's mask is blended into the albedo over the ", repeat.x, "x",
                                   repeat.y, " repeats of the bake that the surface's texture coordinates span."));
        } else {
          Logger::info(logPrefix + "The UE3 composite bake's mask does not line up with a whole number of the bake's repeats, "
                       "so the albedo is exported with the mask at 0.");
        }
      }

      const std::string albedoTexFilename(matName + lss::ext::dds);
      m_exporter.dumpImageToFile(ctx, BASE_DIR + lss::commonDirName::texDir,
                                 albedoTexFilename,
                                 albedoImage);
      const std::string albedoTexPath = str::format(BASE_DIR + lss::commonDirName::texDir, albedoTexFilename);
      lssMat.albedoTexPath = albedoTexPath;
      if (emissiveImage != nullptr) {
        const std::string emissiveTexFilename(matName + "_emissive" + lss::ext::dds);
        m_exporter.dumpImageToFile(ctx, BASE_DIR + lss::commonDirName::texDir,
                                   emissiveTexFilename,
                                   emissiveImage);
        lssMat.emissiveTexPath = str::format(BASE_DIR + lss::commonDirName::texDir, emissiveTexFilename);
        lssMat.emissiveIntensity = materialData.ue3CompositeEmissiveIntensity;
      }
      // Collect sampler info
      const auto& samplerCreateInfo = albedoSampler->info();
      lssMat.sampler.addrModeU = samplerCreateInfo.addressModeU;
      lssMat.sampler.addrModeV = samplerCreateInfo.addressModeV;
      lssMat.sampler.filter = samplerCreateInfo.magFilter;
      lssMat.sampler.borderColor = samplerCreateInfo.borderColor;
    } else if (materialData.hasUe3ConstantAlbedo) {
      // texture-less (constant-color) materials export their color so the Toolkit
      // shows the material's real appearance instead of an unbound white material
      lssMat.hasAlbedoConstant = true;
      lssMat.albedoConstant = pxr::GfVec3f(
        std::clamp(materialData.ue3ConstantAlbedo.x, 0.0f, 1.0f),
        std::clamp(materialData.ue3ConstantAlbedo.y, 0.0f, 1.0f),
        std::clamp(materialData.ue3ConstantAlbedo.z, 0.0f, 1.0f));
    } else {
      // Nothing bound and no constant to fall back on: export the albedo the runtime renders such a
      // material with, so the captured stage matches the game.
      const Vector3& legacyAlbedo = LegacyMaterialDefaults::albedoConstant();
      lssMat.hasAlbedoConstant = true;
      lssMat.albedoConstant = pxr::GfVec3f(legacyAlbedo.x, legacyAlbedo.y, legacyAlbedo.z);
    }
    // Opacity
    lssMat.enableOpacity = bEnableOpacity;

    // Exports the game's flow layer (rtx.d3d9.ue3FlowLayers) as a starting point. The runtime keeps rendering the game's own
    // layer for a material that does not author a flow normal map, whatever is exported here.
    const Ue3FlowLayer& flowLayer = materialData.ue3FlowLayer;
    if (flowLayer.isValid() && flowLayer.samples[0].texture.getImageView() != nullptr) {
      const Ue3FlowLayer::Sample& sample = flowLayer.samples[0];
      lss::Material::FlowLayer& flowOut = lssMat.flowLayer;
      if (flowLayer.blend) {
        Logger::info(logPrefix + "The flow layer blends the surface's normal towards another by a scrolling weight, which the "
                     "flow_* parameters cannot describe, so the flow layer is not exported.");
      } else if (flowLayer.readsSecondaryUv()) {
        Logger::info(logPrefix + "The flow layer reads a second UV set, which a captured mesh does not carry, so the flow layer "
                     "is not exported.");
      } else if (sample.components[0] != 0 || sample.components[1] != 1) {
        Logger::info(logPrefix + "The flow layer's normal map keeps x and y in other channels than red and green, which "
                     "flow_normalmap_encoding cannot describe, so the flow layer is not exported.");
      } else if (!splitFlowTransform(sample.transform, flowOut.textureScale, flowOut.textureOffset, flowOut.textureRotation)) {
        Logger::info(logPrefix + "The flow layer's normal map is sheared against the surface, which flow_texture_scale and "
                     "flow_texture_rotation cannot describe, so the flow layer is not exported.");
      } else {
        const std::string flowTexFilename(matName + "_flow" + lss::ext::dds);
        m_exporter.dumpImageToFile(ctx, BASE_DIR + lss::commonDirName::texDir, flowTexFilename,
                                   sampledImage(ctx, sample.texture.getImageView()));
        flowOut.normalTexPath = str::format(BASE_DIR + lss::commonDirName::texDir, flowTexFilename);
        flowOut.scrollRate = length(sample.velocity);
        flowOut.scrollAngle = flowOut.scrollRate > 0.f
          ? std::atan2(sample.velocity.y, sample.velocity.x) * (180.f / kPi)
          : 0.f;
        flowOut.normalStrength = flowLayer.strength;
        flowOut.roughness = flowLayer.roughness;
        if (flowLayer.sampleCount > 1) {
          Logger::info(logPrefix + "The flow layer blends " + std::to_string(flowLayer.sampleCount) + " normal maps, and the "
                       "flow_* parameters describe one, so only the heaviest is exported.");
        }

        if (flowLayer.mask.getImageView() != nullptr) {
          if (std::abs(flowLayer.maskScale - 1.f) > 1.0e-3f || std::abs(flowLayer.maskBias) > 1.0e-3f || flowLayer.maskIsSrgb) {
            Logger::info(logPrefix + "The flow layer's mask is rescaled or gamma decoded, which the flow_mask_* parameters "
                         "cannot describe, so the mask is not exported.");
          } else {
            const std::string flowMaskFilename(matName + "_flowmask" + lss::ext::dds);
            m_exporter.dumpImageToFile(ctx, BASE_DIR + lss::commonDirName::texDir, flowMaskFilename,
                                       sampledImage(ctx, flowLayer.mask.getImageView()));
            flowOut.maskTexPath = str::format(BASE_DIR + lss::commonDirName::texDir, flowMaskFilename);
            flowOut.maskChannel = flowLayer.maskChannel;
            flowOut.maskScale = pxr::GfVec2f(flowLayer.maskTransform.x, flowLayer.maskTransform.y);
            flowOut.maskOffset = pxr::GfVec2f(flowLayer.maskTransform.z, flowLayer.maskTransform.w);
          }
        }
      }
    }

    // Set populated LSS Material in our cache
    m_pCap->materials[materialHash].lssData = lssMat;
    Logger::debug("[GameCapturer][" + m_pCap->idStr + "][Mat:" + matName + "] New");
  }

  void GameCapturer::captureMesh(const Rc<DxvkContext> ctx,
                                 const XXH64_hash_t currentMeshHash,
                                 const BlasEntry& blas,
                                 const CategoryFlags& flags,
                                 const bool bIsNewMesh,
                                 const bool bCapturePositions,
                                 const bool bCaptureNormals,
                                 const bool bCaptureIndices,
                                 const bool isLhs,
                                 const Matrix4& textureTransform) {
    assert((bIsNewMesh && bCapturePositions && bCaptureNormals && bCaptureIndices) || !bIsNewMesh);
    const RaytraceGeometry& geomData = blas.modifiedGeometryData;
    const SkinningData& skinData = blas.input.getSkinningState();
    const RasterGeometry& rasterGeomData = blas.input.getGeometryData();

    // Safely get a handle to the mesh
    std::shared_ptr<Mesh> pMesh;
    {
      std::lock_guard lock(m_meshMutex);
      pMesh = m_pCap->meshes[currentMeshHash];
    }
          
    // Note: Ensures that reading a Vec3 from the position buffer will result in the proper values. This can be extended if
    // games use odd formats like R32G32B32A32 in the future, but cannot be less than 3 components unless the code is modified
    // to accomodate other strange formats.
    assert((geomData.positionBuffer.vertexFormat() == VK_FORMAT_R32G32B32_SFLOAT) ||
           (geomData.positionBuffer.vertexFormat() == VK_FORMAT_R32G32B32A32_SFLOAT));
    const size_t numVertices = geomData.vertexCount;
    assert(numVertices > 0);
    const size_t numIndices = geomData.indexCount;
    const bool isDoubleSided = geomData.cullMode == VK_CULL_MODE_NONE;
    if (bIsNewMesh) {
      assert(pMesh->lssData.buffers.positionBufs.size() == 0);
      assert(pMesh->lssData.buffers.normalBufs.size() == 0);
      assert(pMesh->lssData.buffers.idxBufs.size() == 0);
      assert(pMesh->lssData.buffers.texcoordBufs.size() == 0);
      assert(pMesh->lssData.buffers.colorBufs.size() == 0);
      // UV-transform mesh variants pre-set a suffixed name; only derive from the hash when unset
      if (pMesh->lssData.meshName.empty()) {
        pMesh->lssData.meshName = dxvk::hashToString(currentMeshHash);
      }
      for (uint32_t i = 0; i < (uint32_t) HashComponents::Count; i++) {
        const HashComponents component = (HashComponents) i;
        pMesh->lssData.componentHashes[getHashComponentName(component)] = geomData.hashes[component];
      }
      for (uint32_t i = 0; i < (uint32_t) InstanceCategories::Count; i++) {
        const InstanceCategories flag = (InstanceCategories) i;
        const bool isSet = flags.test(flag);

        if (!isSet && !isCategoryCapturedWhenFalse(flag)) {
          continue;
        }

        pMesh->lssData.categoryFlags[getInstanceCategorySubKey(flag)] = isSet;
      }
      pMesh->lssData.numVertices = numVertices;
      pMesh->lssData.numIndices = numIndices;
      pMesh->lssData.isDoubleSided = isDoubleSided;
      pMesh->lssData.numBones = skinData.numBones;
      pMesh->lssData.bonesPerVertex = skinData.numBonesPerVertex;
      pMesh->lssData.isLhs = isLhs;
      Logger::debug("[GameCapturer][" + m_pCap->idStr + "][Mesh:" + pMesh->lssData.meshName + "] New");
    }

    if (bCapturePositions && geomData.positionBuffer.defined()) {
      if (skinData.numBones > 0) {
        captureMeshPositions(ctx, rasterGeomData.vertexCount, rasterGeomData.positionBuffer, m_pCap->currentFrameNum, pMesh);
      } else {
        captureMeshPositions(ctx, geomData.vertexCount, geomData.positionBuffer, m_pCap->currentFrameNum, pMesh);
      }
    }
    
    if (bCaptureNormals && geomData.normalBuffer.defined()) {
      if (skinData.numBones > 0) {
        captureMeshNormals(ctx, rasterGeomData.vertexCount, rasterGeomData.normalBuffer, m_pCap->currentFrameNum, pMesh);
      } else {
        captureMeshNormals(ctx, geomData.vertexCount, geomData.normalBuffer, m_pCap->currentFrameNum, pMesh);
      }
    }
    
    if (bCaptureIndices && geomData.indexBuffer.defined()) {
      captureMeshIndices(ctx, geomData, m_pCap->currentFrameNum, m_pCap->camera, pMesh);
    }

    if (bIsNewMesh && geomData.texcoordBuffer.defined()) {
      captureMeshTexCoords(ctx, geomData, textureTransform, m_pCap->currentFrameNum, pMesh);
    }

    // A UE3 flow layer's second UV set is no vertex colour.
    if (bIsNewMesh && geomData.color0Buffer.defined() && !rasterGeomData.hasSecondaryTexcoords()) {
      captureMeshColor(ctx, geomData, m_pCap->currentFrameNum, pMesh);
    }

    if (bIsNewMesh && skinData.numBones > 0) {
      captureMeshBlending(ctx, rasterGeomData, m_pCap->currentFrameNum, pMesh);
      pMesh->lssData.boneXForms = matrix4VecToGfMatrix4dVec(skinData.pBoneMatrices);
    }
  }

  template <typename T>
  void GameCapturer::captureMeshPositions(const Rc<DxvkContext> ctx,
                                          const size_t numVertices,
                                          const T& inputPositionBuffer,
                                          const float currentFrameNum,
                                          std::shared_ptr<Mesh> pMesh) {
                                            
    AssetExporter::BufferCallback captureMeshPositionsAsync = [this, ctx, numVertices, inputPositionBuffer, currentFrameNum, pMesh](Rc<DxvkBuffer> posBuf) {
      // Prep helper vars
      constexpr size_t positionSubElementSize = sizeof(float);
      const size_t positionStride = inputPositionBuffer.stride() / positionSubElementSize;
      const DxvkBufferSlice positionBuffer(posBuf, 0, posBuf->info().size);
      // Ensure no reads are out of bounds
      assert(((size_t) (numVertices - 1) * (size_t)inputPositionBuffer.stride() + sizeof(pxr::GfVec3f)) <=
            (positionBuffer.length() - inputPositionBuffer.offsetFromSlice()));
      // Get copied-to-CPU GPU buffer
      const float* pVkPosBuf = (float*) positionBuffer.mapPtr((size_t)inputPositionBuffer.offsetFromSlice());
      assert(pVkPosBuf);
      // Copy GPU buffer to local VtArray
      pxr::VtArray<pxr::GfVec3f> positions;
      positions.reserve(numVertices);
      OriginCalc originCalc;
      for (size_t idx = 0; idx < numVertices; ++idx) {
        pxr::GfVec3f pos = *reinterpret_cast<const pxr::GfVec3f*>(&pVkPosBuf[idx * positionStride]);
        if(correctBakedTransforms()) {
          originCalc.compareAndSwap(pos);
        }
        positions.push_back(pos);
      }
      if(correctBakedTransforms()) {
        pMesh->originCalc.compareAndSwap(originCalc);
      }
      assert(positions.size() > 0);
      // Create comparison function that returns float
      static auto positionsDifferentEnough = [](const pxr::GfVec3f& a, const pxr::GfVec3f& b) {
        const static float captureMeshPositionDelta = RtxOptions::captureMeshPositionDelta();
        const static float captureMeshPositionDeltaSq = captureMeshPositionDelta * captureMeshPositionDelta;
        return (a - b).GetLengthSq() > captureMeshPositionDeltaSq;
      };
      // Cache buffer iff new buffer differs from previous buffer
      evalNewBufferAndCache(pMesh, pMesh->lssData.buffers.positionBufs, positions, currentFrameNum, positionsDifferentEnough);
    };
    pMesh->meshSync.numOutstandingInc();
    m_exporter.copyBufferFromGPU(ctx, inputPositionBuffer, captureMeshPositionsAsync);
  }

  template <typename T>
  void GameCapturer::captureMeshNormals(const Rc<DxvkContext> ctx,
                                        const size_t numVertices,
                                        const T& inputNormalBuffer,
                                        const float currentFrameNum,
                                        std::shared_ptr<Mesh> pMesh) {
    // Converted raytrace geometry delivers float3 normals, but skinned meshes capture the
    // raw IA stream, which UE3 packs as byte4 (FPackedNormal / D3DCOLOR).
    const VkFormat normalFormat = inputNormalBuffer.vertexFormat();
    const bool bFloatNormals = (normalFormat == VK_FORMAT_R32G32B32_SFLOAT) ||
                               (normalFormat == VK_FORMAT_R32G32B32A32_SFLOAT);
    const bool bByte4Normals = (normalFormat == VK_FORMAT_R8G8B8A8_UNORM) ||
                               (normalFormat == VK_FORMAT_R8G8B8A8_USCALED) ||
                               (normalFormat == VK_FORMAT_R8G8B8A8_SNORM) ||
                               (normalFormat == VK_FORMAT_B8G8R8A8_UNORM);
    if (!bFloatNormals && !bByte4Normals) {
      Logger::warn(str::format("[GameCapturer] Skipping normals for mesh ", pMesh->lssData.meshName,
                               " - unsupported normal buffer format ", normalFormat,
                               ". The mesh is captured without authored normals."));
      return;
    }

    AssetExporter::BufferCallback captureMeshNormalsAsync = [ctx, numVertices, inputNormalBuffer, currentFrameNum, pMesh,
                                                             normalFormat, bFloatNormals](Rc<DxvkBuffer> norBuf) {
      // Prep helper vars
      const size_t strideBytes = inputNormalBuffer.stride();
      const DxvkBufferSlice normalBuffer(norBuf, 0, norBuf->info().size );
      // Ensure no reads are out of bounds
      const size_t elementSize = bFloatNormals ? sizeof(pxr::GfVec3f) : 4 * sizeof(uint8_t);
      assert(((size_t) (numVertices - 1) * strideBytes + elementSize) <=
            (normalBuffer.length() - inputNormalBuffer.offsetFromSlice()));
      // Get copied-to-CPU GPU buffer
      const uint8_t* pVkNormalBuf = (const uint8_t*) normalBuffer.mapPtr((size_t)inputNormalBuffer.offsetFromSlice());
      assert(pVkNormalBuf);
      const bool bSwapRB = (normalFormat == VK_FORMAT_B8G8R8A8_UNORM);
      const bool bSnorm = (normalFormat == VK_FORMAT_R8G8B8A8_SNORM);
      // Copy GPU buffer to local VtArray
      pxr::VtArray<pxr::GfVec3f> normals;
      normals.reserve(numVertices);
      for (size_t idx = 0; idx < numVertices; ++idx) {
        const uint8_t* pElement = pVkNormalBuf + idx * strideBytes;
        if (bFloatNormals) {
          normals.push_back(pxr::GfVec3f(reinterpret_cast<const float*>(pElement)));
        } else {
          // UE3 FPackedNormal decode: n = byte / 127.5 - 1 (SNORM variants store int8 / 127)
          float n[3];
          for (uint32_t c = 0; c < 3; c++) {
            const uint32_t src = bSwapRB ? 2 - c : c;
            n[c] = bSnorm
              ? std::max(static_cast<int8_t>(pElement[src]) / 127.f, -1.f)
              : pElement[src] / 127.5f - 1.f;
          }
          normals.push_back(pxr::GfVec3f(n[0], n[1], n[2]));
        }
      }
      assert(normals.size() > 0);
      // Create comparison function that returns float
      static auto normalsDifferentEnough = [](const pxr::GfVec3f& a, const pxr::GfVec3f& b) {
        const static float captureMeshNormalDelta = RtxOptions::captureMeshNormalDelta();
        const static float captureMeshNormalDeltaSq = captureMeshNormalDelta * captureMeshNormalDelta;
        return (a - b).GetLengthSq() > captureMeshNormalDeltaSq;
      };
      // Cache buffer iff new buffer differs from previous buffer
      evalNewBufferAndCache(pMesh, pMesh->lssData.buffers.normalBufs, normals, currentFrameNum, normalsDifferentEnough);
    };
    pMesh->meshSync.numOutstandingInc();
    m_exporter.copyBufferFromGPU(ctx, inputNormalBuffer, captureMeshNormalsAsync);
  }

  template<typename T>
  static void getIndicesFromVK(const size_t numIndices, const DxvkBufferSlice& indexBuffer, pxr::VtArray<int>& indices) {
    // Ensure no reads are out of bounds
    assert((size_t) numIndices * sizeof(T) <= indexBuffer.length());

    // Get copied-to-CPU GPU buffer
    const T* pVkIndexBuf = (T*) indexBuffer.mapPtr(0);
    assert(pVkIndexBuf);
    for (size_t idx = 0; idx < numIndices; ++idx) {
      indices.push_back(pVkIndexBuf[idx]);
    }
  }

  void GameCapturer::captureMeshIndices(const Rc<DxvkContext> ctx,
                                        const RaytraceGeometry& geomData,
                                        const float currentFrameNum,
                                        const lss::Camera& capCam,
                                        std::shared_ptr<Mesh> pMesh) {

    AssetExporter::BufferCallback captureMeshIndicesAsync = [ctx, geomData, currentFrameNum, pMesh, capCam, this](Rc<DxvkBuffer> idxBuf) {
      const size_t numIndices = geomData.indexCount;
      const DxvkBufferSlice indexBuffer(idxBuf, 0, idxBuf->info().size);
      // Copy GPU buffer to local VtArray
      pxr::VtArray<int> indices;
      indices.reserve(numIndices);

      switch (geomData.indexBuffer.indexType()) {
      case VK_INDEX_TYPE_UINT16:
        getIndicesFromVK<uint16_t>(numIndices, indexBuffer, indices);
        break;
      case VK_INDEX_TYPE_UINT32:
        getIndicesFromVK<uint32_t>(numIndices, indexBuffer, indices);
        break;
      default:
        assert(0);
      }
      assert(indices.size() > 0);

      // Need to change winding order in 3 situations:
      // 1. The mesh is LHS
      // 2. View and Projection transformation have different handedness (because we need to add a mirror transformation in this case)
      // 3. We need to flip meshes in world space to correct upside down
      // However, swap twice is the same as original order. So, we do XOR here make sure we only swap the winding order when 1 or 3 (odd number) of these 3 situations happen.
      const bool isChangingHandedness = (capCam.proj.bInv ^ (pMesh->lssData.isLhs ^ capCam.isLHS()));
      if (isChangingHandedness){
        for (uint32_t i = 0; i < numIndices; i+=3) {
          std::swap(indices[i], indices[i + 2]);
        }
      }

      // Create comparison function that returns float
      static auto differentIndices = [](const int a, const int b) {
        return a != b;
      };
      // Cache buffer iff new buffer differs from previous buffer
      evalNewBufferAndCache(pMesh, pMesh->lssData.buffers.idxBufs, indices, currentFrameNum, differentIndices);
    };
    pMesh->meshSync.numOutstandingInc();
    m_exporter.copyBufferFromGPU(ctx, geomData.indexBuffer, captureMeshIndicesAsync);
  }

  void GameCapturer::captureMeshTexCoords(const Rc<DxvkContext> ctx,
                                          const RaytraceGeometry& geomData,
                                          const Matrix4& textureTransform,
                                          const float currentFrameNum,
                                          std::shared_ptr<Mesh> pMesh) {

    // Only float32 texcoords can be read as float*; the interleaver normally converts the others. This must
    // skip before numOutstandingInc, or the capture waits forever on a callback that never runs.
    const VkFormat texFmt = geomData.texcoordBuffer.vertexFormat();
    if (texFmt != VK_FORMAT_R32G32_SFLOAT && texFmt != VK_FORMAT_R32G32B32_SFLOAT && texFmt != VK_FORMAT_R32G32B32A32_SFLOAT) {
      Logger::err(str::format("[GameCapturer] Skipping texcoord capture for unsupported format: ", texFmt));
      return;
    }

    AssetExporter::BufferCallback captureMeshTexCoordsAsync = [ctx, geomData, textureTransform, currentFrameNum, pMesh](Rc<DxvkBuffer> texBuf) {
      // Prep helper vars
      const size_t numVertices = geomData.vertexCount;
      constexpr size_t texcoordSubElementSize = sizeof(float);
      const size_t texcoordStride = geomData.texcoordBuffer.stride() / texcoordSubElementSize;
      const DxvkBufferSlice texcoordBuffer(texBuf, 0, texBuf->info().size);
      // Ensure no reads are out of bounds
      assert(((size_t) (numVertices - 1) * (size_t) geomData.texcoordBuffer.stride() + sizeof(pxr::GfVec2f)) <=
             (texcoordBuffer.length() - geomData.texcoordBuffer.offsetFromSlice()));
      // Get copied-to-CPU GPU buffer
      const float* pVkTexcoordsBuf = (float*) texcoordBuffer.mapPtr((size_t) geomData.texcoordBuffer.offsetFromSlice());
      assert(pVkTexcoordsBuf);
      // The RT shaders apply surface.textureTransform (material tiling/panning) at hit time;
      // captured USD has no equivalent, so bake it into the exported texcoords. Meshes shared
      // by instances with differing transforms keep the first captured instance's transform.
      const bool hasNonIdentityTextureTransform = textureTransform != Matrix4();
      // Copy GPU buffer to local VtArray
      pxr::VtArray<pxr::GfVec2f> texcoords;
      texcoords.reserve(numVertices);
      for (size_t idx = 0; idx < numVertices; ++idx) {
        float u = pVkTexcoordsBuf[idx * texcoordStride];
        float v = pVkTexcoordsBuf[idx * texcoordStride + 1];
        if (hasNonIdentityTextureTransform) {
          // applied before the USD V-flip, matching surface_interaction.slangh
          const Vector4 transformed = textureTransform * Vector4(u, v, 0.0f, 1.0f);
          u = transformed.x;
          v = transformed.y;
        }
        texcoords.push_back(pxr::GfVec2f(u, 1.0f - v));
      }
      assert(texcoords.size() > 0);
      // Create comparison function that returns float
      static auto differentIndices = [](const pxr::GfVec2f& a, const pxr::GfVec2f& b) {
        const static float captureMeshTexcoordDelta = RtxOptions::captureMeshTexcoordDelta();
        const static float captureMeshTexcoordDeltaSq = captureMeshTexcoordDelta * captureMeshTexcoordDelta;
        return (a - b).GetLengthSq() > captureMeshTexcoordDeltaSq;
      };
      // Cache buffer iff new buffer differs from previous buffer
      evalNewBufferAndCache(pMesh, pMesh->lssData.buffers.texcoordBufs, texcoords, currentFrameNum, differentIndices);
    };
    pMesh->meshSync.numOutstandingInc();
    m_exporter.copyBufferFromGPU(ctx, geomData.texcoordBuffer, captureMeshTexCoordsAsync);
  }

  void GameCapturer::captureMeshColor(const Rc<DxvkContext> ctx,
                                      const RaytraceGeometry& geomData,
                                      const float currentFrameNum,
                                      std::shared_ptr<Mesh> pMesh) {

    // D3DCOLOR streams arrive as B8G8R8A8; UE3 UBYTE4N color streams as R8G8B8A8.
    const VkFormat colorFormat = geomData.color0Buffer.vertexFormat();
    if (colorFormat != VK_FORMAT_B8G8R8A8_UNORM && colorFormat != VK_FORMAT_R8G8B8A8_UNORM) {
      Logger::warn(str::format("[GameCapturer] Skipping vertex color capture for mesh ", pMesh->lssData.meshName,
                               " - unsupported color buffer format ", colorFormat, "."));
      return;
    }

    AssetExporter::BufferCallback captureMeshColorAsync = [ctx, geomData, currentFrameNum, pMesh, colorFormat](Rc<DxvkBuffer> colBuf) {
      // Prep helper vars
      const size_t numVertices = geomData.vertexCount;
      constexpr size_t colorSubElementSize = sizeof(uint8_t);
      const size_t colorStride = geomData.color0Buffer.stride() / colorSubElementSize;
      const DxvkBufferSlice colorBuffer(colBuf, 0, colBuf->info().size);
      // Ensure no reads are out of bounds
      assert(((size_t) (numVertices - 1) * (size_t) geomData.color0Buffer.stride() + sizeof(uint8_t) * 3) <=
             (colorBuffer.length() - geomData.color0Buffer.offsetFromSlice()));
      // Get copied-to-CPU GPU buffer
      const uint8_t* pVkColorBuf = (uint8_t*) colorBuffer.mapPtr((size_t) geomData.color0Buffer.offsetFromSlice());
      assert(pVkColorBuf);
      const uint32_t redOffset = (colorFormat == VK_FORMAT_B8G8R8A8_UNORM) ? 2u : 0u;
      const uint32_t blueOffset = 2u - redOffset;
      // Copy GPU buffer to local VtArray
      pxr::VtArray<pxr::GfVec4f> colors;
      colors.reserve(numVertices);
      for (size_t idx = 0; idx < numVertices; ++idx) {
        colors.push_back(pxr::GfVec4f((float) pVkColorBuf[idx * colorStride + redOffset] / 255.f,
                                      (float) pVkColorBuf[idx * colorStride + 1] / 255.f,
                                      (float) pVkColorBuf[idx * colorStride + blueOffset] / 255.f,
                                      (float) pVkColorBuf[idx * colorStride + 3] / 255.f));
      }
      assert(colors.size() > 0);
      // Create comparison function that returns float
      static auto colorsDifferentEnough = [](const pxr::GfVec4f& a, const pxr::GfVec4f& b) {
        const static float captureMeshColorDelta = RtxOptions::captureMeshColorDelta();
        const static float captureMeshColorDeltaSq = captureMeshColorDelta * captureMeshColorDelta;
        return (a - b).GetLengthSq() > captureMeshColorDeltaSq;
      };
      // Cache buffer iff new buffer differs from previous buffer
      evalNewBufferAndCache(pMesh, pMesh->lssData.buffers.colorBufs, colors, currentFrameNum, colorsDifferentEnough);
    };
    pMesh->meshSync.numOutstandingInc();
    m_exporter.copyBufferFromGPU(ctx, geomData.color0Buffer, captureMeshColorAsync);
  }

  void GameCapturer::captureMeshBlending(const Rc<DxvkContext> ctx,
                                         const RasterGeometry& geomData,
                                         const float currentFrameNum,
                                         std::shared_ptr<Mesh> pMesh) {
    const size_t bonesPerVertex = pMesh->lssData.bonesPerVertex;
    const VkFormat weightFormat = geomData.blendWeightBuffer.vertexFormat();
    // Fixed-function style streams store bonesPerVertex-1 float weights (the last weight is
    // derived); UE3 GPU-skinned meshes store all weights as normalized bytes (UBYTE4N).
    const bool bFloatWeights = (weightFormat == VK_FORMAT_R32_SFLOAT) ||
                               (weightFormat == VK_FORMAT_R32G32_SFLOAT) ||
                               (weightFormat == VK_FORMAT_R32G32B32_SFLOAT);
    const bool bByte4Weights = (weightFormat == VK_FORMAT_R8G8B8A8_UNORM) ||
                               (weightFormat == VK_FORMAT_B8G8R8A8_UNORM);
    if ((!bFloatWeights && !bByte4Weights) || (bByte4Weights && bonesPerVertex > 4)) {
      Logger::warn(str::format("[GameCapturer] Skipping blend weights/indices for mesh ", pMesh->lssData.meshName,
                               " - unsupported blend weight buffer format ", weightFormat,
                               " (", bonesPerVertex, " bones per vertex)."));
      return;
    }

    const VkFormat indicesFormat = geomData.blendIndicesBuffer.defined()
      ? geomData.blendIndicesBuffer.vertexFormat()
      : VK_FORMAT_UNDEFINED;
    const bool bCaptureIndices = geomData.blendIndicesBuffer.defined() &&
                                 (indicesFormat == VK_FORMAT_R8G8B8A8_USCALED ||
                                  indicesFormat == VK_FORMAT_R8G8B8A8_UINT);
    if (geomData.blendIndicesBuffer.defined() && !bCaptureIndices) {
      Logger::warn(str::format("[GameCapturer] Skipping blend indices for mesh ", pMesh->lssData.meshName,
                               " - unsupported blend indices buffer format ", indicesFormat, "."));
    }

    AssetExporter::BufferCallback captureMeshBlendWeightsAsync = [ctx, geomData, currentFrameNum, pMesh,
                                                                  bonesPerVertex, bFloatWeights, weightFormat](Rc<DxvkBuffer> inBuf) {
      // Prep helper vars
      const size_t numVertices = geomData.vertexCount;
      const size_t strideBytes = geomData.blendWeightBuffer.stride();
      const DxvkBufferSlice bufferSlice(inBuf, 0, inBuf->info().size);
      // Ensure no reads are out of bounds
      const size_t elementSize = bFloatWeights ? sizeof(float) * bonesPerVertex : 4 * sizeof(uint8_t);
      assert(((size_t) (numVertices - 1) * strideBytes + elementSize) <=
             (bufferSlice.length() - geomData.blendWeightBuffer.offsetFromSlice()));
      // Get copied-to-CPU GPU buffer
      const uint8_t* pVkBwBuf = (const uint8_t*) bufferSlice.mapPtr((size_t) geomData.blendWeightBuffer.offsetFromSlice());
      assert(pVkBwBuf);
      const bool bSwapRB = (weightFormat == VK_FORMAT_B8G8R8A8_UNORM);
      // Copy GPU buffer to local VtArray
      pxr::VtArray<float> targetBuffer;
      targetBuffer.reserve(numVertices * bonesPerVertex);
      for (size_t idx = 0; idx < numVertices; ++idx) {
        const uint8_t* pElement = pVkBwBuf + idx * strideBytes;
        if (bFloatWeights) {
          const float* pWeights = reinterpret_cast<const float*>(pElement);
          float lastWeight = 1.0;
          for (size_t bone_idx = 0; bone_idx < bonesPerVertex - 1; ++bone_idx) {
            float thisWeight = pWeights[bone_idx];
            lastWeight -= thisWeight;
            targetBuffer.push_back(thisWeight);
          }
          // D3D9 only stores bonesPerVertex - 1 weights. The last weight is 1 minus the other weights.
          targetBuffer.push_back(lastWeight);
        } else {
          for (size_t bone_idx = 0; bone_idx < bonesPerVertex; ++bone_idx) {
            const size_t src = bSwapRB && bone_idx < 3 ? 2 - bone_idx : bone_idx;
            targetBuffer.push_back(pElement[src] / 255.f);
          }
        }
      }
      assert(targetBuffer.size() > 0);
      // Create comparison function that returns float
      static auto weightsDifferentEnough = [](const float& a, const float& b) {
        const static float delta = RtxOptions::captureMeshBlendWeightDelta();
        return std::abs(a - b) > delta;
      };
      // Cache buffer iff new buffer differs from previous buffer
      evalNewBufferAndCache(pMesh, pMesh->lssData.buffers.blendWeightBufs, targetBuffer, currentFrameNum, weightsDifferentEnough);
    };
    AssetExporter::BufferCallback captureMeshBlendIndicesAsync = [ctx, geomData, currentFrameNum, pMesh, bonesPerVertex](Rc<DxvkBuffer> inBuf) {
      // Prep helper vars
      const size_t numVertices = geomData.vertexCount;
      const size_t stride = geomData.blendIndicesBuffer.stride() / sizeof(uint8_t);
      const DxvkBufferSlice bufferSlice(inBuf, 0, inBuf->info().size);
      // Ensure no reads are out of bounds
      assert(((size_t) (numVertices - 1) * (size_t) geomData.blendIndicesBuffer.stride() + sizeof(uint8_t) * bonesPerVertex) <=
             (bufferSlice.length() - geomData.blendIndicesBuffer.offsetFromSlice()));
      // Get copied-to-CPU GPU buffer
      const uint8_t* VkBuf = (uint8_t*) bufferSlice.mapPtr((size_t) geomData.blendIndicesBuffer.offsetFromSlice());
      assert(VkBuf);
      // Copy GPU buffer to local VtArray
      pxr::VtArray<int> targetBuffer;
      targetBuffer.reserve(numVertices * bonesPerVertex);
      for (size_t idx = 0; idx < numVertices; ++idx) {
        for (size_t bone_idx = 0; bone_idx < bonesPerVertex; ++bone_idx) {
          targetBuffer.push_back(VkBuf[idx * stride + bone_idx]);
        }
      }
      assert(targetBuffer.size() > 0);
      // Create comparison function that returns float
      static auto weightsDifferentEnough = [](const int& a, const int& b) {
        return a != b;
      };
      // Cache buffer iff new buffer differs from previous buffer
      evalNewBufferAndCache(pMesh, pMesh->lssData.buffers.blendIndicesBufs, targetBuffer, currentFrameNum, weightsDifferentEnough);
    };
    pMesh->meshSync.numOutstandingInc();
    m_exporter.copyBufferFromGPU(ctx, geomData.blendWeightBuffer, captureMeshBlendWeightsAsync);
    if (bCaptureIndices) {
      pMesh->meshSync.numOutstandingInc();
      m_exporter.copyBufferFromGPU(ctx, geomData.blendIndicesBuffer, captureMeshBlendIndicesAsync);
    }
  }

  template <typename T, typename CompareTReturnBool>
  static void GameCapturer::evalNewBufferAndCache(std::shared_ptr<Mesh> pMesh,
                                                  std::map<float, pxr::VtArray<T>>& bufferCache,
                                                  pxr::VtArray<T>& newBuffer,
                                                  const float currentFrameNum,
                                                  CompareTReturnBool compareT) {
    std::lock_guard lock(pMesh->meshSync.mutex);
    // Discover whether the new buffer is worth cacheing
    bool bSufficientlyDifferent = false;
    if (bufferCache.size() > 0) {
      const auto& prevBuf = (--bufferCache.cend())->second;
      assert(newBuffer.size() == prevBuf.size());
      for (size_t idx = 0; idx < newBuffer.size(); ++idx) {
        const T& newVal = newBuffer[idx];
        const T& prevVal = prevBuf[idx];
        bSufficientlyDifferent = compareT(newVal, prevVal);
        if (bSufficientlyDifferent) {
          // Early out as soon as we've found enough of a difference
          break;
        }
      }
    } else {
      bSufficientlyDifferent = true;
    }
    // Cache VtArray if there is a large enough delta
    if (bSufficientlyDifferent) {
      bufferCache[currentFrameNum] = std::move(newBuffer);
    }
    pMesh->meshSync.numOutstanding--;
    pMesh->meshSync.cond.notify_all();
  }

  void GameCapturer::exportUsd(const Rc<DxvkContext> ctx) {
    assert(m_state.has<State::BeginExport>());
    assert(!m_state.has<State::PreppingExport>());
    assert(!m_state.has<State::Exporting>());
    static auto exportThreadTask = [this](const Rc<DxvkContext> ctx,
                                          std::unique_ptr<Capture> pCap,
                                          State* pState,
                                          CompletedCapture* complete,
                                          const float framesPerSecond) {
      Capture& cap = *pCap;
      const auto numTexExportsInProgress = m_exporter.getNumExportsInFlights();
      constexpr float kTimePerTexExport = 0.0050f; // Liberally decided by inspection, derived from timed out tests
      const float texExportTimeout = numTexExportsInProgress * kTimePerTexExport;
      m_exporter.waitForAllExportsToComplete(texExportTimeout);
      assert(pState->has<State::PreppingExport>());
      const auto exportPrep = prepExport(cap, framesPerSecond);
      pState->set<State::PreppingExport, false>();
      pState->set<State::Exporting, true>();

      Logger::info("[GameCapturer][" + cap.idStr + "] Begin USD export");
      const bool exportOk = lss::GameExporter::exportUsd(exportPrep);
      Logger::info("[GameCapturer][" + cap.idStr + "] End USD export");

      if (!exportOk) {
        complete->stageName = cap.instance.stageName;
        complete->stagePath = cap.instance.stagePath;
        pState->set<State::Exporting, false>();
        pState->set<State::Failed, true>();
        return;
      }

      // Necessary step for being able to properly diff and check for regressions
      const auto flattenCaptureEnvStr = env::getEnvVar("DXVK_CAPTURE_FLATTEN");
      if (!flattenCaptureEnvStr.empty()) {
        flattenExport(exportPrep);
      }

      complete->stageName = cap.instance.stageName;
      complete->stagePath = cap.instance.stagePath;
      pState->set<State::Exporting, false>();
      pState->set<State::Complete, true>();
    };

    m_state.set<State::PreppingExport, true>();
    m_state.set<State::BeginExport, false>();
    std::thread(exportThreadTask,
                ctx,
                std::move(m_pCap),
                &m_state,
                &m_completeCapture,
                static_cast<float>(m_options.fps)).detach();
  }

  lss::Export GameCapturer::prepExport(const Capture& cap,
                                             const float framesPerSecond) {
    lss::Export exportPrep;
    prepExportMetaData(cap, framesPerSecond, exportPrep);
    prepExportMaterials(cap, exportPrep);
    prepExportMeshes(cap, exportPrep);
    if (exportPrep.bExportInstanceStage) {
      prepExportInstances(cap, exportPrep);
      prepExportLights(cap, exportPrep);
      exportPrep.camera = cap.camera;
    }
    // Prep global transform
    exportPrep.globalXform = pxr::GfMatrix4d{1.0};
    const bool bInvX = (!exportPrep.camera.view.bInv) && (exportPrep.camera.proj.bInv || exportPrep.camera.isLHS());
    const bool bInvY = (!exportPrep.camera.view.bInv) && exportPrep.camera.proj.bInv;
    const pxr::GfVec3d scale{ bInvX ? -1.0 : 1.0, bInvY ? -1.0 : 1.0, 1.0 };
    exportPrep.globalXform.SetScale(scale);
    if(exportPrep.meta.bCorrectBakedTransforms) {
      exportPrep.globalXform.SetTranslateOnly(-exportPrep.stageOrigin);
    }
    return exportPrep;
  }

  void GameCapturer::prepExportMetaData(const Capture& cap,
                                        const float framesPerSecond,
                                        lss::Export& exportPrep) {
    // Prep meta data
    exportPrep.meta.windowTitle = window::getWindowTitle(cap.hwnd);
    exportPrep.meta.exeName = env::getExeName();
    exportPrep.meta.iconPath = BASE_DIR + exportPrep.meta.exeName + "_icon.bmp";
    exportPrep.meta.geometryHashRule = RtxOptions::geometryAssetHashRuleString();
    exportPrep.meta.metersPerUnit = RtxOptions::sceneScale();
    exportPrep.meta.timeCodesPerSecond = framesPerSecond;
    exportPrep.meta.startTimeCode = 0.0;
    exportPrep.meta.endTimeCode = floor(static_cast<double>(cap.currentFrameNum));
    exportPrep.meta.numFramesCaptured = cap.numFramesCaptured;
    window::saveWindowIconToFile(exportPrep.meta.iconPath, cap.hwnd);
    exportPrep.meta.bReduceMeshBuffers = true;
    exportPrep.meta.isZUp = RtxOptions::zUp();
    if (s_captureRemixConfigs) {
      // Runs on the export thread; the lock keeps resolved values stable while they are serialized.
      std::lock_guard<std::mutex> lock(RtxOptionImpl::getUpdateMutex());
      const auto globalRtxOptions = RtxOptionImpl::getGlobalOptionMap();
      for (auto& pair : *globalRtxOptions) {
        exportPrep.meta.renderingSettingsDict[pair.second->getFullName()] = pair.second->getResolvedValueAsString();
      }
    }
    exportPrep.meta.bCorrectBakedTransforms = false;

    exportPrep.debugId = cap.idStr;
    exportPrep.baseExportPath = BASE_DIR;
    exportPrep.bExportInstanceStage = cap.bCaptureInstances;
    exportPrep.instanceStagePath = cap.instance.stagePath;
    exportPrep.bakedSkyProbePath = cap.bSkyProbeBaked ? (BASE_DIR + lss::commonDirName::texDir + getBakedSkyProbeName(cap.instance.stageName)) : "";
  }

  void GameCapturer::prepExportMaterials(const Capture& cap,
                                         lss::Export& exportPrep) {
    for (auto& [hash, material] : cap.materials) {
      exportPrep.materials[hash] = material.lssData;
    }
  }

  void GameCapturer::prepExportMeshes(const Capture& cap, lss::Export& exportPrep) {
    OriginCalc stageOriginCalc;
    for (auto& [hash, pMesh] : cap.meshes) {
      std::unique_lock lock(pMesh->meshSync.mutex);
      pMesh->meshSync.cond.wait(lock,
        [pNumOutstanding = &pMesh->meshSync.numOutstanding] { return *pNumOutstanding == 0; });
      if (pMesh->lssData.numIndices == 0 && pMesh->lssData.numVertices == 0) {
        continue;
      }
      if (cap.materials.count(pMesh->matHash) > 0) {
        pMesh->lssData.matId = pMesh->matHash;
      }
      if(correctBakedTransforms()) {
        pMesh->lssData.origin = pMesh->originCalc.calc();
        stageOriginCalc.compareAndSwap(pMesh->lssData.origin);
      }
      exportPrep.meshes[hash] = pMesh->lssData;
    }
    if(correctBakedTransforms()) {
      exportPrep.stageOrigin = stageOriginCalc.calc();
    }
  }

  void GameCapturer::prepExportInstances(const Capture& cap, lss::Export& exportPrep) {
    for (auto& [hash, instance] : cap.instances) {
      if (instance.meshHash == 0) {
        continue;
      }
      auto& exportInstance = exportPrep.instances[hash];
      exportInstance = instance.lssData;

      assert(cap.meshes.count(instance.meshHash) > 0);
      exportInstance.meshId = instance.meshHash;

      const auto pMesh = cap.meshes.at(instance.meshHash);
      if (cap.materials.count(pMesh->matHash) > 0) {
        exportInstance.matId = instance.matHash;
      }
      exportInstance.instanceName = pMesh->lssData.meshName + "_" + std::to_string(instance.meshInstNum);
    }
  }

  void GameCapturer::prepExportLights(const Capture& cap,
                                      lss::Export& exportPrep) {
    // sphere lights
    for (auto& [hash, sphereLight] : cap.sphereLights) {
      exportPrep.sphereLights.emplace(hash, sphereLight);
    }
    // distant lights
    for (auto& [hash, distantLight] : cap.distantLights) {
      exportPrep.distantLights.emplace(hash, distantLight);
    }
  }

  void GameCapturer::flattenExport(const lss::Export& exportPrep) {
    Logger::info("[GameCapturer][" + exportPrep.debugId + "] Flattening USD capture.");
    const auto pStage = pxr::UsdStage::Open(exportPrep.instanceStagePath);
    assert(pStage);
    const auto flattenedStagePath = buildStagePath("flattened.usd");
    const auto pFlattenedStage = pStage->Export(flattenedStagePath, true);
    assert(pFlattenedStage);
    Logger::info("[GameCapturer][" + exportPrep.debugId + "] USD capture flattened.");
  }

  std::string GameCapturer::getCaptureInstanceStageNameWithTimestamp() {

    const std::string& stageName = RtxOptions::captureInstanceStageName();
    const auto timestampPos = stageName.find(RtxOptions::captureTimestampReplacement());
    const auto usdExtPos =
      stageName.find(lss::ext::usd, stageName.length() - lss::ext::usda.length() - 1);
    std::string stageNameWithExt = stageName + ((usdExtPos == std::string::npos) ? lss::ext::usd : "");
    
    if (timestampPos == std::string::npos) {
      return stageNameWithExt;
    }
    
    const std::time_t curTime = std::time(nullptr);
    std::tm locTime;
    // The vanilla versions of localtime are not thread safe, see:
    // https://en.cppreference.com/w/cpp/chrono/c/localtime
    localtime_s(&locTime, &curTime);
    static constexpr size_t kTimeStrLen = 19; // length of YYYY-MM-DD_HH-MM-SS
    const auto putTime = std::put_time(&locTime, "%Y-%m-%d_%H-%M-%S");
    
    std::stringstream stageNameSS;
    stageNameSS << stageNameWithExt.substr(0, timestampPos);
    stageNameSS << putTime;
    stageNameSS << stageNameWithExt.substr(timestampPos + RtxOptions::captureTimestampReplacement().length());

    return stageNameSS.str();
  }
}
