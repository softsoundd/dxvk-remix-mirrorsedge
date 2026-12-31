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
#pragma once

#include "../dxvk_context.h"
#include "rtx_resources.h"
#include "rtx_asset_exporter.h"
#include "rtx_camera_manager.h"
#include "rtx_atmosphere.h"
#include "rtx_clouds.h"
#include "rtx/pass/nrd_args.h"

#include <array>
#include <cstdint>
#include <chrono>
#include <memory>
#include <array>
#include <optional>
#include "rtx_options.h"
#include "rtx_capture_termination_guard.h"

struct VolumeArgs;
struct RaytraceArgs;
struct remixapi_LightHandle_T;
using remixapi_LightHandle = remixapi_LightHandle_T*;

namespace dxvk {
  class DxvkContext;
  class AssetExporter;
  class SceneManager;
  class TerrainBaker;
  struct ExternalDrawState;
  struct LegacyMaterialData;
  struct Ue3CompositeBakeRequest;
  struct Ue3ToneMapCapture;
  struct PendingExternalSkyDraws;

  struct D3D9RtxVertexCaptureData;
  struct D3D9SharedPS;
  
  struct DrawParameters {
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    uint32_t instanceCount = 0;
    uint32_t firstIndex = 0;
    uint32_t vertexOffset = 0;
  };
  /** 
   * \brief RTX context
   * 
   * Tracks pipeline state and records command lists.
   * This is where the actual rendering commands are
   * recorded.
   */

  class RtxContext : public DxvkContext {

  public:
    
    RtxContext(const Rc<DxvkDevice>& device);
    ~RtxContext();

    float getGpuIdleTimeSinceLastCall();

    /**
      * \brief Reset screen resolution, and resize all screen
      *        buffers to specified resolution if required.
      * 
      * \param [in] upscaleExtent: New desired resolution.
      */
    void resetScreenResolution(const VkExtent3D& upscaleExtent);

    // Complete deferred NGX-dependent resolution setup before updating a scene camera.
    void prepareScreenResolution();

    /**
      * \brief Triggers the RTX renderer.  Writes to targetImage (if specified) 
      *        and the currently bound render target if not.
      *        Will flush the scene and perform other non rendering tasks.
      * 
      * \param [in] cachedReflexFrameId: The Reflex frame ID at the time of calling, cached so Reflex can have
      * consistent frame IDs throughout the dispatches of an application frame.
      * \param [in] targetImage: Image to store raytraced result in
      * \param [in] hdrCanvas: When set, stops before tone mapping and leaves the linear HDR image in this
      *        R16G16B16A16_SFLOAT image (outputRect's size) for overlays to draw into; finishInjectRTX
      *        completes the frame. See documentation/UE3Compatibility.md, "Deferred overlays".
      * \param [in] outputRect: Region of the target the raytraced image covers, and the size it is rendered at.
      *        An empty rect, or one outside the target, uses the whole target.
      */
    void injectRTX(std::uint64_t cachedReflexFrameId, Rc<DxvkImage> targetImage = nullptr, Rc<DxvkImage> hdrCanvas = nullptr,
                   const VkRect2D& outputRect = {});

    /**
      * \brief Completes an injectRTX call that was given an hdrCanvas. No-op when none is pending.
      */
    void finishInjectRTX();

    // outputRect is passed to the fallback injectRTX call.
    void endFrame(std::uint64_t cachedReflexFrameId, Rc<DxvkImage> targetImage = nullptr, bool callInjectRtx = true,
                  const VkRect2D& outputRect = {});

    void onPresent(Rc<DxvkImage> targetImage = nullptr);

    /**
      * \brief Set D3D9 specific constant buffers
      *
      * \param [in] vsFixedFunctionConstants: resource idx of the constant buffer for FF vertex shaders
      * \param [in] psFixedFunctionConstants: resource idx of the constant buffer for FF pixel shaders
      * \param [in] vertexCaptureCB: constant buffer for vertex capture
      */
    void setConstantBuffers(const uint32_t vsFixedFunctionConstants, const uint32_t psFixedFunctionConstants, Rc<DxvkBuffer> vertexCaptureCB);

    /**
      * \brief Adds a batch of lights to the scene context
      *
      * \param [in] pLights: array of light structures
      * \param [in] numLights: number of lights
      */
    void addLights(const D3DLIGHT9* pLights, const uint32_t numLights);

    /**
      * \brief Stores a capture of the game's UE3 TdToneMapping pass state
      *        (grade constants and baked colour curve texels) for the
      *        Mirror's Edge tonemapping mode. Called from the D3D9 layer
      *        via EmitCs when the skipped native tonemap draw is seen.
      *
      * \param [in] capture: captured tonemap state
      */
    void setUe3ToneMapCapture(const Ue3ToneMapCapture& capture);

    void clearRenderTarget(const Rc<DxvkImageView>& imageView, VkImageAspectFlags clearAspects, VkClearValue clearValue);
    void clearImageView(const Rc<DxvkImageView>& imageView, VkOffset3D offset, VkExtent3D extent, VkImageAspectFlags aspect, VkClearValue value);

    void commitGeometryToRT(const DrawParameters& params, DrawCallState& drawCallState, bool rasterParticle = false);
    void commitExternalGeometryToRT(std::unique_ptr<ExternalDrawState> state);
    void commitExternalLightToRT(remixapi_LightHandle handle);
    void queueExternalSkyDraw(ExternalDrawState&& state);
    void rasterizePendingExternalSkyDraws();
    void discardPendingExternalSkyDraws();

    static void blitImageHelper(Rc<DxvkContext> ctx, const Rc<DxvkImage>& srcImage, const Rc<DxvkImage>& dstImage, VkFilter filter);
    static void blitImageHelper(Rc<DxvkContext> ctx, const Rc<DxvkImage>& srcImage, const VkRect2D& srcRect,
                                const Rc<DxvkImage>& dstImage, const VkRect2D& dstRect, VkFilter filter);

    // Returns requestedRect when it is non-empty and lies within the image.
    // Returns the whole image otherwise.
    static VkRect2D resolveImageRect(const Rc<DxvkImage>& image, const VkRect2D& requestedRect);

    virtual void flushCommandList() override;

    SceneManager& getSceneManager();
    Resources& getResourceManager();
  
    static void triggerScreenshot() { s_triggerScreenshot = true; }

    void bindCommonRayTracingResources(const Resources::RaytracingOutput& rtOutput);

    void bindResourceView(const uint32_t slot, const Rc<DxvkImageView>& imageView, const Rc<DxvkBufferView>& bufferView);

    void getDenoiseArgs(NrdArgs& outPrimaryDirectNrdArgs, NrdArgs& outPrimaryIndirectNrdArgs, NrdArgs& outSecondaryNrdArgs);
    void updateRaytraceArgsConstantBuffer(Resources::RaytracingOutput& rtOutput, const VkExtent3D& downscaledExtent,
                                         const VkExtent3D& targetExtent, const AtmosphereArgs& atmosphereArgs);

    D3D9RtxVertexCaptureData& allocAndMapVertexCaptureConstantBuffer();
    D3D9FixedFunctionVS& allocAndMapFixedFunctionVSConstantBuffer();
    D3D9SharedPS& allocAndMapPSSharedStateConstantBuffer();

    static bool checkIsShaderExecutionReorderingSupported(DxvkDevice& device);

    const DxvkScInfo& getSpecConstantsInfo(VkPipelineBindPoint pipeline) const;
    void setSpecConstantsInfo(VkPipelineBindPoint pipeline, const DxvkScInfo& newSpecConstantInfo);

    bool useRayReconstruction() const;
    Rc<DxvkImageView> acquireSkyMatteRenderTargetView();
    const std::array<Rc<DxvkImageView>, 6>& acquireSkyProbeRenderTargetViews();

    /** Aerial perspective volume view, or nullptr when Physical Atmosphere is not active. */
    Rc<DxvkImageView> getAerialPerspectiveLutView() const;

    /** 1x1 sky-view LUT hemisphere mean, or nullptr before atmosphere init. */
    Rc<DxvkImageView> getSkyHemisphereMeanView() const;

    /** Atmosphere transmittance / multiscattering / aerosol phase / sky-view LUTs, or nullptr before atmosphere init. */
    Rc<DxvkImageView> getAtmosphereTransmittanceLutView() const;
    Rc<DxvkImageView> getAtmosphereMultiscatteringLutView() const;
    Rc<DxvkImageView> getAtmosphereAerosolPhaseLutView() const;
    Rc<DxvkImageView> getAtmosphereSkyViewLutView() const;
    /** Sky background for ray misses, including cloud shadows in the air when enabled. */
    Rc<DxvkImageView> getSkyBackgroundView() const;

    /** Returns the atmosphere object.
     *  Returns nullptr before Physical Atmosphere has been created. */
    RtxAtmosphere* getAtmosphere() const { return m_atmosphere.get(); }

    RtxClouds& getClouds() const { return *m_clouds; }

    // Lays the material's composite bake (rtx.ue3CompositeMaterialTextures) out over the repeats a capture bakes its
    // mask in over, as the albedo with the mask blended in or as the emission repeated to line up with it.
    // Returns null when the bake has no mask a capture can bake in, or no emission to repeat.
    Rc<DxvkImage> flattenUe3CompositeForCapture(const LegacyMaterialData& material, bool emission);

#ifdef REMIX_DEVELOPMENT
    /** When crash hotkeys are armed, checks if CPU or GPU crash hotkey was pressed; returns true if injectRTX should return immediately (e.g. after GPU crash). */
    bool handleCrashHotkeys();

    // Note: Cache image views for all resources that used by current frame, so we can do query for resource aliasing at the end of frame.
    //       This is automatically called when binding resources for passes, RtxContext::bindCommonRayTracingResources
    //       When we are not using the binding function in the passes such as DLSSRR, we need to manually cache the image views. Please reference the cache logic in DxvkRayReconstruction::dispatch
    void cacheResourceAliasingImageView(const Rc<DxvkImageView>& imageView);
#endif

    inline void setFramePassStage(const RtxFramePassStage currentFramePassStage) {
#ifdef REMIX_DEVELOPMENT
      m_currentPassStage = currentFramePassStage;
#endif
    }

  protected:
    virtual void updateComputeShaderResources() override;
    virtual void updateRaytracingShaderResources() override;

  private:
    // This enum is for internal use only.
    // There is a mode called UpscalerType in RtxOptions, but it doesn't contain DLSS-RR because RR is considered as a special mode of DLSS.
    enum class InternalUpscaler {
      None = 0,
      DLSS,
      NIS,
      TAAU,
      XeSS,
      DLSS_RR,
    };

    void reportCpuSimdSupport();

    void takeScreenshot(std::string imageName, Rc<DxvkImage> image);

    void checkOpacityMicromapSupport();
    void checkShaderExecutionReorderingSupport();
    void checkIndirectLightingSupport();

    VkExtent3D setDownscaleExtent(const VkExtent3D& upscaleExtent);

    void onInjectRtxFrameBegin(const VkExtent3D& downscaledExtent, const VkExtent3D& upscaledExtent);
    void onInjectRtxFrameEnd(bool raytracedThisFrame);

    void injectFrame(std::uint64_t cachedReflexFrameId, Rc<DxvkImage> targetImage, const VkRect2D& requestedOutputRect);
    // Tone mapping through the blit to the game target, on the finished linear HDR image
    void outputFrame(Resources::RaytracingOutput& rtOutput, const Rc<DxvkImage>& targetImage, const VkRect2D& outputRect,
                     bool updateAutoExposure, bool captureScreenImage, bool captureDebugImage);
    void stageHdrCanvas(Resources::RaytracingOutput& rtOutput, const Rc<DxvkImage>& targetImage, const VkRect2D& outputRect,
                        bool updateAutoExposure, bool captureScreenImage, bool captureDebugImage);
    void completeInjection(bool raytracedThisFrame, float gpuIdleTimeMilliseconds);

    void dispatchVolumetrics(const Resources::RaytracingOutput& rtOutput);
    void dispatchIntegrate(const Resources::RaytracingOutput& rtOutput);
    void dispatchPathTracing(const Resources::RaytracingOutput& rtOutput);
    void dispatchDemodulate(const Resources::RaytracingOutput& rtOutput);
    void dispatchNeeCache(const Resources::RaytracingOutput& rtOutput);
    enum class ParticlePass { Tagged, Picking, Dust };
    void dispatchRasterParticles(const Resources::RaytracingOutput& rtOutput, ParticlePass pass);
    void dispatchDLSS(const Resources::RaytracingOutput& rtOutput);
    void dispatchRayReconstruction(const Resources::RaytracingOutput& rtOutput);
    void dispatchDenoise(const Resources::RaytracingOutput& rtOutput);
    void dispatchComposite(const Resources::RaytracingOutput& rtOutput);
    void dispatchReplaceCompositeWithDebugView(const Resources::RaytracingOutput& rtOutput);
    void dispatchNIS(const Resources::RaytracingOutput& rtOutput);
    void dispatchXeSS(const Resources::RaytracingOutput& rtOutput);
    void dispatchTemporalAA(const Resources::RaytracingOutput& rtOutput);
    bool dispatchDlssNR(const Resources::RaytracingOutput& rtOutput);
    // allowDither: nothing runs between tone mapping and the final dither, so a tonemapper may apply it.
    void dispatchToneMapping(const Resources::RaytracingOutput& rtOutput, bool updateAutoExposure, bool allowDither);
    void dispatchSunProbe(const Resources::RaytracingOutput& rtOutput);
    void dispatchBloom(const Resources::RaytracingOutput& rtOutput);
    bool dispatchPostFxMotionBlur(Resources::RaytracingOutput& rtOutput, bool leaveInIntermediate);
    bool dispatchLensFlare(const Resources::RaytracingOutput& rtOutput, bool readIntermediate);
    void dispatchPostFxLensEffects(Resources::RaytracingOutput& rtOutput);
    void dispatchSRGBDither(const Resources::RaytracingOutput& rtOutput, bool performSRGBConversion);
    void dispatchDebugView(Rc<DxvkImage>& srcImage, const Resources::RaytracingOutput& rtOutput, bool captureScreenImage);
    // targetOffset is where the raytraced image starts in the target, which picking requests are relative to.
    void dispatchObjectPicking(Resources::RaytracingOutput& rtOutput, const VkExtent3D& srcExtent, const VkExtent3D& targetExtent,
                               const VkOffset2D& targetOffset);
    // Keeps the first-hit surface-index image alive while a request waits for it, and reads it back.
    void dispatchFirstHitSurfaceIndexReadback(Resources::RaytracingOutput& rtOutput, const VkExtent3D& srcExtent);
    void dispatchDLFG();
    void updateMetrics(const float gpuIdleTimeMilliseconds, const bool raytracedThisFrame);
    void rasterizeToSkyMatte(const DrawParameters& params, const DrawCallState& drawCallState);
    void initSkyProbe();
    void createSkyProbePlaneViews(const Rc<DxvkImage>& image, VkFormat format, std::array<Rc<DxvkImageView>, 6>& planes);
    void prepareApiSkyTargets();
    void rasterizeToSkyProbe(const DrawParameters& params, const DrawCallState& drawCallState);
    void rasterizeSky(const DrawParameters& params, const DrawCallState& drawCallState);
    enum class TryHandleSkyResult {
      Default,
      SkipSubmit,
    };
    TryHandleSkyResult tryHandleSky(const DrawParameters* originalParams, DrawCallState* originalDrawCallState /* can be std::move-d */);

    void bakeTerrain(const DrawParameters& params, DrawCallState& drawCallState, const MaterialData** outOverrideMaterialData);

    // Binds the draw's composite bake (rtx.ue3CompositeMaterialTextures), and bakes it first from the draw's
    // own state when it has none.
    void bakeUe3Composite(DrawCallState& drawCallState);
    // `inPlace` re-renders a live bake into the textures its surface already reads.
    bool bakeUe3CompositeNow(const Ue3CompositeBakeRequest& request, bool inPlace);

    InternalUpscaler getCurrentFrameUpscaler();

    InternalUpscaler m_currentUpscaler = InternalUpscaler::None;
    InternalUpscaler m_previousUpscaler = InternalUpscaler::None;

    uint32_t m_frameLastInjected = kInvalidFrameIndex;
    uint32_t m_firstRaytracedFrameId = kInvalidFrameIndex;
    uint32_t m_lastMetricsFrameId = kInvalidFrameIndex;
    float m_metricsGpuIdleTimeMs = 0.0f;
    bool m_captureStateForRTX = true;

    Rc<DxvkImage> m_skyProbeImage;
    std::array<Rc<DxvkImageView>, 6> m_skyProbeCubePlanes;
    VkFormat m_skyColorFormat = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    VkFormat m_skyRtColorFormat = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    VkClearValue m_skyClearValue;
    bool m_skyClearDirty = false;
    Rc<DxvkImage> m_apiSkyProbeImage;
    std::array<Rc<DxvkImageView>, 6> m_apiSkyProbeCubePlanes;
    uint32_t m_apiSkyFrame = kInvalidFrameIndex;
    std::unique_ptr<PendingExternalSkyDraws> m_pendingExternalSkyDraws;
    SkyMode m_lastSkyMode = SkyMode::SkyboxRasterization;

    std::unique_ptr<RtxAtmosphere> m_atmosphere;
    std::unique_ptr<RtxClouds> m_clouds;

    bool shouldUseDLSS() const;
    bool shouldUseRayReconstruction() const;
    bool shouldUseNIS() const;
    bool shouldUseTAA() const;
    bool shouldUseXeSS() const;
    bool shouldUseUpscaler() const { return shouldUseDLSS() || shouldUseNIS() || shouldUseTAA() || shouldUseXeSS(); }

    inline static bool s_triggerScreenshot = false;
    inline static const bool s_capturePrePresentTestScreenshot = env::getEnvVar("RTX_TAKE_PRE_PRESENT_SCREENSHOT_FRAME") != "";

    bool m_rayTracingSupported;
    bool m_dlssSupported;
    std::optional<VkExtent3D> m_pendingScreenResolution;
    bool m_submitContainsInjectRtx = false;
    uint64_t m_cachedReflexFrameId = 0;

    // True when the Mirror's Edge (UE3) tonemapper ran this frame: its output
    // is already display-encoded (gamma + colour curves), so the final
    // srgb_dither pass must skip its linear -> sRGB conversion.
    bool m_ue3DisplayTransformApplied = false;
    // True when that tonemapper also applied the final dither, leaving srgb_dither nothing to do.
    bool m_ue3DitherApplied = false;

    // What an injectRTX call given an HDR canvas leaves for finishInjectRTX (CS thread only)
    struct PendingInjectFinish {
      Rc<DxvkImage> canvas;
      Rc<DxvkImage> targetImage;
      VkRect2D outputRect {};        // the region of targetImage the canvas maps onto
      bool raytraced = false;        // the canvas holds the scene-unit HDR image
      bool seeded = false;           // the canvas holds a copy of the target
      bool needsCompletion = false;  // completeInjection is deferred to finishInjectRTX
      bool updateAutoExposure = true;
      bool captureScreenImage = false;
      bool captureDebugImage = false;
      float sceneScale = 1.f;
      float gpuIdleTimeMilliseconds = 0.f;
    };
    PendingInjectFinish m_pendingInjectFinish;

    bool m_resetHistory = true;    // Discards use of temporal data in passes

    std::chrono::time_point<std::chrono::steady_clock> m_prevRunningTime;
    uint64_t m_prevGpuIdleTicks = 0;
    bool m_prevGpuIdleTicksInitialized = false;

    bool m_screenshotFrameEnabled = false;
    bool m_triggerDelayedTerminate = false;
    uint32_t m_screenshotFrameNum = -1;
    uint32_t m_terminateAppFrameNum = -1;
    CaptureTerminationGuard m_captureTerminationGuard;
    uint32_t m_framesWithoutValidScene = 0;
    IntegrateIndirectMode m_prevIntegrateIndirectMode = IntegrateIndirectMode::Count;
    float m_prevSparseRenderingSamplingRate = 1.0f;

    DxvkRaytracingInstanceState m_rtState;

    struct {
      std::atomic<uint64_t>           signalValue = 1;
      Rc<sync::Fence>                 signal = new sync::Fence{};
      std::vector<std::future<void>>  asyncTasks = {};
      // Holds the readbacks of the first-hit surface-index image, which do not keep the object-picking image alive.
      std::vector<std::future<void>>  surfaceIndexTasks = {};
    } m_objectPickingReadback {};

    std::vector<DrawCallState> m_delayedRayTracedSky;

#ifdef REMIX_DEVELOPMENT
    void queryAvailableResourceAliasing();
    void clearResourceAliasingCache();
    void analyzeResourceAliasing();

    struct ResourceCache {
      Rc<DxvkImageView> view;
      RtxFramePassStage beginPassStage = RtxFramePassStage::FrameBegin;
      RtxFramePassStage endPassStage = RtxFramePassStage::FrameEnd;
      std::unordered_set<std::string> names;
    };

    // We only have 5 types of format categories and we won't expect this will exceed 10 in near future. So we hard code the category to 10 types for better performance and easier development.
    std::vector<ResourceCache> m_resourceCacheTable[static_cast<uint32_t>(RtxTextureFormatCompatibilityCategory::Count)];
    std::unordered_map<const DxvkImageView*, std::string> m_viewMap;

    RtxFramePassStage m_currentPassStage = RtxFramePassStage::FrameBegin;
#endif
  };
} // namespace dxvk
