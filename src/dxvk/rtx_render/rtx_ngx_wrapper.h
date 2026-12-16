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
#pragma once

// Note: because this header might be included in another module which does not have access
// to the DLSS SDK do not include any SDK headers unconditionally.
#ifdef NVSDK_NGX_H
// Now when we have main NGX header we can include the feature headers
#include <nvsdk_ngx_defs.h>
#include <nvsdk_ngx_defs_dlssg.h>
#include <nvsdk_ngx_defs_dlssnr.h>
#endif

#include <atomic>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include "../util/rc/util_rc_ptr.h"
#include "../util/util_export_macros.h"
#include "rtx_semaphore.h"

// run DLFG in graphics queue for debugging
// note that this incurs heavy CPU serialization and is not meant to be used in general
// it also causes waits on unsignaled semaphores for the first N frames (generally OK on Windows, but will cause VL errors)
#define __DLFG_USE_GRAPHICS_QUEUE 0
// Note: Currently Reflex without its Vulkan extension has no way of marking Vulkan queue submits as belonging to a specific frame, rather just using
// which present end markers it is between to associate with a given frame. This causes issues however when we mark the present on the DLFG thread
// as the DLFG thread may be quite a ways disconnected from where rendering work is being submitted such that occasionally 0 or 2 frames worth of
// work will fall in between the present markers here, which causes Reflex to generate long sleeps where it shouldn't, resulting in stutters.
// Additionally, this only really matters for the Present marker right now, the out-of-band Present marker can stay where it should be without causing issues.
// As such, until this Vulkan extension is used in our Reflex implementation the begin/end Presentation calls are moved from the DLFG thread to the submit
// thread as a hack when this workaround is enabled to ensure they are placed in a more suitable location that will always come after render queue submission.
// Do not disable this workaround without good reason to do so (e.g. implementing the Vulkan extension and testing to ensure no stutters exist).
#define __DLFG_REFLEX_WORKAROUND 1

// Note: Use __DLFG_QUEUE_INFO_CHECK to check for members on DxvkAdapterQueueInfos as it has
// a mix of optional and non-optional types and needs this special logic rather than simply
// checking if the queue family index is VK_QUEUE_FAMILY_IGNORED like was done originally.
#if __DLFG_USE_GRAPHICS_QUEUE
#define __DLFG_QUEUE graphics
// Note: Graphics queue family does not require a check, should always be present.
#define __DLFG_QUEUE_INFO_CHECK(x) (true)
#else
#define __DLFG_QUEUE present
#define __DLFG_QUEUE_INFO_CHECK(x) (x.present.has_value())
#endif

// Forward declarations from NGX library.
struct NVSDK_NGX_Parameter;
struct NVSDK_NGX_Handle;
struct NVSDK_NGX_FeatureCommonInfo;

namespace dxvk {
  class RtCamera;
  class DxvkDevice;
  class DxvkContext;

  class NGXDLSSContext;
  class NGXDLFGContext;
  class NGXNeuralRenderingContext;
  class NGXLatewarpContext;

  // Tells the user that an NGX feature failed and what Remix did instead.
  // Adds a note when video memory is full, which is the likely cause.
  // Safe to call from any thread.
  void showNGXFeatureFailure(const DxvkDevice* pDevice, const std::string& title, const std::string& action);

  class NGXContext final {
  public:
    explicit NGXContext(DxvkDevice* device);

    ~NGXContext() {
      shutdown();
    }

    NGXContext(const NGXContext&)                = delete;
    NGXContext(NGXContext&&) noexcept            = delete;
    NGXContext& operator=(const NGXContext&)     = delete;
    NGXContext& operator=(NGXContext&&) noexcept = delete;

    void shutdown();
    void waitForInitialization() const;

    bool isInitializationComplete() const {
      return m_initializationComplete.load(std::memory_order_acquire);
    }

    bool supportsDLSS() const {
      return isInitializationComplete() && m_initialized && m_supportsDLSS;
    }

    bool supportsDLFG() const {
      return isInitializationComplete() && m_initialized && m_supportsDLFG;
    }

    uint32_t dlfgMaxInterpolatedFrames() const {
      return isInitializationComplete() && m_initialized ? m_dlfgMaxInterpolatedFrames : 0;
    }

    bool supportsDlssNeuralRendering() const {
      return isInitializationComplete() && m_initialized && m_supportsDlssNeuralRendering;
    }

    // The local nvngx_dlssnr.dll has no valid signature.
    // Create, evaluate, and release go through nvngx.dll_dlssnr.dll.
    bool useDirectDlssNeuralRendering() const {
      return m_dlssNeuralRenderingDirectLoad;
    }

    bool isDlssNeuralRenderingSupportChecked() const {
      return isInitializationComplete();
    }

    const std::string& getDLFGNotSupportedReason() const {
      static const std::string kInitializingReason = "DLSS is initializing.";
      if (!isInitializationComplete()) {
        return kInitializingReason;
      }
      return m_dlfgNotSupportedReason;
    }

    // Returns why DLSS-NR is unavailable when the user can do something about it, such as updating the driver.
    // Returns an empty string otherwise, and while NGX is initializing.
    const std::string& getDlssNeuralRenderingNotSupportedReason() const {
      static const std::string kNoReason;
      return isInitializationComplete() ? m_dlssNeuralRenderingNotSupportedReason : kNoReason;
    }

    // NVIDIA Reflex Frame Warp ships as nvngx_latewarp.dll, which the user places next to the runtime.
    bool supportsLatewarp() const {
      return isInitializationComplete() && m_initialized && m_supportsLatewarp;
    }

    const std::string& getLatewarpNotSupportedReason() const {
      static const std::string kInitializingReason = "NGX is initializing.";
      return isInitializationComplete() ? m_latewarpNotSupportedReason : kInitializingReason;
    }
    
    std::unique_ptr<NGXDLSSContext> createDLSSContext();
    std::unique_ptr<NGXDLFGContext> createDLFGContext();
    std::unique_ptr<NGXNeuralRenderingContext> createDlssNeuralRenderingContext();
    std::unique_ptr<NGXLatewarpContext> createLatewarpContext();
    
  private:
    bool initialize();

    DxvkDevice* m_device = nullptr;

    bool m_initialized = false;
    bool m_supportsDLSS = false;
    bool m_supportsDLFG = false;
    uint32_t m_dlfgMaxInterpolatedFrames = 0;
    bool m_supportsDlssNeuralRendering = false;
    bool m_dlssNeuralRenderingDirectLoad = false;
    bool m_supportsLatewarp = false;

    bool checkDLSSSupport(NVSDK_NGX_Parameter* params);
    bool checkDlssNeuralRenderingSupport(NVSDK_NGX_Parameter* params);
    void checkDLFGSupport(NVSDK_NGX_Parameter* params);
    void checkLatewarpSupport(const std::string& featureDirectory, const NVSDK_NGX_FeatureCommonInfo& featureCommonInfo,
                              const std::wstring& logFolder);

    std::string m_dlfgNotSupportedReason;
    std::string m_dlssNeuralRenderingNotSupportedReason;
    std::string m_latewarpNotSupportedReason;
    // Publish the capability fields together after the worker finishes writing them.
    std::atomic<bool> m_initializationComplete = false;
    std::future<void> m_initializationTask;
  };

  class NGXFeatureContext {
  public:
    NGXFeatureContext(const NGXFeatureContext&)                = delete;
    NGXFeatureContext(NGXFeatureContext&&) noexcept            = delete;
    NGXFeatureContext& operator=(const NGXFeatureContext&)     = delete;
    NGXFeatureContext& operator=(NGXFeatureContext&&) noexcept = delete;

    virtual ~NGXFeatureContext();
    virtual void releaseNGXFeature() = 0;

    bool hasParameters() const { return m_parameters != nullptr; }

  protected:
    explicit NGXFeatureContext(DxvkDevice* device);

    DxvkDevice* m_device = nullptr;
    NVSDK_NGX_Parameter* m_parameters = nullptr;
  };
// Note: enabling features only when we have relevant DLSS SDK headers available.
#ifdef NVSDK_NGX_DEFS_H
  class NGXDLSSContext final : public NGXFeatureContext {
  public:
    struct OptimalSettings {
      uint32_t optimalRenderSize[2] = {};
      uint32_t minRenderSize[2] = {};
      uint32_t maxRenderSize[2] = {};
    };

    struct NGXBuffers {
      const Resources::Resource* pUnresolvedColor;
      const Resources::Resource* pResolvedColor;
      const Resources::Resource* pMotionVectors;
      const Resources::Resource* pDepth;
      const Resources::Resource* pExposure;
      const Resources::Resource* pBiasCurrentColorMask;
    };

    struct NGXSettings
    {
      bool resetAccumulation;
      bool antiGhost;
      float preExposure;
      float jitterOffset[2];
      float motionVectorScale[2];
    };

    // Query optimal DLSS settings for a given resolution and performance/quality profile.
    // Returns false and leaves outSettings unchanged when the query fails.
    bool queryOptimalSettings(const uint32_t displaySize[2], NVSDK_NGX_PerfQuality_Value perfQuality, OptimalSettings& outSettings) const;

    // Creates the DLSS feature.
    // Returns false when NGX cannot create it.
    // renderPreset selects the DLSS model (e.g. transformer presets); Default leaves the
    // choice to the snippet/driver
    bool initialize(
      Rc<DxvkContext> renderContext,
      uint32_t maxRenderSize[2],
      uint32_t displayOutSize[2],
      bool isContentHDR,
      bool depthInverted,
      bool autoExposure,
      bool sharpening,
      NVSDK_NGX_DLSS_Hint_Render_Preset dlssPreset,
      NVSDK_NGX_PerfQuality_Value perfQuality = NVSDK_NGX_PerfQuality_Value_MaxPerf);

    /** Release DLSS.
    */
    void releaseNGXFeature() override;

    /** Checks if DLSS is initialized.
    */
    bool isDLSSInitialized() const { return m_initialized && m_featureDLSS != nullptr; }

    /** Evaluate DLSS.
    */
    bool evaluateDLSS(Rc<DxvkContext> renderContext, const NGXBuffers& buffers, const NGXSettings& settings) const;

    void setWorldToViewMatrix(const Matrix4& worldToView) {
      m_worldToViewMatrix = worldToView;
    }

    void setViewToProjectionMatrix(const Matrix4& viewToProjection) {
      m_viewToProjectionMatrix = viewToProjection;
    }

  public:
    // note: ctor is public due to make_unique/unique_ptr, but not intended as public --- use NGXWrapper::createDLSSContext instead
    explicit NGXDLSSContext(DxvkDevice* device);
    ~NGXDLSSContext() override;

    NGXDLSSContext(const NGXDLSSContext&)                = delete;
    NGXDLSSContext(NGXDLSSContext&&) noexcept            = delete;
    NGXDLSSContext& operator=(const NGXDLSSContext&)     = delete;
    NGXDLSSContext& operator=(NGXDLSSContext&&) noexcept = delete;

  private:
    bool m_initialized = false;
    NVSDK_NGX_Handle* m_featureDLSS = nullptr;
    Matrix4 m_worldToViewMatrix;
    Matrix4 m_viewToProjectionMatrix;
  };
#endif // NVSDK_NGX_DEFS_H
#ifdef NVSDK_NGX_DEFS_DLSSG_H
  class NGXDLFGContext final : public NGXFeatureContext {
  public:
    typedef enum {
      Failure,
      Success,
    } EvaluateResult;

    // Set colorBuffersHdr when the swap chain is HDR, so the color buffers hold PQ-encoded HDR10.
    bool initialize(
      Rc<DxvkContext> renderContext,
      VkCommandBuffer commandList,
      uint32_t displayOutSize[2],
      VkFormat outputFormat,
      bool colorBuffersHdr,
      bool litePreset
      );

    // interpolates one frame
    // DLFG keeps copies of each real frame, so we only need to pass in the current frame here
    // the first kNumWarmUpFrames won't be interpolated so interpolatedOutput may not be valid, this function returns true if interpolation happened
    // hudlessColorBuffer (optional, may be null): the composited color without the UI drawn;
    // lets the snippet separate UI from scene exactly instead of heuristically detecting it
    EvaluateResult evaluate(
      Rc<DxvkContext> renderContext,
      VkCommandBuffer clientCommandList,
      Rc<DxvkImageView> interpolatedOutput,
      Rc<DxvkImageView> compositedColorBuffer,
      Rc<DxvkImageView> hudlessColorBuffer,
      Rc<DxvkImageView> motionVectors,
      Rc<DxvkImageView> depth,
      const RtCamera& camera,
      Vector2 motionVectorScale,
      uint32_t interpolatedFrameIndex,
      uint32_t interpolatedFrameCount,
      bool resetHistory);

    void releaseNGXFeature() override;

  public:
    // note: ctor is public due to make_unique/unique_ptr, but not intended as public --- use NGXWrapper::createDLFGContext instead
    explicit NGXDLFGContext(DxvkDevice* device);
    ~NGXDLFGContext() override;

    NGXDLFGContext(const NGXDLFGContext&)                = delete;
    NGXDLFGContext(NGXDLFGContext&&) noexcept            = delete;
    NGXDLFGContext& operator=(const NGXDLFGContext&)     = delete;
    NGXDLFGContext& operator=(NGXDLFGContext&&) noexcept = delete;

  private:
    NVSDK_NGX_Handle* m_feature = nullptr;
    bool m_colorBuffersHdr = false;
  };
#endif // NVSDK_NGX_DEFS_DLSSG_H

#ifdef NVSDK_NGX_DEFS_H
  class NGXNeuralRenderingContext final : public NGXFeatureContext {
  public:
    struct NGXNeuralRenderingBuffers {
      const Resources::Resource* pInColor;
      const Resources::Resource* pOutColor;
      const Resources::Resource* pMotionVectors;
      const Resources::Resource* pDepth;
      const Resources::Resource* pControlMask;
    };

    struct NGXNeuralRenderingSettings {
      bool resetAccumulation;
      // Set when the depth maps near to 1 and far to 0.
      bool depthInverted;
      float jitterOffset[2];
      float motionVectorScale[2];
      float intensity;
      float toneStrength;
      float structuralStrength;
      uint32_t model;
      bool useAutoMask;
      float skinStructureStrength;
    };

    void initialize(Rc<DxvkContext> renderContext, const uint32_t displaySize[2], bool queryVramAllocation);

    bool evaluateNeuralRendering(Rc<DxvkContext> renderContext, const NGXNeuralRenderingBuffers& buffers, const NGXNeuralRenderingSettings& settings) const;

    void releaseNGXFeature() override;

    bool isNeuralRenderingInitialized() const {
      return m_initialized && m_neuralRenderingFeature != nullptr;
    }

    bool hasVramAllocation() const {
      return m_hasVramAllocation;
    }

    uint64_t getVramAllocationBytes() const {
      return m_vramAllocationBytes;
    }

  public:
    // note: ctor is public due to make_unique/unique_ptr, but not intended as public --- use NGXWrapper::createDlssNeuralRenderingContext instead
    explicit NGXNeuralRenderingContext(DxvkDevice* device);
    ~NGXNeuralRenderingContext() override;

    NGXNeuralRenderingContext(const NGXNeuralRenderingContext&) = delete;
    NGXNeuralRenderingContext(NGXNeuralRenderingContext&&) noexcept = delete;
    NGXNeuralRenderingContext& operator=(const NGXNeuralRenderingContext&) = delete;
    NGXNeuralRenderingContext& operator=(NGXNeuralRenderingContext&&) noexcept = delete;

  private:
    bool m_initialized = false;
    bool m_hasVramAllocation = false;
    // The handle came from nvngx.dll_dlssnr.dll.
    // Evaluate and release have to use that DLL.
    bool m_directSnippet = false;
    uint64_t m_vramAllocationBytes = 0;
    NVSDK_NGX_Handle* m_neuralRenderingFeature = nullptr;
  };

  // Drives NVIDIA Reflex Frame Warp, NGX feature 15. See documentation/FrameWarp.md, "How it works".
  class NGXLatewarpContext final : public NGXFeatureContext {
  public:
    struct Inputs {
      // Sampled inputs. The back buffer and the UI alpha are given together or not at all.
      Rc<DxvkImageView> hudlessColor;
      Rc<DxvkImageView> backbuffer;
      Rc<DxvkImageView> uiColorAlpha;
      Rc<DxvkImageView> depth;
      VkExtent2D depthExtent = { 0, 0 };
      // Red above zero keeps a pixel where it is.
      Rc<DxvkImageView> noWarpMask;
      VkExtent2D noWarpMaskExtent = { 0, 0 };
      // Written as a storage image.
      Rc<DxvkImageView> output;
      bool depthInverted = false;
      // Holds the sub-pixel jitter the depth and the no-warp mask were drawn with, in pixels, as DLSS takes it.
      float jitter[2] = { 0.0f, 0.0f };
      // Warping another picture by the same turn repeats the frame's ID.
      uint32_t frameId = 0;
      // The GPU reads the turn from the first 128 bytes of this buffer as it runs.
      // The runtime takes the buffer's address from its handle, so the buffer has to start its allocation.
      Rc<DxvkBuffer> matrixBuffer;

      // These stand in for the buffer when it is not set. Each points to 16 floats, row-major with row vectors,
      // as clip = position * worldToView * viewToClip.
      // The target camera is the one the picture is turned to, and the rendered camera is the one it was drawn with.
      const float* targetWorldToView = nullptr;
      const float* targetViewToClip = nullptr;
      const float* renderedWorldToView = nullptr;
      const float* renderedViewToClip = nullptr;
    };

    // Creates the feature for an output of this size, and returns whether that worked.
    bool initialize(Rc<DxvkContext> renderContext, uint32_t width, uint32_t height);

    bool isInitialized() const {
      return m_feature != nullptr;
    }

    bool evaluate(Rc<DxvkContext> renderContext, const Inputs& inputs);

    void releaseNGXFeature() override;

    // Returns the NVSDK_NGX_Result of the last create or evaluate.
    uint32_t getLastResult() const {
      return m_lastResult;
    }

  public:
    // note: ctor is public due to make_unique/unique_ptr, but not intended as public --- use NGXContext::createLatewarpContext instead
    explicit NGXLatewarpContext(DxvkDevice* device);
    ~NGXLatewarpContext() override;

    NGXLatewarpContext(const NGXLatewarpContext&) = delete;
    NGXLatewarpContext(NGXLatewarpContext&&) noexcept = delete;
    NGXLatewarpContext& operator=(const NGXLatewarpContext&) = delete;
    NGXLatewarpContext& operator=(NGXLatewarpContext&&) noexcept = delete;

  private:
    NVSDK_NGX_Handle* m_feature = nullptr;
    uint32_t m_lastResult = 0;
    // NGX copies the cameras from these during the evaluate call.
    float m_matrices[4][16] = {};
  };
#endif // NVSDK_NGX_DEFS_H
}

// -1 while NGX support is unknown, 0 when unavailable, and 1 when available.
extern "C" REMIXAPI int remixinternal_GetDlssNeuralRenderingStatus();
