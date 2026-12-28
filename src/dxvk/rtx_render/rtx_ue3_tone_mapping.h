/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include <array>
#include <mutex>

#include "dxvk_format.h"
#include "dxvk_include.h"
#include "dxvk_context.h"
#include "rtx_resources.h"
#include "rtx_options.h"

#include "../util/util_vector.h"

namespace dxvk {

  class DxvkDevice;
  class DxvkPipelineManager;

  // The game bakes its per-map colour curves into 16 piecewise linear
  // segments (FCurveInfo.Ms[16]/Bs[16]) uploaded as two 16x1 LUT textures.
  constexpr uint32_t kUe3CurveSegmentCount = 16;

  // D3D9 captures the game's grade constants and blended colour curves from the skipped TdToneMapping draw.
  struct Ue3ToneMapCapture {
    Vector4 sceneShadowsAndDesaturation = Vector4(0.f, 0.f, 0.f, 1.f); // rgb: shadows, a: (1 - desaturation)
    Vector4 sceneInverseHighLights = Vector4(1.f, 1.f, 1.f, 1.f);
    Vector4 sceneMidTones = Vector4(1.f, 1.f, 1.f, 1.f);
    Vector4 sceneScaledLuminanceWeights = Vector4(0.f, 0.f, 0.f, 0.f);
    Vector4 gammaColorScaleAndInverse = Vector4(1.f, 1.f, 1.f, 0.5f);  // a: 1 / DisplayGamma (ME default 2.0)
    Vector4 gammaOverlayColor = Vector4(0.f, 0.f, 0.f, 0.f);
    bool hasConstants = false;
    bool hasCurves = false;
    // The shader matches the filter the game bound for its curve textures.
    bool curvePointFiltering = false;
    std::array<Vector4, kUe3CurveSegmentCount> curveK = {};
    std::array<Vector4, kUe3CurveSegmentCount> curveM = {};
  };

  // Selects the target hue for over-range colours in Faithful Luma.
  enum class Ue3HueReference : int {
    Scene = 0,         // the scene's hue
    ApprovedLook = 1,  // turned toward the shipped clip's hue by the share of luminance the clip could not show
  };

  // Mirror's Edge (UE3 / TdToneMapping) display transform pass. Replaces the
  // Global/Local tonemappers when rtx.tonemappingMode selects it. Outputs
  // display-encoded color (gamma + colour curves applied), so the final
  // srgb_dither pass must skip its linear -> sRGB conversion for this mode.
  class DxvkUe3ToneMapping : public CommonDeviceObject {
  public:
    explicit DxvkUe3ToneMapping(DxvkDevice* device);
    ~DxvkUe3ToneMapping();

    void dispatch(
      Rc<RtxContext> ctx,
      Rc<DxvkSampler> linearSampler,
      Rc<DxvkImageView> exposureView,
      const Resources::RaytracingOutput& rtOutput,
      bool autoExposureEnabled,
      bool resetHistory,
      // Applies the srgb_dither pass's dither too, so the caller can skip that pass.
      bool applyDither);

    // Called on the CS thread (via RtxContext::setUe3ToneMapCapture).
    void onCapture(const Ue3ToneMapCapture& capture, uint32_t frameId);

    // Returns the exposure bias multiplier shared by the HDR overlay canvas and the display transform.
    static float sceneUnitScale();

    // Scales a linear HDR image in place and clamps it to the float16 range.
    void dispatchSceneUnitScale(Rc<RtxContext> ctx, const Resources::Resource& color, float scale);

    void prewarmShaders(DxvkPipelineManager& pipelineManager) const;

    void showImguiSettings();

  private:
    void createResources(Rc<RtxContext> ctx);
    void uploadMsBsTexels(Rc<RtxContext> ctx,
                          const std::array<Vector4, kUe3CurveSegmentCount>& texelsK,
                          const std::array<Vector4, kUe3CurveSegmentCount>& texelsM);

    Resources::Resource m_curveK;
    Resources::Resource m_curveM;

    // Only surface coverage persists across frames. Recovery uses the current resolved colour.
    std::array<Resources::Resource, 2> m_recoveryHistory;
    uint32_t m_recoveryFrame = ~0u;
    VkExtent2D m_recoveryInputSize = {};
    float m_recoveryDetailSize = 0.f;

    Rc<DxvkBuffer> m_constants;

    // Last texel payloads uploaded to the GPU curve textures (change detection)
    std::array<Vector4, kUe3CurveSegmentCount> m_uploadedK = {};
    std::array<Vector4, kUe3CurveSegmentCount> m_uploadedM = {};
    bool m_hasUploadedMsBs = false;

    // Captured game state (CS thread only)
    Ue3ToneMapCapture m_capture;
    bool m_hasCapture = false;
    uint32_t m_captureFrameId = 0;

    // Status snapshot for the ImGui thread
    struct Status {
      bool usingCapturedCurves = false;
      bool captureSeen = false;
      bool captureFresh = false;
      bool captureHasCurves = false;
      uint32_t captureAgeFrames = 0;
      bool usingCapturedConstants = false;
      Ue3ToneMapCapture capturedState;
    };
    mutable std::mutex m_statusMutex;
    Status m_status;

    RTX_OPTION("rtx.tonemap.ue3", float, exposureBias, 0.f,
               "Adjusts exposure in stops before the game's colour grade. Each stop doubles the exposure. "
               "This bias also applies when Auto Exposure is disabled.");
    RTX_OPTION("rtx.tonemap.ue3", int, captureStaleFrames, 8,
               "Number of frames a live capture of the game's tonemap pass stays fresh. When exceeded (e.g. the game's TdTonemapping is disabled), behavior follows rtx.tonemap.ue3.holdStaleCapture.");
    RTX_OPTION("rtx.tonemap.ue3", bool, holdStaleCapture, true,
               "Keep using the last captured curves and grade constants when the capture goes stale (e.g. loading screens, or the game's tonemap pass temporarily stopping) instead of snapping back to identity curves and manual constants. New captures always replace the held state.");
    RTX_OPTION("rtx.tonemap.ue3", bool, useCapturedConstants, true,
               "Use the grade constants (shadows/highlights/midtones/desaturation/display gamma) captured live from the game's tonemap pass when available. When disabled (or stale), the manual rtx.tonemap.ue3.manual* options are used instead.");
    RTX_OPTION("rtx.tonemap.ue3", bool, applyCapturedOverlayColor, true,
               "Apply the captured GammaOverlayColor engine constant (engine-side screen fades) in the tone map. Disable if fades are double-applied by replayed overlay draws.");

    RTX_OPTION("rtx.tonemap.ue3", bool, faithfulLuma, true,
               "Enables Faithful Luma to preserve bright surface detail and correct hue in OKLab. "
               "Keeps the game's grade, gamma and colour curves and lets black reach zero. "
               "Disable to use the shipped TdToneMapping shader with its hard clip and #020202 black floor.");
    RTX_OPTION("rtx.tonemap.ue3", float, faithfulLumaWhiteClip, 100.0f,
               "Sets the graded value that reaches display white in Faithful Luma. "
               "Lower values turn bright sources white sooner. Set to 1 for a hard clip.");
    RTX_OPTION("rtx.tonemap.ue3", float, faithfulLumaContrast, 1.0f,
               "Adjusts Faithful Luma contrast around mid grey (0.18) while preserving colour ratios. "
               "The white clip follows the same contrast adjustment. Set to 1 for no change.");
    RTX_OPTION("rtx.tonemap.ue3", float, faithfulLumaHighlightRecovery, 0.8f,
               "Brings out detail on bright surfaces by slightly darkening pale highlights. "
               "Ranges from 0 (off) to 1 stop. Leaves exposure and White Clip unchanged.");
    RTX_OPTION("rtx.tonemap.ue3", float, faithfulLumaDetailSizeCm, 10.0f,
               "Sets the feature width in centimetres used to fade highlight recovery with distance. "
               "Larger values extend recovery farther into the scene. The sky and first-person models keep their original brightness. "
               "Set to 0 to use a uniform curve everywhere, including the sky and first-person models.");
    RTX_OPTION("rtx.tonemap.ue3", float, huePreservation, 1.0f,
               "Controls how closely Faithful Luma matches the target hue in OKLab. "
               "Set to 0 to keep the curve's hue or 1 to match the target. The correction preserves peak brightness and saturation.");
    RTX_OPTION("rtx.tonemap.ue3", float, bezoldBruckePerStop, 1.5f,
               "Shifts the target hue towards yellow or blue as the curve darkens a colour. "
               "Sets the shift in degrees of OKLab hue per stop. Set to 0 to disable this shift.");
    RTX_OPTION("rtx.tonemap.ue3", Ue3HueReference, hueReference, Ue3HueReference::ApprovedLook,
               "Selects the hue reference for Faithful Luma. Valid values: <Scene=0, ApprovedLook=1>. "
               "Scene uses the scene's hue. ApprovedLook shifts bright saturated colours towards the hue of the game's clipped result. "
               "The shift grows with the fraction of luminance above display white and decreases with the chroma left after clipping.");
    RTX_OPTION("rtx.tonemap.ue3", float, highlightDesaturation, 0.0f,
               "Reduces saturation in highlights towards the game's clipped result while preserving hue and peak brightness. "
               "Set to 0 to keep the light's tint or 1 to restore the game's white highlights.");

    // Manual grade constants, used when captured constants are unavailable or disabled
    RTX_OPTION("rtx.tonemap.ue3", Vector3, manualSceneShadows, Vector3(0.f, 0.f, 0.f),
               "Manual Scene_Shadows grade (subtracted after the highlights scale). UE3 default is 0.");
    RTX_OPTION("rtx.tonemap.ue3", Vector3, manualSceneHighLights, Vector3(1.f, 1.f, 1.f),
               "Manual Scene_HighLights grade (scene color is scaled by its reciprocal). UE3 default is 1.");
    RTX_OPTION("rtx.tonemap.ue3", Vector3, manualSceneMidTones, Vector3(1.f, 1.f, 1.f),
               "Manual Scene_MidTones grade (per-channel pow exponents). UE3 default is 1.");
    RTX_OPTION("rtx.tonemap.ue3", float, manualSceneDesaturation, 0.f,
               "Manual Scene_Desaturation grade in [0, 1]. UE3 default is 0 (no desaturation).");
    RTX_OPTION("rtx.tonemap.ue3", float, manualDisplayGamma, 2.0f,
               "Manual display gamma for the final encode. Mirror's Edge maps its brightness slider midpoint to 2.0 (not stock UE3's 2.2).");
    RTX_OPTION("rtx.tonemap.ue3", Vector3, manualGammaColorScale, Vector3(1.f, 1.f, 1.f),
               "Manual GammaColorScale applied before the display gamma encode.");
  };

}
