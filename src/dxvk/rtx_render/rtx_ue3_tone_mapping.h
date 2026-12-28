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

#include "dxvk_format.h"
#include "dxvk_include.h"
#include "dxvk_context.h"
#include "rtx_resources.h"
#include "rtx_options.h"

#include "../util/util_vector.h"

#include <array>
#include <atomic>
#include <mutex>

namespace dxvk {

  class DxvkDevice;
  class DxvkPipelineManager;

  // The game bakes its per-map colour curves into 16 piecewise linear
  // segments (FCurveInfo.Ms[16]/Bs[16]) uploaded as two 16x1 LUT textures.
  constexpr uint32_t kUe3CurveSegmentCount = 16;

  // Snapshot of the game's TdToneMapping pass state, captured by the D3D9
  // layer when the (skipped) native tonemap fullscreen draw is seen. Grade
  // constants are the pixel shader constants verbatim; curve texels are the
  // game's baked/blended ColorCurvesK/ColorCurvesM 16x1 LUT contents.
  struct Ue3ToneMapCapture {
    Vector4 sceneShadowsAndDesaturation = Vector4(0.f, 0.f, 0.f, 1.f); // rgb: shadows, a: (1 - desaturation)
    Vector4 sceneInverseHighLights = Vector4(1.f, 1.f, 1.f, 1.f);
    Vector4 sceneMidTones = Vector4(1.f, 1.f, 1.f, 1.f);
    Vector4 sceneScaledLuminanceWeights = Vector4(0.f, 0.f, 0.f, 0.f);
    Vector4 gammaColorScaleAndInverse = Vector4(1.f, 1.f, 1.f, 0.5f);  // a: 1 / DisplayGamma (ME default 2.0)
    Vector4 gammaOverlayColor = Vector4(0.f, 0.f, 0.f, 0.f);
    bool hasConstants = false;
    bool hasCurves = false;
    // Sampler filter the game bound for the curve LUTs; matched by the shader
    bool curvePointFiltering = false;
    std::array<Vector4, kUe3CurveSegmentCount> curveK = {};
    std::array<Vector4, kUe3CurveSegmentCount> curveM = {};

    // The (skipped) TdToneMapExposure pass's constants for the current PostProcessVolume.
    // ExposureSettings = (Scene_ExposureManual, dt * min(Scene_ExposureSpeedUp, 2.5),
    // Scene_ExposureLow, Scene_ExposureHigh); the clamps apply to sqrt(E).
    // MaxDeltaDown = dt * min(Scene_ExposureSpeedDown, 3.0).
    bool hasExposureSettings = false;
    Vector4 exposureSettings = Vector4(1.f, 0.f, 0.85f, 1.65f); // PostProcessVolume defaults
    float maxDeltaDown = 0.f;
  };

  // Which hue the Faithful Luma range compression aims an over-range colour at.
  enum class Ue3HueReference : int {
    Scene = 0,         // the scene's hue
    ApprovedLook = 1,  // turned toward the shipped clip's hue by the share of luminance the clip could not show
  };

  // Where the exposure the display transform applies comes from.
  enum class Ue3ExposureModel : int {
    RemixAutoExposure = 0,  // rtx.autoExposure, as for the other tonemappers
    MirrorsEdgeMeter = 1,   // the game's TdToneMapExposure model on Remix's radiance, with the captured per-volume clamps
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
      float frameTimeMilliseconds,
      bool resetHistory,
      // Applies the srgb_dither pass's dither too, so the caller can skip that pass.
      bool applyDither);

    // Called on the CS thread (via RtxContext::setUe3ToneMapCapture).
    void onCapture(const Ue3ToneMapCapture& capture, uint32_t frameId);

    // Factor taking Remix's linear radiance into the game's scene units (rtx.tonemap.ue3.exposureBias)
    static float sceneUnitScale();

    // Multiplies the colour of a linear HDR image in place, clamped to the float16 range
    void dispatchSceneUnitScale(Rc<RtxContext> ctx, const Resources::Resource& color, float scale);

    void prewarmShaders(DxvkPipelineManager& pipelineManager) const;

    void showImguiSettings();

  private:
    // Holds the meter's view of a frame, as read back from the texels of its state texture (UE3_EXPOSURE_METER_TEXEL_*).
    struct MeterReadout {
      bool valid = false;
      float exposure = 0.f;
      float luminosity = 0.f;
      float wanted = 0.f;
      float target = 0.f;
    };

    void createResources(Rc<RtxContext> ctx);
    void uploadMsBsTexels(Rc<RtxContext> ctx,
                          const std::array<Vector4, kUe3CurveSegmentCount>& texelsK,
                          const std::array<Vector4, kUe3CurveSegmentCount>& texelsM);
    // Copies the meter's state toward the CPU, which reads it kMeterReadbackRing - 1 frames later.
    void readBackMeter(Rc<RtxContext> ctx);

    Resources::Resource m_curveK;
    Resources::Resource m_curveM;
    // Holds the R32F state of the Mirror's Edge exposure meter, laid out by UE3_EXPOSURE_METER_TEXEL_*.
    // Its exposure texel is E as the game stores it, which persists across frames for the adaptation.
    Resources::Resource m_meterExposure;
    bool m_meterResetPending = true;

    // Only surface coverage persists across frames. Recovery uses the current resolved colour.
    std::array<Resources::Resource, 2> m_recoveryHistory;
    uint32_t m_recoveryFrame = ~0u;
    VkExtent2D m_recoveryInputSize = {};
    float m_recoveryDetailSize = 0.f;

    Rc<DxvkBuffer> m_constants;

    // These run the meter readback on the CS thread while the settings UI asks for it.
    static constexpr uint32_t kMeterReadbackRing = 8;
    std::array<Rc<DxvkBuffer>, kMeterReadbackRing> m_meterReadback;
    uint32_t m_meterReadbackCount = 0;
    MeterReadout m_meterReadout;
    // Counts down the frames the readback keeps running. The settings UI refills it each time it is drawn.
    std::atomic<uint32_t> m_meterReadoutFramesLeft { 0 };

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
      // Exposure meter as dispatched this frame
      bool usingMeter = false;
      bool meterClampsFromCapture = false;
      float meterLow = 0.f;
      float meterHigh = 0.f;
      float meterManual = 1.f;
      float meterSpeedFactorUp = 1.f;
      float meterSpeedFactorDown = 1.f;
      float meterHeadroom = 0.f;
      // Trails the frame by the readback ring, so it can disagree with the clamps above for a few frames after a volume change.
      MeterReadout meterReadout;
      Ue3ToneMapCapture capturedState;
    };
    mutable std::mutex m_statusMutex;
    Status m_status;

    RTX_OPTION("rtx.tonemap.ue3", float, exposureBias, 0.f,
               "Scene calibration in EV: exp2 of this scales Remix's linear radiance into the game's scene units (exposed 1.0 = display white) before the meter and the grade, so one value serves every area and the per-volume clamps do the rest. With Remix auto exposure it is a bias on top of the auto exposure result, or the exposure itself when auto exposure is disabled.");
    RTX_OPTION("rtx.tonemap.ue3", Ue3ExposureModel, exposureModel, Ue3ExposureModel::MirrorsEdgeMeter,
               "Valid values: <RemixAutoExposure=0, MirrorsEdgeMeter=1>. "
               "MirrorsEdgeMeter runs the game's TdToneMapExposure model on Remix's radiance: every channel clamped at 1.0 (the shipped fixed-point downsample chain), the shipped 0.3/0.59/0.11 luminosity, key 0.25, and sqrt(E) clamped to the Scene_ExposureLow/High captured from the current PostProcessVolume. Those clamps are authored per area and are what holds a bright exterior at its floor while an interior may rise to its ceiling, so the authored per-area exposure carries over. "
               "Two compensations for path-traced interiors apply on top: a power mean in place of the shipped arithmetic mean (rtx.tonemap.ue3.meterMeanExponent) and headroom above the ceiling (rtx.tonemap.ue3.meterCeilingHeadroom). Adaptation follows Faithful Luma's stops-per-second law. "
               "RemixAutoExposure uses rtx.autoExposure as the other tonemappers do.");
    RTX_OPTION("rtx.tonemap.ue3", bool, meterUseCapturedSettings, true,
               "Mirror's Edge meter: take Scene_ExposureLow/High/Manual from the live capture of the game's exposure pass. When disabled, or while no capture is available, the manual values apply.");
    RTX_OPTION("rtx.tonemap.ue3", float, manualExposureLow, 0.85f,
               "Mirror's Edge meter: Scene_ExposureLow when no capture is used; clamps sqrt(E) from below (0.85 is the PostProcessVolume default).");
    RTX_OPTION("rtx.tonemap.ue3", float, manualExposureHigh, 1.65f,
               "Mirror's Edge meter: Scene_ExposureHigh when no capture is used; clamps sqrt(E) from above (1.65 is the PostProcessVolume default).");
    RTX_OPTION("rtx.tonemap.ue3", float, manualExposureManual, 1.0f,
               "Mirror's Edge meter: Scene_ExposureManual when no capture is used; multiplies the metered exposure.");
    RTX_OPTION("rtx.tonemap.ue3", float, meterMeanExponent, 0.5f,
               "Mirror's Edge meter: how much small bright areas, such as a window or a lamp, weigh in the meter's average, from 0.1 to 1. At 1 the meter averages as the game does, and a window in view exposes a path-traced room dark. "
               "Lower values weigh such areas less, so dim interiors are exposed brighter, while bright exteriors barely change. The value is the exponent of a power mean over the meter's samples, which are clamped at 1.0 as shipped.");
    RTX_OPTION("rtx.tonemap.ue3", float, meterCeilingHeadroom, 1.0f,
               "Mirror's Edge meter: how many stops the exposure of a dark area may rise above its volume's Scene_ExposureHigh ceiling. The ceilings were set for the game's baked lighting, and path-traced interiors are darker, so at the ceiling they stay underexposed. "
               "Past the ceiling, the exposure follows the meter at first and eases toward this limit. 0 is the game's hard ceiling. Areas bright enough to stay under the ceiling, such as exteriors, are unaffected.");
    RTX_OPTION("rtx.tonemap.ue3", float, meterSpeedToLight, 12.0f,
               "Mirror's Edge meter: adaptation speed in stops per second while the exposure falls (into light). 12 / 6 feel like an eye; 3 / 1 are typical engine defaults and feel like a camera.");
    RTX_OPTION("rtx.tonemap.ue3", float, meterSpeedToDark, 6.0f,
               "Mirror's Edge meter: adaptation speed in stops per second while the exposure rises (into dark).");
    RTX_OPTION("rtx.tonemap.ue3", float, meterTransitionStops, 1.5f,
               "Mirror's Edge meter: distance from the target, in stops, inside which the adaptation eases in exponentially with the same slope (time constant = transition / speed).");
    RTX_OPTION("rtx.tonemap.ue3", bool, meterHonourLevelSpeeds, true,
               "Mirror's Edge meter: scale the adaptation speeds by the level's Scene_ExposureSpeedUp/Down relative to the engine caps (2.5 / 3.0), recovered from the captured uploads. The PostProcessVolume defaults exceed the caps, so most areas run at full speed; a level that zeroes a speed holds the exposure, as shipped.");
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
