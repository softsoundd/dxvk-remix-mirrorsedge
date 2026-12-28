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
#ifndef TONEMAPPING_UE3_H
#define TONEMAPPING_UE3_H

#include "rtx/utility/shader_types.h"

#ifdef __cplusplus
#include "rtx/utility/cpu_gpu_compat.h"
#endif

#define TONEMAPPING_UE3_COLOR_INPUT         0
#define TONEMAPPING_UE3_EXPOSURE_INPUT      1
#define TONEMAPPING_UE3_CURVE_K_INPUT       2
#define TONEMAPPING_UE3_CURVE_M_INPUT       3
#define TONEMAPPING_UE3_CONSTANTS_INPUT     4
#define TONEMAPPING_UE3_COLOR_OUTPUT        5
#define TONEMAPPING_UE3_BLUE_NOISE_INPUT    6
#define TONEMAPPING_UE3_SURFACE_FLAGS_INPUT 7
#define TONEMAPPING_UE3_DEPTH_INPUT         8
#define TONEMAPPING_UE3_MOTION_INPUT        9
#define TONEMAPPING_UE3_HISTORY_INPUT      10
#define TONEMAPPING_UE3_HISTORY_OUTPUT     11

// Mirror's Edge bakes its per-map colour curves into 16 piecewise-linear
// segments (FCurveInfo.Ms[16]/Bs[16]) uploaded as two 16x1 LUT textures:
// ColorCurvesK texel = [Ms.r, Bs.r, Ms.g, Bs.g], ColorCurvesM texel = [Ms.b, Bs.b, -, -].
#define UE3_TONEMAP_NUM_CURVE_SEGMENTS   16

// Selects the target hue for over-range colours.
#define UE3_TONEMAP_HUE_REFERENCE_SCENE          0  // the scene's hue
#define UE3_TONEMAP_HUE_REFERENCE_APPROVED_LOOK  1  // turned toward the shipped clip's hue by the share of luminance the clip could not show

// Note: layout is kept to full 16-byte rows (vec4 or 4 scalars) so the C++ struct
// matches the shader constant buffer layout without packing surprises.
struct ToneMappingUe3Args {
  vec4 sceneShadowsAndDesaturation;   // rgb: SceneShadows, a: (1 - SceneDesaturation)
  vec4 sceneInverseHighLights;        // rgb: 1 / SceneHighLights
  vec4 sceneMidTones;                 // rgb: per-channel midtone grade exponents
  vec4 sceneScaledLuminanceWeights;   // rgb: LuminanceWeights * SceneDesaturation
  vec4 gammaColorScaleAndInverse;     // rgb: GammaColorScale, a: 1 / DisplayGamma
  vec4 gammaOverlayColor;             // rgb: engine overlay colour (fades)

  uint enableAutoExposure;
  float exposureFactor;               // exp2(exposure bias + user brightness EV), multiplied into the auto exposure
  uint applyColorCurves;              // 0 when no captured curves are available (identity)
  uint curvePointSampling;            // 1 when the game bound the curve LUTs with point filtering

  uint faithfulLuma;                  // Zero selects the shipped TdToneMapping shader.
  float faithfulLumaWhiteClip;        // Includes the contrast adjustment around mid grey.
  float faithfulLumaContrast;         // Raises luminance to this power around mid grey.
  float recoveryAmount;               // Scales highlight recovery at full coverage.

  float huePreservation;              // 0 = the curve's per-channel hue shifts, 1 = the target hue
  float bezoldBruckePerStop;          // degrees of OKLab hue the target turns per stop the curve darkened the colour
  uint hueReference;                  // UE3_TONEMAP_HUE_REFERENCE_*
  float highlightDesaturation;        // 0..1: desaturate over-range colours to the chroma the shipped clip left them

  // Apply the srgb_dither pass's dither here when that pass is skipped.
  uint ditherMode;
  uint ditherFrameIndex;
  uint pad0;
  uint pad1;

  float detailSize;                   // Feature width in world units. Zero selects a uniform response.
  float missDepth;
  uint useRecoveryHistory;
  uint pad2;
  vec4 outputToGuide;                 // Maps output pixel centres to jittered render texel indices (xy scale, zw offset).
};

#ifdef __cplusplus
namespace dxvk {
#endif

static const float kUe3MidGrey = 0.18f;

#ifdef __cplusplus
// Apply the same contrast to the white point as the shader applies to luminance.
inline void setUe3FaithfulLumaParams(ToneMappingUe3Args& args, float whiteClip, float contrast, float stops) {
  whiteClip = max(whiteClip, 1.f);
  args.faithfulLumaContrast = std::clamp(contrast, 0.1f, 4.f);
  args.faithfulLumaWhiteClip = whiteClip;
  if (args.faithfulLumaContrast != 1.f) {
    args.faithfulLumaWhiteClip = max(kUe3MidGrey * std::pow(whiteClip / kUe3MidGrey, args.faithfulLumaContrast), 1.f);
  }

  // Faithful Luma works in squared exposure. Limit recovery to the headroom available
  // both before and after contrast so a hard clip always disables it.
  const float headroom = std::log2(min(whiteClip, args.faithfulLumaWhiteClip));
  args.recoveryAmount = 1.f - std::exp2(-2.f * min(std::clamp(stops, 0.f, 1.f), headroom));
}
#endif

// Fade recovery between one and four arcminutes regardless of render resolution.
inline float calcUe3DetailVisibility(float size, float depth)
{
  const float arcMinutes = (60.0f * 180.0f / 3.14159265f) * size / max(depth, 1e-6f);
  const float t = min(max((arcMinutes - 1.0f) / 3.0f, 0.0f), 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// Limit history to one standard deviation so a thin edge cannot retain a newly occluded surface.
inline float resolveUe3RecoveryCoverage(float current, float secondMoment, float low, float high, float previous)
{
  const float radius = sqrt(max(0.0f, secondMoment - current * current));
  const float history = min(max(previous, max(low, current - radius)), min(high, current + radius));
  const float filtered = history + 0.125f * (current - history);

  // Allow five R8 steps of drift for small LOD changes inside the distance fade.
  // Keep the strict clamp at full coverage and at excluded pixels.
  const float tolerance = min(5.0f / 255.0f, min(low, 1.0f - high));
  return min(max(previous, filtered - tolerance), filtered + tolerance);
}

// The guided shoulder reaches half strength near 0.67 and rolls off at display white.
// See "Highlight recovery" in UE3Compatibility.md for both curves.
inline float calcUe3RecoveredLight(float value, float amount, bool useGuide)
{
  const float square = value * value;
  const float fourth = square * square;
  const float eighth = fourth * fourth;
  if (!useGuide)
  {
    return value - amount * fourth * (1.0f - eighth);
  }

  const float shoulder = eighth / (eighth + 0.04f);
  const float headroom = 1.0f - eighth * fourth * square;
  return value - amount * 0.21f * shoulder * headroom;
}

// Average the colour limit over [1/8, 3/8] of the remaining luma range.
// This rounds both corners of the clamp as a coloured shadow turns neutral.
// Each clamped target is monotone in RGB, so their average is too.
inline float calcUe3HighlightGain(float stockLuma, float recoveredLuma, float recoveredPeak)
{
  const float radius = 0.125f * (1.0f - stockLuma);
  const float colourLimit = recoveredPeak - 2.0f * radius;
  const float centre = min(stockLuma, max(recoveredLuma, colourLimit));

  // Integrating the ramps adds a triangle at the lower bound and removes one at the upper bound.
  // The two terms cancel exactly at zero recovery.
  const float low = max(radius - abs(colourLimit - recoveredLuma), 0.0f);
  const float high = max(radius - abs(colourLimit - stockLuma), 0.0f);
  const float target = centre + (low * low - high * high) / max(4.0f * radius, 1e-7f);

  return stockLuma > 0.0f ? target / stockLuma : 1.0f;
}

#ifdef __cplusplus
}
#include "rtx/utility/cpu_gpu_compat_undef.h"
#endif

#endif  // TONEMAPPING_UE3_H
