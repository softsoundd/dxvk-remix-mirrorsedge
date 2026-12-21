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
#ifndef TONEMAPPING_UE3_EXPOSURE_H
#define TONEMAPPING_UE3_EXPOSURE_H

#include "rtx/utility/shader_types.h"

#ifdef __cplusplus
#include "rtx/utility/cpu_gpu_compat.h"
#endif

#define TONEMAPPING_UE3_EXPOSURE_COLOR_INPUT  0
#define TONEMAPPING_UE3_EXPOSURE_OUTPUT       1

// The meter samples the image on a fixed grid: one workgroup of 16x16 threads, each thread
// covering a 16x16 block of grid points, 65536 samples in total.
#define UE3_EXPOSURE_METER_THREADS_PER_AXIS   16
#define UE3_EXPOSURE_METER_SAMPLES_PER_THREAD 16
#define UE3_EXPOSURE_METER_GRID               (UE3_EXPOSURE_METER_THREADS_PER_AXIS * UE3_EXPOSURE_METER_SAMPLES_PER_THREAD)

// These index the texels of the meter's state texture.
// The tone mapper reads only the exposure, which persists across frames.
// The other texels hold the meter's view of the frame for the settings UI.
#define UE3_EXPOSURE_METER_TEXEL_EXPOSURE     0  // Holds E as the game's shader stores it, before Scene_ExposureManual.
#define UE3_EXPOSURE_METER_TEXEL_LUMINOSITY   1  // Holds the metered luminosity in the game's scene units.
#define UE3_EXPOSURE_METER_TEXEL_WANTED       2  // Holds the exposure the key asks for, floored at Scene_ExposureLow^2.
#define UE3_EXPOSURE_METER_TEXEL_TARGET       3  // Holds the adaptation's target, after the ceiling and its headroom.
#define UE3_EXPOSURE_METER_TEXEL_COUNT        4

// Mirror's Edge (TdToneMapExposure) exposure model run on Remix's radiance.
struct ToneMappingUe3ExposureArgs {
  float sceneScale;          // Remix linear radiance -> the game's scene units (exp2 of the calibration EV)
  float deltaTimeSeconds;    // frame time for the adaptation
  float exposureLow;         // Scene_ExposureLow: clamp on sqrt(E), as uploaded
  float exposureHigh;        // Scene_ExposureHigh: clamp on sqrt(E), as uploaded

  float speedToLight;        // stops per second while the exposure falls (already scaled by the level's speed factor)
  float speedToDark;         // stops per second while it rises
  float transitionStops;     // distance from the target inside which the movement eases in exponentially
  uint resetHistory;         // 1 = start on the target (camera cut / history reset)

  // Is the exponent of the power mean the clamped samples are averaged with. 1 is the shipped arithmetic mean.
  float meanExponent;
  // Is how many stops the exposure may rise above Scene_ExposureHigh^2. 0 is the shipped hard ceiling.
  float ceilingHeadroomStops;
  float pad0;
  float pad1;
};

#ifdef __cplusplus
namespace dxvk {
#endif

// Returns the highest exposure the meter can reach, which is the ceiling raised by the headroom.
inline float calcUe3MeterExtendedCeiling(float ceiling, float headroomStops)
{
  return ceiling * exp2(max(headroomStops, 0.0f));
}

// Returns the exposure the meter adapts toward, from the exposure the key asks for.
// Returns the wanted exposure when it is at or below the ceiling.
// Returns the ceiling for anything above it when there is no headroom, which is the shipped hard clamp.
// Otherwise the target leaves the ceiling with the meter's own slope and approaches headroomStops above it.
// See "Interior compensation" in UE3Compatibility.md.
inline float calcUe3MeterTarget(float wanted, float ceiling, float headroomStops)
{
  if (wanted <= ceiling || headroomStops <= 0.0f)
  {
    return min(wanted, ceiling);
  }

  const float excessStops = log2(wanted / ceiling);
  return ceiling * exp2(headroomStops * (1.0f - exp(-excessStops / headroomStops)));
}

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include "rtx/utility/cpu_gpu_compat_undef.h"
#endif

#endif  // TONEMAPPING_UE3_EXPOSURE_H
