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
#ifndef AUTO_EXPOSURE_H
#define AUTO_EXPOSURE_H

#include "rtx/pass/tonemap/tonemapping.h"

#ifdef __cplusplus
#include "rtx/utility/cpu_gpu_compat.h"

namespace dxvk {
#endif

static const float kExposureMiddleGrey = 0.18f;

// A percentile can cut through a bin, even when every sample lands in the same bin.
inline float calcExposureBinWeight(float cumulativeWeight, float binWeight, float lowCut, float highCut)
{
  return max(0.f, min(cumulativeWeight, highCut) - max(cumulativeWeight - binWeight, lowCut));
}

// Bound the reflected-light reading by the skylight at the camera.
// Weak skylight relaxes the limit so an enclosed room can brighten.
inline float limitExposureBySkylight(float exposure, float reflectedLuminance, float skyLuminance, float key)
{
  if (skyLuminance <= 0.f || key <= 0.f)
  {
    return exposure;
  }

  const float skyExposure = kExposureMiddleGrey / skyLuminance;
  const float reflectedExposure = key / max(reflectedLuminance, 1e-6f);
  const float limit = min(max(reflectedExposure, key * skyExposure), skyExposure);
  return min(exposure, limit);
}

inline float calcTrimmedExposure(float meanLuminance, float sceneLuminance, float reflectedLuminance,
                                 float skyLuminance, ToneMappingAutoExposureArgs args)
{
  // Protect midtones when the selected band consists mostly of sunlit surfaces.
  const float exposure = max(args.targetLuminance / meanLuminance, args.minAverageLuminance / sceneLuminance);
  const float limited = limitExposureBySkylight(exposure, reflectedLuminance, skyLuminance, args.skyMeteringKey);
  return min(max(limited, exp2(args.minExposureStops)), exp2(args.maxExposureStops));
}

// Equal changes in either direction take equally long in stops.
inline float adaptExposure(float previous, float target, float speedTimesSeconds)
{
  return exp2(log2(target) + (log2(previous) - log2(target)) * exp2(-speedTimesSeconds));
}

#ifdef __cplusplus
}
#include "rtx/utility/cpu_gpu_compat_undef.h"
#endif

#endif  // AUTO_EXPOSURE_H
