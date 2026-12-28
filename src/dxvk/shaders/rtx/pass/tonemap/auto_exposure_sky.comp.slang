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
#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/tonemap/tonemapping.h"

#include "rtx/utility/common.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/utility/sampling.slangh"
#include "rtx/concept/ray/ray.slangh"
#include "rtx/algorithm/visibility.slangh"
#include "rtx/pass/atmosphere/atmosphere_common.slangh"

#if AUTO_EXPOSURE_SKY_OUTPUT <= COMMON_MAX_BINDING
#error "Auto exposure sky output overlaps common bindings"
#endif

layout(binding = AUTO_EXPOSURE_SKY_OUTPUT)
RWTexture1D<uint> OutHistogram;

static const uint kSkySamples = 256;
groupshared float g_sky[kSkySamples];

// Estimate the radiance of a horizontal diffuse white card at the camera.
// Cosine sampling cancels the Lambertian cosine and normalization factors.
[shader("compute")]
[numthreads(kSkySamples, 1, 1)]
void main(uint index : SV_GroupIndex)
{
  // A fixed Fibonacci lattice around world up keeps the reading independent of camera rotation and jitter.
  const float kGoldenRatioConjugate = 0.61803398875f;
  const float2 xi = float2((index + 0.5f) / kSkySamples, frac((index + 0.5f) * kGoldenRatioConjugate));
  float pdf;
  const float3 localDir = calcCosineHemisphereDirectionSample(xi, pdf);
  const float3 direction = cb.isZUp ? localDir : localDir.xzy;

  // Match the two-sided sky visibility test for aerial perspective.
  // The mask excludes the player and view model.
  Ray ray = rayCreateEmpty();
  ray.origin = cb.atmosphereArgs.cameraPosition + direction * (0.02f * cb.metersToWorldUnitScale);
  ray.direction = direction;
  ray.tMax = 20000.f * cb.metersToWorldUnitScale;
  const uint8_t mask = OBJECT_MASK_OPAQUE | OBJECT_MASK_ALPHA_BLEND;
  const VisibilityResult result = traceVisibilityRay<visibilityModeDisableCulling>(
    ray, mask, invalidRayPortalIndex, PORTAL_SPACE_NONE);

  float luminance = 0.f;
  if (!result.hasOpaqueHit)
  {
    const float3 sky = sampleSkyAmbientForVolume(localDir.xzy, cb.atmosphereArgs, AtmosphereSkyViewLut);
    luminance = calcBt709Luminance(sky * saturate(result.attenuation));
  }
  g_sky[index] = isValidValue(luminance) ? max(luminance, 0.f) : 0.f;
  GroupMemoryBarrierWithGroupSync();

  for (uint stride = kSkySamples / 2; stride > 0; stride /= 2)
  {
    if (index < stride)
    {
      g_sky[index] += g_sky[index + stride];
    }
    GroupMemoryBarrierWithGroupSync();
  }

  if (index == 0)
  {
    OutHistogram[EXPOSURE_SKY_TEXEL] = asuint(g_sky[0] / kSkySamples);
  }
}
