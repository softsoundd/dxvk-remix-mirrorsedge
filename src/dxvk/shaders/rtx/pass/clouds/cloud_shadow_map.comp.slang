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

// Trace the sunlight entering each texel at the cloud base. The toroidal window follows
// the field. New strips bake in full while the rest of the rows refresh in turn.

#include "rtx/pass/clouds/cloud_binding_indices.h"
#include "rtx/pass/clouds/cloud_field.slangh"
#include "rtx/pass/clouds/cloud_shadow_map.slangh"

layout(binding = CLOUD_BINDING_CONSTANTS)
ConstantBuffer<CloudConstants> constants;

layout(binding = CLOUD_BINDING_VOLUME_SAMPLER)
SamplerState volumeSampler;

layout(binding = CLOUD_BINDING_NVDF)
Texture3D<float> nvdf;

layout(binding = CLOUD_BINDING_DETAIL_NOISE)
Texture3D<float4> detailNoise;

layout(binding = CLOUD_BINDING_BAKE_OUTPUT, rg16f)
RWTexture2D<float2> shadowRays;

layout(push_constant)
ConstantBuffer<CloudPassArgs> passArgs;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID)
{
  const CloudArgs cloud = constants.cloud;
  const AtmosphereArgs atmosphere = constants.atmosphere;

  const uint period = max(passArgs.period, 1u);
  const uint2 texel = uint2(dispatchId.x + passArgs.offset, cloudInterleavedTexel(dispatchId.y, period, passArgs.phase)) % uint2(CLOUD_SHADOW_MAP_SIZE);

  const float extentKm = max(cloud.shadowMapExtentKm, 1e-3f);
  const vec2 uv = (vec2(texel) + 0.5f) / float(CLOUD_SHADOW_MAP_SIZE);
  const vec2 fieldXz = vec2(
    cloudWindowTexelToFieldKm(uv.x, cloud.gridOriginKm.z, extentKm),
    cloudWindowTexelToFieldKm(uv.y, cloud.gridOriginKm.w, extentKm));
  const vec3 baseKm = vec3(fieldXz.x + cloud.windOffsetKm.x, cloud.baseAltitudeKm, fieldXz.y + cloud.windOffsetKm.y);

  const vec3 sunDir = normalize(atmosphere.sunDirection);
  if (sunDir.y <= 1e-3f)
  {
    shadowRays[texel] = vec2(1.0f);
    return;
  }

  const float tExit = cloudSlabExitDistance(baseKm.y, sunDir.y, cloud, atmosphere.planetRadius);
  const float span = clamp(tExit, 0.0f, kCloudShadowRangeKm);
  if (span <= 0.0f || cloudSunPathFullyFaded(baseKm.xz, baseKm.xz + sunDir.xz * span, cloud))
  {
    shadowRays[texel] = vec2(0.0f);
    return;
  }

  // Neighbouring rays sample the same planes perpendicular to the sun in the moving field.
  // The trapezoids start at zero density on the base and end exactly at the clipped exit.
  const float spacing = cloudShadowSpacingKm(span);
  const float along = dot(fieldXz, sunDir.xz) + baseKm.y * sunDir.y;
  const float first = (1.0f - frac(along / spacing)) * spacing;
  const float footprint = (extentKm / float(CLOUD_SHADOW_MAP_SIZE)) * exp2(-cloud.detailLodBias);
  float integral = 0.0f;
  float previous = 0.0f;
  float lastDensity = 0.0f;
  float emptyUntil = 0.0f;
  for (float plane = first; previous < span; plane += spacing)
  {
    const float t = min(plane, span);
    float density = 0.0f;
    if (t >= emptyUntil)
    {
      const vec3 p = vec3(baseKm.x + sunDir.x * t, cloudAltitudeAlong(baseKm.y, sunDir.y, t, atmosphere.planetRadius), baseKm.z + sunDir.z * t);
      const vec2 controls = cloudControls(p.xz, cloud);
      float emptyKm;
      density = cloudSampleExtinctionDensity(p, controls.x, controls.y, true, footprint, cloud, nvdf, detailNoise, volumeSampler, emptyKm);
      emptyUntil = t + emptyKm * cloud.nvdfStepScale;
    }
    integral += 0.5f * (lastDensity + density) * (t - previous);
    previous = t;
    lastDensity = density;

    // Beyond nine optical depths both occlusions round to one in half precision.
    if (integral * cloud.shadowExtinctionKm >= 9.0f)
    {
      break;
    }
  }

  // Filter the fraction of light blocked by the cloud. Zero also represents a cleared map.
  shadowRays[texel] = 1.0f - exp(-integral * vec2(cloud.extinctionKm, cloud.shadowExtinctionKm));
}
