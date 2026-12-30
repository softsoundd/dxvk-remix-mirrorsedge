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

#include "rtx/pass/clouds/cloud_binding_indices.h"
#include "rtx/pass/clouds/cloud_shadow_map.slangh"

layout(binding = CLOUD_BINDING_CONSTANTS)
ConstantBuffer<CloudConstants> constants;

layout(binding = CLOUD_BINDING_VOLUME_SAMPLER)
SamplerState volumeSampler;

layout(binding = CLOUD_BINDING_BAKE_INPUT)
Texture2D<float2> shadowRays;

layout(binding = CLOUD_BINDING_BAKE_OUTPUT, rgba16f)
RWTexture2D<float4> shadowMapOutput;

float shadowTap(vec2 relativeKm, CloudArgs cloud)
{
  const vec2 uv = cloudShadowTapUv(relativeKm, cloud.gridOriginKm.zw, cloud.shadowMapExtentKm);
  return shadowRays.SampleLevel(volumeSampler, uv, 0).y;
}

// Integrate parallel chords across the disc. Each chord carries its own length
// as weight. Two Gauss points resolve its width once it spans more than a texel.
float filterShadow(vec2 relativeKm, vec2 along, vec2 radiiKm, float centre, CloudArgs cloud)
{
  const float texelKm = cloud.shadowMapExtentKm / float(CLOUD_SHADOW_MAP_SIZE);
  if (max(radiiKm.x, radiiKm.y) <= 0.5f * texelKm)
  {
    return centre;
  }

  // Account for the texel footprint on both axes. Grow the first three chords
  // continuously out of the centre and bound the work for very large discs.
  const vec2 resolved = sqrt(max(radiiKm * radiiKm - 0.25f * texelKm * texelKm, vec2(0.0f)));
  const float radius = clamp(resolved.x / texelKm, 1.5f, 24.0f);
  const int steps = int(radius);
  const vec2 stride = along * (resolved.x / radius);
  const vec2 across = vec2(-along.y, along.x);
  const float width = resolved.y * rsqrt(3.0f);
  float sum = 0.0f;
  float weights = 0.0f;
  for (int i = -steps; i <= steps; ++i)
  {
    const float u = float(i) / radius;
    const float chord = sqrt(saturate(1.0f - u * u));
    const vec2 p = relativeKm + float(i) * stride;
    if (width > 0.0f)
    {
      const vec2 offset = across * (width * chord);
      sum += chord * 0.5f * (shadowTap(p - offset, cloud) + shadowTap(p + offset, cloud));
    }
    else
    {
      sum += chord * shadowTap(p, cloud);
    }
    weights += chord;
  }
  return sum / weights;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID)
{
  const CloudArgs cloud = constants.cloud;
  const AtmosphereArgs atmosphere = constants.atmosphere;
  const vec3 sun = atmosphere.sunDirection;
  const vec2 along = dot(sun.xz, sun.xz) > 1e-8f ? normalize(sun.xz) : vec2(1.0f, 0.0f);
  const float casterKm = cloudShadowCasterKm(cloud, sun.y, atmosphere.planetRadius);
  const vec2 halfRadii = cloudShadowRadiiKm(0.5f * cloud.baseAltitudeKm, casterKm,
    sun.y, atmosphere.planetRadius, atmosphere.sunAngularRadius, atmosphere.sunVerticalScale);
  const vec2 groundRadii = cloudShadowRadiiKm(0.0f, casterKm,
    sun.y, atmosphere.planetRadius, atmosphere.sunAngularRadius, atmosphere.sunVerticalScale);

  const vec2 uv = (vec2(dispatchId.xy) + 0.5f) / float(CLOUD_SHADOW_MAP_SIZE);
  const float extent = cloud.shadowMapExtentKm;
  const vec2 relativeKm = (frac(uv - cloud.gridOriginKm.zw / extent + 0.5f) - 0.5f) * extent;
  const vec2 centre = shadowRays.Load(int3(dispatchId.xy, 0));
  const float halfway = filterShadow(relativeKm, along, halfRadii, centre.y, cloud);
  const float ground = filterShadow(relativeKm, along, groundRadii, centre.y, cloud);
  shadowMapOutput[dispatchId.xy] = vec4(centre, halfway, ground);
}
