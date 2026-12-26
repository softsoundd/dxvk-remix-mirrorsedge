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

// Voxelises the cloud bodies (the placement map through the column model, at the nominal coverage) into the
// tile periodic occupancy grid the jump flood turns into the body distance field. The detail volume stays out:
// it erodes at sample time and must not move the baked surface. The live coverage becomes a level set offset
// at sample time, so only a large drift from the nominal needs a re-bake.

#include "rtx/pass/clouds/cloud_binding_indices.h"
#include "rtx/pass/clouds/cloud_field.slangh"
#include "rtx/pass/clouds/cloud_placement.slangh"
#include "rtx/pass/clouds/cloud_nvdf_common.slangh"

layout(binding = CLOUD_BINDING_CONSTANTS)
ConstantBuffer<CloudConstants> constants;

layout(binding = CLOUD_BINDING_PLACEMENT_MAP)
Texture2D<float4> placementMap;

layout(binding = CLOUD_BINDING_VOLUME_SAMPLER)
SamplerState placementSampler;

layout(binding = CLOUD_BINDING_BAKE_OUTPUT, r8)
RWTexture3D<float> occupancyOutput;

// Sample the outflow sources on a disk in the plane of the stable layer. The
// golden-angle spiral avoids a ring of repeated copies of each feeding tower.
// Weight by distance so even a small isolated plume can form an attached skirt.
float cloudOutflow(vec2 uv, float radiusUv, float centre)
{
  float supply = centre;
  vec2 axis = vec2(1.0f, 0.0f);
  const int taps = 16;
  for (int i = 0; i < taps; ++i)
  {
    const float r2 = (float(i) + 0.5f) / float(taps);
    const vec2 offset = axis * (radiusUv * sqrt(r2));
    supply += (1.0f - r2) * placementMap.SampleLevel(placementSampler, frac(uv + offset), 0).a;
    axis = -0.73736888f * axis + 0.67549029f * vec2(-axis.y, axis.x);
  }
  return smoothstep(0.0f, 0.32f, supply / (1.0f + 0.5f * float(taps)));
}

[shader("compute")]
[numthreads(8, 4, 8)]
void main(uint3 threadId : SV_DispatchThreadID) {
  if (any(threadId >= uint3(CLOUD_NVDF_SIZE_XZ, CLOUD_NVDF_SIZE_Y, CLOUD_NVDF_SIZE_XZ))) {
    return;
  }

  const CloudArgs cloud = constants.cloud;

  const vec2 tileUv = cloudNvdfVoxelToTileUv(threadId);
  const float heightFraction = cloudNvdfVoxelToHeightFraction(threadId);
  const float depthKm = cloud.thicknessKm * cloud.columnTopFlatten;
  const float spacingKm = min(cloudUpdraftSpacingKm(cloud), cloud.tileKm);
  const float tall = smoothstep(0.5f, 1.5f, depthKm / cloud.cellSizeKm);
  const float height = saturate(heightFraction / cloud.columnTopFlatten);

  // Break the vertical extrusion of the placement map. A rising column bends and
  // entrains dry air at its sides. Anchor the base and let the crown narrow.
  vec2 uv = tileUv;
  if (tall > 0.0f)
  {
    const float cells = clamp(round(cloud.tileKm / spacingKm), 1.0f, 32.0f);
    const vec3 period = vec3(cells, max(1.0f, round(cloud.thicknessKm / spacingKm)), cells);
    const vec3 p = vec3(tileUv.x, heightFraction, tileUv.y) * period;
    const vec2 drift = vec2(cloudPerlinNoisePeriodic(p + 17.3f, period), cloudPerlinNoisePeriodic(p + 31.7f, period));
    uv += drift * (0.38f * tall * height / cells);
  }
  vec4 placement = placementMap.SampleLevel(placementSampler, frac(uv), 0);
  placement.r -= tall * (0.25f * height * height - 0.04f);

  // A placement blob through a column band is convex, and the detail erosion is only surface deep. Shifting the
  // placement's waterline with a height varying periodic FBM bakes overhangs, notches and lumps into the body
  // itself. Zero mean, so the coverage is unchanged.
  if (cloud.nvdfBodyErosion > 0.0f)
  {
    const float carveCyclesXZ = clamp(round(1.8f * cloud.tileKm / spacingKm), 4.0f, 24.0f);
    const float carveCyclesY = max(1.0f, round(carveCyclesXZ * cloud.thicknessKm / max(cloud.tileKm, 1e-3f)));
    const vec3 carvePeriod = vec3(carveCyclesXZ, carveCyclesY, carveCyclesXZ);
    const float carve = cloudFbmPeriodic(vec3(tileUv.x, heightFraction, tileUv.y) * carvePeriod, 4, 67.3f, carvePeriod);
    placement.r += carve * 0.25f * cloud.nvdfBodyErosion;
    // A saturated core has no waterline left to move. Carry the same lobes
    // onto the crown through its growth, without roughening the base.
    placement.g = saturate(placement.g + carve * 0.45f * cloud.nvdfBodyErosion);
  }
  placement.r = saturate(placement.r);

  const CloudColumn column = cloudComputeColumn(placement, saturate(cloud.nvdfNominalCoverage), cloud);
  float top = column.topFrac;
  bool shelf = false;
  if (cloud.spreading > 0.0f)
  {
    // Moderate plumes flatten as they approach a stable layer. Vigorous towers
    // penetrate it, leaving a skirt attached partway up the cloud.
    const float overshoot = max(top - cloud.spreadHeight, 0.0f);
    const float through = smoothstep(0.06f, 0.33f, overshoot);
    top -= cloud.spreading * (1.0f - through) * overshoot;

    // Keep the spreading layer thin and bounded in physical units. Gather
    // only in this narrow band, and only in the bake. The resulting overhangs
    // share the body's normal distance field, live erosion and lighting.
    const float depth = min(0.26f, min(0.85f, 0.24f * spacingKm) / cloud.thicknessKm);
    const float bandY = (heightFraction - cloud.spreadHeight) / depth;
    if (abs(bandY) < 1.0f && heightFraction < cloud.columnTopFlatten)
    {
      const float radius = (0.14f + 0.38f * cloud.spreading) * spacingKm / cloud.tileKm;
      const float supply = cloudOutflow(uv, radius, placement.a);
      // Thicken the underside near the parent and let the existing carved
      // shoulders break up the edges, without filling the gap under a shelf.
      const float shoulder = saturate(placement.r + cloud.nvdfNominalCoverage - 0.5f);
      const float localDepth = sqrt(supply * cloud.spreading) * (0.68f + 0.52f * shoulder);
      const float centre = -0.16f * localDepth + 0.28f * (placement.b - 0.5f);
      shelf = abs(bandY - centre) < 0.5f * localDepth;
    }
  }
  const bool occupied = shelf || (column.presence > 0.001f && heightFraction > column.baseFrac && heightFraction < top);

  occupancyOutput[threadId] = occupied ? 1.0f : 0.0f;
}
