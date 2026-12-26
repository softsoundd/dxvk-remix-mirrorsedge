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

// The placement map the per-column body model reads, tiling at the field's tile:
//   R: strength of the clustered updrafts, including their smaller turrets and regional moisture.
//   G: growth of the local cloud top.
//   B: low frequency lift of the local cloud base.
//   A: potential outflow from columns reaching the stable layer, before body carving.
// Every lattice wraps to an integer period. Adjacent integer cell counts blend, so the cell size is continuous.

#include "rtx/pass/clouds/cloud_binding_indices.h"
#include "rtx/pass/clouds/cloud_field.slangh"
#include "rtx/pass/clouds/cloud_placement.slangh"

layout(binding = CLOUD_BINDING_CONSTANTS)
ConstantBuffer<CloudConstants> constants;

layout(binding = CLOUD_BINDING_BAKE_OUTPUT, rgba8)
RWTexture2D<float4> placementOutput;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
  if (any(threadId.xy >= uint2(CLOUD_PLACEMENT_MAP_SIZE)))
  {
    return;
  }

  const CloudArgs cloud = constants.cloud;
  const vec2 uv = (vec2(threadId.xy) + 0.5f) / float(CLOUD_PLACEMENT_MAP_SIZE);
  const float cells = clamp(cloud.tileKm / cloudUpdraftSpacingKm(cloud), 1.0f, 32.0f);
  const vec3 placement = cloudPlacement(uv, cells, cloud.weatherSeed, cloud.development);
  float outflow = 0.0f;
  if (cloud.spreading > 0.0f)
  {
    // Use the same rise and feather as the occupancy pass. A weak shoulder, an
    // updraft that never reaches the layer or a base above it supplies no outflow.
    const CloudColumn column = cloudComputeColumn(vec4(placement, 0.0f), cloud.nvdfNominalCoverage, cloud);
    outflow = smoothstep(0.25f, 0.85f, column.presence)
            * smoothstep(0.0f, 0.12f, column.topFrac - cloud.spreadHeight)
            * smoothstep(0.0f, 0.14f, cloud.spreadHeight - column.baseFrac);
  }
  placementOutput[threadId.xy] = vec4(placement, outflow);
}
