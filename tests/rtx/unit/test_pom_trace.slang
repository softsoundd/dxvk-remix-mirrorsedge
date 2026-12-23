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

#define RAY_TRACING_PRIMARY_RAY
#define OPAQUE_MATERIAL_USE_POM 1

// Supply the ray constants locally so the CPU test needs no GPU resources.
#define cb unusedConstants
#include "rtx/pass/common_bindings.slangh"
#undef cb

static RaytraceArgs cb;
#include "rtx/pass/gbuffer/gbuffer_binding_indices.h"
#include "rtx/pass/gbuffer/gbuffer_bindings.slangh"
#include "rtx/algorithm/geometry_resolver.slangh"

float4 traceHeight(
  Texture2D heightMap, SamplerState sampler, float2 uv, float3 direction, float footprintTexels,
  float4 bounds = float4(0.0f), float neutralHeight = 1.0f)
{
  uint width;
  uint height;
  heightMap.GetDimensions(width, height);
  const float2 footprint = footprintTexels / float2(width, height);
  uint iterations = 0;
  const float3 hit = pomTraceRay(
    heightMap, sampler, float3(uv, 1.0f), direction, float2(footprint.x, 0.0f), float2(0.0f, footprint.y),
    iterations, neutralHeight, bounds);
  return float4(hit, float(iterations));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void testPomTrace(
  uniform Texture2D pane, uniform Texture2D ramp, uniform SamplerState sampler,
  uniform RWStructuredBuffer<float4> hits, uniform uint maxIterations)
{
  cb.pomMaxIterations = maxIterations;
  cb.enableUvBoundsLooping = true;
  const float2 center = float2(0.5f);
  const float3 perpendicular = float3(0.0f, -0.0f, -1.0f);
  const float3 alongU = float3(0.25f, -0.0f, -1.0f);

  // A flat pane has the same height at every mip, including when the first cell ends the trace.
  hits[0] = traceHeight(pane, sampler, center, perpendicular, 0.0f);
  hits[1] = traceHeight(pane, sampler, center, alongU, 0.0f);
  hits[2] = traceHeight(pane, sampler, center, perpendicular, 4.0f);
  hits[3] = traceHeight(pane, sampler, center, alongU, 2.0f);
  hits[4] = traceHeight(pane, sampler, center, perpendicular, 64.0f);
  hits[5] = traceHeight(pane, sampler, float2(0.6875f, 0.5f), alongU, 0.0f, float4(0.25f, 0.25f, 0.75f, 0.75f));

  // The ray would cross U = 0.5 just below the height field.
  // Streaming in a finer mip doubles the footprint in texels without moving the hit on a flat pane.
  const float2 uv = float2(0.375f, 0.46875f);
  const float3 oblique = float3(0.124f, 0.0625f, -1.0f);
  hits[6] = traceHeight(pane, sampler, uv, oblique, 1.0f);
  hits[7] = traceHeight(pane, sampler, uv, oblique, 2.0f);

  // The ramp's height equals U. Cross fine cells in both directions and a coarse cell at U = 0.375.
  hits[8] = traceHeight(ramp, sampler, float2(0.40625f, 0.5f), perpendicular, 0.0f);
  hits[9] = traceHeight(ramp, sampler, float2(0.25f, 0.5f), alongU, 0.0f);
  hits[10] = traceHeight(ramp, sampler, center, float3(-0.25f, 0.0f, -1.0f), 0.0f);
  hits[11] = traceHeight(ramp, sampler, float2(0.1875f, 0.5f), float3(0.3125f, 0.0f, -1.0f), 2.0f);

  // At a repeat boundary, a small step along this ray rounds back to U = 8.
  const float2 boundary = float2(8.0f, 0.5f);
  const float3 backward = float3(-0.00005f, 0.0f, -1.0f);
  hits[12] = traceHeight(pane, sampler, boundary, backward, 0.0f);
  hits[13] = traceHeight(pane, sampler, boundary, backward, 2.0f);

  // The first mip visited has seven rows. Rounding V = 6/7 back into the last row stalls this ray.
  hits[14] = traceHeight(pane, sampler, float2(0.5f, 1.0f), float3(0.0f, -1.0f, -1.0f), 0.0f);

  // Outward rays exit at the top. Tangent rays and invalid directions leave the mesh hit undisplaced.
  const float3 invalid = float3(asfloat(0x7fc00000u), 0.0f, -1.0f);
  hits[15] = traceHeight(pane, sampler, center, float3(0.25f, 0.0f, 1.0f), 0.0f, float4(0.0f), 0.25f);
  hits[16] = traceHeight(pane, sampler, center, float3(1.0f, 0.0f, 0.0f), 0.0f, float4(0.0f), 0.25f);
  hits[17] = traceHeight(pane, sampler, center, invalid, 0.0f, float4(0.0f), 0.25f);
}
