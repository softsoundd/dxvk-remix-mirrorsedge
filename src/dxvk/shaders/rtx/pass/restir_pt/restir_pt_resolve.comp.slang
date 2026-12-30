/*
* Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx/pass/integrate/integrate_indirect_binding_indices.h"
#include "rtx/pass/restir_pt/reconstruction.slangh"
#include "rtx/utility/geometry_flags.slangh"
#include "rtx/utility/debug_view_helpers.slangh"
#include "rtx/algorithm/integrator_helpers.slangh"

layout(push_constant)
ConstantBuffer<ReSTIRPTArgs> ptArgs;
layout(binding = RESTIR_PT_CURRENT)
StructuredBuffer<PackedPTReservoir> PTNextHistory;
layout(binding = RESTIR_PT_HISTORY)
StructuredBuffer<PackedPTReservoir> PTShading;
layout(r16ui, binding = RESTIR_PT_DUPLICATION)
RWTexture2D<uint> PTDuplication;
layout(rg16f, binding = RESTIR_PT_MOTION)
Texture2D<float2> PTMotion;
layout(r16ui, binding = INTEGRATE_INDIRECT_BINDING_SHARED_FLAGS_INPUT)
RWTexture2D<uint16_t> SharedFlags;
layout(rgba16f, binding = INTEGRATE_INDIRECT_BINDING_INDIRECT_RADIANCE_HIT_DISTANCE_OUTPUT)
RWTexture2D<float4> IndirectRadianceHitDistance;
layout(r32f, binding = INTEGRATE_INDIRECT_BINDING_REFLECTION_SEGMENT_OUTPUT)
RWTexture2D<float> ReflectionSegment;

static const uint kPTTile = RESTIR_PT_RESOLVE_SIZE + 2 * kPTRadius;
groupshared uint ptSampleIds[kPTTile * kPTTile];

// Estimate the incident energy on similar surfaces using the read-only
// shading page. Include a halo so the support is the same across groups.
static const uint kPTGuardRadius = 5u;
static const uint kPTGuardTile = RESTIR_PT_RESOLVE_SIZE + 2u * kPTGuardRadius;
groupshared uint4 ptLighting[kPTGuardTile * kPTGuardTile];

// Interleaved spatial reuse never feeds back into history. Unscheduled
// tiles still have their temporal estimate, including in the filter halo.
PackedPTReservoir ptLoadShading(uint2 pixel)
{
  if ((ptArgs.reuseFlags & RESTIR_PT_INTERLEAVE) &&
      !ptHasSpatialSample(pixel, cb.camera.resolution, cb.frameIdx, ptArgs.reuseFlags >> RESTIR_PT_PHASE_SHIFT))
  {
    return PTNextHistory[ptIndex(pixel)];
  }
  return PTShading[ptIndex(pixel)];
}

void ptLoadLighting(uint2 origin, uint lane)
{
  for (uint i = lane; i < kPTGuardTile * kPTGuardTile; i += RESTIR_PT_RESOLVE_SIZE * RESTIR_PT_RESOLVE_SIZE)
  {
    const uint2 coord = origin + uint2(i % kPTGuardTile, i / kPTGuardTile) - kPTGuardRadius;
    uint4 sample = 0u;
    if (all(coord < cb.camera.resolution))
    {
      const PackedPTReservoir q = ptLoadShading(coord);
      const float y = calcBt709Luminance(q.targetWeight.rgb) * q.targetWeight.w;
      if (asfloat(q.guides.w) > 0.0f && y >= 0.0f && isfinite(y))
      {
        sample = uint4(asuint(y), q.guides.x, q.guides.y & 0x00ffffffu, ptSampleId(q.seedAndPath));
      }
    }
    ptLighting[i] = sample;
  }
  GroupMemoryBarrierWithGroupSync();
}

float2 ptOutlierLimits(uint2 local, PTReservoir r, out float sparse)
{
  sparse = 0.0f;
  const float roughness = float(r.material & 255u) / 255.0f;
  if (roughness < 0.1f)
  {
    return 0.0f;
  }
  const float3 normal = signedOctahedralToSphereDirection(snorm2x16ToFloat2x32(r.normal));
  // A shared or reprojected path can appear at multiple pixels.
  // A copy of the centre path cannot corroborate its own brightness.
  const uint centreId = ptLighting[(local.y + kPTGuardRadius) * kPTGuardTile + local.x + kPTGuardRadius].w;
  float sumSquared = 0.0f;
  float brightest = 0.0f;
  float second = 0.0f;
  uint count = 0;
  uint eligible = 0u;
  for (uint y = 0u; y <= 2u * kPTGuardRadius; ++y)
  {
    for (uint x = 0u; x <= 2u * kPTGuardRadius; ++x)
    {
      const uint4 sample = ptLighting[(local.y + y) * kPTGuardTile + local.x + x];
      const uint material = sample.z;
      if (sample.w == 0u || sample.w == centreId ||
          (material >> 16) != (r.material >> 16) ||
          abs(int(material & 255u) - int(r.material & 255u)) > 24 ||
          abs(int((material >> 8) & 255u) - int((r.material >> 8) & 255u)) > 24)
      {
        continue;
      }
      const float3 other = signedOctahedralToSphereDirection(snorm2x16ToFloat2x32(sample.y));
      if (dot(normal, other) < 0.95f)
      {
        continue;
      }
      // A black estimate still measures the frequency of light on this
      // surface. An absent path or a different surface tells us nothing.
      ++eligible;
      if (sample.x == 0u)
      {
        continue;
      }
      const float z = asfloat(sample.x);
      sumSquared += z * z;
      second = max(second, min(brightest, z));
      brightest = max(brightest, z);
      ++count;
    }
  }
  sparse = ptLightingSparsity(count, eligible);
  if (count < 12u)
  {
    return 0.0f;
  }
  // RMS identifies noisy history. Use a peak estimate for fresh
  // contributions, since a few paths can carry most of the light.
  const float rms = sqrt(sumSquared / float(count));
  const float supported = max(rms, ptSupportedPeak(brightest, second, sparse));
  return ptArgs.fireflyThreshold * float2(rms, supported);
}

// Compare all three estimates on exactly the same paths. A neutral
// pixel indicates agreement before the first-bounce NEE cache pass.
void ptCompareRadiance(uint2 pixel, PTReservoir r, float3 resolved)
{
  const float3 fresh = IndirectRadianceHitDistance[pixel].rgb;
  const float3 reused = r.valid() ? r.target * r.weight : fresh;
  storeInDebugView(pixel, float3(calcBt709Luminance(fresh),
    calcBt709Luminance(reused), calcBt709Luminance(resolved)));
}

void ptStoreLighting(uint2 pixel, PTReservoir r, float3 radiance, float distance)
{
  const float4 light = sanitizeRadianceHitDistance(radiance, distance);
  if (cb.debugView == DEBUG_VIEW_RESTIR_PT_RADIANCE)
  {
    ptCompareRadiance(pixel, r, light.rgb);
  }
  IndirectRadianceHitDistance[pixel] = light;
}

[shader("compute")]
[numthreads(RESTIR_PT_RESOLVE_SIZE, RESTIR_PT_RESOLVE_SIZE, 1)]
void main(uint2 pixel : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
  const uint2 origin = group.xy * RESTIR_PT_RESOLVE_SIZE;
  if (ptArgs.reduceDuplication)
  {
    for (uint i = lane; i < kPTTile * kPTTile; i += RESTIR_PT_RESOLVE_SIZE * RESTIR_PT_RESOLVE_SIZE)
    {
      const uint2 coord = origin + uint2(i % kPTTile, i / kPTTile) - kPTRadius;
      uint id = 0u;
      if (all(coord < cb.camera.resolution))
      {
        const PackedPTReservoir sample = PTNextHistory[ptIndex(coord)];
        id = sample.targetWeight.w > 0.0f ? ptSampleId(sample.seedAndPath) : 0u;
      }
      ptSampleIds[i] = id;
    }
    GroupMemoryBarrierWithGroupSync();
  }
  const bool guard = ptArgs.fireflyThreshold > 0.0f && ptArgs.rrDecorrelation > 0.0f && ptArgs.rrDecorrelation < 1.0f;
  if (guard)
  {
    ptLoadLighting(origin, lane);
  }
  if (any(pixel >= cb.camera.resolution))
  {
    return;
  }

  const PackedPTReservoir packed = ptLoadShading(pixel);
  const PTReservoir r = PTReservoir::unpack(packed);
  uint count = 0u;
  if (ptArgs.reduceDuplication)
  {
    const uint2 local = pixel - origin;
    const uint id = ptSampleIds[(local.y + kPTRadius) * kPTTile + local.x + kPTRadius];
    if (id)
    {
      for (uint y = 0u; y <= 2u * kPTRadius; ++y)
      {
        for (uint x = 0u; x <= 2u * kPTRadius; ++x)
        {
          count += uint(ptSampleIds[(local.y + y) * kPTTile + local.x + x] == id);
        }
      }
      --count;
    }
    PTDuplication[pixel] = count;
  }

  if (cb.debugView == DEBUG_VIEW_RESTIR_PT_SOURCE)
  {
    const float3 color = r.age ? float3(1, 0, 0) :
      (r.seed != ptPackPixel(pixel) ? float3(0, 1, 0) : float3(0, 0, 1));
    storeInDebugView(pixel, r.valid() ? color : float3(0.0f));
  }
  else if (cb.debugView == DEBUG_VIEW_RESTIR_PT_RECONNECTION)
  {
    const float3 color = !r.reconnectDepth() ? float3(0, 0, 1) :
      (r.reconnectDepth() == 1u ? float3(0, 1, 0) : float3(1, 0.5f, 0));
    storeInDebugView(pixel, r.valid() ? color : float3(0.0f));
  }
  else if (cb.debugView == DEBUG_VIEW_RESTIR_PT_HISTORY)
  {
    const float paths = (ptArgs.reuseFlags & RESTIR_PT_SPATIAL_PASS) ? 2.0f : 1.0f;
    const float maxConfidence = paths * (1.0f + float(ptArgs.historyLength));
    const float3 history = float3(float(r.age) / float(ptMaxAge(ptArgs.historyLength)),
      r.confidence / maxConfidence, float(count) / float(kPTNeighbours));
    storeInDebugView(pixel, r.valid() ? history : float3(0.0f));
  }

  float3 radiance = r.target * r.weight;
  const bool resample = r.valid() && ptArgs.rrDecorrelation < 1.0f && all(isfinite(radiance));
  if (!resample && cb.debugView == DEBUG_VIEW_RESTIR_PT_RADIANCE)
  {
    ptCompareRadiance(pixel, r, IndirectRadianceHitDistance[pixel].rgb);
  }
  if (!resample && !r.freshLobeChanged())
  {
    return;
  }
  GeometryFlags flags = geometryFlagsReadFromGBuffer(pixel, SharedFlags);
  flags.firstSampledLobeIsSpecular = flags.firstSampledLobeIsSpecular != r.freshLobeChanged();
  if (!resample)
  {
    geometryFlagsWriteToGBuffer(flags, pixel, SharedFlags);
    return;
  }
  if (ptArgs.rrDecorrelation > 0.0f)
  {
    // Average the two estimates whenever a single denoiser lobe can
    // represent both. A zero draw carries no light in either channel.
    const float4 fresh = IndirectRadianceHitDistance[pixel];
    float limit = 0.0f;
    float weight = ptArgs.rrDecorrelation;
    if (guard)
    {
      float sparse;
      const float2 limits = ptOutlierLimits(pixel - origin, r, sparse);
      const float freshY = calcBt709Luminance(fresh.rgb);
      const float reusedY = r.importance() * r.weight;
      limit = limits.y;
      weight = ptReconstructionWeight(weight, PTMotion[pixel], sparse, freshY, reusedY, limits);
    }
    bool useFresh = weight >= 1.0f;
    if (useFresh)
    {
      radiance = fresh.rgb;
    }
    else if (r.specular() == flags.firstSampledLobeIsSpecular || !any(fresh.rgb > 0.0f))
    {
      // Keep the distance from the estimate that supplies more light.
      useFresh = ptBlendLobe(radiance, fresh.rgb, weight, 0.5f);
    }
    else
    {
      useFresh = ptMixLobes(radiance, fresh.rgb, weight, ptRandom(pixel, 130u));
    }
    radiance = ptCompressOutlier(radiance, limit);
    if (useFresh)
    {
      // The local estimate already carries the matching segment and distance.
      geometryFlagsWriteToGBuffer(flags, pixel, SharedFlags);
      ptStoreLighting(pixel, r, radiance, fresh.a);
      return;
    }
  }
  flags.firstSampledLobeIsSpecular = r.specular();
  geometryFlagsWriteToGBuffer(flags, pixel, SharedFlags);
  ptStoreLighting(pixel, r, radiance, r.denoiserHitDistance());
  if (cb.volumeArgs.enable && !flags.performedAnyPSR() && !flags.secondarySurfaceMask)
  {
    ReflectionSegment[pixel] = r.hitDistance;
  }
}
