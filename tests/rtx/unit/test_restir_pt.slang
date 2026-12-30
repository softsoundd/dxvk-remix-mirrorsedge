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

#define cb unusedConstants
#include "rtx/pass/common_bindings.slangh"
#undef cb

static RaytraceArgs cb;
#include "rtx/pass/restir_pt/trace.slangh"
#include "rtx/pass/restir_pt/reconstruction.slangh"
#include "rtx/utility/common.slangh"

[shader("compute")]
[numthreads(1, 1, 1)]
void testRestirPT(uniform RWStructuredBuffer<uint> results)
{
  PTTrace trace = (PTTrace)0;
  trace.survival = 1.0f;
  trace.result.seed = ptPackPixel(uint2(3617, 2159));
  trace.result.frame = 91;
  trace.result.path = kPTFirstSpecular;
  trace.result.confidence = 1.0f;
  trace.result.hitDistance = 1024.0f;
  trace.result.material = 1234;
  trace.result.age = 42;
  trace.offer(1, kPTEmission, 0.0f);
  results[0] = !trace.result.valid() && trace.weightSum == 0.0f;

  trace.offer(1, kPTEmission, 2.0f);
  trace.offer(2, kPTNEE, 4.0f);
  PTReservoir center = trace.result;
  center.weight = trace.weightSum / center.importance();
  results[1] = all(abs(center.target * center.weight - 6.0f) < 0.0001f) &&
    ((center.depth() == 1 && center.endpoint() == kPTEmission) ||
     (center.depth() == 2 && center.endpoint() == kPTNEE));
  const PTReservoir unpacked = PTReservoir::unpack(center.pack());
  results[2] = all(ptUnpackPixel(unpacked.seed) == uint2(3617, 2159)) && unpacked.frame == 91 &&
    unpacked.specular() && unpacked.path == center.path && unpacked.material == 1234 && unpacked.age == 42 &&
    unpacked.hitDistance == 1024.0f && unpacked.confidence == 1.0f;

  const float3 z = float3(0, 0, 1);
  trace.minFootprint = 1.0f;
  trace.beginEdge(0.0f, z, z, 2.0f, false, true);
  trace.recordHit(1, z, -z, 0.5f, 0.0f);
  results[4] = trace.edgeFlags == 0u;
  trace.beginEdge(0.0f, z, z, 0.5f, false, true);
  trace.recordHit(1, z, -z, 2.0f, 0.0f);
  results[5] = trace.edgeFlags == 0u;
  trace.beginEdge(0.0f, z, z, 1.0f, true, false);
  trace.recordHit(1, 3.0f * z, -z, 1.0f, 0.0f);
  results[16] = trace.edgeFlags == 0u;
  trace.beginEdge(0.0f, z, z, 0.5f, true, true);
  trace.recordHit(2, 2.0f * z, -z, 0.5f, 0.0f);
  trace.recordHit(3, 3.0f * z, -z, 0.5f, 0.0f);
  results[3] = trace.edgeFlags == ((2u << 8) | kPTReconnectSpecular) &&
    all(trace.edge == float4(0, 0, 2, 0.125f));
  results[17] = trace.result.reconnectDepth() == 0 && trace.result.reconnect.w == 0.0f;

  PTReservoir empty = (PTReservoir)0;
  PTReservoir r = ptCombine(center, empty, 1, 0, 0, 0.5f);
  results[6] = r.seed == center.seed && r.confidence == 1 && abs(r.weight - center.weight) < 0.00001f;
  PTReservoir donor = center;
  donor.target = 6.0f;
  donor.weight = 1.0f;
  donor.confidence = 9;
  donor.seed = 17;
  donor.material = 23;
  donor.normal = 37;
  r = ptCombine(center, donor, 0.1f, 0.9f, 1, 0.5f);
  results[7] = all(abs(r.target * r.weight - 6.0f) < 0.0001f) && r.confidence == 10;
  results[8] = r.material == center.material && r.normal == center.normal && r.seed == donor.seed;
  r = ptCombine(center, donor, 0.5f, 0.5f, 2, 0.75f);
  results[9] = all(abs(r.target * r.weight - 9.0f) < 0.0001f);

  bool reciprocal = true;
  for (uint f = 0; f < 64; ++f)
  {
    for (uint lane = 0; lane < kPTLaneCount; ++lane)
    {
      const uint2 group = uint2(f, 3);
      const uint other = ptPartner(lane, group, f);
      reciprocal = reciprocal && other != lane && other < kPTLaneCount && ptPartner(other, group, f) == lane;
    }
  }
  results[10] = reciprocal;
  results[11] = ptHistoryCap(12, 0) == 12 && ptHistoryCap(12, kPTNeighbours) == 1 &&
    ptHistoryCap(12, 1) > ptHistoryCap(12, 5) && ptHistoryCap(12, 1) < 12;
  results[12] = abs(ptBalance(2, 5 * 0.5f) + ptBalance(5, 2 * 2) - 1.0f) < 1e-6f;
  results[13] = !ptValidJacobian(asfloat(0x7fc00000u)) && !ptValidJacobian(0) &&
    !ptValidJacobian(17) && !ptValidJacobian(1.0f / 17.0f) && ptValidJacobian(1.0f);
  results[14] = !ptCombine(empty, empty, 1, 0, 0, 0.5f).valid();
  results[15] = ptRandom(uint2(10, 30), 128) != ptRandom(uint2(10, 30), 130);

  empty.confidence = 1;
  r = ptCombine(center, empty, 0.5f, 0.5f, 0, 0.5f);
  results[18] = r.confidence == 2 && all(abs(r.target * r.weight - 3.0f) < 0.0001f);
  r = ptCombine(empty, empty, 0.5f, 0.5f, 0, 0.5f);
  results[19] = r.confidence == 2 && !r.valid();
  trace = (PTTrace)0;
  trace.survival = 1.0f;
  trace.minFootprint = 1.0f;
  trace.beginEdge(0.0f, -z, z, 0.5f, false, true);
  trace.recordHit(1, -z, z, 0.5f, 0.0f);
  results[20] = !trace.edgeFlags;
  trace.beginEdge(0.0f, z, z, 0.5f, false, true);
  trace.offerAtHit(1, kPTNEE, 1.0f, z, -z, 0.5f, 0.0f);
  trace.recordHit(1, z, -z, 2.0f, 0.0f);
  results[21] = trace.result.reconnectDepth() == 1 && !trace.edgeFlags;
  trace.recordHit(1, z, -z, asfloat(0x7fc00000u), 0.0f);
  results[23] = !trace.edgeFlags;
  trace.offer(1, kPTSegment, 0.0f);
  trace.offer(2, kPTEmission, 0.0f);
  trace.offer(2, kPTSegment, 0.0f);
  results[22] = trace.segmentIndex == 2;

  trace.result.path = (2u << 16) | (1u << 8) | kPTReconnectSpecular | 3u;
  trace.edgeFlags = (1u << 8) | kPTReconnectSpecular;
  results[24] = trace.matchesEndpoint(3, kPTSegment, 2) && !trace.matchesEndpoint(2, kPTSegment, 2) &&
    !trace.matchesEndpoint(3, kPTSegment, 1) && !trace.matchesEndpoint(3, kPTEmission, 2);
  trace.edgeFlags = 1u << 8;
  results[25] = !trace.matchesEndpoint(3, kPTSegment, 2);
  trace.edgeFlags = ~0u;
  results[26] = !trace.matchesEndpoint(3, kPTSegment, 2);
  trace.result.reconnect = float4(z, 1.0f);
  trace.result.reconnectNormal = sphereDirectionToSnorm2x16(-z);
  results[27] = trace.matchesConnection(z, -z, 1.0f, 0.0f) && !trace.matchesConnection(z, z, 1.0f, 0.0f) &&
    !trace.matchesConnection(z * 0.9f, -z, 1.0f, 0.0f) && trace.matchesConnection(z * 0.999f, -z, 1.0f, 0.001f);

  center.target = float3(2, 0, 0);
  center.weight = 2.0f;
  donor.target = float3(0, 1, 0);
  donor.weight = 3.0f;
  const PTReservoir red = ptCombine(center, donor, 0.5f, 0.25f, 2.0f, 0.999f, true);
  const PTReservoir green = ptCombine(center, donor, 0.5f, 0.25f, 2.0f, 0.0f, true);
  const float3 estimate = float3(2, 1.5f, 0);
  results[28] = red.seed == center.seed && green.seed == donor.seed &&
    all(abs(red.weight * red.target - estimate) < 0.0001f) && all(abs(green.weight * green.target - estimate) < 0.0001f);
  results[29] = abs(red.importance() - center.importance()) < 0.0001f &&
    abs(green.importance() - donor.importance()) < 0.0001f;
  r = ptCombine(center, donor, 0.5f, 0.25f, 2.0f, 0.0f);
  results[30] = all(r.target == donor.target) && r.weight == green.weight;
  donor.path ^= kPTFirstSpecular;
  r = ptCombine(center, donor, 0.5f, 0.25f, 2.0f, 0.0f, true);
  results[31] = all(r.target == donor.target) && !r.specular();

  float3 reusedOnly = 8.0f;
  float3 freshOnly = 8.0f;
  results[32] = !ptMixLobes(reusedOnly, 4.0f, 0.0f, 0.0f) &&
    ptMixLobes(freshOnly, 4.0f, 1.0f, 0.999f) && all(abs(reusedOnly - 8.0f) < 0.0001f) &&
    all(abs(freshOnly - 4.0f) < 0.0001f);
  results[33] = abs(ptTemporalWeight(2.0f, 1.0f, 1.0f) - 2.0f / 3.0f) < 0.0001f;

  const uint2 extent = uint2(13, 9);
  bool bijective = true;
  for (uint f = 0; f < 64; ++f)
  {
    const uint2 offset = ptTranslate(uint2(0u), extent, f);
    for (uint i = 0; i < extent.x * extent.y; ++i)
    {
      const uint2 pixel = uint2(i % extent.x, i / extent.x);
      const uint2 mapped = ptTranslate(pixel, extent, f);
      bijective = bijective && all(mapped < extent) && all((mapped + extent - offset) % extent == pixel);
    }
  }
  results[34] = bijective;
  results[46] = ptTemporalWeight(8.0f, 0.25f, 16.0f) * 16.0f == 0.25f;
  results[47] = ptTemporalWeight(1.0f, 0.0f, 0.0f) == 0.5f;

  // Pan right. The nearer object was three pixels farther right last frame.
  uint2 alternate;
  const float2 pixelCenter = float2(3.5f, 4.5f);
  const float2 previous = float2(10, 4);
  results[48] = ptAlternatePixel(pixelCenter, previous, float2(7, 4), extent, alternate) &&
    all(alternate == uint2(6, 4));
  results[49] = !ptAlternatePixel(pixelCenter, previous, float2(14, 4), extent, alternate) &&
    all(alternate == uint2(0, 0));
  results[50] = !ptAlternatePixel(pixelCenter, float2(64, 1), float2(1, 1), uint2(256), alternate) &&
    !ptAlternatePixel(pixelCenter, previous, float2(0, 0), extent, alternate);
  results[51] = ptOccludedFootprint(float4(25, 30, 32, 48), 10.0f) &&
    !ptOccludedFootprint(float4(25, 30, 32, 99), 10.0f) && !ptOccludedFootprint(0.0f, 10.0f);
  PTReservoir one = (PTReservoir)0;
  one.confidence = 1.0f;
  one.target = 4.0f;
  one.weight = 2.0f;
  one.normal = 13u;
  one.frame = 51u;
  PTReservoir two = one;
  two.frame = ptSampleFrame(one.frame, 1u);
  two.normal = 0u;
  two.target = 2.0f;
  two.weight = 1.0f;
  PTReservoir combined = ptAddInitial(one, two, 1u, 0.1f);
  results[52] = combined.frame == two.frame && combined.normal == one.normal && combined.confidence == 1.0f &&
    all(abs(combined.target * combined.weight - 5.0f) < 0.0001f);
  two.weight = 0.0f;
  two.target = 0.0f;
  combined = ptAddInitial(combined, two, 2u, 0.5f);
  combined = ptAddInitial(combined, two, 3u, 0.9f);
  results[53] = combined.confidence == 1.0f && all(abs(combined.target * combined.weight - 2.5f) < 0.0001f);
  results[54] = ptSampleFrame(17u, 0u) == 17u && (ptSampleFrame(17u, 1u) & 63u) != (17u & 63u) &&
    ptSampleFrame(17u, 2u) > ptSampleFrame(17u, 1u) + 255u;

  results[55] = ptThinReveal(float2(7, 3), float2(5, 3)) &&
    !ptThinReveal(float2(7, 3), float2(5, 4)) && !ptThinReveal(float2(-16, 0), float2(5, 3));
  results[56] = ptAlbedoDrop(40u << 8, 82u << 8) && !ptAlbedoDrop(40u << 8, 81u << 8);
  results[57] = !ptAlbedoDrop(100u << 8, 30u << 8) && !ptAlbedoDrop(0u, (1u << 8) | 255u);
  results[58] = ptAlbedoDrop((14u << 8) | 255u, 30u << 8) && !ptAlbedoDrop(127u << 8, 255u << 8);

  float3 darkLobe = 2.0f;
  float3 brightLobe = darkLobe;
  results[59] = ptMixLobes(brightLobe, 18.0f, 0.25f, 0.749f) &&
    !ptMixLobes(darkLobe, 18.0f, 0.25f, 0.751f) &&
    all(abs(brightLobe - 6.0f) < 0.0001f) && all(abs(darkLobe - brightLobe) < 0.0001f);
  const float3 a = float3(1, 5, 9);
  const float3 b = float3(14, 1, 0);
  float3 fromA = a;
  float3 fromB = a;
  const float probabilityB = calcBt709Luminance(0.6f * b) / calcBt709Luminance(0.4f * a + 0.6f * b);
  results[60] = !ptMixLobes(fromA, b, 0.6f, 0.999f) && ptMixLobes(fromB, b, 0.6f, 0.0f) &&
    all(abs(fromA * (1.0f - probabilityB) - 0.4f * a) < 0.0001f) &&
    all(abs(fromB * probabilityB - 0.6f * b) < 0.0001f);
  float3 zero = 0.0f;
  results[61] = !ptMixLobes(zero, 0.0f, 0.5f, 0.0f) && all(zero == 0.0f) &&
    ptMixLobes(zero, a, 0.25f, 0.9f) && all(abs(zero - 0.25f * a) < 0.0001f);

  center.path = 15u | (kPTSegment << 4) | (14u << 8) | kPTReconnectSpecular | (123u << 16);
  center.age = 64;
  center.material = 0x1abcd;
  PTReservoir last = PTReservoir::unpack(center.pack());
  results[35] = last.depth() == 15 && last.endpoint() == kPTSegment && last.reconnectDepth() == 14 &&
    last.path == center.path && last.age == 64 && last.material == center.material;

  donor.target = asfloat(0x7fc00000u);
  r = ptCombine(center, donor, 0.5f, 0.5f, 1, 0.25f);
  results[36] = r.seed == center.seed && all(r.target == center.target) && r.weight == center.weight;
  results[37] = ptMaxAge(1) > 1 && ptMaxAge(64) <= 255 && ptMaxAge(12) < ptMaxAge(64);

  // One bright draw in a long run of zero contributions. The normalization
  // must include the dark candidates before and after that draw.
  bool retainsLight = true;
  for (uint limit = 1; limit <= 64; limit *= 2)
  {
    empty.confidence = float(limit);
    center.target = 1.0f;
    center.weight = 1.0f;
    const float historyMIS = ptBalance(float(limit), 1.0f);
    r = ptCombine(center, empty, 1.0f - historyMIS, historyMIS, 0.0f, 0.5f);
    float energy = r.importance() * r.weight;
    empty.confidence = 1.0f;
    for (uint age = 0; age < ptMaxAge(limit); ++age)
    {
      r.confidence = ptHistoryConfidence(r.confidence, limit, 0u, false);
      r = ptCombine(empty, r, 1.0f - historyMIS, historyMIS, 1.0f, 0.5f);
      energy += r.importance() * r.weight;
    }
    retainsLight = retainsLight && energy > 0.96f && energy <= 1.0f;
  }
  results[38] = retainsLight;

  center.hitDistance = 123456.0f;
  last = PTReservoir::unpack(center.pack());
  results[39] = last.hitDistance == 123456.0f && last.denoiserHitDistance() == float16Max;
  center.hitDistance = -1.0f;
  last = PTReservoir::unpack(center.pack());
  results[40] = last.hitDistance == -1.0f && last.denoiserHitDistance() == 0.0f;

  center.target = 1.0f;
  center.weight = 1.0f;
  center.confidence = 1.0f;
  center.normal = 1234u;
  donor = center;
  donor.target = float3(1, 2, 3);
  donor.normal = 456u;
  donor.age = 42u;
  const PTReservoir expected = ptCombine(center, donor, 0.25f, 0.75f, 2.0f, 0.0f, true);
  last = PTReservoir::unpack(ptPackShift(donor, 0.75f, 2.0f));
  r = ptCombine(center, last, 0.25f, asfloat(last.normal), 1.0f, 0.0f, true);
  results[41] = all(abs(r.target - expected.target) < 0.0001f) && abs(r.weight - expected.weight) < 0.0001f &&
    r.normal == center.normal && r.age == donor.age;
  last = PTReservoir::unpack(ptPackShift(donor, 0.0f, 0.0f));
  results[42] = asfloat(last.normal) == 1.0f && last.weight == 0.0f;

  trace = (PTTrace)0;
  trace.result.confidence = 1.0f;
  trace.survival = 0.25f;
  trace.offer(1, kPTNEE, 8.0f);
  results[43] = all(trace.result.target == 2.0f) && abs(trace.initialWeight() - 4.0f) < 0.0001f;
  trace.survival *= 0.5f;
  trace.offer(2, kPTEmission, 0.0f);
  trace.result.weight = trace.initialWeight();
  results[44] = all(abs(trace.result.target * trace.result.weight - 8.0f) < 0.0001f);
  donor = trace.result;
  donor.target = 2.0f;
  r = ptCombine(trace.result, donor, 0.5f, 0.5f, 1.0f, 0.25f);
  results[45] = all(abs(r.target * r.weight - 8.0f) < 0.0001f);

  PTReservoir local = (PTReservoir)0;
  local.target = 1.0f;
  local.weight = 2.0f;
  local.confidence = 1.0f;
  PTReservoir old = local;
  old.age = 1u;
  old.weight = 30.0f;
  results[62] = !ptCanShare(local, old, 8.0f) && !ptCanShare(old, local, 8.0f);
  results[63] = ptCanShare(old, local, 0.0f) && ptCanShare(local, old, 0.0f);
  old.age = 0u;
  results[64] = ptCanShare(old, local, 8.0f);
  old.age = 2u;
  old.target = 0.1f;
  results[65] = ptCanShare(local, old, 2.0f) && ptCanShare(old, local, 2.0f);
  local.weight = 0.0f;
  results[66] = !ptCanShare(local, old, 2.0f);
  old.weight = 0.0f;
  results[67] = ptCanShare(old, local, 2.0f);

  float3 accumulated = float3(0, 4, 8);
  results[68] = !ptAccumulateFresh(accumulated, float3(6, 2, 4), 1u, true, 0.99f) &&
    all(accumulated == float3(3, 3, 6));
  accumulated = 2.0f;
  results[69] = ptAccumulateFresh(accumulated, 6.0f, 1u, false, 0.6f) &&
    all(abs(accumulated - 4.0f) < 0.0001f);
  results[70] = !ptAccumulateFresh(accumulated, 0.0f, 2u, false, 0.0f) &&
    all(abs(accumulated - 8.0f / 3.0f) < 0.0001f);
  accumulated = 0.0f;
  const bool switched = ptAccumulateFresh(accumulated, 6.0f, 1u, false, 0.99f);
  results[71] = switched && !ptAccumulateFresh(accumulated, 3.0f, 2u, true, 0.99f) &&
    all(abs(accumulated - 3.0f) < 0.0001f);
  local.weight = old.weight = 1.0f;
  local.path = kPTFreshLobeChanged;
  old.path = (7u << 16) | (1u << 8) | kPTFirstSpecular | 2u;
  r = PTReservoir::unpack(ptCombine(local, old, 0.0f, 1.0f, 1.0f, 0.0f).pack());
  results[72] = r.freshLobeChanged() && r.specular() && r.reconnectDepth() == 1u &&
    r.depth() == 2u && (r.path >> 16) == 7u;
  r = ptAddInitial(old, local, 1u, 0.0f);
  results[73] = !r.freshLobeChanged() && !r.specular();

  const float moved = ptMotionFreshWeight(0.65f, float2(3, 4));
  results[74] = ptGuardedFreshWeight(10.0f, 1.0f, 0.65f, moved, 0.0f) == moved;
  results[75] = abs(ptGuardedFreshWeight(10.0f, 1.0f, 0.65f, moved, 2.5f) - 0.65f) < 0.0001f;
  results[76] = abs(ptGuardedFreshWeight(1.0f, 3.75f, 0.65f, moved, 2.5f) - lerp(moved, 1.0f, 0.5f)) < 0.0001f;
  results[77] = ptGuardedFreshWeight(10.0f, 1.0f, 0.65f, 0.65f, 1.0f) == 0.65f;
  results[78] = ptGuardedFreshWeight(0.0f, 0.0f, 0.5f, moved, 1.0f) == moved;
  results[79] = abs(ptGuardedFreshWeight(10.0f, 0.0f, 0.65f, moved, 1.0f) - 0.65f) < 0.0001f;
  results[80] = ptGuardedFreshWeight(0.0f, 10.0f, 0.65f, moved, 1.0f) == 1.0f;
  results[81] = ptGuardedFreshWeight(1.0f, 1.0f, 0.25f, moved, 0.5f) == moved;

  results[82] = ptMotionFreshWeight(0.65f, float2(0.6f, -0.5f)) == 0.65f;
  results[83] = abs(ptMotionFreshWeight(0.65f, float2(3, 4)) - 0.8775f) < 0.0001f;
  results[84] = ptMotionFreshWeight(0.65f, float2(2, 0)) == ptMotionFreshWeight(0.65f, float2(0, -2));
  results[85] = abs(ptMotionFreshWeight(0.5f, float2(0, 2.5f)) - 0.625f) < 0.0001f;
  results[86] = ptMotionFreshWeight(0.0f, float2(9, 9)) == 0.0f &&
    ptMotionFreshWeight(1.0f, float2(9, 9)) == 1.0f;
  results[87] = ptMotionFreshWeight(0.65f, float2(asfloat(0x7fc00000u), 0.0f)) == 0.65f;

  results[88] = ptPrimaryMask(0u) == 0u && ptPrimaryMask(1u) == 0xc04080c0u;
  bool covers = true;
  for (uint code = 0u; code < 256u; ++code)
  {
    uint quarters = 0u;
    for (uint draw = 0u; draw < 4u; ++draw)
    {
      const uint shiftedByte = code ^ (ptPrimaryMask(draw) & 255u);
      quarters |= 1u << (shiftedByte >> 6);
      covers = covers && shiftedByte < 256u && (shiftedByte & 63u) == (code & 63u);
    }
    covers = covers && quarters == 15u;
  }
  results[89] = covers;
  results[90] = ptPrimaryFrame(ptSampleFrame(0xfffffffeu, 3u), 3u) == 0xfffffffeu;
  trace = (PTTrace)0;
  trace.survival = 1.0f;
  trace.result.path = kPTFirstSpecular | (2u << 6);
  trace.result.confidence = 1.0f;
  trace.offer(3u, kPTEmission, 1.0f);
  r = PTReservoir::unpack(trace.result.pack());
  results[91] = r.drawIndex() == 2u && r.specular() && r.endpoint() == kPTEmission && r.depth() == 3u;
  r.weight = 1.0f;
  local.path = kPTFreshLobeChanged;
  r = ptCombine(local, r, 0.0f, 1.0f, 1.0f, 0.0f);
  results[92] = r.drawIndex() == 2u && r.freshLobeChanged();

  accumulated = 0.0f;
  results[93] = ptAccumulateFresh(accumulated, 4.0f, 3u, true, 0.999f) &&
    all(abs(accumulated - 1.0f) < 0.0001f);
  results[94] = !ptAccumulateFresh(accumulated, 0.0f, 1u, true, 0.0f) &&
    all(abs(accumulated - 0.5f) < 0.0001f);
  accumulated = 1.0f;
  results[95] = ptBlendLobe(accumulated, 4.0f, 0.25f, 0.5f) &&
    all(abs(accumulated - 1.75f) < 0.0001f);
  accumulated = 10.0f;
  results[96] = !ptBlendLobe(accumulated, 1.0f, 0.8f, 0.5f) &&
    all(abs(accumulated - 2.8f) < 0.0001f);
  accumulated = 0.0f;
  results[97] = !ptBlendLobe(accumulated, 0.0f, 0.5f, 0.0f) && all(accumulated == 0.0f);

  trace = (PTTrace)0;
  trace.result.path = 3u << 6;
  trace.result.confidence = 1.0f;
  trace.survival = 1.0f;
  trace.offer(2u, kPTTriangleNEE, 3.0f);
  r = PTReservoir::unpack(trace.result.pack());
  results[98] = r.drawIndex() == 3u && r.isLightEndpoint() && r.endpoint() == kPTTriangleNEE && r.depth() == 2u;
  results[99] = trace.matchesEndpoint(2u, kPTTriangleNEE, 0u) &&
    !trace.matchesEndpoint(2u, kPTNEE, 0u) && !trace.matchesEndpoint(2u, kPTSegment, 0u);
  trace.offer(2u, kPTNEE, 4.0f);
  results[100] = trace.result.isLightEndpoint() && abs(trace.initialWeight() * trace.result.importance() - 7.0f) < 0.0001f;

  trace = (PTTrace)0;
  trace.result.confidence = 1.0f;
  trace.survival = 1.0f;
  trace.offer(1u, kPTEmission, 12000.0f);
  const float filteredWeight = trace.initialWeight(1000.0f);
  results[101] = abs(trace.initialWeight() - 1.0f) < 0.0001f && all(trace.result.target == 12000.0f);
  results[102] = abs(filteredWeight * trace.result.importance() - 1000.0f) < 0.01f;
  PTReservoir brightPath = trace.result;
  brightPath.weight = filteredWeight;
  PTReservoir noLight = (PTReservoir)0;
  noLight.confidence = 1.0f;
  PTReservoir firstBright = ptAddInitial(brightPath, noLight, 1u, 0.5f);
  PTReservoir lastBright = ptAddInitial(noLight, brightPath, 1u, 0.5f);
  results[103] = abs(firstBright.weight - lastBright.weight) < 0.0001f &&
    abs(lastBright.weight * lastBright.importance() - 500.0f) < 0.01f;
  float3 clampedFirst = fireflyFiltering(float3(12000.0f), 1000.0f);
  float3 clampedLast = 0.0f;
  ptAccumulateFresh(clampedFirst, 0.0f, 1u, true, 0.2f);
  ptAccumulateFresh(clampedLast, fireflyFiltering(float3(12000.0f), 1000.0f), 1u, true, 0.2f);
  results[104] = all(abs(clampedFirst - clampedLast) < 0.001f) && all(abs(clampedFirst - 500.0f) < 0.01f);

  trace = (PTTrace)0;
  trace.survival = 1.0f;
  trace.result.confidence = 1.0f;
  trace.offer(1u, kPTNEE, 1.0f);
  results[105] = !trace.result.separateLights();
  trace.result.path = kPTSeparateLights;
  trace.weightSum = 0.0f;
  trace.offer(2u, kPTTriangleNEE, 2.0f);
  r = PTReservoir::unpack(trace.result.pack());
  results[106] = r.separateLights() && r.drawIndex() == 0u && r.endpoint() == kPTTriangleNEE;
  results[107] = trace.matchesEndpoint(2u, kPTTriangleNEE, 0u) && !trace.matchesEndpoint(2u, kPTNEE, 0u);

  uint azimuths = 0u;
  uint elevations = 0u;
  uint lobeAngle = 0u;
  uint lobeHeight = 0u;
  uint angleHeight = 0u;
  uint elevationSum = 0u;
  uint rouletteQuarters = 0u;
  for (uint draw = 0u; draw < 4u; ++draw)
  {
    const uint mask = ptPrimaryMask(draw);
    const uint lobeHalf = (mask >> 7) & 1u;
    const uint angleHalf = (mask >> 15) & 1u;
    const uint heightHalf = (mask >> 23) & 1u;
    azimuths |= 1u << ((mask >> 14) & 3u);
    elevationSum += ((mask >> 16) & 255u) ^ 117u;
    rouletteQuarters |= 1u << (mask >> 30);
    elevations |= 1u << ((mask >> 22) & 3u);
    lobeAngle |= 1u << (lobeHalf * 2u + angleHalf);
    lobeHeight |= 1u << (lobeHalf * 2u + heightHalf);
    angleHeight |= 1u << (angleHalf * 2u + heightHalf);
  }
  results[108] = elevationSum == 510u;
  results[109] = rouletteQuarters == 15u;
  results[110] = azimuths == 15u && elevations == 15u;
  results[111] = (lobeAngle & lobeHeight & angleHeight) == 15u;

  const float3 warm = float3(20.0f, 8.0f, 2.0f);
  const float3 limited = ptCompressOutlier(warm, 1.0f);
  results[112] = all(ptCompressOutlier(warm, 0.0f) == warm);
  results[113] = all(ptCompressOutlier(warm, 24.0f) == warm) && all(ptCompressOutlier(0.0f, 1.0f) == 0.0f);
  results[114] = calcBt709Luminance(limited) < 2.0f && calcBt709Luminance(limited) > 1.0f;
  results[115] = abs(limited.x - 10.0f * limited.z) < 1e-5f && abs(limited.y - 4.0f * limited.z) < 1e-5f;
  results[116] = all(abs(ptCompressOutlier(2.0f, 1.0f) - 1.5f) < 1e-5f);
  results[117] = all(abs(ptCompressOutlier(0.01f * warm, 0.01f) - 0.01f * limited) < 1e-6f);

  const uint2 emitterPixel = uint2(105, 320);
  const float4 emitter = ptEmitterRandom(emitterPixel, ptSampleFrame(27u, 1u), 1u);
  results[118] = all(emitter >= 0.0f) && all(emitter < 1.0f);
  results[119] = all(emitter == ptEmitterRandom(ptUnpackPixel(ptPackPixel(emitterPixel)), 4126u, 1u));
  results[120] = all(emitter != ptEmitterRandom(emitterPixel, ptSampleFrame(27u, 2u), 1u));
  results[121] = all(emitter != ptEmitterRandom(emitterPixel, ptSampleFrame(27u, 1u), 2u));

  const uint id = ptSampleId(uint4(301u, 9u, 0u, 0u));
  results[122] = id != 0u && id == ptSampleId(uint4(301u, 9u, kPTFirstSpecular, 128u));
  results[123] = id != ptSampleId(uint4(301u, ptSampleFrame(9u, 1u), 0u, 0u));
  results[124] = ptLightingSparsity(0u, 0u) == 0.0f && ptLightingSparsity(4u, 23u) == 0.0f;
  results[125] = ptLightingSparsity(12u, 48u) == 1.0f && ptLightingSparsity(48u, 48u) == 0.0f;
  results[126] = abs(ptLightingSparsity(42u, 80u) - 0.5f) < 1e-5f;
  const float2 limits = float2(3.0f, 6.0f);
  results[127] = ptReconstructionWeight(0.65f, 0.0f, 0.0f, 1.0f, 1.0f, limits) == 0.65f;
  results[128] = abs(ptReconstructionWeight(0.65f, 0.0f, 1.0f, 1.0f, 1.0f, limits) - moved) < 1e-5f;
  results[129] = abs(ptReconstructionWeight(0.65f, float2(7, 0), 1.0f, 1.0f, 1.0f, limits) - moved) < 1e-5f;
  results[130] = ptReconstructionWeight(0.65f, float2(3, 4), 0.0f, 1.0f, 7.0f, limits) == 1.0f;
  results[131] = ptReconstructionWeight(0.65f, float2(3, 4), 0.0f, 13.0f, 1.0f, limits) == 0.65f;
  results[132] = ptSupportedPeak(10.0f, 0.1f, 0.0f) == 10.0f;
  results[133] = ptSupportedPeak(10.0f, 0.1f, 1.0f) == 4.0f;
  results[134] = ptSupportedPeak(10.0f, 3.6f, 1.0f) == 6.0f;
  results[135] = ptSupportedPeak(10.0f, 9.0f, 1.0f) == 8.0f;
  results[136] = ptSupportedPeak(10.0f, 3.6f, 0.5f) == 8.0f;
  results[137] = ptSupportedPeak(0.0f, 0.0f, 1.0f) == 0.0f;

  results[138] = ptLastInitialSample(3u, RESTIR_PT_REFINE_DARK, 32u << 8) == 7u;
  results[139] = ptLastInitialSample(3u, RESTIR_PT_REFINE_DARK, 33u << 8) == 3u;
  results[140] = ptLastInitialSample(3u, 0u, 0u) == 3u;
  results[141] = ptLastInitialSample(2u, RESTIR_PT_REFINE_DARK, 0u) == 2u;
  uint distinct = 0;
  PTReservoir eight = (PTReservoir)0;
  eight.confidence = 1.0f;
  for (uint pathIndex = 0; pathIndex < 8u; ++pathIndex)
  {
    PTReservoir drawPath = (PTReservoir)0;
    drawPath.frame = ptSampleFrame(0xfffffff0u, pathIndex);
    drawPath.path = (ptDrawInSet(pathIndex) << 6) | kPTSeparateLights | kPTFirstSpecular;
    drawPath.confidence = 1.0f;
    drawPath.weight = 1.0f;
    drawPath.target = float3(float(pathIndex));
    const PTReservoir replayPath = PTReservoir::unpack(drawPath.pack());
    if (ptPrimaryFrame(replayPath.frame, replayPath.drawIndex()) == ptSampleFrame(0xfffffff0u, pathIndex & 4u) &&
        replayPath.drawIndex() == (pathIndex & 3u) && replayPath.separateLights() && replayPath.specular())
    {
      distinct |= 1u << pathIndex;
    }
    eight = ptAddInitial(eight, drawPath, pathIndex, 0.4f);
  }
  results[142] = distinct == 255u;
  results[143] = abs(eight.importance() * eight.weight - 3.5f) < 1e-4f && eight.confidence == 1.0f;

  PTReservoir history = eight;
  history.confidence = ptHistoryConfidence(8.0f, 2u, 0u, false);
  const PTReservoir independent = ptCombine(eight, history, 0.5f, 0.5f, 1.0f, 0.0f);
  results[144] = independent.confidence == 3.0f;
  history.confidence = ptHistoryConfidence(8.0f, 2u, kPTNeighbours, false);
  const PTReservoir repeated = ptCombine(eight, history, 0.5f, 0.5f, 1.0f, 0.0f);
  results[145] = repeated.confidence == 2.0f && ptBalance(independent.confidence, repeated.confidence) > 0.5f;
  const PTReservoir pair = ptCombine(independent, repeated, 0.6f, 0.4f, 1.0f, 0.0f, true);
  results[146] = pair.confidence == 5.0f && ptHistoryConfidence(pair.confidence, 2u, 0u, false) == 2.0f;
  results[147] = ptHistoryConfidence(pair.confidence, 8u, 0u, true) == 1.0f;

  trace = (PTTrace)0;
  trace.recordSegment(1u, 9.0f);
  trace.recordSegment(1u, 1.0f);
  results[148] = trace.bounceDistance == 10.0f && trace.result.denoiserHitDistance() == 10.0f;
  trace.bounceDistance = 0.0f;
  trace.recordSegment(2u, 3.0f);
  results[149] = trace.bounceDistance == 3.0f && trace.result.hitDistance == 10.0f;
  trace.recordSegment(1u, -1.0f);
  results[150] = trace.result.hitDistance == -1.0f && trace.result.denoiserHitDistance() == 0.0f;

  trace.beginEdge(0.0f, z, z, 0.5f, false, true);
  trace.redirectEdge();
  trace.recordHit(1u, z, -z, 0.5f, 0.0f);
  results[151] = trace.redirected && !trace.edgeFlags;
  trace.beginEdge(z, z, z, 0.5f, false, true);
  trace.recordHit(2u, 2.0f * z, -z, 0.5f, 0.0f);
  results[152] = !trace.redirected && trace.edgeFlags == (2u << 8);
  trace.redirectEdge();
  results[153] = trace.edgeFlags == (2u << 8) && trace.edge.w == 0.5f;

  trace.result.path = 2u | (kPTNEE << 4) | trace.edgeFlags;
  results[154] = trace.acceptsReplay(2u, kPTNEE, 0u, 0.0f);
  results[155] = !trace.acceptsReplay(2u, kPTTriangleNEE, 0u, 0.0f) &&
    !trace.acceptsReplay(2u, kPTNEE, 0u, asfloat(0x7fc00000u)) && !trace.acceptsReplay(1u, kPTNEE, 0u, 0.0f);

  const uint reflected = 1u << 16;
  const float4 movingHit = float4(z, 0.0f);
  const float4 remoteHit = float4(z, 1.0f);
  results[156] = ptUseWorldMotion(0u, movingHit) && ptAcceptMotion(0u, movingHit);
  results[157] = !ptAcceptMotion(reflected, movingHit) && ptAcceptMotion(reflected, 0.0f);
  results[158] = ptAcceptMotion(0u, remoteHit) && !ptUseWorldMotion(0u, remoteHit);
  results[159] = !ptAcceptMotion(0u, float4(z, -1.0f)) && !ptAcceptMotion(reflected, float4(z, -1.0f));

  results[160] = ptLastInitialSample(0u, RESTIR_PT_REFINE_DARK, 0u) == 0u;
  results[161] = ptLastInitialSample(1u, RESTIR_PT_REFINE_DARK, 0u) == 1u;

  // Compare each prefix with a reservoir stored and reloaded after every draw.
  PTReservoir localPath = eight;
  localPath.age = 0u;
  localPath.material = 32u << 8;
  localPath.path |= kPTFreshLobeChanged;
  PTReservoir storedPath = localPath;
  bool samePath = true;
  const uint lastDraw = ptLastInitialSample(3u, RESTIR_PT_REFINE_DARK, localPath.material);
  for (uint index = 1u; index <= lastDraw; ++index)
  {
    PTReservoir extra = (PTReservoir)0;
    extra.seed = ptPackPixel(uint2(15, 27));
    extra.frame = ptSampleFrame(27u, index);
    extra.path = (ptDrawInSet(index) << 6) | kPTSeparateLights;
    extra.confidence = 1.0f;
    extra.target = float3(index, index * index, 1u);
    extra.weight = index == 2u ? 0.0f : 1.0f;
    extra.hitDistance = 0.125f * float(index);
    const float pick = ptRandomAtFrame(uint2(15, 27), 27u, index);
    localPath = ptAddInitial(localPath, extra, index, pick);
    storedPath = ptAddInitial(PTReservoir::unpack(storedPath.pack()), extra, index, pick);
    const PackedPTReservoir a = localPath.pack();
    const PackedPTReservoir b = storedPath.pack();
    samePath = samePath && all(a.seedAndPath == b.seedAndPath) && all(a.targetWeight == b.targetWeight) &&
      all(a.guides == b.guides) && all(a.reconnectPositionDensity == b.reconnectPositionDensity);
  }
  results[162] = samePath && lastDraw == 7u;

  uint visited = 0u;
  uint validCount = 0u;
  const uint2 cornerBlock = uint2(960, 540);
  bool sameBlock = true;
  for (uint i = 0u; i < 4u; ++i)
  {
    const uint2 receiver = ptInterleavedCoord(cornerBlock, 0xfffffffeu + i);
    sameBlock = sameBlock && all(receiver / 2u == cornerBlock);
    visited |= 1u << ((receiver.x & 1u) + 2u * (receiver.y & 1u));
    validCount += uint(all(receiver < uint2(1921, 1081)));
  }
  results[163] = visited == 15u;
  results[164] = sameBlock && validCount == 1u;

  PTReservoir redPath = eight;
  redPath.target = float3(1, 0, 0);
  redPath.weight = 2.0f;
  redPath.confidence = 1.0f;
  PTReservoir greenPath = redPath;
  greenPath.target = float3(0, 1, 0);
  greenPath.seed = ptPackPixel(uint2(20, 31));
  greenPath.confidence = 2.0f;
  const PTReservoir color = ptCombine(redPath, greenPath, 0.25f, 0.75f, 1.0f, 0.0f, true);
  const PTReservoir scalar = ptCombine(redPath, greenPath, 0.25f, 0.75f, 1.0f, 0.0f);
  results[165] = color.seed == greenPath.seed && color.weight == scalar.weight && color.confidence == 3.0f &&
    length(color.target * color.weight - float3(0.5f, 1.5f, 0.0f)) < 1e-5f;

  bool allReceivers = true;
  for (uint phase = 0u; phase < 4u; ++phase)
  {
    uint covered = 0u;
    for (uint page = 0u; page < 4u; ++page)
    {
      const uint2 coord = ptInterleavedCoord(uint2(8, 123), phase + page);
      covered |= 1u << ((coord.x & 1u) + 2u * (coord.y & 1u));
    }
    allReceivers = allReceivers && covered == 15u;
  }
  results[166] = allReceivers;

  bool expanded = true;
  bool shadingPage = true;
  for (uint phase = 0u; phase < 4u; ++phase)
  {
    const uint2 size = phase == 0u ? uint2(3, 5) : uint2(19, 17);
    const uint frame = phase + 17u;
    for (uint y = 0u; y < size.y; ++y)
    {
      for (uint x = 0u; x < size.x; ++x)
      {
        const uint2 dispatch = uint2(x, y);
        const uint2 tile = dispatch / RESTIR_PT_GROUP_SIZE;
        const uint2 local = dispatch % RESTIR_PT_GROUP_SIZE;
        uint2 compact = tile / 2u;
        uint2 coord = compact * RESTIR_PT_GROUP_SIZE + local;
        ptExpandSpatialTile(coord, compact, phase);
        expanded = expanded && all(coord / RESTIR_PT_GROUP_SIZE == compact) &&
          all(compact == ptInterleavedCoord(tile / 2u, phase)) && all(coord % RESTIR_PT_GROUP_SIZE == local);
        const uint2 translated = ptTranslate(dispatch, size, frame);
        shadingPage = shadingPage && (ptHasSpatialSample(translated, size, frame, phase) == all(coord == dispatch));
      }
    }
  }
  results[167] = expanded;
  results[168] = shadingPage;

  PTTrace prefix = (PTTrace)0;
  prefix.result.path = 3u | (kPTNEE << 4) | (2u << 8) | kPTReconnectSpecular;
  const bool beforeEdge = prefix.canContinueReplay(1u);
  const bool missing = !prefix.canContinueReplay(2u);
  prefix.edgeFlags = (2u << 8) | kPTReconnectSpecular;
  results[169] = beforeEdge && prefix.canContinueReplay(2u) && !prefix.canContinueReplay(3u) &&
    prefix.matchesEndpoint(3u, kPTNEE, 0u);
  prefix.edgeFlags = 1u << 8;
  const bool early = !prefix.canContinueReplay(1u);
  prefix.edgeFlags = 2u << 8;
  const bool wrongLobe = !prefix.canContinueReplay(2u);
  prefix.edgeFlags = ~0u;
  results[170] = missing && early && wrongLobe && !prefix.canContinueReplay(2u);

  PTReservoir largeEstimate = (PTReservoir)0;
  largeEstimate.target = 1e10f;
  largeEstimate.weight = 1.0f;
  largeEstimate.confidence = 1.0f;
  PTReservoir faint = largeEstimate;
  faint.seed = 1u;
  faint.target = 1e-30f;
  r = ptCombine(largeEstimate, faint, 0.5f, 0.5f, 1.0f, 0.0f);
  results[171] = r.seed == largeEstimate.seed && r.weight == largeEstimate.weight && r.confidence == largeEstimate.confidence;
  faint.target = 1e-20f;
  r = ptCombine(largeEstimate, faint, 0.5f, 0.5f, 1.0f, 0.0f);
  results[172] = r.seed == faint.seed && isfinite(r.weight) && abs(r.importance() * r.weight / 5e9f - 1.0f) < 1e-5f;

  PTTrace segments = (PTTrace)0;
  const uint firstOffset = segments.calculateUnorderedSampleOffset();
  segments.offer(1u, kPTSegment, 0.0f);
  const uint secondOffset = segments.calculateUnorderedSampleOffset();
  results[173] = secondOffset == firstOffset + kApproxRNGSamplesPerBounce;
  segments.offer(1u, kPTEmission, 0.0f);
  results[174] = segments.calculateUnorderedSampleOffset() == secondOffset;
}
