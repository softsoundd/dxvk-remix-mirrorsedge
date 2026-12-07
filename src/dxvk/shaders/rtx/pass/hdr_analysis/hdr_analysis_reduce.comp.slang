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

#include "rtx/pass/hdr_analysis/hdr_analysis_common.slangh"

layout(binding = HDR_ANALYSIS_BINDING_ARGS)
ConstantBuffer<HdrAnalysisArgs> Args;

layout(binding = HDR_ANALYSIS_BINDING_PARTIALS)
RWStructuredBuffer<HdrAnalysisPartial> Partials;

layout(binding = HDR_ANALYSIS_BINDING_STATS)
RWStructuredBuffer<HdrAnalysisStats> Stats;

groupshared float4 gMaxValues[HDR_ANALYSIS_REDUCE_THREADS];
groupshared float4 gMinValues[HDR_ANALYSIS_REDUCE_THREADS];
groupshared float4 gSumValues[HDR_ANALYSIS_REDUCE_THREADS];
groupshared float4 gCllValues[HDR_ANALYSIS_REDUCE_THREADS];
groupshared uint4 gCounts[HDR_ANALYSIS_REDUCE_THREADS];

[shader("compute")]
[numthreads(HDR_ANALYSIS_REDUCE_THREADS, 1, 1)]
void main(uint threadIndex : SV_GroupThreadID) {
  float4 maxValues = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 minValues = float4(1e20f, 1e20f, 1e20f, 1e20f);
  float4 sumValues = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 cllValues = float4(0.0f, 1e20f, 0.0f, 0.0f);
  uint4 counts = uint4(0, 0, 0, 0);

  for (uint index = threadIndex; index < Args.partialCount; index += HDR_ANALYSIS_REDUCE_THREADS) {
    const HdrAnalysisPartial partial = Partials[index];
    maxValues = max(maxValues, partial.maxValues);
    if (partial.counts.x != 0) {
      minValues = min(minValues, partial.minValues);
      cllValues.y = min(cllValues.y, partial.cllValues.y);
    }
    sumValues += partial.sumValues;
    cllValues.x = max(cllValues.x, partial.cllValues.x);
    cllValues.z += partial.cllValues.z;
    counts += partial.counts;
  }

  gMaxValues[threadIndex] = maxValues;
  gMinValues[threadIndex] = minValues;
  gSumValues[threadIndex] = sumValues;
  gCllValues[threadIndex] = cllValues;
  gCounts[threadIndex] = counts;
  GroupMemoryBarrierWithGroupSync();

  for (uint stride = HDR_ANALYSIS_REDUCE_THREADS / 2; stride > 0; stride >>= 1) {
    if (threadIndex < stride) {
      const float4 cllA = gCllValues[threadIndex];
      const float4 cllB = gCllValues[threadIndex + stride];
      gMaxValues[threadIndex] = max(gMaxValues[threadIndex], gMaxValues[threadIndex + stride]);
      gMinValues[threadIndex] = min(gMinValues[threadIndex], gMinValues[threadIndex + stride]);
      gSumValues[threadIndex] += gSumValues[threadIndex + stride];
      gCllValues[threadIndex] = float4(max(cllA.x, cllB.x), min(cllA.y, cllB.y), cllA.z + cllB.z, 0.0f);
      gCounts[threadIndex] += gCounts[threadIndex + stride];
    }
    GroupMemoryBarrierWithGroupSync();
  }

  if (threadIndex == 0) {
    const bool empty = gCounts[0].x == 0;

    HdrAnalysisStats stats;
    stats.maxValues = gMaxValues[0];
    stats.minValues = empty ? float4(0.0f, 0.0f, 0.0f, 0.0f) : gMinValues[0];
    stats.sumValues = gSumValues[0];
    stats.cllValues = empty ? float4(0.0f, 0.0f, 0.0f, 0.0f) : gCllValues[0];
    stats.counts = gCounts[0];

    const HdrAnalysisPartial probe = Partials[Args.partialCount];
    stats.probeValues = probe.maxValues;
    stats.probeChromaticity = probe.minValues;
    stats.probeInfo = probe.counts;
    Stats[0] = stats;
  }
}
