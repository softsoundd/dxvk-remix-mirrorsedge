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

layout(binding = HDR_ANALYSIS_BINDING_SOURCE)
Texture2D<float4> Source;

layout(binding = HDR_ANALYSIS_BINDING_PARTIALS)
RWStructuredBuffer<HdrAnalysisPartial> Partials;

layout(binding = HDR_ANALYSIS_BINDING_CIE_HISTOGRAM)
RWStructuredBuffer<uint> CieHistogram;

layout(binding = HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM)
RWStructuredBuffer<uint> WaveformHistogram;

groupshared float4 gMaxValues[HDR_ANALYSIS_TILE_SIZE * HDR_ANALYSIS_TILE_SIZE];
groupshared float4 gMinValues[HDR_ANALYSIS_TILE_SIZE * HDR_ANALYSIS_TILE_SIZE];
groupshared float4 gSumValues[HDR_ANALYSIS_TILE_SIZE * HDR_ANALYSIS_TILE_SIZE];
groupshared float4 gCllValues[HDR_ANALYSIS_TILE_SIZE * HDR_ANALYSIS_TILE_SIZE];
groupshared uint4 gCounts[HDR_ANALYSIS_TILE_SIZE * HDR_ANALYSIS_TILE_SIZE];
groupshared float4 gProbeValues;
groupshared float4 gProbeChromaticity;
groupshared uint4 gProbeInfo;

void analysisAddWaveformSample(uint plane, uint areaX, float value) {
  const uint column = analysisWaveformColumn(areaX, plane, Args);
  const uint level = analysisWaveformLevel(value, Args);
  InterlockedAdd(WaveformHistogram[analysisWaveformIndex(plane, column, level, Args)], 1);
}

void analysisAddWaveform(uint areaX, float3 cll, float y) {
  if (Args.waveformMode == HDR_ANALYSIS_WAVEFORM_LUMINANCE) {
    analysisAddWaveformSample(0, areaX, y);
  } else if (Args.waveformMode == HDR_ANALYSIS_WAVEFORM_MAX_CHANNEL) {
    analysisAddWaveformSample(0, areaX, max(max(cll.r, cll.g), cll.b));
  } else {
    // The RGB overlay and the parade both keep each channel in its own plane.
    // They differ in the columns analysisWaveformColumn puts them in.
    analysisAddWaveformSample(0, areaX, cll.r);
    analysisAddWaveformSample(1, areaX, cll.g);
    analysisAddWaveformSample(2, areaX, cll.b);
  }
}

[shader("compute")]
[numthreads(HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1)]
void main(uint2 groupId : SV_GroupID, uint2 groupThreadId : SV_GroupThreadID, uint threadIndex : SV_GroupIndex) {
  if (threadIndex == 0) {
    gProbeValues = float4(0.0f, 0.0f, 0.0f, 0.0f);
    gProbeChromaticity = float4(0.0f, 0.0f, 0.0f, 0.0f);
    gProbeInfo = uint4(0, 0, 0, 0);
  }
  GroupMemoryBarrierWithGroupSync();

  float4 maxValues = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 minValues = float4(1e20f, 1e20f, 1e20f, 1e20f);
  float4 sumValues = float4(0.0f, 0.0f, 0.0f, 0.0f);
  // Holds the largest, smallest and summed max(R, G, B).
  float4 cllValues = float4(0.0f, 1e20f, 0.0f, 0.0f);
  uint4 counts = uint4(0, 0, 0, 0);

  const uint2 areaPixel = groupId * HDR_ANALYSIS_TILE_SIZE + groupThreadId;
  if (all(areaPixel < Args.areaExtent)) {
    const int2 sourcePixel = int2(Args.areaOffset + areaPixel);
    const float3 encoded = Source[sourcePixel].rgb;
    const AnalysisSample sample = analysisSampleColour(encoded, Args);
    const float4 values = float4(sample.cll, sample.y);
    const float cll = max(max(sample.cll.r, sample.cll.g), sample.cll.b);

    maxValues = values;
    minValues = values;
    sumValues = values;
    cllValues = float4(cll, cll, cll, 0.0f);
    counts.x = 1;

    if (Args.hdr) {
      const uint gamut = analysisClassifyGamut(sample.cll);
      if (gamut == HDR_ANALYSIS_GAMUT_BT709) {
        counts.y = 1;
      } else if (gamut == HDR_ANALYSIS_GAMUT_DCI_P3) {
        counts.z = 1;
      } else {
        counts.w = 1;
      }
    }

    if (all(sourcePixel == Args.probePixel)) {
      float2 xy = float2(0.0f, 0.0f);
      uint hasChroma = 0;
      if (Args.hdr) {
        xy = analysisBt2020ToXy(sample.cll);
        hasChroma = sample.y > 0.0f ? 1 : 0;
      } else {
        const float3 linear709 = sample.cll / 100.0f;
        const float3 xyz = mul(kAnalysisBt709ToXyz, linear709);
        const float sum = xyz.x + xyz.y + xyz.z;
        if (sum > 1e-10f) {
          xy = xyz.xy / sum;
          hasChroma = 1;
        }
      }

      const float2 uv = analysisXyToUv(xy);
      const uint gamut = Args.hdr ? analysisClassifyGamut(sample.cll) : HDR_ANALYSIS_GAMUT_BT709;
      const uint clipped = Args.hdr
        ? (cll >= Args.peakNits * 0.999f ? 1 : 0)
        : (cll >= 99.9f ? 1 : 0);

      gProbeValues = values;
      gProbeChromaticity = float4(xy, uv);
      gProbeInfo = uint4(1, gamut, clipped, hasChroma);
    }

    if ((Args.histograms & HDR_ANALYSIS_HISTOGRAM_CIE) != 0 &&
        (areaPixel.x & 1) == 0 && (areaPixel.y & 1) == 0 && sample.y > 0.0f) {
      float2 chroma = float2(0.0f, 0.0f);
      if (Args.hdr) {
        chroma = analysisBt2020ToXy(sample.cll);
      } else {
        const float3 xyz = mul(kAnalysisBt709ToXyz, sample.cll / 100.0f);
        const float sum = xyz.x + xyz.y + xyz.z;
        if (sum > 1e-10f) {
          chroma = xyz.xy / sum;
        }
      }
      if (Args.cieSpace == HDR_ANALYSIS_CIE_SPACE_UV) {
        chroma = analysisXyToUv(chroma);
      }

      const uint2 cell = analysisCieCell(chroma, Args.cieSpace, Args.cieExtent);
      InterlockedAdd(CieHistogram[cell.y * Args.cieExtent.x + cell.x], 1);
    }

    if ((Args.histograms & HDR_ANALYSIS_HISTOGRAM_WAVEFORM) != 0 &&
        (areaPixel.x & 1) == 0 && (areaPixel.y & 1) == 0) {
      analysisAddWaveform(areaPixel.x, sample.cll, sample.y);
    }
  }

  gMaxValues[threadIndex] = maxValues;
  gMinValues[threadIndex] = minValues;
  gSumValues[threadIndex] = sumValues;
  gCllValues[threadIndex] = cllValues;
  gCounts[threadIndex] = counts;
  GroupMemoryBarrierWithGroupSync();

  for (uint stride = (HDR_ANALYSIS_TILE_SIZE * HDR_ANALYSIS_TILE_SIZE) / 2; stride > 0; stride >>= 1) {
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
    HdrAnalysisPartial partial;
    partial.maxValues = gMaxValues[0];
    partial.minValues = gCounts[0].x == 0 ? float4(0.0f, 0.0f, 0.0f, 0.0f) : gMinValues[0];
    partial.sumValues = gSumValues[0];
    partial.cllValues = gCounts[0].x == 0 ? float4(0.0f, 0.0f, 0.0f, 0.0f) : gCllValues[0];
    partial.counts = gCounts[0];

    const uint groupIndex = groupId.y * Args.measureGroupsX + groupId.x;
    Partials[groupIndex] = partial;

    // The probe rides in the slot after the per-group partials.
    if (gProbeInfo.x) {
      HdrAnalysisPartial probe;
      probe.maxValues = gProbeValues;
      probe.minValues = gProbeChromaticity;
      probe.sumValues = float4(0.0f, 0.0f, 0.0f, 0.0f);
      probe.cllValues = float4(0.0f, 0.0f, 0.0f, 0.0f);
      probe.counts = gProbeInfo;
      Partials[Args.partialCount] = probe;
    }
  }
}
