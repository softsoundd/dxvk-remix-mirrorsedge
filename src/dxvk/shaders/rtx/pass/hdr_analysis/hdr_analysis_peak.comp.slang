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

// Finds the histograms' peaks, which scale the brightness of the CIE diagram and the waveform.
// A thread reads one cell, the CIE histogram's cells first and the waveform's after them.

layout(binding = HDR_ANALYSIS_BINDING_ARGS)
ConstantBuffer<HdrAnalysisArgs> Args;

layout(binding = HDR_ANALYSIS_BINDING_CIE_HISTOGRAM)
RWStructuredBuffer<uint> CieHistogram;

layout(binding = HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM)
RWStructuredBuffer<uint> WaveformHistogram;

groupshared uint gCiePeak[HDR_ANALYSIS_PEAK_THREADS];
groupshared float gWaveformPeak[HDR_ANALYSIS_PEAK_THREADS];

[shader("compute")]
[numthreads(HDR_ANALYSIS_PEAK_THREADS, 1, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex) {
  const uint cieCells = (Args.histograms & HDR_ANALYSIS_HISTOGRAM_CIE) != 0
    ? Args.cieExtent.x * Args.cieExtent.y
    : 0;
  const uint planeCells = Args.waveformExtent.x * Args.waveformExtent.y;
  const uint waveformCells = (Args.histograms & HDR_ANALYSIS_HISTOGRAM_WAVEFORM) != 0
    ? HDR_ANALYSIS_WAVEFORM_CHANNELS * planeCells
    : 0;

  uint ciePeak = 0;
  float waveformPeak = 0.0f;
  const uint index = dispatchId.x;
  if (index < cieCells) {
    ciePeak = CieHistogram[index];
  } else if (index - cieCells < waveformCells) {
    const uint cell = index - cieCells;
    const uint plane = cell / planeCells;
    const uint column = (cell % planeCells) / Args.waveformExtent.y;
    const uint level = (cell % planeCells) % Args.waveformExtent.y;
    const uint count = WaveformHistogram[cell];
    waveformPeak = analysisWaveformDensity(count, column, plane, Args);

    // The outline takes each column's extremes over all of its planes.
    // Reading first skips the atomics for the many cells that can't move an extreme.
    if (Args.waveformOutline && count > 0) {
      const uint top = level + 1;
      const uint bottom = Args.waveformExtent.y - level;
      if (top > WaveformHistogram[HDR_ANALYSIS_WAVEFORM_TOP_INDEX + column]) {
        InterlockedMax(WaveformHistogram[HDR_ANALYSIS_WAVEFORM_TOP_INDEX + column], top);
      }
      if (bottom > WaveformHistogram[HDR_ANALYSIS_WAVEFORM_BOTTOM_INDEX + column]) {
        InterlockedMax(WaveformHistogram[HDR_ANALYSIS_WAVEFORM_BOTTOM_INDEX + column], bottom);
      }
    }
  }

  gCiePeak[threadIndex] = ciePeak;
  gWaveformPeak[threadIndex] = waveformPeak;
  GroupMemoryBarrierWithGroupSync();

  for (uint stride = HDR_ANALYSIS_PEAK_THREADS / 2; stride > 0; stride >>= 1) {
    if (threadIndex < stride) {
      gCiePeak[threadIndex] = max(gCiePeak[threadIndex], gCiePeak[threadIndex + stride]);
      gWaveformPeak[threadIndex] = max(gWaveformPeak[threadIndex], gWaveformPeak[threadIndex + stride]);
    }
    GroupMemoryBarrierWithGroupSync();
  }

  // The waveform's peak is a non-negative float, whose bits order the same way as the values.
  if (threadIndex == 0) {
    if (gCiePeak[0] > 0) {
      InterlockedMax(CieHistogram[HDR_ANALYSIS_CIE_PEAK_INDEX], gCiePeak[0]);
    }
    if (gWaveformPeak[0] > 0.0f) {
      InterlockedMax(WaveformHistogram[HDR_ANALYSIS_WAVEFORM_PEAK_INDEX], asuint(gWaveformPeak[0]));
    }
  }
}
