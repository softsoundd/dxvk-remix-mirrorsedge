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

layout(binding = HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM)
RWStructuredBuffer<uint> WaveformHistogram;

layout(binding = HDR_ANALYSIS_BINDING_WAVEFORM_IMAGE, rgba8)
RWTexture2D<float4> WaveformImage;

// Occupied cells start at this brightness, so a few pixels at a level, such as a highlight, stay visible.
static const float kMinBrightness = 0.3f;
static const float3 kOutlineColour = float3(0.85f, 0.85f, 0.85f);

// Returns whether a cell lies on the line from a column's extreme to its left neighbour's,
// which keeps the outline continuous where neighbouring columns differ.
bool analysisOnOutlineStep(uint level, uint extreme, uint leftExtreme) {
  return level >= min(extreme, leftExtreme) && level <= max(extreme, leftExtreme);
}

// Returns whether a cell lies on the outline of its column's highest and lowest occupied levels.
bool analysisOnOutline(uint column, uint level) {
  const uint levels = Args.waveformExtent.y;
  const uint top = WaveformHistogram[HDR_ANALYSIS_WAVEFORM_TOP_INDEX + column];
  if (top == 0) {
    return false;
  }
  const uint bottom = WaveformHistogram[HDR_ANALYSIS_WAVEFORM_BOTTOM_INDEX + column];

  // An empty neighbour leaves the column's own extremes in its place.
  uint leftTop = top;
  uint leftBottom = bottom;
  if (column > 0 && WaveformHistogram[HDR_ANALYSIS_WAVEFORM_TOP_INDEX + column - 1] != 0) {
    leftTop = WaveformHistogram[HDR_ANALYSIS_WAVEFORM_TOP_INDEX + column - 1];
    leftBottom = WaveformHistogram[HDR_ANALYSIS_WAVEFORM_BOTTOM_INDEX + column - 1];
  }

  return analysisOnOutlineStep(level, top - 1, leftTop - 1)
      || analysisOnOutlineStep(level, levels - bottom, levels - leftBottom);
}

// Returns a cell's brightness, from the log of its density against the peak's.
float analysisWaveformBrightness(uint plane, uint column, uint level, float logPeak) {
  const uint count = WaveformHistogram[analysisWaveformIndex(plane, column, level, Args)];
  const float density = analysisWaveformDensity(count, column, plane, Args);
  return density > 0.0f ? lerp(kMinBrightness, 1.0f, saturate(log2(1.0f + density) / logPeak)) : 0.0f;
}

[shader("compute")]
[numthreads(HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1)]
void main(uint2 threadId : SV_DispatchThreadID) {
  if (any(threadId >= Args.waveformExtent)) {
    return;
  }

  // The image's first row is the top of the scale, which ImPlot draws at the top.
  const uint column = threadId.x;
  const uint level = Args.waveformExtent.y - 1 - threadId.y;

  float4 colour = float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float peak = asfloat(WaveformHistogram[HDR_ANALYSIS_WAVEFORM_PEAK_INDEX]);
  if (peak > 0.0f) {
    const float logPeak = log2(1.0f + peak);

    if (Args.waveformMode == HDR_ANALYSIS_WAVEFORM_LUMINANCE ||
        Args.waveformMode == HDR_ANALYSIS_WAVEFORM_MAX_CHANNEL) {
      const float brightness = analysisWaveformBrightness(0, column, level, logPeak);
      if (brightness > 0.0f) {
        float3 rgb = float3(brightness, brightness, brightness);
        if (Args.waveformHeatmap) {
          // The heatmap colours are linear, as the per-pixel view encodes them, so they get the same encoding.
          const float code = (float(level) + 0.5f) / float(Args.waveformExtent.y) * Args.waveformTopCode;
          const float value = Args.hdr
            ? analysisPqDecode(code)
            : pow(saturate(code), 2.2f) * 100.0f;
          rgb = pow(saturate(analysisHeatmapColour(value, Args.heatmapLevels, Args.heatmapTop)), 1.0f / 2.2f);
        }
        colour = float4(rgb, saturate(0.35f + 0.65f * brightness));
      }
    } else {
      const float3 brightness = float3(
        analysisWaveformBrightness(0, column, level, logPeak),
        analysisWaveformBrightness(1, column, level, logPeak),
        analysisWaveformBrightness(2, column, level, logPeak));
      const float strongest = max(max(brightness.r, brightness.g), brightness.b);
      if (strongest > 0.0f) {
        colour = float4(brightness, saturate(0.35f + 0.65f * strongest));
      }
    }
  }

  if (Args.waveformOutline && analysisOnOutline(column, level)) {
    colour = float4(kOutlineColour, 1.0f);
  }

  WaveformImage[threadId] = colour;
}
