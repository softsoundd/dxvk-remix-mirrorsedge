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

layout(binding = HDR_ANALYSIS_BINDING_CIE_HISTOGRAM)
RWStructuredBuffer<uint> CieHistogram;

layout(binding = HDR_ANALYSIS_BINDING_CIE_IMAGE, rgba8)
RWTexture2D<float4> CieImage;

static const float kSpectralLocusXy[HDR_ANALYSIS_SPECTRAL_LOCUS_COUNT * 2] = { HDR_ANALYSIS_SPECTRAL_LOCUS_XY };

// The fill inside the locus stays dim so the frame's chromaticities stand out over it.
// Both are brightnesses of the gamma-encoded panel colour.
static const float kFillBrightness = 0.2f;
static const float kDensityMinBrightness = 0.5f;

float2 analysisSpectralLocusPoint(uint index) {
  return float2(kSpectralLocusXy[index * 2], kSpectralLocusXy[index * 2 + 1]);
}

// Returns whether a CIE 1931 chromaticity lies inside the spectral locus, closed by the line of purples.
bool analysisInsideSpectralLocus(float2 xy) {
  bool inside = false;
  float2 a = analysisSpectralLocusPoint(HDR_ANALYSIS_SPECTRAL_LOCUS_COUNT - 1);
  for (uint index = 0; index < HDR_ANALYSIS_SPECTRAL_LOCUS_COUNT; index++) {
    const float2 b = analysisSpectralLocusPoint(index);
    // An edge only reaches the division when it crosses the point's row, so a.y and b.y differ.
    if ((a.y > xy.y) != (b.y > xy.y) &&
        xy.x < (b.x - a.x) * (xy.y - a.y) / (b.y - a.y) + a.x) {
      inside = !inside;
    }
    a = b;
  }
  return inside;
}

[shader("compute")]
[numthreads(HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1)]
void main(uint2 threadId : SV_DispatchThreadID) {
  if (any(threadId >= Args.cieExtent)) {
    return;
  }

  const float2 chroma = analysisCieCellCentre(threadId, Args.cieSpace, Args.cieExtent);

  // u'v' is a projective map of xy, which keeps the inside of the locus inside,
  // so both diagrams test and colour their cells in xy.
  const float2 xy = Args.cieSpace == HDR_ANALYSIS_CIE_SPACE_UV ? analysisUvToXy(chroma) : chroma;

  float4 colour = float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (analysisInsideSpectralLocus(xy)) {
    colour = float4(analysisXyToDisplayRgb(xy) * kFillBrightness, 1.0f);
  }

  const uint count = CieHistogram[threadId.y * Args.cieExtent.x + threadId.x];
  if (count > 0) {
    const uint peak = max(CieHistogram[HDR_ANALYSIS_CIE_PEAK_INDEX], 1);
    const float density = log2(1.0f + float(count)) / log2(1.0f + float(peak));
    colour = float4(analysisXyToDisplayRgb(xy) * lerp(kDensityMinBrightness, 1.0f, density), 1.0f);
  }

  CieImage[threadId] = colour;
}
