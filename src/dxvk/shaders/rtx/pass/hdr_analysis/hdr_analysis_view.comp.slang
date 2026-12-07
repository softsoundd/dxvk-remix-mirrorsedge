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

layout(binding = HDR_ANALYSIS_BINDING_VIEW_OUTPUT, rgba16f)
RWTexture2D<float4> ViewOutput;

[shader("compute")]
[numthreads(HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1)]
void main(uint2 threadId : SV_DispatchThreadID) {
  if (any(threadId >= Args.sourceExtent)) {
    return;
  }

  const float3 encoded = Source[threadId].rgb;
  const AnalysisSample sample = analysisSampleColour(encoded, Args);
  const float peak = max(max(sample.cll.r, sample.cll.g), sample.cll.b);
  float3 colour = encoded;
  bool replaced = false;

  const bool inArea = all(threadId >= Args.areaOffset) &&
                      all(threadId < Args.areaOffset + Args.areaExtent);

  if (inArea) {
    if ((Args.views & HDR_ANALYSIS_VIEW_HEATMAP) != 0) {
      const bool clipped = Args.hdr
        ? peak >= Args.peakNits * 0.999f
        : peak >= 99.9f;
      if (clipped) {
        colour = analysisEncodeViewColour(float3(HDR_ANALYSIS_COLOUR_CLIPPED), Args.viewWhite, Args.hdr);
      } else {
        colour = analysisEncodeViewColour(
          analysisHeatmapColour(sample.y, Args.heatmapLevels, Args.heatmapTop),
          Args.viewWhite, Args.hdr);
      }
      replaced = true;
    }

    if (Args.hdr && (Args.views & HDR_ANALYSIS_VIEW_GAMUT_MAP) != 0) {
      const uint gamut = analysisClassifyGamut(sample.cll);
      float3 mapColour;
      if (gamut == HDR_ANALYSIS_GAMUT_BT709) {
        const float grey = saturate(sample.y / HDR_ANALYSIS_GAMUT_MAP_WHITE_NITS);
        mapColour = float3(grey, grey, grey);
      } else if (gamut == HDR_ANALYSIS_GAMUT_DCI_P3) {
        mapColour = float3(HDR_ANALYSIS_GAMUT_MAP_COLOUR_DCI_P3);
      } else {
        mapColour = float3(HDR_ANALYSIS_GAMUT_MAP_COLOUR_BT2020);
      }
      colour = analysisEncodeViewColour(mapColour, Args.viewWhite, Args.hdr);
      replaced = true;
    }

    if ((Args.views & HDR_ANALYSIS_VIEW_HIGHLIGHT) != 0 &&
        sample.y >= Args.highlightMin && sample.y <= Args.highlightMax) {
      const float amount = Args.highlightColour.a * (0.55f + 0.45f * Args.highlightPulse);
      const float3 encodedHighlight = analysisEncodeViewColour(Args.highlightColour.rgb, Args.viewWhite, Args.hdr);
      colour = lerp(colour, encodedHighlight, amount);
      replaced = true;
    }

    if ((Args.views & HDR_ANALYSIS_VIEW_BLACK_ABOVE) != 0 && sample.y > Args.blackAbove) {
      colour = float3(0.0f, 0.0f, 0.0f);
      replaced = true;
    }

    if ((Args.views & HDR_ANALYSIS_VIEW_BLACK_BELOW) != 0 && sample.y < Args.blackBelow) {
      colour = float3(0.0f, 0.0f, 0.0f);
      replaced = true;
    }
  }

  ViewOutput[threadId] = float4(replaced ? colour : encoded, 1.0f);
}
