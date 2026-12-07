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
#pragma once

#include "rtx/utility/shader_types.h"
#include "rtx/pass/hdr_analysis/hdr_analysis_constants.h"

// See documentation/Hdr.md, "Analysis".

#define HDR_ANALYSIS_BINDING_ARGS               0
#define HDR_ANALYSIS_BINDING_SOURCE             1
#define HDR_ANALYSIS_BINDING_PARTIALS           2
#define HDR_ANALYSIS_BINDING_STATS              3
#define HDR_ANALYSIS_BINDING_CIE_HISTOGRAM      4
#define HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM 5
#define HDR_ANALYSIS_BINDING_CIE_IMAGE          6
#define HDR_ANALYSIS_BINDING_WAVEFORM_IMAGE     7
#define HDR_ANALYSIS_BINDING_VIEW_OUTPUT        8

#define HDR_ANALYSIS_TILE_SIZE      16
#define HDR_ANALYSIS_REDUCE_THREADS 256
#define HDR_ANALYSIS_PEAK_THREADS   256

// The CIE diagram and the waveform get a cell for each pixel they cover on screen, up to these sizes.
// Their histograms and images are allocated at these sizes, and use the top-left part the panels cover.
#define HDR_ANALYSIS_CIE_MAX_SIZE             1024
#define HDR_ANALYSIS_WAVEFORM_MAX_COLUMNS     1024
#define HDR_ANALYSIS_WAVEFORM_MAX_LEVELS      512
#define HDR_ANALYSIS_WAVEFORM_CHANNELS        3

// Each histogram keeps its peak in the element after its largest set of cells.
// The CIE histogram's peak is a count. The waveform's is the float bits of its highest density,
// which is a cell's count over the screen columns sampled into its column.
#define HDR_ANALYSIS_CIE_PEAK_INDEX      (HDR_ANALYSIS_CIE_MAX_SIZE * HDR_ANALYSIS_CIE_MAX_SIZE)
#define HDR_ANALYSIS_WAVEFORM_PEAK_INDEX (HDR_ANALYSIS_WAVEFORM_CHANNELS * HDR_ANALYSIS_WAVEFORM_MAX_COLUMNS * HDR_ANALYSIS_WAVEFORM_MAX_LEVELS)

// The waveform keeps each column's highest and lowest occupied level after its peak, for its outline.
// The highest is stored as its level plus one, and the lowest as the level count minus its level,
// so that 0 means an empty column for both, and both grow with InterlockedMax.
#define HDR_ANALYSIS_WAVEFORM_TOP_INDEX    (HDR_ANALYSIS_WAVEFORM_PEAK_INDEX + 1)
#define HDR_ANALYSIS_WAVEFORM_BOTTOM_INDEX (HDR_ANALYSIS_WAVEFORM_TOP_INDEX + HDR_ANALYSIS_WAVEFORM_MAX_COLUMNS)
#define HDR_ANALYSIS_WAVEFORM_ELEMENTS     (HDR_ANALYSIS_WAVEFORM_BOTTOM_INDEX + HDR_ANALYSIS_WAVEFORM_MAX_COLUMNS)

// The CIE diagram covers chromaticities from 0 to these, in CIE 1931 xy and in CIE 1976 u'v'.
#define HDR_ANALYSIS_CIE_XY_RANGE_X 0.8f
#define HDR_ANALYSIS_CIE_XY_RANGE_Y 0.9f
#define HDR_ANALYSIS_CIE_UV_RANGE_U 0.65f
#define HDR_ANALYSIS_CIE_UV_RANGE_V 0.6f

#define HDR_ANALYSIS_CIE_SPACE_XY 0
#define HDR_ANALYSIS_CIE_SPACE_UV 1

#define HDR_ANALYSIS_WAVEFORM_LUMINANCE   0
#define HDR_ANALYSIS_WAVEFORM_MAX_CHANNEL 1
#define HDR_ANALYSIS_WAVEFORM_RGB         2
#define HDR_ANALYSIS_WAVEFORM_PARADE      3

#define HDR_ANALYSIS_HISTOGRAM_CIE      1
#define HDR_ANALYSIS_HISTOGRAM_WAVEFORM 2

#define HDR_ANALYSIS_VIEW_HEATMAP     1
#define HDR_ANALYSIS_VIEW_GAMUT_MAP   2
#define HDR_ANALYSIS_VIEW_HIGHLIGHT   4
#define HDR_ANALYSIS_VIEW_BLACK_ABOVE 8
#define HDR_ANALYSIS_VIEW_BLACK_BELOW 16

// Values hold nits in HDR, as the display receives them, and percent of white in SDR.
struct HdrAnalysisArgs {
  // These hold the back buffer's size, and the rectangle the statistics and graphs cover.
  uvec2 sourceExtent;
  uvec2 areaOffset;
  uvec2 areaExtent;
  // Holds the pixel the probe reads. It is only read when it lies in the area the statistics cover.
  ivec2 probePixel;
  // Holds the CIE diagram's size in cells, which is its size on screen.
  uvec2 cieExtent;
  // Holds the waveform's columns and levels, which are its size on screen.
  uvec2 waveformExtent;

  // These describe the output as the encode pass applies it.
  uint hdr;
  uint encoding;
  float uiWhiteNits;
  float peakNits;

  uint measureGroupsX;
  uint partialCount;
  uint histograms;
  uint cieSpace;

  uint waveformMode;
  // Holds the PQ code in HDR, or the gamma 2.2 code in SDR, at the top of the waveform.
  float waveformTopCode;
  uint waveformHeatmap;
  uint views;

  // Holds the back buffer's linear value for the views' white, before its gamma 2.2 encoding.
  float viewWhite;
  float highlightMin;
  float highlightMax;
  float blackAbove;

  float blackBelow;
  // Holds the top of the heatmap, which is the top of its last band.
  float heatmapTop;
  uint waveformOutline;
  // Holds the highlight's pulse, which rises and falls between 0 and 1 over time.
  float highlightPulse;

  // Holds the heatmap's levels below its top. It is grey below the first.
  vec4 heatmapLevels;
  // Holds the highlight's colour in BT.709, and how far it replaces the picture.
  vec4 highlightColour;
};

// The values hold R, G, B and luminance.
struct HdrAnalysisPartial {
  vec4 maxValues;
  vec4 minValues;
  vec4 sumValues;
  // Holds the largest, smallest and summed max(R, G, B) of each pixel, which is its content light level in HDR.
  vec4 cllValues;
  // Holds the pixel count, then the counts whose narrowest gamut is BT.709, DCI-P3 and BT.2020.
  uvec4 counts;
};

struct HdrAnalysisStats {
  // The values hold R, G, B and luminance, over the area the statistics cover.
  vec4 maxValues;
  vec4 minValues;
  vec4 sumValues;
  // Holds the largest, smallest and summed max(R, G, B) of each pixel, which is its content light level in HDR.
  vec4 cllValues;
  // Holds the pixel count, then the counts whose narrowest gamut is BT.709, DCI-P3 and BT.2020.
  uvec4 counts;
  // Holds the probed pixel's R, G, B and luminance.
  vec4 probeValues;
  // Holds the probed pixel's CIE 1931 xy, then its CIE 1976 u'v'.
  vec4 probeChromaticity;
  // Holds whether the probe read a pixel, its gamut, whether it is clipped, and whether it has a chromaticity.
  uvec4 probeInfo;
};
