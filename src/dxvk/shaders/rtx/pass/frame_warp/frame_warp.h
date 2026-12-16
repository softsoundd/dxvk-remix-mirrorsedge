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

#define FRAME_WARP_UI_ALPHA_BACKBUFFER                 0
#define FRAME_WARP_UI_ALPHA_HUDLESS                    1
#define FRAME_WARP_UI_ALPHA_OUTPUT                     2
#define FRAME_WARP_UI_ALPHA_OVERLAY_OVER_WHITE_INPUT   3
#define FRAME_WARP_UI_ALPHA_OVERLAY_OVER_GREY_INPUT    4
#define FRAME_WARP_UI_ALPHA_OVERLAY_OVER_BLACK_INPUT   5

struct FrameWarpUiAlphaArgs {
  uvec2 resolution;
  // A channel that moved further than this from the HUD-less copy marks its pixel as UI.
  float threshold;
  // Set when the overlays drawn after the HUD-less copy are bound as drawn over white, grey and black pictures.
  uint overlayResponse;
  // The back buffer is within this of what the overlays' response predicts, where the response explains a pixel.
  float overlayTolerance;
  // Holds the grey the overlays were drawn over.
  float greyLevel;
  // Set when the back buffer clamps at 1, as one in an 8-bit format does.
  uint clampsToOne;
  uint pad;
};

#define FRAME_WARP_OVERLAY_COMPOSE_BACKBUFFER_INPUT         0
#define FRAME_WARP_OVERLAY_COMPOSE_HUDLESS_INPUT            1
#define FRAME_WARP_OVERLAY_COMPOSE_OVER_WHITE_INPUT         2
#define FRAME_WARP_OVERLAY_COMPOSE_OVER_GREY_INPUT          3
#define FRAME_WARP_OVERLAY_COMPOSE_OVER_BLACK_INPUT         4
#define FRAME_WARP_OVERLAY_COMPOSE_OUTPUT_INPUT_OUTPUT      5

struct FrameWarpOverlayComposeArgs {
  uvec2 resolution;
  // Brings the warp's copies of the back buffer back to its scale while an HDR picture is scaled for the warp.
  float copyScale;

  // These match FrameWarpUiAlphaArgs, so that both passes read each pixel alike.
  float threshold;
  float tolerance;
  float greyLevel;
  uint clampsToOne;

  uint pad;
};

#define FRAME_WARP_MARKER_OUTPUT 0

struct FrameWarpMarkerArgs {
  uvec2 resolution;
  uvec2 pad;
};

#define FRAME_WARP_SCALE_IMAGE_INPUT_OUTPUT 0

struct FrameWarpScaleArgs {
  uvec2 resolution;
  // Multiplies the color channels. The alpha is left as it is.
  float scale;
  uint pad;
};

#define FRAME_WARP_UNRENDERED_MATRICES      0
#define FRAME_WARP_UNRENDERED_HUDLESS       1
#define FRAME_WARP_UNRENDERED_WARPED_MARKER 2
#define FRAME_WARP_UNRENDERED_NO_WARP_MASK  3
#define FRAME_WARP_UNRENDERED_UI_ALPHA      4
#define FRAME_WARP_UNRENDERED_OUTPUT        5

// Holds the turn of a warped frame, as the buffer the warp reads it from does.
// The first takes the clip space of the camera the frame is turned to into that of the camera it was drawn with.
// The second is its inverse.
struct FrameWarpMatrices {
  mat4 targetToRendered;
  mat4 renderedToTarget;
};

struct FrameWarpUnrenderedArgs {
  uvec2 resolution;
  // Holds the size of the no-warp mask's picture in pixels, which is zero when the warp has no mask.
  uvec2 maskResolution;
  // Two colors no further apart than this in any channel count as the same.
  float sameColor;
  // The runtime takes a warped pixel from no further than this many pixels from where the turn puts its source, along either axis.
  uint maxSourceMissPixels;
  // Brings the HUD-less picture back to the warped frame's scale while an HDR picture is scaled for the warp.
  float hudlessScale;
  uint pad;
};
