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

// See documentation/Hdr.md, "Encode pass".

#define HDR_OUTPUT_SOURCE_INPUT  0
#define HDR_OUTPUT_OVERLAY_INPUT 1

#define HDR_OUTPUT_COMPUTE_INPUT  0
#define HDR_OUTPUT_COMPUTE_OUTPUT 1

#define HDR_OUTPUT_COMPUTE_TILE_SIZE 16

#define HDR_SDR_BRIDGE_ORIGINAL_INPUT 0
#define HDR_SDR_BRIDGE_INPUT_OUTPUT   1

#define HDR_SDR_BRIDGE_TILE_SIZE 16

#define HDR_OUTPUT_ENCODING_SCRGB 0
#define HDR_OUTPUT_ENCODING_PQ    1

struct HdrOutputPushConstants {
  // These hold the source rectangle in pixels, and the reciprocal of the source image size.
  vec2 sourceOffset;
  vec2 sourceExtent;
  vec2 sourceInverseSize;
  // These hold the destination rectangle in pixels.
  vec2 destOffset;
  vec2 destExtent;
  // These hold the nits that 1.0 in the intermediate stands for, and the nits no channel may exceed.
  float uiWhiteNits;
  float peakNits;
  uint encoding;
  uint useOverlay;
  uint dither;
  uint pad0;
};

// See documentation/Hdr.md, "Upscalers and frame generation".
struct HdrSdrBridgePushConstants {
  uvec2 extent;
  // Holds the game's white in the intermediate's encoding, which the SDR picture puts at 1.
  float gameWhite;
  uint restore;
  // Holds where highlight recovery reaches the original, in multiples of gameWhite. Recovery starts at gameWhite.
  float recoveryEnd;
  uint recovery;
  uint pad0;
  uint pad1;
};
