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

// Writes the marker picture that Frame Warp's unrendered areas pass has the runtime warp alongside the frame.
// Each pixel's color is the pixel's own place in the picture, as frame_warp_marker.slangh codes it.
// The runtime shows whole pixels of the picture it warps, so the warped marker tells which pixel each of its pixels came from.

#include "rtx/pass/frame_warp/frame_warp.h"
#include "rtx/pass/frame_warp/frame_warp_marker.slangh"

layout(binding = FRAME_WARP_MARKER_OUTPUT)
RWTexture2D<float4> Marker;

layout(push_constant)
ConstantBuffer<FrameWarpMarkerArgs> cb;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 pixelCoordinate : SV_DispatchThreadID) {
  if (any(pixelCoordinate >= cb.resolution)) {
    return;
  }

  Marker[pixelCoordinate] = float4(markerColor(pixelCoordinate), 1.0f);
}
