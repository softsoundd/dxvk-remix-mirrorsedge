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

// Writes Frame Warp's UI alpha from the pixels the game's UI changed.
// The HUD-less copy holds the back buffer from just before the UI was drawn.
// A pixel that differs from it carries UI, and the warp leaves that pixel where it is.

#include "rtx/pass/frame_warp/frame_warp.h"

layout(binding = FRAME_WARP_UI_ALPHA_BACKBUFFER)
Texture2D<float4> Backbuffer;

layout(binding = FRAME_WARP_UI_ALPHA_HUDLESS)
Texture2D<float4> Hudless;

layout(binding = FRAME_WARP_UI_ALPHA_OUTPUT, rgba8)
RWTexture2D<float4> UiColorAlpha;

layout(push_constant)
ConstantBuffer<FrameWarpUiAlphaArgs> cb;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 pixelCoordinate : SV_DispatchThreadID) {
  if (any(pixelCoordinate >= cb.resolution)) {
    return;
  }

  const float3 difference = abs(Backbuffer[pixelCoordinate].rgb - Hudless[pixelCoordinate].rgb);
  const bool isUi = max(difference.r, max(difference.g, difference.b)) > cb.threshold;
  UiColorAlpha[pixelCoordinate] = float4(0.0f, 0.0f, 0.0f, isUi ? 1.0f : 0.0f);
}
