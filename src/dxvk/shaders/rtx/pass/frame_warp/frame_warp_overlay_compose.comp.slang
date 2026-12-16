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

// Puts the overlays drawn after the HUD-less copy back over the warped frame.
// With such overlays, the warp turns the HUD-less color alone.
// Where the overlays scale the scene, this gives offset + multiplier * the warped scene,
// and the pixels the UI alpha held get the back buffer's pixel back. See documentation/FrameWarp.md, "How it works".

#include "rtx/pass/frame_warp/frame_warp.h"
#include "rtx/pass/frame_warp/frame_warp_overlay.slangh"

layout(binding = FRAME_WARP_OVERLAY_COMPOSE_BACKBUFFER_INPUT)
Texture2D<float4> Backbuffer;

layout(binding = FRAME_WARP_OVERLAY_COMPOSE_HUDLESS_INPUT)
Texture2D<float4> Hudless;

layout(binding = FRAME_WARP_OVERLAY_COMPOSE_OVER_WHITE_INPUT)
Texture2D<float4> OverlayOverWhite;

layout(binding = FRAME_WARP_OVERLAY_COMPOSE_OVER_GREY_INPUT)
Texture2D<float4> OverlayOverGrey;

layout(binding = FRAME_WARP_OVERLAY_COMPOSE_OVER_BLACK_INPUT)
Texture2D<float4> OverlayOverBlack;

layout(binding = FRAME_WARP_OVERLAY_COMPOSE_OUTPUT_INPUT_OUTPUT)
RWTexture2D<float4> Output;

layout(push_constant)
ConstantBuffer<FrameWarpOverlayComposeArgs> cb;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 pixelCoordinate : SV_DispatchThreadID) {
  if (any(pixelCoordinate >= cb.resolution)) {
    return;
  }

  const float4 backbuffer = Backbuffer[pixelCoordinate];
  const float3 backbufferColor = backbuffer.rgb * cb.copyScale;
  const float3 hudless = Hudless[pixelCoordinate].rgb * cb.copyScale;
  const FrameWarpOverlayPixel pixel = classifyFrameWarpOverlay(
    backbufferColor, hudless, OverlayOverWhite[pixelCoordinate].rgb, OverlayOverGrey[pixelCoordinate].rgb, OverlayOverBlack[pixelCoordinate].rgb,
    cb.greyLevel, cb.threshold, cb.tolerance, cb.clampsToOne);

  if (pixel.kind == kFrameWarpOverlayScaled) {
    const float4 warped = Output[pixelCoordinate];
    Output[pixelCoordinate] = float4(pixel.offset + pixel.multiplier * warped.rgb, warped.a);
  } else if (pixel.kind == kFrameWarpOverlayHeld) {
    Output[pixelCoordinate] = float4(backbufferColor, backbuffer.a);
  }
}
