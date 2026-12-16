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

// Shows a warped frame without the Frame Warp runtime's inpainting, as a diagnostic.
// A turn brings into view what the game never drew: what lay outside the drawn frame, and what the first person meshes hid.
// The runtime fills those areas with the drawn frame's own pixels, and dithers that fill a little way into the picture beside them.
// This paints the fill white. The runtime picks the dithered pixels afresh each time it runs, so the white dither is the one
// it gave the marker picture, which it warped by the same turn. See documentation/FrameWarp.md, "The unrendered areas".

#include "rtx/pass/frame_warp/frame_warp.h"
#include "rtx/pass/frame_warp/frame_warp_marker.slangh"

layout(binding = FRAME_WARP_UNRENDERED_MATRICES)
StructuredBuffer<FrameWarpMatrices> Matrices;

layout(binding = FRAME_WARP_UNRENDERED_HUDLESS)
Texture2D<float4> Hudless;

layout(binding = FRAME_WARP_UNRENDERED_WARPED_MARKER)
Texture2D<float4> WarpedMarker;

layout(binding = FRAME_WARP_UNRENDERED_NO_WARP_MASK)
Texture2D<float4> NoWarpMask;

layout(binding = FRAME_WARP_UNRENDERED_UI_ALPHA)
Texture2D<float4> UiColorAlpha;

layout(binding = FRAME_WARP_UNRENDERED_OUTPUT)
RWTexture2D<float4> Output;

layout(push_constant)
ConstantBuffer<FrameWarpUnrenderedArgs> cb;

static const float4 kUnrenderedColor = float4(1.0f, 1.0f, 1.0f, 1.0f);

// Returns whether the first person meshes cover a place in the drawn frame, which the warp then leaves where it was drawn.
bool isFirstPerson(float2 uv) {
  if (cb.maskResolution.x == 0) {
    return false;
  }

  const uint2 texel = min(uint2(saturate(uv) * float2(cb.maskResolution)), cb.maskResolution - 1);
  return NoWarpMask[texel].r > 0.0f;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 pixelCoordinate : SV_DispatchThreadID) {
  if (any(pixelCoordinate >= cb.resolution)) {
    return;
  }

  // The UI and the first person meshes show where they were drawn, whatever the turn.
  const float2 uv = (float2(pixelCoordinate) + 0.5f) / float2(cb.resolution);
  if (UiColorAlpha[pixelCoordinate].a > 0.5f || isFirstPerson(uv)) {
    return;
  }

  // The turn keeps the camera where it is, so the place a pixel comes from in the drawn frame is the same at any depth.
  const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
  const float4 drawnClip = mul(Matrices[0].targetToRendered, float4(ndc.x, ndc.y, 0.5f, 1.0f));
  const float2 drawnNdc = drawnClip.xy / drawnClip.w;
  const float2 drawnUv = float2(drawnNdc.x * 0.5f + 0.5f, 0.5f - drawnNdc.y * 0.5f);
  const bool outsideFrame = drawnClip.w <= 0.0f || any(drawnUv < 0.0f) || any(drawnUv > 1.0f);

  if (outsideFrame || isFirstPerson(drawnUv)) {
    Output[pixelCoordinate] = kUnrenderedColor;
    return;
  }

  // The runtime takes each warped pixel whole from the drawn frame, from within a couple of pixels of where the turn puts its source.
  // A pixel the turn moved no further than that can come from its own place, like one the runtime filled, so it is left alone.
  const float2 shift = abs(drawnUv - uv) * float2(cb.resolution);
  if (max(shift.x, shift.y) < float(cb.maxSourceMissPixels)) {
    return;
  }

  // A marker pixel that kept its own place is one the runtime filled.
  const float3 warpedMarker = WarpedMarker[pixelCoordinate].rgb;
  if (all(markerOffset(warpedMarker, pixelCoordinate) == 0)) {
    Output[pixelCoordinate] = kUnrenderedColor;
    return;
  }

  // Any other marker pixel tells which pixel of the drawn frame the runtime warps to this place.
  // One that does not come from around the turn's source is not a pixel the runtime carried over whole, and tells nothing.
  const int2 turnSource = min(int2(drawnUv * float2(cb.resolution)), int2(cb.resolution) - 1);
  const int2 sourceMiss = markerOffset(warpedMarker, uint2(turnSource));
  const int2 source = turnSource + sourceMiss;
  if (any(abs(sourceMiss) > int(cb.maxSourceMissPixels)) || any(source < 0) || any(source >= int2(cb.resolution))) {
    return;
  }

  // The frame's own dither falls on other pixels than the marker's. A pixel of it shows the drawn frame's pixel at its own place,
  // and is given the pixel the runtime warps there.
  const float4 shown = Output[pixelCoordinate];
  if (all(abs(shown.rgb - Hudless[pixelCoordinate].rgb * cb.hudlessScale) <= cb.sameColor)) {
    Output[pixelCoordinate] = float4(Hudless[source].rgb * cb.hudlessScale, shown.a);
  }
}
