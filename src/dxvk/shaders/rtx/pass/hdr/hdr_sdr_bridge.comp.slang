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

#include "rtx/pass/hdr/hdr_output_args.h"

// Turns the HDR intermediate into the SDR picture for a pass that takes SDR colour, and the pass's result back.
// See documentation/Hdr.md, "Upscalers and frame generation".

[[vk::push_constant]]
ConstantBuffer<HdrSdrBridgePushConstants> pc;

layout(binding = HDR_SDR_BRIDGE_ORIGINAL_INPUT)
Texture2D<float4> Original;

layout(binding = HDR_SDR_BRIDGE_INPUT_OUTPUT)
RWTexture2D<float4> Image;

[shader("compute")]
[numthreads(HDR_SDR_BRIDGE_TILE_SIZE, HDR_SDR_BRIDGE_TILE_SIZE, 1)]
void main(uint2 threadId : SV_DispatchThreadID)
{
  if (any(threadId >= pc.extent))
  {
    return;
  }

  const float4 color = Image[threadId];

  // The SDR picture puts the game's white at 1 and clips each channel there, as an SDR swap chain does.
  if (!pc.restore)
  {
    Image[threadId] = float4(saturate(color.rgb / pc.gameWhite), color.a);
    return;
  }

  const float3 original = Original[threadId].rgb;

  // A pass can return non-finite values, which the original replaces.
  if (any(isnan(color.rgb)) || any(isinf(color.rgb)))
  {
    Image[threadId] = float4(original, color.a);
    return;
  }

  const float3 result = max(color.rgb, 0.0f);
  const float3 sdr = saturate(original / pc.gameWhite);

  // Up to the game's white, adding the pass's change in the intermediate's units gives the pass's result.
  // Negative channels, which colours outside BT.709 have, keep the part the SDR picture clipped at 0.
  const float3 added = original + (result - sdr) * pc.gameWhite;

  // Above the game's white, the pass only saw the clip at 1, so its change scales the original.
  // Its errors keep the relative size they have in its result.
  const float3 scaled = original * result;

  float3 restored = lerp(added, scaled, float3(original > pc.gameWhite));

  // The pass only saw the brightest highlights as clipped, so they keep the original.
  if (pc.recovery)
  {
    const float brightness = max(max(original.r, original.g), original.b) / pc.gameWhite;
    restored = lerp(restored, original, smoothstep(1.0f, pc.recoveryEnd, brightness));
  }

  Image[threadId] = float4(restored, color.a);
}
