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

#include "rtx/pass/hdr/hdr_output.slangh"

[[vk::push_constant]]
ConstantBuffer<HdrOutputPushConstants> pc;

layout(binding = HDR_OUTPUT_SOURCE_INPUT)
Sampler2D<float4> Source;

// The overlay is premultiplied, because ImGui blends into a transparent target.
layout(binding = HDR_OUTPUT_OVERLAY_INPUT)
Texture2D<float4> Overlay;

[shader("fragment")]
float4 main(float4 svPosition : SV_Position) : SV_Target0
{
  // At equal extents this lands on texel centres, so the bilinear sample is an exact copy.
  const float2 relative = (svPosition.xy - pc.destOffset) / pc.destExtent;
  const float2 sourcePixel = pc.sourceOffset + relative * pc.sourceExtent;
  float3 encoded = Source.SampleLevel(sourcePixel * pc.sourceInverseSize, 0.0f).rgb;

  // The overlay is blended in the intermediate's gamma domain, as the UI was blended in SDR.
  if (pc.useOverlay)
  {
    const float4 overlay = Overlay[uint2(svPosition.xy)];
    encoded = encoded * (1.0f - overlay.a) + overlay.rgb;
  }

  return float4(hdrEncodeOutput(encoded, svPosition.xy, pc), 1.0f);
}
