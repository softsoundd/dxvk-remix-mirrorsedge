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

// This runs the encode at equal extents and without the overlay, for images that have to match the
// presented frame without being presented, such as frame generation's HUD-less input.
// It runs in the middle of the game's frame, where a graphics pass would disturb the game's state.

[[vk::push_constant]]
ConstantBuffer<HdrOutputPushConstants> pc;

layout(binding = HDR_OUTPUT_COMPUTE_INPUT)
Texture2D<float4> Source;

layout(binding = HDR_OUTPUT_COMPUTE_OUTPUT)
RWTexture2D<float4> Output;

[shader("compute")]
[numthreads(HDR_OUTPUT_COMPUTE_TILE_SIZE, HDR_OUTPUT_COMPUTE_TILE_SIZE, 1)]
void main(uint2 threadId : SV_DispatchThreadID)
{
  if (any(threadId >= uint2(pc.destExtent)))
  {
    return;
  }

  const float3 encoded = Source[threadId].rgb;
  Output[threadId] = float4(hdrEncodeOutput(encoded, float2(threadId) + 0.5f, pc), 1.0f);
}
