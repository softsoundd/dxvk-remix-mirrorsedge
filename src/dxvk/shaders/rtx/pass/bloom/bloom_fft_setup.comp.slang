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

// Fits the linear HDR image into the centre of an FFT buffer, near or coarse, leaving the padding black so that the
// circular convolution does not wrap glow around to the opposite edge. An FFT spreads every input texel over the
// whole frame, so the non-finite pixels are dropped here.

#include "rtx/pass/bloom/bloom.h"
#include "rtx/utility/math.slangh"

layout(binding = BLOOM_FFT_SETUP_COLOR_INPUT)
Texture2D<float4> InColor;

layout(rgba32f, binding = BLOOM_FFT_SETUP_SPECTRUM_OUTPUT)
RWTexture2D<float4> OutSpectrum;

layout(push_constant)
ConstantBuffer<BloomFftSetupArgs> cb;

// Integrate a unit tent up to a pixel edge measured in buffer texels from the tent's centre.
float tentIntegral(float edge)
{
  const float height = max(1.0f - abs(edge), 0.0f);
  const float tail = 0.5f * height * height;
  return edge < 0.0f ? tail : 1.0f - tail;
}

// Integrate the tent across each source pixel. Adjacent tents sum to one everywhere, so each pixel keeps its
// energy and centroid even at fractional scales. The image extends with black into the buffer's padding.
vec3 tentResample(vec2 center, float pixelsPerTexel)
{
  const int2 first = max(int2(floor(center - pixelsPerTexel)), int2(cb.imageInset));
  const int2 end = min(int2(ceil(center + pixelsPerTexel)), int2(cb.imageSize - cb.imageInset));

  if (any(first >= end))
  {
    return vec3(0.0f);
  }

  vec3 sum = vec3(0.0f);
  const float left = tentIntegral((float(first.x) - center.x) * cb.texelsPerPixel);
  float top = tentIntegral((float(first.y) - center.y) * cb.texelsPerPixel);

  for (int y = first.y; y < end.y; y++)
  {
    const float bottom = tentIntegral((float(y + 1) - center.y) * cb.texelsPerPixel);
    const float weightY = bottom - top;
    top = bottom;
    float previous = left;

    for (int x = first.x; x < end.x; x++)
    {
      const float right = tentIntegral((float(x + 1) - center.x) * cb.texelsPerPixel);
      const float weight = (right - previous) * weightY;
      previous = right;
      const vec3 value = InColor.Load(int3(x, y, 0)).rgb;

      if (any(isnan(value)) || any(isinf(value)))
      {
        continue;
      }

      sum += weight * min(value, vec3(cb.maxInputRadiance));
    }
  }

  return max(sum, vec3(0.0f));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
  const uint2 texel = threadId.xy;

  if (any(texel >= cb.bufferSize))
  {
    return;
  }

  const float pixelsPerTexel = 1.0f / cb.texelsPerPixel;
  const float2 pixelCenter = (float2(texel) + 0.5f - cb.bufferOffset) * pixelsPerTexel;
  const float3 color = tentResample(pixelCenter, pixelsPerTexel);

  OutSpectrum[texel] = float4(color, 0.0f);
}
