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

// Apply the air shadow to the sky behind the cloud layer. Keep the clear atmosphere
// bake intact so moving clouds never accumulate shadows from previous frames.

#include "rtx/pass/clouds/cloud_binding_indices.h"
#include "rtx/pass/clouds/cloud_sky_shadow.slangh"

layout(binding = CLOUD_BINDING_VOLUME_SAMPLER)
SamplerState volumeSampler;

layout(binding = CLOUD_BINDING_SKY_VIEW_LUT)
Texture2D<float4> clearSky;

layout(binding = CLOUD_BINDING_SKY_SHADOW)
Texture2D<float4> skyShadow;

layout(binding = CLOUD_BINDING_BAKE_OUTPUT, rgba16f)
RWTexture2D<float4> skyOutput;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 pixel : SV_DispatchThreadID)
{
  uint width;
  uint height;
  skyOutput.GetDimensions(width, height);
  if (pixel.x >= width || pixel.y >= height)
  {
    return;
  }

  const vec4 sky = clearSky.Load(int3(pixel, 0));
  const vec2 uv = (vec2(pixel) + 0.5f) / vec2(width, height);
  const vec3 shadow = skyShadow.SampleLevel(volumeSampler, cloudSkyShadowUv(uv, sky.a), 0).rgb;
  skyOutput[pixel] = vec4(sky.rgb * (1.0f - shadow), sky.a);
}
