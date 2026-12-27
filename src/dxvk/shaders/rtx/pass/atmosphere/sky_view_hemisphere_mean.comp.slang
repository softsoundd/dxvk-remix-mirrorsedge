/*
* Copyright (c) 2024-2026, NVIDIA CORPORATION. All rights reserved.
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

// Isotropic hemisphere mean of the sky-view LUT.

#include "rtx/pass/atmosphere/atmosphere_common.slangh"

layout(binding = 0)
ConstantBuffer<AtmosphereArgs> atmosphereArgs;

layout(binding = 1)
Texture2D skyViewLutInput;

layout(rgba16f, binding = 2)
RWTexture2D<float4> hemisphereMeanOutput;

static const uint kColumns = 32;
static const uint kRows = 8;
groupshared vec3 gSkySum[kColumns * kRows];

[shader("compute")]
[numthreads(kColumns, kRows, 1)]
void main(uint3 thread : SV_GroupThreadID, uint index : SV_GroupIndex)
{
  const uint width = atmosphereArgs.skyViewLutWidth;
  const uint height = atmosphereArgs.skyViewLutHeight;
  const float horizon = asin(atmosphereArgs.horizonCosine);
  vec3 sum = vec3(0.0f);
  for (uint y = height / 2 + thread.y; y < height; y += kRows)
  {
    vec3 row = vec3(0.0f);
    for (uint x = thread.x; x < width; x += kColumns)
    {
      row += skyViewLutInput.Load(int3(x, y, 0)).rgb;
    }

    // The compressed horizon rows cover much less solid angle than the rows above them.
    const float lower = max(0.0f, skyViewLutVToElevation(float(y) / float(height), horizon));
    const float upper = max(0.0f, skyViewLutVToElevation(float(y + 1) / float(height), horizon));
    sum += row * (sin(upper) - sin(lower));
  }

  gSkySum[index] = sum;
  GroupMemoryBarrierWithGroupSync();
  for (uint stride = kColumns * kRows / 2; stride > 0; stride /= 2)
  {
    if (index < stride)
    {
      gSkySum[index] += gSkySum[index + stride];
    }
    GroupMemoryBarrierWithGroupSync();
  }
  if (index == 0)
  {
    hemisphereMeanOutput[uint2(0, 0)] = vec4(gSkySum[0] / float(width), 1.0f);
  }
}
