/*
* Copyright (c) 2022-2024, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx/pass/tonemap/tonemapping.slangh"

layout(binding = AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT)
RWTexture1D<uint> OutHistogram;

layout(binding = AUTO_EXPOSURE_COLOR_INPUT)
RWTexture2D<float4> InColorBuffer;

layout(push_constant)
ConstantBuffer<ToneMappingAutoExposureArgs> cb;

groupshared uint g_localData[EXPOSURE_HISTOGRAM_SIZE];

float centerMeteringWeight(float2 screenUV, float aspect)
{
  if (!cb.enableCenterMetering)
  {
    return 1.f;
  }

  const float radius = length((screenUV - 0.5f) / float2(1.f, aspect));
  return 1.f - saturate(radius / cb.centerMeteringSize);
}

[shader("compute")]
[numthreads(EXPOSURE_HISTOGRAM_GROUP_WIDTH, EXPOSURE_HISTOGRAM_GROUP_WIDTH, 1)]
void main(uint2 threadId : SV_DispatchThreadID, uint linearIndex : SV_GroupIndex)
{
  g_localData[linearIndex] = 0;
  GroupMemoryBarrierWithGroupSync();

  uint2 dimensions;
  InColorBuffer.GetDimensions(dimensions.x, dimensions.y);
  if (all(threadId < dimensions))
  {
    const float luminance = calcBt709Luminance(InColorBuffer[threadId].xyz);
    if (isValidValue(luminance) && luminance >= 1e-5f)
    {
      // Center metering changes the sample's vote, leaving its luminance intact.
      const float weight = centerMeteringWeight((float2(threadId) + 0.5f) / dimensions, float(dimensions.x) / dimensions.y);
      const uint votes = uint(round(weight * cb.histogramScale));
      const float normalizedEV = (calcLuminanceEV100(luminance) - cb.evMinValue) / cb.evRange;
      const float bin = normalizedEVToHistogramOffset(normalizedEV);

      // Split the vote between adjacent bins to avoid visible steps on slowly changing flat surfaces.
      const uint lower = uint(bin);
      const uint upperVotes = uint(round(frac(bin) * votes));
      InterlockedAdd(g_localData[lower], votes - upperVotes);
      if (upperVotes)
      {
        InterlockedAdd(g_localData[lower + 1], upperVotes);
      }
    }
  }

  GroupMemoryBarrierWithGroupSync();

  const uint localBinValue = g_localData[linearIndex];
  if (localBinValue)
  {
    InterlockedAdd(OutHistogram[linearIndex], localBinValue);
  }
}
