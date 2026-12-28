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
#include "rtx/pass/tonemap/auto_exposure.h"

layout(binding = AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT)
RWTexture1D<uint> InOutHistogram;

layout(binding = AUTO_EXPOSURE_EXPOSURE_INPUT_OUTPUT)
RWTexture1D<float> OutExposure;

layout(binding = AUTO_EXPOSURE_DEBUG_VIEW_OUTPUT)
RWTexture2D<float4> DebugView;

layout(push_constant)
ConstantBuffer<ToneMappingAutoExposureArgs> cb;

groupshared float g_cumulativeWeight[EXPOSURE_HISTOGRAM_SIZE];
groupshared float3 g_binSums[EXPOSURE_HISTOGRAM_SIZE];
groupshared float g_debugBin;

// Accumulate bins in luminance order independently of how the GPU assigns lanes to waves.
float computeCumulativeWeight(float weight, uint index)
{
  g_cumulativeWeight[index] = weight;
  GroupMemoryBarrierWithGroupSync();

  for (uint width = 1; width < EXPOSURE_HISTOGRAM_SIZE; width *= 2)
  {
    // Only odd blocks write. Their left neighbours hold the totals for the preceding blocks.
    const uint block = index / width;
    if (block & 1)
    {
      g_cumulativeWeight[index] += g_cumulativeWeight[block * width - 1];
    }
    GroupMemoryBarrierWithGroupSync();
  }

  return g_cumulativeWeight[EXPOSURE_HISTOGRAM_SIZE - 1];
}

float3 sumBins(float3 contribution, uint index)
{
  g_binSums[index] = contribution;
  GroupMemoryBarrierWithGroupSync();

  for (uint stride = EXPOSURE_HISTOGRAM_SIZE / 2; stride > 0; stride /= 2)
  {
    if (index < stride)
    {
      g_binSums[index] += g_binSums[index + stride];
    }
    GroupMemoryBarrierWithGroupSync();
  }

  return g_binSums[0];
}

float getHistogramWeight(uint index)
{
  const float offset = histogramOffsetToNormalizedEV(index) * (kExposureCurvePoints - 1);
  const uint lower = min(uint(offset), kExposureCurvePoints - 2);
  return lerp(cb.curve[lower], cb.curve[lower + 1], offset - lower);
}

[shader("compute")]
[numthreads(EXPOSURE_HISTOGRAM_SIZE, 1, 1)]
void main(uint linearIndex : SV_GroupIndex)
{
  const float weight = cb.useExposureCompensation ? getHistogramWeight(linearIndex) : 1.f;
  const uint bin = InOutHistogram[linearIndex];
  const float count = linearIndex == EXPOSURE_SKY_TEXEL ? 0.f : float(bin) * weight / cb.histogramScale;
  InOutHistogram[linearIndex] = 0;

  const float totalWeight = computeCumulativeWeight(count, linearIndex);
  if (cb.debugMode)
  {
    DebugView[uint2(linearIndex, 0)] = float4(count / 10000.f, 0, weight, 1);
  }

  // Hold exposure through a fade to black. A cut still needs the first valid reading.
  if (totalWeight <= 0.f)
  {
    if (linearIndex == 0 && cb.resetHistory)
    {
      InOutHistogram[EXPOSURE_RESET_TEXEL] = 1;
    }
    return;
  }

  const bool trimmed = cb.averageMode == ExposureAverageMode::TrimmedMean;
  float averageBin = 0.f;
  float sceneBin = 0.f;
  float reflectedLuminance = 0.f;
  if (cb.averageMode == ExposureAverageMode::Median)
  {
    if (linearIndex == 0)
    {
      uint median = 1;
      while (median < EXPOSURE_HISTOGRAM_SIZE - 1 && g_cumulativeWeight[median] < totalWeight * 0.5f)
      {
        ++median;
      }
      averageBin = float(median);
    }
  }
  else
  {
    float binWeight = count;
    float retainedWeight = totalWeight;
    float root = 0.f;
    if (trimmed)
    {
      const float lowCut = totalWeight * cb.lowPercentile;
      const float highCut = totalWeight * cb.highPercentile;
      binWeight = calcExposureBinWeight(g_cumulativeWeight[linearIndex], count, lowCut, highCut);
      retainedWeight = highCut - lowCut;
      if (cb.skyMeteringKey > 0.f)
      {
        // Clipping at white and averaging square roots limits the influence of small lights.
        const float ev = histogramOffsetToNormalizedEV(linearIndex) * cb.evRange + cb.evMinValue;
        root = sqrt(saturate(calcEV100Luminance(ev)));
      }
    }

    const float3 sums = sumBins(float3(binWeight * linearIndex, count * linearIndex, count * root), linearIndex);
    averageBin = sums.x / retainedWeight;
    sceneBin = sums.y / totalWeight;
    const float meanRoot = sums.z / totalWeight;
    reflectedLuminance = meanRoot * meanRoot;
  }

  if (linearIndex == 0)
  {
    const bool resetHistory = cb.resetHistory || InOutHistogram[EXPOSURE_RESET_TEXEL];
    InOutHistogram[EXPOSURE_RESET_TEXEL] = 0;

    const float normalizedEV = histogramOffsetToNormalizedEV(averageBin);
    const float luminance = calcEV100Luminance(normalizedEV * cb.evRange + cb.evMinValue);
    const float previous = sanitizeExposure(OutExposure[0]);
    if (trimmed)
    {
      const float sceneLuminance = calcEV100Luminance(histogramOffsetToNormalizedEV(sceneBin) * cb.evRange + cb.evMinValue);
      const float target = calcTrimmedExposure(luminance, sceneLuminance, reflectedLuminance, asfloat(bin), cb);
      const float adapted = resetHistory ? target : adaptExposure(previous, target, cb.autoExposureSpeed);
      OutExposure[0] = clamp(adapted, exp2(cb.minExposureStops), exp2(cb.maxExposureStops));
    }
    else
    {
      // Preserve the original middle grey mapping and linear adaptation for Mean and Median.
      const float target = kExposureMiddleGrey / max(0.001f, luminance * (1.f - kExposureMiddleGrey));
      OutExposure[0] = resetHistory ? target : lerp(previous, target, 1.f - exp2(-cb.autoExposureSpeed));
    }
    g_debugBin = averageBin;
  }

  if (cb.debugMode)
  {
    AllMemoryBarrierWithGroupSync();
    if (linearIndex == uint(round(g_debugBin)))
    {
      DebugView[uint2(linearIndex, 0)] = float4(0, 1, weight, 1);
    }
  }
}
