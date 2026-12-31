/*
* Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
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

#include "rtx/pass/post_fx/post_fx.h"
#include "rtx/utility/shader_types.slangh"
#include "rtx/utility/color.slangh"

layout(binding = POST_FX_HIGHLIGHT_INPUT)
Texture2D<float4> InColorTexture;

layout(binding = POST_FX_HIGHLIGHT_OBJECT_PICKING_INPUT)
Texture2D<uint> ObjectPickingTexture;

layout(binding = POST_FX_HIGHLIGHT_OUTPUT)
RWTexture2D<float4> OutColorTexture;

layout(binding = POST_FX_HIGHLIGHT_VALUES)
StructuredBuffer<uint> InValues;

layout(push_constant)
ConstantBuffer<PostFxHighlightingArgs> cb;

// The outline filter reads one pixel beyond each edge of the tile.
static const uint kPaddedSize = POST_FX_TILE_SIZE + 2;
groupshared uint s_objectPickingValue[kPaddedSize][kPaddedSize];

void preload(int2 pixel, uint groupIndex)
{
  const int2 origin = pixel / POST_FX_TILE_SIZE * POST_FX_TILE_SIZE - 1;
  for (uint i = groupIndex; i < kPaddedSize * kPaddedSize; i += POST_FX_TILE_SIZE * POST_FX_TILE_SIZE)
  {
    const uint x = i % kPaddedSize;
    const uint y = i / kPaddedSize;
    const int2 tap = origin + int2(x, y);
    uint value = cb.clearColorPicking;
    if (all(uint2(tap) < cb.imageSize))
    {
      value = ObjectPickingTexture[tap];
    }
    s_objectPickingValue[y][x] = value;
  }
}

bool findValueInArray(uint target)
{
  // Search the padded list with a uniform number of steps.
  uint foundIndex = 0;

  for (int power = int(cb.valuesToHighlightCountPow) - 1; power >= 0; power--)
  {
    foundIndex += 
      (InValues[foundIndex + (1 << power)] <= target) 
        ? (1 << power)
        : 0;
  }

  return InValues[foundIndex] == target;
}

bool requiresHighlight(const int2 basePixInOutput, const int2 offsetInOutput)
{
  // A particle can supply a picking ID even when the primary ray missed the scene.
  const int2 tap = basePixInOutput % POST_FX_TILE_SIZE + 1 + offsetInOutput;
  const uint valueAtPixel = s_objectPickingValue[tap.y][tap.x];
  if (valueAtPixel == cb.clearColorPicking)
  {
    return false;
  }

  if (cb.pixel.x >= 0)
  {
    return valueAtPixel == ObjectPickingTexture[cb.pixel];
  }
  return findValueInArray(valueAtPixel);
}

f16vec3 highlightColor(uint packed)
{
  return f16vec3(
    float16_t((packed >>  0) & 0xFF) / float16_t(255),
    float16_t((packed >>  8) & 0xFF) / float16_t(255),
    float16_t((packed >> 16) & 0xFF) / float16_t(255)
  );
}

float highlightIntensity()
{
  const float ymax = 0.65;
  float t10 = 1.0 - fract(cb.timeSinceStartMS / 1000.0);
  return clamp(t10 > ymax ? t10 - (1.0 - ymax) : t10, 0.0, 1.0) / ymax;
}

uint makeEncodedForSobel(int2 basePix, bool valueAtCenter)
{
  // 3x3 pixels encoded into one 32-bit value
  uint encoded = 0;
  encoded |= requiresHighlight(basePix, int2(-1, -1)) ? (1 << 0) : 0;
  encoded |= requiresHighlight(basePix, int2(-1,  0)) ? (1 << 1) : 0;
  encoded |= requiresHighlight(basePix, int2(-1, +1)) ? (1 << 2) : 0;
  encoded |= requiresHighlight(basePix, int2( 0, -1)) ? (1 << 3) : 0;
  encoded |= valueAtCenter                            ? (1 << 4) : 0;
  encoded |= requiresHighlight(basePix, int2( 0, +1)) ? (1 << 5) : 0;
  encoded |= requiresHighlight(basePix, int2(+1, -1)) ? (1 << 6) : 0;
  encoded |= requiresHighlight(basePix, int2(+1,  0)) ? (1 << 7) : 0;
  encoded |= requiresHighlight(basePix, int2(+1, +1)) ? (1 << 8) : 0;
  return encoded;
}

// to access a value in 'encoded', x=[-1..1], y=[-1..1]
#define ACCESS_PIX( encoded, x, y ) float16_t(                \
    ((encoded) & ( 1 << ( ((x) + 1) * 3 + ((y) + 1) ) )) != 0 \
      ? 1.0                                                   \
      : 0.0 )

[shader("compute")]
[numthreads(POST_FX_TILE_SIZE, POST_FX_TILE_SIZE, 1)]
void main(uint2 pixelPos : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
  // Threads outside the image still fill the border of a partial tile.
  preload(int2(pixelPos), groupIndex);
  GroupMemoryBarrierWithGroupSync();

  if (any(pixelPos >= cb.imageSize))
  {
    return;
  }

  float4 result = InColorTexture[pixelPos];
  const bool toHighlight = requiresHighlight(pixelPos, int2(0, 0));

  if (cb.desaturateNonHighlighted)
  {
    if (!toHighlight)
    {
      float lum = calcBt709Luminance(result.rgb);
      result.rgb = float3(max(0.01, lum));
    }
  }

  // basic outline
  {
    uint encoded = makeEncodedForSobel(pixelPos, toHighlight);

    vec2 gradient = vec2(0.0);
    for (int16_t i = -1; i <= 1; i++)
    {
      for (int16_t j = -1; j <= 1; j++)
      {
        // sobel x, y kernels + normalization
        // (-1,0,+1)    (-1,-2,-1)
        // (-2,0,+2)    ( 0, 0, 0)
        // (-1,0,+1)    (+1,+2,+1)
        const vec2 sobel = vec2(
          float(j) * (i == 0 ? 2.0f : 1.0f),
          float(i) * (j == 0 ? 2.0f : 1.0f)
        );

        gradient += sobel * ACCESS_PIX(encoded, i, j);
      }
    }
    const float magnitude = saturate(length(gradient));

    result.rgb = lerp(
      result.rgb,
      highlightColor(cb.highlightColorPacked),
      magnitude * highlightIntensity());
  }

  OutColorTexture[pixelPos] = result;
}
