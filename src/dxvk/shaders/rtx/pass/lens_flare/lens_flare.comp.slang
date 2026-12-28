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

// The fast lens flare adds the sun's ghosts to the linear HDR image, after Lee and Eisemann 2013.
// At each wavelength, a fit to a few traced rays maps each pixel back to the entrance plane and the iris.
// Light reaches the pixel only through the iris and the clear apertures along that path.

#include "rtx/pass/lens_flare/lens_flare.h"
#include "rtx/utility/lens_aperture.slangh"

layout(binding = LENS_FLARE_APERTURE_INPUT)
ConstantBuffer<LensApertureData> aperture;

layout(binding = LENS_FLARE_GHOSTS_INPUT)
StructuredBuffer<LensFlareGhost> Ghosts;

layout(binding = LENS_FLARE_SUN_VISIBILITY_INPUT)
Texture2D<float4> InSunVisibility;

layout(binding = LENS_FLARE_COLOR_INPUT)
RWTexture2D<float4> InColor;

layout(binding = LENS_FLARE_COLOR_INPUT_OUTPUT)
RWTexture2D<float4> InOutColor;

layout(push_constant)
ConstantBuffer<LensFlareArgs> cb;

static const uint kTileSize = LENS_FLARE_TILE_SIZE;

groupshared uint g_tileGhostCount;
groupshared uint g_tileGhosts[LENS_FLARE_MAX_GHOSTS];

vec2 pixelToNdcAspect(vec2 pixel)
{
  const vec2 ndc = vec2(pixel.x * cb.invImageSize.x * 2.0f - 1.0f, 1.0f - pixel.y * cb.invImageSize.y * 2.0f);

  return vec2(ndc.x * cb.aspectRatio, ndc.y);
}

// Evaluate one wavelength at sensor position p in mm in the frame of the sun's meridian.
float ghostIrradiance(vec2 p, LensFlareGhostSample ghost, float irisBlur, uint discCount, vec2 discs[LENS_FLARE_PASS_DISCS])
{
  // Invert the radial expansion. The inverse map contracts tangentially by s and radially by s³.
  const vec2 offset = vec2(p.x - ghost.sensorCenter, p.y) * ghost.entranceFromSensor;
  const float s = rsqrt(1.0f + ghost.radial * dot(offset, offset));
  const float area = s * s * s * s;
  const vec2 e = offset * s + vec2(ghost.entranceCenter, 0.0f);
  const float edgeOnEntrance = max(ghost.edgeOnEntrance * s * s, 1e-6f);
  float pass = 1.0f;

  for (uint k = 0; k < discCount; k++)
  {
    pass = min(pass, saturate(0.5f - (length(vec2(e.x - discs[k].x, e.y)) - discs[k].y) / edgeOnEntrance));
  }

  // The discs are far cheaper than the iris.
  if (pass <= 0.0f)
  {
    return 0.0f;
  }

  const float radial = ghost.stopRadial * dot(e, e);
  const float stopScale = ghost.stopFromEntrance + radial;
  const vec2 irisPoint = (e * stopScale + vec2(ghost.stopOffset, 0.0f)) / cb.stopRadius;
  const float irisEdge = max(edgeOnEntrance * max(abs(stopScale), abs(stopScale + 2.0f * radial)) / cb.stopRadius, irisBlur);
  const float radius = length(irisPoint);
  if (radius + 0.5f * irisEdge <= aperture.inradius)
  {
    return area * pass;
  }
  if (radius - 0.5f * irisEdge >= aperture.reach)
  {
    return 0.0f;
  }

  // Rotate out of the sun's meridian and into the same lens frame as the diffraction aperture.
  const vec2 stop = irisPoint.x * cb.meridian + irisPoint.y * vec2(-cb.meridian.y, cb.meridian.x);
  const float iris = lensApertureCoverage(stop, aperture, irisEdge);


  // At corners the distance to the nearest blade can be smaller than the distance to the opening.
  // Fade to zero at the same radius as the early exit above.
  const float radialCoverage = saturate(0.5f - (radius - aperture.reach) / irisEdge);
  return area * min(iris, radialCoverage) * pass;
}

bool ghostOverlapsRect(uint ghostIndex, vec2 rectMin, vec2 rectMax)
{
  const vec2 center = Ghosts[ghostIndex].boundCenter;
  const vec2 closest = clamp(center, rectMin, rectMax);

  // Project the tile onto both axes of the fitted bundle. The camera and output can have different aspect ratios.
  const vec2 delta = 0.5f * (rectMin + rectMax) - center;
  const vec2 axis = cb.meridian;
  const vec2 distance = abs(vec2(dot(delta, axis), axis.x * delta.y - axis.y * delta.x));
  const vec2 halfSize = 0.5f * (rectMax - rectMin);
  const vec2 tileReach = vec2(dot(halfSize, abs(axis)), dot(halfSize, abs(axis.yx)));
  return length(closest - center) <= Ghosts[ghostIndex].boundRadius &&
         all(distance <= Ghosts[ghostIndex].halfExtent + tileReach);
}

[shader("compute")]
[numthreads(kTileSize, kTileSize, 1)]
void main(uint2 pixel : SV_DispatchThreadID, uint2 groupId : SV_GroupID, uint threadIndex : SV_GroupIndex)
{
  const vec3 visibility = InSunVisibility.Load(int3(0, 0, 0)).rgb;

  // An occluded sun casts no ghosts, so the image only passes through. The branch is uniform across the dispatch.
  if (all(visibility <= vec3(0.0f)) && cb.debugView == LENS_FLARE_DEBUG_VIEW_NONE)
  {
    if (cb.separateInput && all(pixel < cb.imageSize))
    {
      InOutColor[pixel] = InColor[pixel];
    }

    return;
  }

  if (threadIndex == 0)
  {
    g_tileGhostCount = 0;
  }

  GroupMemoryBarrierWithGroupSync();

  if (threadIndex < cb.ghostCount)
  {
    // Rows run down while NDC runs up, so the tile's corners swap in y.
    const vec2 cornerA = pixelToNdcAspect(vec2(groupId * kTileSize));
    const vec2 cornerB = pixelToNdcAspect(vec2((groupId + 1) * kTileSize));

    if (ghostOverlapsRect(threadIndex, min(cornerA, cornerB), max(cornerA, cornerB)))
    {
      uint slot;
      InterlockedAdd(g_tileGhostCount, 1, slot);
      g_tileGhosts[slot] = threadIndex;
    }
  }

  GroupMemoryBarrierWithGroupSync();

  if (any(pixel >= cb.imageSize))
  {
    return;
  }

  const vec2 ndcAspect = pixelToNdcAspect(vec2(pixel) + 0.5f);
  const vec2 sensorPosition = -ndcAspect * cb.sensorScale;

  // The ghosts' maps lie in the frame of the sun's meridian, the direction its rays tilt in.
  const vec2 meridian = cb.meridian;
  const vec2 meridianPosition = vec2(dot(sensorPosition, meridian), meridian.x * sensorPosition.y - meridian.y * sensorPosition.x);

  vec3 flare = vec3(0.0f);

  for (uint i = 0; i < g_tileGhostCount; i++)
  {
    const uint ghostIndex = g_tileGhosts[i];
    const uint sampleCount = Ghosts[ghostIndex].sampleCount;
    const float irisBlur = Ghosts[ghostIndex].irisBlur;
    const uint discCount = Ghosts[ghostIndex].passDiscCount;
    const vec2 discs[LENS_FLARE_PASS_DISCS] = Ghosts[ghostIndex].passDiscs;

    for (uint k = 0; k < sampleCount; k++)
    {
      const LensFlareGhostSample ghost = Ghosts[ghostIndex].samples[k];

      flare += ghost.radiance * ghostIrradiance(meridianPosition, ghost, irisBlur, discCount, discs);
    }
  }

  flare *= cb.sourceIlluminance * visibility;

  vec4 color = cb.separateInput ? InColor[pixel] : InOutColor[pixel];

  if (cb.debugView == LENS_FLARE_DEBUG_VIEW_FLARE_ONLY)
  {
    color.rgb = flare;
  }
  else
  {
    color.rgb += flare;
  }

  if (cb.debugView == LENS_FLARE_DEBUG_VIEW_GHOST_BOUNDS)
  {
    const float lineWidth = 3.0f * cb.invImageSize.y;

    for (uint i = 0; i < cb.ghostCount; i++)
    {
      const float distance = length(ndcAspect - Ghosts[i].boundCenter);

      if (abs(distance - Ghosts[i].boundRadius) < lineWidth)
      {
        color.rgb = vec3(0.0f, 1.0f, 0.0f);
      }
    }
  }

  InOutColor[pixel] = color;
}
