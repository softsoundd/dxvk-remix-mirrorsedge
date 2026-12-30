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

#include "rtx/pass/clouds/cloud_glossy.slangh"
#include "rtx/pass/clouds/cloud_lighting.slangh"
#include "rtx/pass/clouds/cloud_shadow_map.slangh"
#include "rtx/pass/clouds/cloud_sky_shadow.slangh"
#include "rtx/pass/clouds/cloud_placement.slangh"
#include "rtx/pass/clouds/cloud_transport.slangh"
#include "rtx/utility/debug_view_indices.h"
#include "rtx/utility/brdf.slangh"

// The test ray samples only the base of the layer, so it needs no lighting textures.
#define cloudBeginRay(dirYUp, cloud, atmosphere) testRay(dirYUp)
#include "rtx/pass/clouds/cloud_march.slangh"
#undef cloudBeginRay

vec2 cloudAmbientWeights(float muView, float asymmetry, float tauTop, float tauBase)
{
  const vec4 terms = cloudAmbientTerms(muView, asymmetry, 0.75f * vec2(tauTop, tauBase));
  return terms.xy + terms.zw;
}

CloudRayContext testRay(vec3 direction)
{
  CloudRayContext ray = (CloudRayContext)0;
  ray.dirYUp = direction;
  return ray;
}

// A spacing edit crosses integer cell counts. Compare the placement variance
// over several seeds so one unusually clear patch cannot dominate the result.
float testPlacementVariance(float cells)
{
  float sum = 0.0f;
  float sumSquares = 0.0f;
  for (uint i = 0u; i < 1024u; ++i)
  {
    const vec2 uv = (vec2(float(i % 16u), float((i / 16u) % 16u)) + 0.5f) / 16.0f;
    const float strength = cloudPlacement(uv, cells, i / 256u).x;
    sum += strength;
    sumSquares += strength * strength;
  }
  const float mean = sum / 1024.0f;
  return sumSquares / 1024.0f - mean * mean;
}

// Development redistributes growth and footprint within a tile without shifting the base.
bool testMixedUpdrafts(float cells, uint seed)
{
  bool shallower = false;
  bool taller = false;
  bool changedFootprint = false;
  for (uint i = 0u; i < 64u; ++i)
  {
    const vec2 uv = (vec2(float(i % 8u), float(i / 8u)) + 0.5f) / 8.0f;
    const vec3 original = cloudPlacement(uv, cells, seed);
    const vec3 developed = cloudPlacement(uv, cells, seed, 1.0f);
    if (developed.z != original.z || !all(isfinite(developed)))
      return false;
    shallower = shallower || developed.y < original.y - 0.05f;
    taller = taller || developed.y > original.y + 0.05f;
    changedFootprint = changedFootprint || abs(developed.x - original.x) > 0.01f;
  }
  return shallower && taller && changedFootprint;
}

// The eye is 320 m above the world origin and 450 m above sea level.
// Clouds retain absolute horizontal coordinates while the air starts under the eye.
bool testCloudWorldFrame(float sceneScale, bool zUp)
{
  const float unitsPerMeter = 100.0f * sceneScale;
  const vec3 eyeMeters = vec3(1200.0f, 320.0f, -500.0f);
  const vec3 pointMeters = vec3(1440.0f, 500.0f, -820.0f);
  const vec3 pointWorld = (zUp ? pointMeters.xzy : pointMeters) * unitsPerMeter;
  AtmosphereArgs atmosphere = (AtmosphereArgs)0;
  atmosphere.isZUp = zUp;
  atmosphere.worldUnitsPerKilometer = 1000.0f * unitsPerMeter;
  atmosphere.cameraPosition = (zUp ? eyeMeters.xzy : eyeMeters) * unitsPerMeter;
  atmosphere.aerialPerspectiveViewAltitude = 0.45f;

  CloudArgs cloud = (CloudArgs)0;
  cloud.worldUnitsPerKm = atmosphere.worldUnitsPerKilometer;
  cloud.cameraPositionKm = vec3(1.2f, atmosphere.aerialPerspectiveViewAltitude, -0.5f);
  cloud.cameraWorldHeightKm = 0.32f;
  const vec3 pointKm = cloudWorldPositionToKm(pointWorld, cloud, atmosphere);
  const vec3 deltaWorld = pointWorld - atmosphere.cameraPosition;
  const vec3 direction = aerialPerspectiveWorldToAtmosphereDirection(deltaWorld, atmosphere);
  const vec3 airKm = aerialPerspectiveRayOrigin(atmosphere) + direction * (length(deltaWorld) / atmosphere.worldUnitsPerKilometer);
  return all(abs(pointKm - vec3(1.44f, 0.63f, -0.82f)) < 1e-6f)
      && all(abs(pointKm - vec3(cloud.cameraPositionKm.x, 0.0f, cloud.cameraPositionKm.z) - airKm) < 1e-6f);
}

// The empty-space skip bounds the coverage gradient in both horizontal axes.
// Small steps also catch loss of precision if a large seed enters the fractional coordinates.
bool testCoverageGradient(CloudArgs cloud)
{
  const float stepKm = 1.0f / 512.0f;
  const float bound = 1.5f * sqrt(2.0f) * abs(cloud.coverageSpread) * cloud.coverageSpreadFrequency;
  for (uint i = 0u; i < 16u; ++i)
  {
    const vec2 p = vec2(-7.25f, 4.0f) + vec2(float(i % 4u), float(i / 4u)) * vec2(5.875f, -3.0f);
    const float coverage = cloudControls(p, cloud).y;
    const float dx = cloudControls(p + vec2(stepKm, 0.0f), cloud).y - coverage;
    const float dz = cloudControls(p + vec2(0.0f, stepKm), cloud).y - coverage;
    if (length(vec2(dx, dz)) > bound * stepKm + 2e-6f)
      return false;
  }
  return true;
}

// Sample a periodic stand-in for the volume. Vertex order and wrapped UVs
// can jump at a seam while the blended field must stay continuous.
vec2 testHexField(vec2 fieldXz, CloudArgs cloud)
{
  const CloudHexTile hex = cloudComputeHexTile(fieldXz, cloud);
  return hex.w1 * cos(2.0f * kPi * hex.uv1)
       + hex.w2 * cos(2.0f * kPi * hex.uv2)
       + hex.w3 * cos(2.0f * kPi * hex.uv3);
}

bool testHexContinuity(vec2 edgeKm, vec2 deltaKm, CloudArgs cloud)
{
  return all(abs(testHexField(edgeKm + deltaKm, cloud) - testHexField(edgeKm - deltaKm, cloud)) < 1e-3f);
}

// Sweep the full slab with both signs of the centred noise, including a clear column.
bool testUpperProfileBounds()
{
  for (int i = 0; i < 16; ++i)
  {
    const float cover = (i & 1) == 0 ? -0.2f : 0.5f;
    const float mound = (i & 2) == 0 ? -0.75f : 0.75f;
    const vec4 lobes = vec4((i & 4) == 0 ? -0.5f : 0.5f);
    const vec4 fine = vec4((i & 8) == 0 ? -0.5f : 0.5f);
    for (int j = 0; j <= 32; ++j)
    {
      const float h = float(j) / 32.0f;
      vec2 bounds;
      const float density = cloudUpperProfile(h, cover, mound, lobes, fine, bounds);
      if (!(bounds.x >= 0.0f && bounds.x < bounds.y && bounds.y <= 1.0f)
       || !(density >= 0.0f && density <= 1.0f)
       || ((h <= bounds.x || h >= bounds.y) && density != 0.0f))
      {
        return false;
      }
    }
  }
  return true;
}

bool testSaturatedColumn()
{
  const vec4 neutral = vec4(0.0f);
  const int steps = 256;
  float sum = 0.0f;
  for (int i = 0; i < steps; ++i)
  {
    const float h = (float(i) + 0.5f) / float(steps);
    vec2 bounds;
    sum += cloudUpperProfile(h, 0.5f, 0.0f, neutral, neutral, bounds);
  }
  return abs(cloudUpperColumnFraction(0.5f) - sum / float(steps)) < 1e-4f;
}

bool testUpperColumnGrowth()
{
  float previous = 0.0f;
  for (int i = -32; i <= 32; ++i)
  {
    const float fraction = cloudUpperColumnFraction(float(i) / 64.0f);
    if (!(fraction >= previous && fraction <= 1.0f))
    {
      return false;
    }
    previous = fraction;
  }
  const float partial = cloudUpperColumnFraction(0.0f);
  return cloudUpperColumnFraction(-0.25f) == 0.0f && partial > 0.0f && partial < previous
      && cloudUpperColumnFraction(0.25f) == previous;
}

bool testDiffuseAttenuation()
{
  float previous = 1.0f;
  for (float tau = 1.0f / 1024.0f; tau <= 16384.0f; tau *= 2.0f)
  {
    const float transmission = cloudDiffuseTransmission(tau);
    if (!(transmission > 0.0f && transmission < previous))
    {
      return false;
    }
    previous = transmission;
  }
  return previous < 1e-4f;
}

// A strongly reflecting column lies in shadow and a weaker one in sun.
// Only the first reflection retains this correlation after diffuse mixing.
bool testLayerReflections()
{
  const vec4 shadow = vec4(0.8f * 0.1f, 0.8f * 0.5f, 0.8f, 0.5f);
  const vec4 lit = vec4(0.2f * 0.8f, 0.2f * 0.9f, 0.2f, 0.1f);
  const vec4 mean = 0.5f * (shadow + lit);
  vec2 expected = vec2(0.0f);
  vec2 light = mean.xy;
  for (int i = 0; i < 12; ++i)
  {
    expected += light;
    light *= mean.w;
    light *= mean.z;
  }
  return all(abs(cloudLayerReturn(mean) - expected) < 1e-6f);
}

// Read the actual crossings in order, one digit per layer (1 primary, 2 upper).
// Check each midpoint against its shell so an incorrect piece label cannot pass.
int testLayerOrder(vec3 dir, CloudArgs cloud, float radiusKm)
{
  int order = 0;
  float previousExit = 0.0f;
  for (int piece = cloudFirstPiece(dir, cloud); piece < cloudPieceEnd(cloud); ++piece)
  {
    float start;
    float end;
    if (!cloudPieceSpan(dir, cloud, radiusKm, piece, start, end))
    {
      continue;
    }
    const bool upper = cloudPieceIsUpper(piece);
    const float base = upper ? cloud.upperBaseKm : cloud.baseAltitudeKm;
    const float depth = upper ? kCloudUpperDepthKm : cloud.thicknessKm;
    const float altitude = cloudRayAltitudeKm(dir, (start + end) * 0.5f, cloud, radiusKm);
    if (!(start >= previousExit && end > start && altitude >= base && altitude <= base + depth))
    {
      return -1;
    }
    order = 10 * order + (upper ? 2 : 1);
    previousExit = end;
  }
  return order;
}

// Integrate the projected column along the dense part of the upper layer.
// Weight each elevation by the width of its slice through the solar disc.
float testUpperTransmission(vec3 p, float elevation, float sunRadius, CloudArgs cloud, float radiusKm)
{
  const int kSlices = 9;
  const int kSamples = 24;
  const float middle = cloud.upperBaseKm + 0.5f * kCloudUpperDepthKm;
  const float halfDepth = 0.5f * kCloudUpperDepthKm * kUpperColumnFraction;
  float sum = 0.0f;
  float weights = 0.0f;
  for (int i = 0; i < kSlices; ++i)
  {
    const float u = (2.0f * float(i) + 1.0f) / float(kSlices) - 1.0f;
    const float weight = sqrt(1.0f - u * u);
    const float angle = elevation + u * sunRadius;
    const float entry = cloudShellDistance(p.y, sin(angle), middle - halfDepth, radiusKm);
    const float exitKm = cloudShellDistance(p.y, sin(angle), middle + halfDepth, radiusKm);
    float column = 0.0f;
    for (int j = 0; j < kSamples; ++j)
    {
      const float t = lerp(entry, exitKm, (float(j) + 0.5f) / float(kSamples));
      const float cover = cloudUpperCover(p.xz + vec2(t * cos(angle), 0.0f), cloud);
      column += cloudUpperColumnFraction(cover);
    }
    const float path = (exitKm - entry) / (2.0f * halfDepth);
    sum += weight * exp(-column / float(kSamples) * path * cloud.upperOpticalDepth * (1.0f - cloud.upperForwardPeak));
    weights += weight;
  }
  return sum / weights;
}

// A ray that grazes the planet below both layers without reaching the ground.
vec3 testGrazingDirection(CloudArgs cloud, float radiusKm)
{
  const float horizontal = (radiusKm + 0.5f * cloud.baseAltitudeKm) / (radiusKm + cloud.cameraPositionKm.y);
  return vec3(horizontal, -sqrt(1.0f - horizontal * horizontal), 0.0f);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void testCloudMarch(uniform RWStructuredBuffer<uint> results)
{
  CloudArgs cloud = (CloudArgs)0;
  cloud.enabled = true;
  cloud.cameraPositionKm = vec3(30.0f, 1.0f, -40.0f);
  cloud.horizonBiasStartKm = 10.0f;
  cloud.horizonBiasEndKm = 15.0f;

  // The ray crosses both fade limits at exact distances from the camera.
  const vec2 origin = cloud.cameraPositionKm.xz;
  const vec2 stepKm = vec2(3.0f, 4.0f);
  const vec2 nearLimit = origin + 2.0f * stepKm;
  const vec2 middle = origin + 2.5f * stepKm;
  const vec2 farLimit = origin + 3.0f * stepKm;
  const vec2 outer = origin + 4.0f * stepKm;
  results[0] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.horizonBias = 1.0f;
  results[1] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.horizonBiasShiftKm = 3.5f;
  results[2] = cloudSpanFullyFaded(origin, nearLimit, cloud);
  results[3] = !cloudSpanFullyFaded(origin, middle, cloud);
  cloud.debugView = DEBUG_VIEW_CLOUD_SAMPLE_COUNT;
  results[4] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.debugView = DEBUG_VIEW_DISABLED;
  cloud.horizonBias = 0.99f;
  results[5] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.horizonBias = -1.0f;
  results[6] = cloudSpanFullyFaded(farLimit, outer, cloud);
  results[7] = !cloudSpanFullyFaded(middle, outer, cloud);
  cloud.horizonBias = -0.99f;
  results[8] = !cloudSpanFullyFaded(farLimit, outer, cloud);

  // A vertical ray reaches the cloud base after two kilometres.
  AtmosphereArgs atmosphere = (AtmosphereArgs)0;
  atmosphere.planetRadius = 100.0f;
  cloud.baseAltitudeKm = 3.0f;
  cloud.thicknessKm = 2.0f;
  cloud.extinctionKm = 10.0f;
  cloud.coverage = 0.4f;
  cloud.maxMarchKm = 10.0f;
  const vec3 up = vec3(0.0f, 1.0f, 0.0f);
  results[9] = !cloudRayEntersLayer(up, 1.0f, cloud, atmosphere);
  results[10] = !cloudRayEntersLayer(up, 2.0f, cloud, atmosphere);
  results[11] = cloudRayEntersLayer(up, 3.0f, cloud, atmosphere);
  cloud.maxMarchKm = 1.0f;
  results[12] = !cloudRayEntersLayer(up, 3.0f, cloud, atmosphere);
  cloud.maxMarchKm = 10.0f;
  cloud.enabled = false;
  results[13] = !cloudRayEntersLayer(up, 3.0f, cloud, atmosphere);

  cloud.enabled = true;
  cloud.maxMarchKm = 300.0f;
  results[14] = !cloudRayEntersLayer(-up, 300.0f, cloud, atmosphere);
  cloud.cameraPositionKm.y = 4.0f;
  results[15] = !cloudRayEntersLayer(up, 0.0f, cloud, atmosphere);
  results[16] = cloudRayEntersLayer(-up, 0.5f, cloud, atmosphere);

  // A horizontal ray at radius 12 enters the layer at 5 km and exits just beyond the 10 km fade limit.
  // Zero jitter places its single sample exactly on the base at radius 13.
  atmosphere.planetRadius = 11.0f;
  cloud.cameraPositionKm.y = 1.0f;
  cloud.baseAltitudeKm = 2.0f;
  cloud.thicknessKm = 3.0f;
  cloud.horizonBias = 1.0f;
  const vec3 horizontal = vec3(1.0f, 0.0f, 0.0f);
  CloudMarchSettings settings = (CloudMarchSettings)0;
  settings.maxSamples = 1u;
  settings.stepKm = 10.0f;
  settings.minStepKm = 1.0f;
  settings.maxDistanceKm = 10.0f;
  results[17] = cloudRayEntersLayer(horizontal, settings.maxDistanceKm, cloud, atmosphere);
  results[18] = cloudMarch(horizontal, settings, 0.0f, cloud, atmosphere).sampleCount == 0.0f;
  cloud.debugView = DEBUG_VIEW_CLOUD_SAMPLE_COUNT;
  results[19] = cloudMarch(horizontal, settings, 0.0f, cloud, atmosphere).sampleCount == 1.0f;
  cloud.debugView = DEBUG_VIEW_DISABLED;
  settings.maxDistanceKm = 11.0f;
  results[20] = cloudMarch(horizontal, settings, 0.0f, cloud, atmosphere).sampleCount == 1.0f;

  const float cells = 3.25f;
  const uint seed = 6999999u;
  const vec2 uv = vec2(0.3125f, 0.9375f);
  const vec3 placement = cloudPlacement(uv, cells, seed);
  results[21] = all(abs(placement - cloudPlacement(uv + vec2(1.0f, 0.0f), cells, seed)) < 1e-5f)
             && all(abs(placement - cloudPlacement(uv - vec2(0.0f, 1.0f), cells, seed)) < 1e-5f);
  results[22] = all(placement == cloudPlacement(uv, cells, seed));
  results[23] = any(abs(placement.xy - cloudPlacement(uv, cells, seed - 1u).xy) > 0.01f);
  results[24] = all(abs(cloudPlacement(uv, 3.999f, seed) - cloudPlacement(uv, 4.001f, seed)) < 1e-4f);

  cloud.cloudType = 0.5f;
  cloud.typeSpread = 0.6f;
  cloud.coverageSpread = 0.25f;
  cloud.typeSpreadFrequency = 0.5f;
  cloud.coverageSpreadFrequency = 0.125f;
  const vec2 beforeWind = cloudControls(origin, cloud);
  cloud.windOffsetKm = vec2(-1.25f, 7.5f);
  results[25] = all(beforeWind == cloudControls(origin + cloud.windOffsetKm, cloud));
  cloud.typeSpread = 0.0f;
  cloud.coverageSpread = 0.0f;
  results[26] = all(cloudControls(origin, cloud) == vec2(cloud.cloudType, cloud.coverage));

  cloud.columnTopFlatten = 0.8f;
  cloud.columnBaseVariation = 0.1f;
  const CloudColumn deck = cloudComputeColumn(vec4(1.0f), 1.0f, cloud);
  results[27] = abs(deck.topFrac - 0.82f) < 1e-5f;

  cloud.columnBaseVariation = 0.0f;
  cloud.columnFeather = 1.0f;
  cloud.columnTopShape = 4.0f;
  cloud.columnTopFlatten = 1.0f;
  results[28] = cloudComputeColumn(vec4(1.0f), 0.25f, cloud).topFrac == 1.0f;
  results[29] = cloudComputeColumn(vec4(1.0f), 0.0f, cloud).presence == 0.0f;
  cloud.cellSizeKm = 1.5f;
  cloud.thicknessKm = 6.0f;
  results[30] = cloudUpdraftSpacingKm(cloud) > 4.0f;
  cloud.columnTopFlatten = 0.2f;
  results[31] = cloudUpdraftSpacingKm(cloud) == cloud.cellSizeKm;
  const float variance = 0.5f * (testPlacementVariance(6.0f) + testPlacementVariance(7.0f));
  const float midVariance = testPlacementVariance(6.5f);
  results[32] = midVariance > 0.8f * variance && midVariance < 1.2f * variance;

  cloud.baseAltitudeKm = 1.0f;
  cloud.thicknessKm = 0.5f;
  results[33] = abs(cloudSlabExitDistance(1.375f, 1.0f, cloud, 6371.0f) - 0.125f) < 0.001f;
  results[34] = abs(cloudSlabExitDistance(1.375f, -1.0f, cloud, 6371.0f) - 0.375f) < 0.001f;
  results[35] = abs(cloudShellDistance(1.499f, 1.0f, 1.5f, 6371.0f) - 0.001f) < 1e-6f;
  results[36] = cloudValueErosion(1.0f, 2.0f) == 1.0f && cloudValueErosion(0.5f, 2.0f) == 0.0f;
  results[37] = abs(cloudValueErosion(0.9f, 0.80001f) - cloudValueErosion(0.9f, 0.79999f)) < 1e-4f;
  results[38] = abs(cloudValueErosion(0.75f, 0.5f) - 0.5f) < 1e-6f;
  results[39] = cloudSpanStepKm(0.1f, settings, cloud) == 0.1f;
  settings.maxSamples = 160u;
  settings.cameraDetail = true;
  cloud.columnTopFlatten = 0.5f;
  results[40] = abs(cloudSpanStepKm(0.1f, settings, cloud) - 0.01f) < 1e-6f;

  // Variation must survive a common inversion even when every core below it is full.
  cloud.columnBaseVariation = 0.1f;
  cloud.columnTopVariation = 0.2f;
  cloud.columnTopFlatten = 0.8f;
  const CloudColumn young = cloudComputeColumn(vec4(1.0f, 0.0f, 1.0f, 1.0f), 1.0f, cloud);
  const CloudColumn mature = cloudComputeColumn(vec4(1.0f), 1.0f, cloud);
  results[41] = abs(young.topFrac - 0.676f) < 1e-5f && abs(mature.topFrac - 0.82f) < 1e-5f;
  results[42] = young.baseFrac == mature.baseFrac && young.baseFrac == 0.1f;
  cloud.columnTopVariation = 0.0f;
  results[43] = cloudComputeColumn(vec4(1.0f, 0.0f, 1.0f, 1.0f), 1.0f, cloud).topFrac == mature.topFrac;

  cloud.columnTopShape = 1.0f;
  cloud.columnFeather = 0.065f;
  cloud.columnTopFlatten = 1.0f;
  const CloudColumn shoulder = cloudComputeColumn(vec4(0.75f, 1.0f, 1.0f, 1.0f), 0.4f, cloud);
  results[44] = shoulder.presence == 1.0f && shoulder.topFrac > 0.55f && shoulder.topFrac < 0.8f;
  results[45] = cloudComputeColumn(vec4(0.6f), 0.4f, cloud).presence == 0.0f;
  // Same quantised sample as the offline placement survey.
  results[46] = all(abs(placement * 255.0f - vec3(105.0f, 34.0f, 87.0f)) < 0.51f);

  results[47] = testCloudWorldFrame(0.5f, false);
  results[48] = testCloudWorldFrame(1.0f, false);
  results[49] = testCloudWorldFrame(2.0f, false);
  results[50] = testCloudWorldFrame(0.5f, true);
  results[51] = testCloudWorldFrame(1.0f, true);
  results[52] = testCloudWorldFrame(2.0f, true);

  // The expected heights and distances use double precision spherical geometry.
  const float radiusKm = 6371.0f;
  cloud.cameraPositionKm.y = 0.1f;
  results[53] = abs(cloudRayAltitudeKm(horizontal, 124.0f, cloud, radiusKm) - 1.306584746f) < 1e-5f;
  cloud.cameraPositionKm.y = 0.001f;
  results[54] = abs(cloudRayAltitudeKm(horizontal, 1.0f, cloud, radiusKm) - 0.001078481f) < 1e-6f;
  results[55] = abs(cloudRayAltitudeKm(-up, 0.00075f, cloud, radiusKm) - 0.00025f) < 1e-6f;

  // Cross the same 50 m layer from one metre below and one metre above.
  float entryKm;
  float exitKm;
  cloud.baseAltitudeKm = 1.3f;
  cloud.thicknessKm = 0.05f;
  cloud.cameraPositionKm.y = 1.299f;
  const bool ascending = cloudSlabSpan(up, cloud, radiusKm, 0, entryKm, exitKm);
  results[56] = ascending && abs(entryKm - 0.001f) < 1e-6f && abs(exitKm - 0.051f) < 1e-6f;
  cloud.cameraPositionKm.y = 1.351f;
  const bool descending = cloudSlabSpan(-up, cloud, radiusKm, 0, entryKm, exitKm);
  results[57] = descending && abs(entryKm - 0.001f) < 1e-6f && abs(exitKm - 0.051f) < 1e-6f;
  results[58] = !cloudSlabSpan(-up, cloud, radiusKm, 1, entryKm, exitKm);

  // A tangent at sea level clears the planet. Even a shallow descent enters the ground.
  cloud.baseAltitudeKm = 0.001f;
  cloud.cameraPositionKm.y = 0.0f;
  const bool tangent = cloudSlabSpan(horizontal, cloud, radiusKm, 0, entryKm, exitKm);
  results[59] = tangent && abs(entryKm - 3.569593954f) < 1e-5f && abs(exitKm - 25.492049761f) < 1e-5f;
  const vec3 belowHorizon = normalize(vec3(1.0f, -0.001f, 0.0f));
  results[60] = !cloudSlabSpan(belowHorizon, cloud, radiusKm, 0, entryKm, exitKm);
  cloud.cameraPositionKm.y = 0.0005f;
  results[61] = !cloudSlabSpan(belowHorizon, cloud, radiusKm, 0, entryKm, exitKm);

  const float sunCosine = sin(3.0f * kPi / 180.0f);
  results[62] = abs(cloudShellDistance(0.1f, sunCosine, 1.3f, radiusKm) - 22.192422093f) < 1e-5f;

  // The disc probe and the visible march use the same opacity threshold.
  results[63] = cloudReportedTransmittance(exp(-6.0f), 0.005f) == 0.0f;
  results[64] = cloudReportedTransmittance(1.0f, 0.005f) == 1.0f;
  results[65] = abs(cloudReportedTransmittance(0.505f, 0.01f) - 0.5f) < 1e-6f;

  // A hit still inside the froxel range must not sample the sky LUT.
  cloud.flags = CLOUD_FLAG_SKY_AERIAL_PERSPECTIVE;
  cloud.apStartDistanceKm = 0.05f;
  const CloudAirSegment nearby = cloudSampleSkyAp(vec2(0.5f), 0.025f, cloud);
  results[66] = all(nearby.inScatter == vec3(0.0f)) && all(nearby.transmittance == vec3(1.0f));

  // Only isolated, optically thick lobes should lose lateral light.
  const float thickDeck = 1.0f - 2.25f * exp(-5.0f);
  results[67] = abs(cloudFarDiffuseWeight(5.0f, 0.0f, 1.0f) - thickDeck) < 1e-6f;
  results[68] = abs(cloudFarDiffuseWeight(0.75f, 1.0f, 1.0f) - (1.0f - 1.1875f * exp(-0.75f))) < 1e-6f;
  results[69] = abs(cloudFarDiffuseWeight(5.0f, 1.0f, -1.0f) - thickDeck) < 1e-6f;
  results[70] = abs(cloudFarDiffuseWeight(5.0f, 1.0f, 0.0f) - 0.5f * thickDeck) < 1e-6f;
  results[71] = cloudFarDiffuseWeight(5.0f, 1.0f, 1.0f) == 0.0f;

  CloudArgs weather = (CloudArgs)0;
  weather.tileKm = 12.0f;
  weather.cloudType = 0.5f;
  weather.coverage = 0.5f;
  weather.typeSpread = 0.6f;
  weather.coverageSpread = 0.75f;
  weather.typeSpreadFrequency = 0.5f;
  weather.coverageSpreadFrequency = 0.125f;
  weather.weatherSeed = seed;
  const vec2 pointKm = vec2(-4.75f, 2.125f);
  const vec2 controls = cloudControls(pointKm, weather);
  const vec2 field = testHexField(pointKm, weather);
  weather.weatherSeed = seed - 1u;
  results[72] = all(abs(controls - cloudControls(pointKm, weather)) > 0.01f);
  results[73] = any(abs(field - testHexField(pointKm, weather)) > 0.01f);
  weather.weatherSeed = seed;
  results[74] = all(controls == cloudControls(pointKm, weather)) && all(field == testHexField(pointKm, weather));
  results[75] = testCoverageGradient(weather);
  weather.windOffsetKm = vec2(-1.25f, 7.5f);
  const vec2 advected = pointKm + weather.windOffsetKm;
  results[76] = all(controls == cloudControls(advected, weather))
             && all(field == testHexField(cloudFieldXz(advected, weather), weather));

  // From the centre of a 9.6 km equilateral triangle, all vertices
  // contribute equally and a 625 m step stays inside the same triangle.
  const vec2 centreKm = vec2(4.8f, 2.7712813f);
  const CloudHexTile a = cloudComputeHexTile(centreKm, weather);
  const CloudHexTile b = cloudComputeHexTile(centreKm + vec2(0.375f, -0.5f), weather);
  results[77] = all(abs(vec3(a.w1, a.w2, a.w3) - 1.0f / 3.0f) < 1e-5f)
             && abs(a.boundaryKm - centreKm.y) < 1e-5f && abs(b.w1 + b.w2 + b.w3 - 1.0f) < 1e-6f;
  const vec3 distances = vec3(length(frac(b.uv1 - a.uv1 + 0.5f) - 0.5f),
                              length(frac(b.uv2 - a.uv2 + 0.5f) - 0.5f),
                              length(frac(b.uv3 - a.uv3 + 0.5f) - 0.5f));
  // The rotated coordinates may shorten (wider cells), never lengthen a step.
  const vec3 ratios = distances * (weather.tileKm / 0.625f);
  results[78] = all(ratios >= 0.7071f) && all(ratios <= 1.00001f);

  const vec2 epsilonKm = vec2(0.0001f, 0.0f);
  results[79] = testHexContinuity(vec2(12.0f, 2.0f), epsilonKm, weather)
             && testHexContinuity(vec2(-3.0f, -12.0f), epsilonKm.yx, weather);
  results[80] = testHexContinuity(vec2(4.8f, 0.0f), epsilonKm.yx, weather)
             && testHexContinuity(vec2(7.2f, 4.156922f), epsilonKm, weather);

  // A map that disables live variation keeps its original tile transforms.
  weather.coverageSpread = 0.0f;
  const vec2 fixedTiles = testHexField(pointKm, weather);
  weather.weatherSeed = 0u;
  results[81] = all(fixedTiles == testHexField(pointKm, weather));
  weather.coverageSpread = 1e-5f;
  results[82] = all(abs(fixedTiles - testHexField(pointKm, weather)) < 1e-4f);
  results[83] = cloudFarDiffuseWeight(0.0f, 1.0f, 0.5f) == 0.0f;
  results[84] = any(abs(ratios - ratios.yzx) > 0.01f);
  weather.coverageSpread = 0.0f;
  const CloudHexTile fixedA = cloudComputeHexTile(centreKm, weather);
  const CloudHexTile fixedB = cloudComputeHexTile(centreKm + vec2(0.375f, -0.5f), weather);
  const vec3 fixedDistances = vec3(length(frac(fixedB.uv1 - fixedA.uv1 + 0.5f) - 0.5f),
                                   length(frac(fixedB.uv2 - fixedA.uv2 + 0.5f) - 0.5f),
                                   length(frac(fixedB.uv3 - fixedA.uv3 + 0.5f) - 0.5f));
  results[85] = all(abs(fixedDistances * weather.tileKm - 0.625f) < 1e-5f);

  results[86] = cloudUpdraftFalloff(0.0f) == 1.0f && cloudUpdraftFalloff(0.001f) > 0.99999f
             && abs(cloudUpdraftFalloff(0.18f) - 0.865f) < 1e-6f;
  results[87] = abs(cloudUpdraftFalloff(0.359f) - 0.641f) < 5e-6f
             && abs(cloudUpdraftFalloff(0.361f) - 0.639f) < 1e-6f
             && cloudUpdraftFalloff(1.0f) == 0.0f && cloudUpdraftFalloff(1.1f) == 0.0f;
  const vec3 dome = cloudPlacement(vec2(0.140625f, 0.109375f), cells, seed);
  results[88] = all(abs(dome * 255.0f - vec3(247.0f, 222.0f, 127.0f)) < 0.51f);

  // A broad feather isolates the rounded shoulder. Presence reaches one at
  // placement 0.75, where growth is 0.9 and its slope is half the rising slope.
  CloudArgs profile = (CloudArgs)0;
  profile.columnFeather = 0.375f;
  profile.columnTopShape = 1.0f;
  profile.columnTopFlatten = 1.0f;
  const float delta = 1.0f / 1024.0f;
  const CloudColumn knee = cloudComputeColumn(vec4(0.75f), 0.625f, profile);
  const CloudColumn left = cloudComputeColumn(vec4(0.75f - delta), 0.625f, profile);
  const CloudColumn right = cloudComputeColumn(vec4(0.75f + delta), 0.625f, profile);
  results[89] = knee.presence == 1.0f && abs(knee.topFrac - 0.9f) < 1e-6f;
  results[90] = abs((knee.topFrac - left.topFrac) / delta - 4.0f / 3.0f) < 0.01f
             && abs((right.topFrac - knee.topFrac) / delta - 4.0f / 3.0f) < 0.01f;
  const CloudColumn waterline = cloudComputeColumn(vec4(0.375f), 0.625f, profile);
  results[91] = waterline.presence == 0.0f && waterline.topFrac == waterline.baseFrac
             && cloudComputeColumn(vec4(0.375f + delta), 0.625f, profile).topFrac > 0.0f;
  results[92] = cloudComputeColumn(vec4(1.0f), 0.4375f, profile).topFrac == 1.0f
             && cloudComputeColumn(vec4(1.0f), 0.25f, profile).topFrac == 1.0f;

  // Neighbours block only the excess depth in the relevant hemisphere.
  const vec2 slab = vec2(0.25f, 0.5f);
  results[93] = all(cloudAmbientBlockage(slab, slab, 8.0f) == vec2(0.0f))
             && all(cloudAmbientBlockage(slab, vec2(0.0f), 8.0f) == vec2(0.0f));
  results[94] = all(cloudAmbientBlockage(slab, vec2(5.0f), 0.0f) == vec2(0.0f));
  const vec2 wall = cloudAmbientBlockage(slab, vec2(0.125f, 1.0f), 8.0f);
  results[95] = wall.x == 0.0f && wall.y > 0.0f && wall.y < 0.5f
             && all(cloudAmbientBlockage(slab.yx, vec2(1.0f, 0.125f), 8.0f) == wall.yx);
  // A 500 m stencil must be out of use before a lookup can wrap to the
  // opposite side of either lighting grid.
  results[96] = cloudAmbientWindowWeight(0.5f, kCloudNearWindowBandKm, 0.5f) == 0.0f
             && cloudAmbientWindowWeight(0.125f, kCloudFarWindowBandKm, 0.5f) == 0.0f;
  results[97] = cloudAmbientWindowWeight(1.0f, kCloudNearWindowBandKm, 0.5f) == 1.0f
             && cloudAmbientWindowWeight(0.75f, kCloudNearWindowBandKm, 0.5f) == 0.5f;

  const vec3 mixed = cloudPlacement(uv, cells, seed, 0.8f);
  results[98] = all(mixed == cloudPlacement(uv, cells, seed, 0.8f))
             && all(placement == cloudPlacement(uv, cells, seed, 0.0f));
  results[99] = all(abs(mixed - cloudPlacement(uv + vec2(1.0f, 0.0f), cells, seed, 0.8f)) < 1e-5f)
             && all(abs(mixed - cloudPlacement(uv - vec2(0.0f, 1.0f), cells, seed, 0.8f)) < 1e-5f);
  results[100] = testMixedUpdrafts(cells, seed);

  // A 500 m upper deck separated from the default cumulus field by 700 m.
  CloudArgs layers = (CloudArgs)0;
  layers.enabled = true;
  layers.weatherSeed = seed;
  layers.baseAltitudeKm = 1.3f;
  layers.thicknessKm = 2.5f;
  layers.extinctionKm = 10.0f;
  layers.coverage = 0.5f;
  layers.upperBaseKm = 4.5f;
  layers.upperOpticalDepth = 2.0f;
  layers.upperForwardPeak = 0.5f;
  layers.maxMarchKm = 160.0f;
  layers.cameraPositionKm.y = 0.1f;
  atmosphere.planetRadius = radiusKm;
  results[101] = !cloudUpperSpan(up, layers, radiusKm, 0, entryKm, exitKm)
              && cloudUpperBeam(layers.cameraPositionKm, up, layers, radiusKm, true) == 1.0f;
  layers.upperCoverage = 0.5f;
  const bool fromBelow = cloudUpperSpan(up, layers, radiusKm, 0, entryKm, exitKm);
  results[102] = fromBelow && abs(entryKm - 4.4f) < 1e-5f && abs(exitKm - 4.9f) < 1e-5f;
  layers.cameraPositionKm.y = 4.0f;
  results[103] = !cloudRayEntersLayer(up, 0.49f, layers, atmosphere)
              && cloudRayEntersLayer(up, 0.51f, layers, atmosphere);
  layers.cameraPositionKm.y = 4.75f;
  const bool fromInside = cloudUpperSpan(up, layers, radiusKm, 0, entryKm, exitKm);
  results[104] = fromInside && entryKm == 0.0f && abs(exitKm - 0.25f) < 1e-5f;
  layers.cameraPositionKm.y = 6.0f;
  const bool fromAbove = cloudUpperSpan(-up, layers, radiusKm, 0, entryKm, exitKm);
  results[105] = fromAbove && abs(entryKm - 1.0f) < 1e-5f && abs(exitKm - 1.5f) < 1e-5f
              && cloudRayEntersLayer(-up, 1.25f, layers, atmosphere);
  results[106] = !cloudUpperSpan(-up, layers, radiusKm, 1, entryKm, exitKm);

  // An exact translation in binary floats isolates the pattern's drift from interpolation.
  layers.cameraPositionKm.y = 0.1f;
  CloudArgs moving = layers;
  moving.windOffsetKm = vec2(10.0f, -5.0f);
  const vec2 upperWind = cloudUpperWind(moving.windOffsetKm);
  results[107] = all(abs(upperWind - vec2(18.5f, -0.5f)) < 1e-5f);
  CloudArgs reseeded = layers;
  reseeded.weatherSeed = seed - 1u;
  bool stable = true;
  bool changedSeed = false;
  bool differentWind = false;
  float strongestCover = -1e9f;
  vec3 underDeck = layers.cameraPositionKm;
  for (uint j = 0u; j < 64u; ++j)
  {
    const vec2 p = (vec2(float(j % 8u), float(j / 8u)) - 3.5f) * 2.5f;
    const float cover = cloudUpperCover(p, layers);
    stable = stable && abs(cover - cloudUpperCover(p + upperWind, moving)) < 1e-5f;
    differentWind = differentWind || abs(cover - cloudUpperCover(p + moving.windOffsetKm, moving)) > 0.01f;
    changedSeed = changedSeed || abs(cover - cloudUpperCover(p, reseeded)) > 0.01f;
    if (cover > strongestCover)
    {
      strongestCover = cover;
      underDeck.xz = p;
    }
  }
  results[108] = stable && differentWind && changedSeed;

  // For vertical sunlight the path through the deck is exactly one column.
  const float upperTau = layers.upperOpticalDepth * cloudUpperColumnFraction(strongestCover);
  const float direct = cloudUpperBeam(underDeck, up, layers, radiusKm, true);
  const float scattered = cloudUpperBeam(underDeck, up, layers, radiusKm, false);
  results[109] = upperTau > 0.1f && abs(direct - exp(-upperTau)) < 1e-5f;
  results[110] = scattered > direct && abs(scattered - exp(-(1.0f - layers.upperForwardPeak) * upperTau)) < 1e-5f;
  results[111] = cloudUpperBeam(vec3(underDeck.x, 6.0f, underDeck.z), up, layers, radiusKm, true) == 1.0f;
  layers.maxMarchKm = 4.0f;
  results[112] = cloudUpperBeam(underDeck, up, layers, radiusKm, true) == 1.0f;
  const vec3 inDeck = vec3(underDeck.x, 4.75f, underDeck.z);
  results[113] = abs(cloudUpperBeam(inDeck, up, layers, radiusKm, true) - exp(-0.5f * upperTau)) < 1e-5f;
  // The deck centre lies halfway through the fade over the last quarter of the range.
  layers.maxMarchKm = (4.75f - underDeck.y) / 0.875f;
  results[114] = abs(cloudUpperBeam(underDeck, up, layers, radiusKm, true) - exp(-0.5f * upperTau)) < 1e-5f;

  results[115] = testUpperProfileBounds();
  const vec4 neutral = vec4(0.0f);
  vec2 lowBounds;
  vec2 highBounds;
  cloudUpperProfile(0.5f, 0.5f, -0.2f, neutral, neutral, lowBounds);
  cloudUpperProfile(0.5f, 0.5f, 0.2f, neutral, neutral, highBounds);
  const float probe = (lowBounds.y + highBounds.y) * 0.5f;
  vec2 bounds;
  const float trough = cloudUpperProfile(probe, 0.5f, -0.2f, neutral, neutral, bounds);
  const float crest = cloudUpperProfile(probe, 0.5f, 0.2f, neutral, neutral, bounds);
  results[116] = trough == 0.0f && crest > 0.0f;
  results[117] = highBounds.y - lowBounds.y > abs(highBounds.x - lowBounds.x);

  layers.cameraPositionKm.y = 0.1f;
  results[118] = testLayerOrder(up, layers, radiusKm) == 12;
  layers.cameraPositionKm.y = 4.0f;
  results[119] = testLayerOrder(up, layers, radiusKm) == 2 && testLayerOrder(-up, layers, radiusKm) == 1;
  layers.cameraPositionKm.y = layers.upperBaseKm;
  results[120] = testLayerOrder(testGrazingDirection(layers, radiusKm), layers, radiusKm) == 112;
  layers.cameraPositionKm.y = 4.75f;
  results[121] = testLayerOrder(up, layers, radiusKm) == 2 && testLayerOrder(-up, layers, radiusKm) == 21;
  layers.cameraPositionKm.y = 6.0f;
  results[122] = testLayerOrder(up, layers, radiusKm) == 0 && testLayerOrder(-up, layers, radiusKm) == 21;
  const vec3 limb = testGrazingDirection(layers, radiusKm);
  results[123] = testLayerOrder(limb, layers, radiusKm) == 2112;
  layers.upperCoverage = 0.0f;
  results[124] = cloudFirstPiece(limb, layers) == 0 && cloudPieceEnd(layers) == 2
              && testLayerOrder(limb, layers, radiusKm) == 11;
  layers.upperCoverage = 0.5f;
  layers.cameraPositionKm.y = 2.0f;
  results[125] = testLayerOrder(up, layers, radiusKm) == 12 && testLayerOrder(-up, layers, radiusKm) == 1;

  results[126] = testSaturatedColumn();
  results[127] = testUpperColumnGrowth();
  results[128] = cloudDiffuseTransmission(0.0f) == 1.0f
              && abs(cloudDiffuseTransmission(4.0f / 3.0f) - 0.5f) < 1e-6f;
  results[129] = testDiffuseAttenuation();
  results[130] = all(cloudLayerReturn(vec4(0.0f, 0.0f, 0.0f, 0.6f)) == vec2(0.0f));
  results[131] = all(cloudLayerReturn(vec4(0.5f, 0.5f, 0.5f, 0.0f)) == vec2(0.5f));
  results[132] = testLayerReflections();
  const float thin = 1.0f - cloudDiffuseTransmission(0.001f);
  const vec2 thinReturn = cloudLayerReturn(vec4(thin * 0.4f, thin * 0.6f, thin, 0.4f));
  results[133] = all(abs(thinReturn - 0.00075f * vec2(0.4f, 0.6f)) < 1e-6f);
  results[134] = all(cloudLayerReturn(vec4(0.0f, 0.0f, 1.0f, 1.0f)) == vec2(0.0f));

  layers.farGridExtentKm = 96.0f;
  const float spacing = cloudReturnTexelKm(layers);
  layers.gridOriginKm.xy = spacing * vec2(0.49f, -0.49f);
  const vec2 returnOrigin = cloudReturnOriginKm(layers);
  results[135] = spacing > 0.0f && all(abs(returnOrigin) < 1e-6f);
  layers.gridOriginKm.xy = spacing * vec2(0.51f, -0.51f);
  results[136] = all(abs(cloudReturnOriginKm(layers) - returnOrigin - vec2(spacing, -spacing)) < 1e-6f);
  const float border = 0.5f * (16 - CLOUD_RETURN_TILE_SIZE);
  const float reach = spacing * (0.5f * CLOUD_RETURN_MAP_SIZE + border + 1.0f);
  results[137] = reach + 0.25f * layers.farGridExtentKm < 0.5f * layers.farGridExtentKm - kCloudFarWindowBandKm;

  // The sun crosses a 75 m layer along a 125 m chord even though its
  // largest direction component points along the 250 m horizontal axis.
  const vec3 cellKm = vec3(0.25f, 0.075f, 0.25f);
  results[138] = abs(cloudCellChordKm(up, cellKm) - 0.075f) < 1e-6f
              && abs(cloudCellChordKm(-horizontal, cellKm) - 0.25f) < 1e-6f;
  const float chordKm = cloudCellChordKm(vec3(-0.8f, 0.6f, 0.0f), cellKm);
  results[139] = abs(chordKm - 0.125f) < 1e-6f
              && abs(cloudCellChordKm(vec3(0.6f, 0.0f, -0.8f), cellKm) - 0.3125f) < 1e-6f;

  // The beam enters at optical depth 0.3. Three successive layers add
  // 0.3, 0.6 and 1.2. Their integrated deposits must equal the lost beam.
  const float deposited = chordKm * (
      cloudBeamDeposit(0.0375f, 0.2f, chordKm, 12.0f)
    + cloudBeamDeposit(0.075f, 0.4f, chordKm, 12.0f)
    + cloudBeamDeposit(0.15f, 0.8f, chordKm, 12.0f));
  results[140] = abs(deposited - (exp(-0.3f) - exp(-2.4f))) < 1e-6f;
  results[141] = abs(chordKm * cloudBeamDeposit(0.0f, 0.5f, chordKm, 16.0f) - (1.0f - exp(-1.0f))) < 1e-6f;
  results[142] = cloudBeamDeposit(0.1f, 0.0f, chordKm, 12.0f) == 0.0f
              && cloudBeamDeposit(0.1f, 0.5f, chordKm, 0.0f) == 0.0f;

  const vec2 thinUp = cloudAmbientWeights(0.8f, 0.5f, 0.0f, 0.0f);
  const vec2 thinDown = cloudAmbientWeights(-0.8f, 0.5f, 0.0f, 0.0f);
  results[143] = all(abs(thinUp - vec2(0.8f, 0.2f)) < 1e-6f) && all(abs(thinDown - thinUp.yx) < 1e-6f);
  results[144] = all(cloudAmbientWeights(1.0f, 0.9f, 0.0f, 0.0f) == vec2(1.0f, 0.0f))
              && all(cloudAmbientWeights(-1.0f, 0.9f, 0.0f, 0.0f) == vec2(0.0f, 1.0f));
  const vec2 atTop = cloudAmbientWeights(0.0f, 0.5f, 0.0f, 4.0f);
  const vec2 atBase = cloudAmbientWeights(0.0f, 0.5f, 4.0f, 0.0f);
  results[145] = all(abs(atTop - vec2(0.875f, 0.125f)) < 1e-6f) && all(abs(atBase - atTop.yx) < 1e-6f);
  const vec2 below = cloudAmbientWeights(0.65f, 0.5f, 8.0f, 0.25f);
  const vec2 above = cloudAmbientWeights(-0.65f, 0.5f, 0.25f, 8.0f);
  results[146] = abs(below.x + below.y - 1.0f) < 1e-6f && all(abs(above - below.yx) < 1e-6f);
  // At the top of a thick column the light reflected from below is diffuse.
  // Only the incident part should retain its angular dependence.
  const vec4 forward = cloudAmbientTerms(1.0f, 0.9f, vec2(0.0f, 3.0f));
  const vec4 backward = cloudAmbientTerms(-1.0f, 0.9f, vec2(0.0f, 3.0f));
  results[147] = all(forward == vec4(0.25f, 0.0f, 0.75f, 0.0f))
              && all(backward == vec4(0.0f, 0.25f, 0.75f, 0.0f));
  results[148] = cloudSunRefinementKm(0.125f, 0.25f, 1.0f) == 0.0f
              && cloudSunRefinementKm(0.125f, 0.5f, 0.0f) == 0.0f
              && cloudSunRefinementKm(0.125f, 0.3125f, 1.0f) == 0.0625f
              && cloudSunRefinementKm(0.125f, 0.375f, 1.0f) == 0.125f;
  CloudArgs pinned = (CloudArgs)0;
  pinned.nvdfNominalCoverage = 0.5f;
  pinned.upperCoverage = 0.5f;
  pinned.extinctionKm = 10.0f;
  results[149] = cloudPrimaryEmpty(pinned);
  pinned.coverageSpread = 0.5f;
  results[150] = !cloudPrimaryEmpty(pinned);
  pinned.extinctionKm = 0.0f;
  results[151] = cloudPrimaryEmpty(pinned);

  // A surface in the gap hides the upper deck even when a pinned body field remains below it.
  layers.cameraPositionKm.y = 0.1f;
  layers.nvdfNominalCoverage = layers.coverage;
  layers.coverage = 0.0f;
  results[152] = !cloudRayEntersLayer(up, 4.0f, layers, atmosphere)
              && cloudRayEntersLayer(up, 4.7f, layers, atmosphere);
  results[153] = testLayerOrder(up, layers, radiusKm) == 2;
  layers.cameraPositionKm.y = 6.0f;
  results[154] = testLayerOrder(limb, layers, radiusKm) == 22;
  results[155] = cloudInPrimaryLayer(2.0f, layers) && !cloudInPrimaryLayer(4.0f, layers)
              && !cloudInPrimaryLayer(4.75f, layers);

  // Aim the high sun at the dense column used by the vertical beam test.
  layers.maxMarchKm = 160.0f;
  const float sunRadius = 0.5f * 0.545f * kPi / 180.0f;
  const vec3 highSun = vec3(0.6f, 0.8f, 0.0f);
  const float middleKm = layers.upperBaseKm + 0.5f * kCloudUpperDepthKm;
  const float distanceKm = cloudShellDistance(underDeck.y, highSun.y, middleKm, radiusKm);
  const float highMu = ((radiusKm + underDeck.y) * highSun.y + distanceKm) / (radiusKm + middleKm);
  const vec3 receiver = underDeck - vec3(highSun.x * distanceKm, 0.0f, 0.0f);
  const vec2 highDepths = cloudUpperDepths(receiver, highSun, layers, radiusKm, sunRadius);
  results[156] = highDepths.x > 0.0f && highDepths.x == highDepths.y && abs(highDepths.x - upperTau / highMu) < 1e-5f;

  layers.upperCoverage = 0.38f;
  layers.upperOpticalDepth = 4.7f;
  const uint kSeeds = 256u;
  const float elevation = 3.0f * kPi / 180.0f;
  const vec3 lowSun = vec3(cos(elevation), sin(elevation), 0.0f);
  const vec3 p = vec3(0.0f, 1.75f, 0.0f);
  float error = 0.0f;
  float bias = 0.0f;
  float variation = 0.0f;
  float discDifference = 0.0f;
  bool singleRay = true;
  for (uint i = 0u; i < kSeeds; ++i)
  {
    layers.weatherSeed = i;
    const float expected = testUpperTransmission(p, elevation, sunRadius, layers, radiusKm);
    const float beam = cloudUpperBeam(p, lowSun, layers, radiusKm, false, sunRadius);
    error += abs(beam - expected);
    bias += beam - expected;
    variation += abs(beam - cloudUpperBeam(p + vec3(0.0f, 0.01f, 0.0f), lowSun, layers, radiusKm, false, sunRadius));
    discDifference += abs(beam - cloudUpperBeam(p, lowSun, layers, radiusKm, false));
    singleRay = singleRay && cloudUpperBeam(p, lowSun, layers, radiusKm, true, sunRadius)
                           == cloudUpperBeam(p, lowSun, layers, radiusKm, true);
  }
  results[157] = error / float(kSeeds) < 0.14f && abs(bias / float(kSeeds)) < 0.06f;
  results[158] = variation / float(kSeeds) < 0.03f;
  results[159] = discDifference / float(kSeeds) > 0.001f;
  results[160] = singleRay;
  results[161] = abs(cloudMeanTransmission(vec2(0.0f, 20.0f)) - 0.5f) < 1e-5f;

  // The clear half passes its beam and contributes no diffuse light.
  const float ground = cloudGroundSunTransmission(vec2(1.0f, 0.25f), vec2(0.0f, 4.0f), 0.5f);
  results[162] = abs(ground - 0.5f * (1.0f + 0.25f + 0.75f * 0.5f * cloudDiffuseTransmission(4.0f))) < 1e-5f;

  // A high tower still sees the deck when the sun dips below the horizontal.
  layers.upperCoverage = 1.0f;
  const vec3 tower = vec3(0.0f, 3.75f, 0.0f);
  const vec3 horizon = vec3(1.0f, 0.0f, 0.0f);
  const vec3 justBelow = normalize(vec3(1.0f, -0.0002f, 0.0f));
  results[163] = cloudUpperBeam(tower, horizon, layers, radiusKm, false, sunRadius) < 0.1f
              && cloudUpperBeam(tower, justBelow, layers, radiusKm, false, sunRadius) < 0.1f;

  layers.maxMarchKm = cloudShellDistance(tower.y, horizon.y, middleKm, radiusKm);
  const vec2 atLimit = cloudUpperDepths(tower, horizon, layers, radiusKm, sunRadius);
  results[164] = atLimit.x > 0.0f && atLimit.y == 0.0f;

  layers.maxMarchKm = 1000.0f;
  const vec3 belowLimb = normalize(vec3(1.0f, -0.05f, 0.0f));
  results[165] = all(cloudUpperDepths(tower, belowLimb, layers, radiusKm, sunRadius) == vec2(0.0f));

  // When no light gets through the air to the eye, a cloud beyond it must
  // disappear into that same air at every coverage, including its last pixel.
  const vec3 litAir = vec3(0.7f, 0.5f, 0.4f);
  const vec3 blocked = vec3(0.8f, 0.3f, 0.1f);
  const vec3 clearSky = litAir + blocked;
  const vec3 skyBehind = clearSky * (1.0f - cloudSkyShadowFraction(clearSky, litAir, blocked));
  bool continuous = true;
  for (int i = 0; i <= 8; ++i)
  {
    const float transmission = float(i) / 8.0f;
    const vec4 layer = vec4(litAir * (1.0f - transmission), transmission);
    continuous = continuous && all(abs(cloudCompositeOverSky(layer, skyBehind) - litAir) < vec3(1e-6f));
  }
  results[166] = continuous;
  const vec3 beyond = vec3(0.25f, 0.5f, 0.75f);
  const vec3 loss = cloudSkyShadowFraction(clearSky + beyond, litAir, blocked);
  results[167] = all(abs((clearSky + beyond) * (1.0f - loss) - (litAir + beyond)) < vec3(1e-6f));
  results[168] = all(cloudSkyShadowFraction(vec3(0.0f), vec3(0.0f), vec3(0.0f)) == vec3(0.0f))
              && all(cloudSkyShadowFraction(clearSky, clearSky, vec3(0.0f)) == vec3(0.0f));
  const vec3 dimLoss = cloudSkyShadowFraction(0.5f * clearSky, litAir, blocked);
  results[169] = all(abs(dimLoss - blocked / clearSky) < vec3(1e-6f));
  const vec2 limbUv = cloudSkyShadowUv(vec2(0.75f, 0.5f), -0.01f);
  results[170] = limbUv.x == 0.75f && abs(limbUv.y - skyViewLutElevationToV(asin(-0.01f))) < 1e-6f;
  const float halfTexel = 0.5f / float(CLOUD_SKY_AP_LUT_HEIGHT);
  results[171] = cloudSkyShadowUv(vec2(0.0f), -0.01f).y == halfTexel
              && cloudSkyShadowUv(vec2(1.0f), -0.01f).y == 1.0f - halfTexel;

  layers.enabled = 1u;
  layers.shadowStrength = 1.0f;
  layers.flags = CLOUD_FLAG_FOG_SHADOWS;
  bool valid = !cloudSkyShadowsEnabled(layers);
  layers.flags = CLOUD_FLAG_SKY_AERIAL_PERSPECTIVE;
  valid = valid && !cloudSkyShadowsEnabled(layers);
  layers.flags |= CLOUD_FLAG_FOG_SHADOWS;
  valid = valid && cloudSkyShadowsEnabled(layers);
  layers.shadowStrength = 0.0f;
  results[172] = valid && !cloudSkyShadowsEnabled(layers);

  // A sun path can approach the eye and recede again within one crossing.
  CloudArgs sunGrid = (CloudArgs)0;
  sunGrid.cameraPositionKm.xz = origin;
  sunGrid.horizonBiasStartKm = length(nearLimit - origin);
  sunGrid.horizonBiasEndKm = length(farLimit - origin);
  sunGrid.horizonBiasShiftKm = 1.0f;
  sunGrid.horizonBias = 1.0f;
  const vec2 oppositeLimit = origin - (nearLimit - origin);
  const bool faded = cloudSunPathFullyFaded(oppositeLimit, nearLimit, sunGrid);
  sunGrid.debugView = DEBUG_VIEW_CLOUD_SAMPLE_COUNT;
  results[173] = faded && cloudSunPathFullyFaded(oppositeLimit, nearLimit, sunGrid);
  sunGrid.debugView = DEBUG_VIEW_DISABLED;
  results[174] = !cloudSunPathFullyFaded(middle, nearLimit, sunGrid)
              && !cloudSunPathFullyFaded(nearLimit, middle, sunGrid);
  sunGrid.horizonBias = -1.0f;
  results[175] = !cloudSunPathFullyFaded(origin - (outer - origin), outer, sunGrid);
  sunGrid.horizonBias = 0.99f;
  results[176] = !cloudSunPathFullyFaded(origin, nearLimit, sunGrid);
  sunGrid.horizonBias = 1.0f;
  sunGrid.horizonBiasShiftKm = 0.0f;
  results[177] = !cloudSunPathFullyFaded(origin, nearLimit, sunGrid);

  CloudArgs singleLayer = (CloudArgs)0;
  singleLayer.weatherSeed = 33u;
  singleLayer.coverage = 0.45f;
  singleLayer.typeSpread = 0.54f;
  results[178] = cloudHasUniformLayer(singleLayer);
  singleLayer.coverageSpread = 1e-6f;
  results[179] = !cloudHasUniformLayer(singleLayer);
  singleLayer.coverageSpread = 0.0f;
  singleLayer.upperCoverage = 1e-6f;
  results[180] = !cloudHasUniformLayer(singleLayer);

  // These adjacent R8 values straddle the transition from a full march to the dome blend.
  const float sharp = calcRoughness(25.0f / 255.0f);
  const float glossy = calcRoughness(26.0f / 255.0f);
  const vec3 forwardRay = vec3(0.0f, 0.0f, 1.0f);
  const vec3 nearbyRay = normalize(vec3(0.02f, 0.0f, 1.0f));
  const float shareCosine = cos(radians(4.0f));
  uint leader = kCloudGlossyNoLeader;
  vec3 leaderDirection = vec3(0.0f);
  results[181] = cloudGlossyReflectionWeight(sharp) == 1.0f && cloudGlossyReflectionWeight(glossy) < 1.0f
              && cloudGlossyReflectionWeight(kCloudGlossyDomeRoughness) == 0.0f;
  const bool sharpFirst = cloudGlossyFollowsLeader(0u, sharp, forwardRay, shareCosine, leader, leaderDirection);
  results[182] = !sharpFirst && leader == kCloudGlossyNoLeader;
  const bool glossyFirst = cloudGlossyFollowsLeader(1u, glossy, nearbyRay, shareCosine, leader, leaderDirection);
  results[183] = !glossyFirst && leader == 1u && all(leaderDirection == nearbyRay);
  results[184] = !cloudGlossyFollowsLeader(2u, calcRoughness(0.0f), nearbyRay, -1.0f, leader, leaderDirection);
  results[185] = cloudGlossyFollowsLeader(3u, glossy, forwardRay, shareCosine, leader, leaderDirection);
  results[186] = !cloudGlossyFollowsLeader(3u, glossy, -nearbyRay, shareCosine, leader, leaderDirection);
  results[187] = !cloudGlossyFollowsLeader(3u, glossy, nearbyRay, 2.0f, leader, leaderDirection);

  // Eroding half the profile brings a point 360 m inside the body to within 10 m of the rim.
  const float coreDepth = cloudInteriorDepthKm(-0.36f, 0.0f, 0.7f);
  const float rimDepth = cloudInteriorDepthKm(-0.36f, 0.5f, 0.7f);
  results[188] = abs(coreDepth - 0.36f) < 1e-6f && abs(rimDepth - 0.01f) < 1e-6f;
  results[189] = cloudInteriorDepthKm(-0.1f, 0.5f, 0.7f) == 0.0f;
  results[190] = abs(cloudInteriorDepthKm(-1.0f, 1.5f, 0.7f) - 0.3f) < 1e-6f;

  CloudArgs fine = (CloudArgs)0;
  fine.shadowTapRangeKm = 0.25f;
  fine.adiabaticMax = 2.0f;
  fine.shadowExtinctionKm = 0.15f;
  results[191] = cloudFineShadowTaps(fine) == 0u;
  fine.shadowTaps = 3u;
  results[192] = cloudFineShadowTaps(fine) == 1u;
  fine.shadowExtinctionKm *= 2.0f;
  results[193] = cloudFineShadowTaps(fine) == 2u;
  fine.adiabaticMax *= 2.0f;
  results[194] = cloudFineShadowTaps(fine) == 3u;
  fine.shadowTapRangeKm *= 2.0f;
  results[195] = cloudFineShadowTaps(fine) == 3u;
  fine.shadowTaps = 1u;
  results[196] = cloudFineShadowTaps(fine) == 1u;

  results[197] = abs(cloudShadowSpacingKm(2.0f) - 0.1f) < 1e-6f && cloudShadowSpacingKm(12.0f) == 0.3f;
  results[198] = abs(40.0f / cloudShadowSpacingKm(40.0f) - 96.0f) < 1e-4f;

  // Compare the projected radius with the displacement of two rays on either side of the sun.
  const float lowAngle = radians(4.0f);
  const float smallAngle = 1e-4f;
  const float upperAngle = lowAngle + smallAngle;
  const float lowerAngle = lowAngle - smallAngle;
  const float nearEdge = cloudShellDistance(0.0f, sin(upperAngle), 1.3f, radiusKm) * cos(upperAngle);
  const float farEdge = cloudShellDistance(0.0f, sin(lowerAngle), 1.3f, radiusKm) * cos(lowerAngle);
  const vec2 radii = cloudShadowRadiiKm(0.0f, 1.3f, sin(lowAngle), radiusKm, smallAngle, 1.0f);
  results[199] = abs(radii.x - 0.5f * (farEdge - nearEdge)) < 1e-5f;
  results[200] = abs(radii.y - smallAngle * cloudShellDistance(0.0f, sin(lowAngle), 1.3f, radiusKm)) < 1e-6f;
  const vec2 flattened = cloudShadowRadiiKm(0.0f, 1.3f, sin(lowAngle), radiusKm, smallAngle, 0.8f);
  results[201] = all(abs(flattened - radii * vec2(0.8f, 1.0f)) < 1e-6f);
  results[202] = all(abs(cloudShadowRadiiKm(0.0f, 1.3f, 1.0f, radiusKm, sunRadius, 1.0f) - 1.3f * sunRadius) < 1e-6f);
  results[203] = all(cloudShadowRadiiKm(1.3f, 1.3f, sunCosine, radiusKm, sunRadius, 1.0f) == vec2(0.0f))
              && all(cloudShadowRadiiKm(0.0f, 1.3f, sunCosine, radiusKm, 0.0f, 1.0f) == vec2(0.0f));

  const vec4 occlusion = vec4(1.0f, 0.75f, 0.25f, 0.5f);
  results[204] = cloudShadowOcclusion(occlusion, 0.0f, 2.0f, true) == occlusion.x;
  results[205] = cloudShadowOcclusion(occlusion, 2.0f, 2.0f, false) == occlusion.y
              && cloudShadowOcclusion(occlusion, 1.0f, 2.0f, false) == occlusion.z
              && cloudShadowOcclusion(occlusion, 0.0f, 2.0f, false) == occlusion.w;
  results[206] = cloudShadowOcclusion(occlusion, 1.5f, 2.0f, false) == 0.5f
              && cloudShadowOcclusion(occlusion, 0.5f, 2.0f, false) == 0.375f;
  results[207] = cloudShadowOcclusion(vec4(0.0f), -1.0f, 0.0f, false) == 0.0f;

  const float halfShadowTexel = 0.5f / float(CLOUD_SHADOW_MAP_SIZE);
  const vec2 shadowBorder = cloudShadowTapUv(vec2(-35.0f, 40.0f), vec2(32.0f), 64.0f);
  results[208] = all(shadowBorder == vec2(halfShadowTexel, 1.0f - halfShadowTexel));
  const vec2 wrapped = cloudShadowTapUv(vec2(2.0f, -2.0f), vec2(63.0f, 1.0f), 64.0f);
  results[209] = all(wrapped == vec2(1.0f / 64.0f, 63.0f / 64.0f));

  CloudArgs castingLayer = (CloudArgs)0;
  castingLayer.baseAltitudeKm = 1.0f;
  castingLayer.thicknessKm = 4.0f;
  castingLayer.columnTopFlatten = 0.5f;
  results[210] = cloudShadowCasterKm(castingLayer, 1.0f, radiusKm) == 2.0f;
  const float limitKm = cloudAltitudeAlong(1.0f, sunCosine, kCloudShadowRangeKm, radiusKm);
  castingLayer.columnTopFlatten = 1.0f;
  results[211] = abs(cloudShadowCasterKm(castingLayer, sunCosine, radiusKm) - 0.5f * (1.0f + limitKm)) < 1e-5f;

  // The two windows can overlap only partially when the map follows a low sun.
  results[212] = all(cloudShadowWeights(0.75f, 1.0f, 0.5f) == vec2(0.75f, 0.25f));
  results[213] = all(cloudShadowWeights(1.0f, 1.0f, 0.75f) == vec2(0.5f));
  results[214] = all(cloudShadowWeights(0.75f, 1.0f, 1.0f) == vec2(0.0f, 1.0f));
  results[215] = all(cloudShadowWeights(1.0f, 0.0f, 3.0f) == vec2(1.0f, 0.0f));
  results[216] = all(cloudShadowWeights(0.5f, 0.25f, 2.0f) == vec2(0.375f, 0.25f));
  results[217] = all(cloudShadowWeights(0.0f, 0.25f, 2.0f) == vec2(0.0f, 0.25f));

  const float rooftopMu = sin(radians(8.0f));
  const float baseDistance = cloudShellDistance(0.2f, rooftopMu, 1.3f, radiusKm);
  const float projectedKm = cloudProjectedRadiusKm(baseDistance, 0.2f, 1.3f, rooftopMu, radiusKm, radians(0.545f) * 0.5f);
  const float texelKm = 64.0f / float(CLOUD_SHADOW_MAP_SIZE);
  results[218] = all(cloudShadowWeights(1.0f, 1.0f, projectedKm / texelKm) == vec2(0.0f, 1.0f));
}
