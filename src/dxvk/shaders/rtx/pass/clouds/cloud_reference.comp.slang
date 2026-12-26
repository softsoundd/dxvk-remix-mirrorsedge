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

// Ground truth for the cloud layer: a progressive path tracer of the same field under the same sun, sky and
// ground, against which the march's lighting model is judged (debug views Clouds Reference and Reference Error).
//
// Free flights use delta tracking (Woodcock) against each layer's maximum extinction. Shell crossings skip
// the clear gap and the lower field's distance bound skips empty space within that layer.
// The sun is sampled at every collision by ratio tracking toward it through both layers, traced with
// a probability that follows the sun grid's estimate of its transmittance (the estimate sets only the
// probability, so the result stays unbiased). Paths leaving through the top see the sky's spherical harmonics
// there, the same sky the march lights the clouds with. Paths leaving through the base reach a Lambertian
// ground of the atmosphere's albedo, which takes the sun through the clouds and sends the path on upward.
//
// The first referenceExactBounces collisions scatter by the droplets' exact Mie phase (disc convolved toward the
// sun) under the full extinction, new directions drawn by one-sample MIS over the three channels' phases (a
// channel picked at random, its inverse CDF sampled, every channel weighted by its phase against their mean).
// Later collisions continue in the delta-M similar medium, extinction (1 - f) sigma and phase HG(g'), which
// keeps the high orders' diffusion exact to second order in the phase's moments for a third of the collisions;
// a path through a thick cumulus still takes thousands.
//
// Paths persist across frames. One thread owns a 4x4 pixel tile and advances its path by at most
// referenceBouncesPerFrame collisions a frame, so no dispatch runs long however deep the cloud, and a path runs
// until it leaves the layer or referenceMaxBounces. A finished path adds to its pixel's sums and the tile's next
// pixel (in Bayer order) starts one.

#include "rtx/pass/raytrace_args.h"
#include "rtx/pass/clouds/cloud_march.slangh"
#include "rtx/pass/sparse_rendering/compact_active_pixels.slangh"
#include "rtx/utility/geometry_flags.slangh"
#include "rtx/utility/debug_view_indices.h"

layout(binding = CLOUD_BINDING_CAMERA)
ConstantBuffer<RaytraceArgs> cb;

layout(r32f, binding = CLOUD_BINDING_PRIMARY_LINEAR_VIEW_Z)
Texture2D<float> PrimaryLinearViewZ;

layout(r32f, binding = CLOUD_BINDING_PSR_FIRST_HIT_DISTANCE)
Texture2D<float> PsrFirstHitDistance;

// Under sparse rendering the PSR output above sits at an active pixel's compacted slot, which these resolve.
layout(binding = CLOUD_BINDING_COMPACTED_PIXEL_INDICES)
Texture2D<uint16_t> CompactedPixelIndices;

layout(binding = CLOUD_BINDING_TILE_ACTIVE_COUNTS)
Texture2D<uint2> TileActiveCounts;

// Read by pixel: the compacted GBuffer's dense copy, which inactive pixels have too.
layout(r16ui, binding = CLOUD_BINDING_SHARED_FLAGS)
Texture2D<uint16_t> SharedFlags;

// The march's layer this frame, which pixels without reference samples fall back to.
layout(binding = CLOUD_BINDING_HISTORY)
Texture2D<float4> CloudMarchLayer;

// Scattering angle at CDF values of each channel's phase (r, g, b).
layout(binding = CLOUD_BINDING_PHASE_CDF)
Texture2D<float4> CloudPhaseInverseCdf;

// Per pixel: the finished paths' summed radiance and transmittance.
layout(binding = CLOUD_BINDING_REFERENCE_ACCUMULATION, rgba32f)
RWTexture2D<float4> ReferenceAccumulation;

// Per tile, the path in flight: its position (w the index of the collision there, negative for no path), its
// direction (w the paths the tile has finished), its throughput (w the largest channel it started with, for
// the roulette) and the radiance it has gathered.
layout(binding = CLOUD_BINDING_REFERENCE_PATH_POSITION, rgba32f)
RWTexture2D<float4> ReferencePathPosition;

layout(binding = CLOUD_BINDING_REFERENCE_PATH_DIRECTION, rgba32f)
RWTexture2D<float4> ReferencePathDirection;

layout(binding = CLOUD_BINDING_REFERENCE_PATH_THROUGHPUT, rgba32f)
RWTexture2D<float4> ReferencePathThroughput;

layout(binding = CLOUD_BINDING_REFERENCE_PATH_RADIANCE, rgba32f)
RWTexture2D<float4> ReferencePathRadiance;

// This frame's error statistics (CLOUD_REFERENCE_STATISTICS_SIZE uints), cleared before the pass.
layout(binding = CLOUD_BINDING_REFERENCE_STATISTICS)
RWStructuredBuffer<uint> ReferenceStatistics;

layout(binding = CLOUD_BINDING_LAYER_OUTPUT, rgba16f)
RWTexture2D<float4> ReferenceLayerOutput;

layout(binding = CLOUD_BINDING_DEBUG_VIEW)
RWTexture2D<float4> CloudDebugView;

// phase: frames since the reset, for the random streams. level: 0 starts the sums over.
layout(push_constant)
ConstantBuffer<CloudPassArgs> passArgs;

static const uint kRussianRouletteStart = 8u;

// The virtual ground's altitude, kept clear of the planet's surface like the atmosphere's march origins.
static const float kGroundAltitudeKm = 0.01f;

// The order a tile visits its pixels in, and each pixel's place in that order (a 4x4 Bayer matrix), so the
// first paths after a reset spread over the tile.
static const uint kTileOrder[16] = { 0u, 10u, 2u, 8u, 5u, 15u, 7u, 13u, 1u, 11u, 3u, 9u, 4u, 14u, 6u, 12u };
static const uint kTileRank[16] = { 0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u };

struct ReferenceRng {
  uint state;
};

uint referenceHash(uint value) {
  const uint state = value * 747796405u + 2891336453u;
  const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float nextRandom(inout ReferenceRng rng) {
  rng.state = rng.state * 747796405u + 2891336453u;
  uint word = ((rng.state >> ((rng.state >> 28u) + 4u)) ^ rng.state) * 277803737u;
  word = (word >> 22u) ^ word;
  return float(word >> 8u) * (1.0f / 16777216.0f);
}

struct ReferencePath {
  vec3 positionKm;          // Cloud frame (horizontal km, altitude)
  float collision;          // Index of the collision at positionKm; negative with no path in flight
  vec3 direction;
  vec3 throughput;
  float rouletteReference;  // The throughput's largest channel at the start
  vec3 radiance;            // Gathered so far, the air in front of the first collision included
};

// Sample the lower field at full resolution, keeping all camera-dependent controls anchored to the eye.
float referenceLowerDensity(vec3 positionKm, CloudArgs cloud, out float emptyKm)
{
  emptyKm = 0.0f;
  if (!cloudInPrimaryLayer(positionKm.y, cloud))
  {
    return 0.0f;
  }
  const float heightFraction = cloudHeightFraction(positionKm.y, cloud);
  const vec2 controls = cloudControls(positionKm.xz, cloud);
  const float cameraDistanceKm = length(positionKm - cloud.cameraPositionKm);
  const CloudDensitySample s = cloudSampleDensity(
    positionKm, heightFraction, controls.x, controls.y, cameraDistanceKm, 0.0f, false, cloud, CloudNvdf, CloudDetailNoise, CloudVolumeSampler);
  emptyKm = s.density > 0.0f ? 0.0f : max(s.emptyKm, 0.0f);
  return s.density * cloudVerticalProfile(heightFraction, cloud);
}

// At each vertex the shell solver needs the cosine against the *local* up vector. The horizontal
// displacement and scattering angles stay in the eye's tangent frame throughout the path.
vec3 referenceUp(vec3 positionKm, CloudArgs cloud, float planetRadiusKm)
{
  const vec2 horizontal = (positionKm.xz - cloud.cameraPositionKm.xz) / (planetRadiusKm + positionKm.y);
  return vec3(horizontal.x, sqrt(saturate(1.0f - dot(horizontal, horizontal))), horizontal.y);
}

vec3 advance(vec3 positionKm, vec3 ray, float t, float planetRadiusKm)
{
  return vec3(positionKm.x + ray.x * t, cloudAltitudeAlong(positionKm.y, ray.y, t, planetRadiusKm), positionKm.z + ray.z * t);
}

struct ReferenceTrace
{
  float collisionKm;
  float transmittance;
};

// Delta tracking stops at the first accepted collision. Ratio tracking instead carries one
// transmittance estimate through all crossings on a ray to the sun.
ReferenceTrace traceCloudRay(vec3 originKm, vec3 ray, float limitKm, bool exact, bool primary, bool shadow,
  CloudArgs cloud, float planetRadiusKm, inout ReferenceRng rng)
{
  ReferenceTrace result;
  result.collisionKm = -1.0f;
  result.transmittance = 1.0f;
  CloudArgs geometry = cloud;
  geometry.cameraPositionKm = originKm;
  for (int piece = cloudFirstPiece(ray, geometry); piece < cloudPieceEnd(geometry); ++piece)
  {
    float entryKm;
    float exitKm;
    if (!cloudPieceSpan(ray, geometry, planetRadiusKm, piece, entryKm, exitKm))
    {
      continue;
    }
    exitKm = min(exitKm, limitKm);
    if (exitKm <= entryKm)
    {
      continue;
    }

    // Each medium has a different majorant and forward peak. Resample on entry while
    // measuring every position from the original vertex to preserve grazing-ray curvature.
    const bool upper = cloudPieceIsUpper(piece);
    const float forwardPeak = upper ? cloud.upperForwardPeak : cloud.forwardPeakFraction;
    const float scale = exact ? 1.0f : 1.0f - forwardPeak;
    const float extinction = scale * (upper ? cloud.upperOpticalDepth / kCloudUpperDepthKm : cloud.extinctionKm);
    const float maxDensity = upper ? 1.0f : max(cloud.adiabaticMax, 1.0f);
    const float majorant = max(extinction * maxDensity, 1e-3f);
    float t = entryKm;
    float emptyKm = 0.0f;
    for (uint i = 0u; i < 4096u; ++i)
    {
      const bool jump = emptyKm > 1e-4f;
      t += jump ? emptyKm * 0.95f : -log(max(nextRandom(rng), 1e-7f)) / majorant;
      if (t >= exitKm)
      {
        break;
      }
      const vec3 positionKm = advance(originKm, ray, t, planetRadiusKm);
      float density;
      if (upper)
      {
        density = cloudUpperDensity(positionKm, 0.0f, cloud);
        if (primary)
        {
          density *= cloudUpperRange(t, cloud);
        }
      }
      else
      {
        density = referenceLowerDensity(positionKm, cloud, emptyKm);
      }
      // A conservative distance jump ends at a probe, never a Poisson sample.
      if (jump)
      {
        continue;
      }
      const float accept = saturate(density * extinction / majorant);
      if (shadow)
      {
        result.transmittance *= 1.0f - accept;
        if (result.transmittance < 1e-3f)
        {
          if (nextRandom(rng) > 0.1f)
          {
            result.transmittance = 0.0f;
            return result;
          }
          result.transmittance *= 10.0f;
        }
      }
      else if (nextRandom(rng) < accept)
      {
        result.collisionKm = t;
        return result;
      }
    }
  }
  return result;
}

// The sun grid's estimate of the transmittance toward the sun in the similar medium (an upper bound on the
// exact medium's), or 1 outside the grid's window.
float sunTransmittanceEstimate(vec3 positionKm, CloudArgs cloud) {
  if (positionKm.y >= cloud.baseAltitudeKm + cloud.thicknessKm || !cloudGridContains(positionKm.xz, cloud))
  {
    return 1.0f;
  }
  const float opticalDepth = CloudSunGrid.SampleLevel(CloudVolumeSampler, cloudGridUvw(positionKm, cloud), 0).x;
  return exp(-cloud.extinctionKm * (1.0f - cloud.forwardPeakFraction) * opticalDepth);
}

vec3 rotateAbout(vec3 axis, float cosTheta, float phi) {
  const vec3 helper = abs(axis.y) < 0.999f ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f);
  const vec3 tangent = normalize(cross(helper, axis));
  const vec3 bitangent = cross(axis, tangent);
  const float sinTheta = sqrt(max(1.0f - cosTheta * cosTheta, 0.0f));
  return normalize(axis * cosTheta + tangent * (sinTheta * cos(phi)) + bitangent * (sinTheta * sin(phi)));
}

// Draw from the same mixture of radius rows that cloudMiePhase linearly filters.
float samplePhaseCosine(uint channel, CloudArgs cloud, inout ReferenceRng rng) {
  const float row = clamp(floor(cloud.phaseLutRow + nextRandom(rng)), 0.0f, float(CLOUD_PHASE_LUT_RADII - 1));
  uint width, height;
  CloudPhaseInverseCdf.GetDimensions(width, height);
  const float x = nextRandom(rng) * float(width) - 0.5f;
  const int i0 = clamp(int(floor(x)), 0, int(width) - 1);
  const int i1 = min(i0 + 1, int(width) - 1);
  const float frac = saturate(x - float(i0));
  const float theta = lerp(CloudPhaseInverseCdf.Load(int3(i0, int(row), 0))[channel], CloudPhaseInverseCdf.Load(int3(i1, int(row), 0))[channel], frac);
  return cos(theta);
}

float sampleHgCosine(float g, float u) {
  if (abs(g) < 1e-3f) {
    return 1.0f - 2.0f * u;
  }
  const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u);
  return clamp((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
}

// A ray that misses the ground escapes above the shells, even if it initially descended.
// The top of the sky atlas represents both decks, as in the view march.
vec3 environmentRadiance(vec3 direction) {
  float basis[CLOUD_SKY_SH_COEFFICIENTS];
  cloudShBasis(direction, basis);
  const int altitude = CLOUD_SKY_SH_ALTITUDES - 1;
  vec3 radiance = vec3(0.0f);
  [unroll]
  for (int m = 0; m < CLOUD_SKY_SH_COEFFICIENTS; ++m) {
    radiance += (cloudLoadSkySh(m, altitude, 0) + cloudLoadSkySh(m, altitude, 1)) * basis[m];
  }
  return max(radiance, vec3(0.0f));
}

// The camera ray of a new path at a pixel, to its first collision. False when it gets through the layer.
bool startPath(uint2 pixel, CloudArgs cloud, AtmosphereArgs atmosphere, inout ReferencePath path, inout ReferenceRng rng) {
  const vec2 jitter = vec2(nextRandom(rng), nextRandom(rng)) - 0.5f;
  const vec2 screenUv = (vec2(pixel) + 0.5f + jitter) / vec2(cb.camera.resolution);
  const CameraDirections directions = cameraScreenUVToDirection(cb.camera, screenUv, false);
  const vec3 dirYUp = normalize(cloudWorldToYUp(directions.worldDirection, atmosphere.isZUp != 0));

  // How far the scene lets the ray go (the first surface a mirror or glass reflects from, for those), on past glass
  // the sky is seen through, as in the screen pass.
  const GeometryFlags geometryFlags = geometryFlagsReadFromGBuffer(ivec2(pixel), SharedFlags);
  const float linearViewZ = PrimaryLinearViewZ[pixel];
  const bool performedPsr = geometryFlags.performedAnyPSR() && !geometryFlags.secondarySurfaceMask;
  const bool primaryMiss = linearViewZ == cb.primaryDirectMissLinearViewZ && !geometryFlags.performedAnyPSR();
  const bool transmittedSky = (cloud.flags & CLOUD_FLAG_PSR_REFLECTIONS) != 0
    && geometryFlags.performPSTR && linearViewZ == cb.primaryDirectMissLinearViewZ;
  const float kmPerWorldUnit = 1.0f / max(cloud.worldUnitsPerKm, 1e-6f);
  float sceneDistanceKm = 1e9f;
  if (performedPsr && !transmittedSky) {
    uvec2 psrCoordinate;
    const bool hasPsrOutputs = compactedCoordinateFromPixelIfActive(
      CompactedPixelIndices, TileActiveCounts, pixel, cb.sparseRenderingArgs, psrCoordinate);
    const float firstHit = hasPsrOutputs ? PsrFirstHitDistance[psrCoordinate] : 0.0f;
    if (firstHit > 0.0f) {
      sceneDistanceKm = firstHit * kmPerWorldUnit;
    } else if (!hasPsrOutputs) {
      // A mirror at an inactive pixel is at no known distance, so it takes no layer, as in the screen pass.
      sceneDistanceKm = 0.0f;
    }
  } else if (!primaryMiss && !transmittedSky) {
    sceneDistanceKm = length(cameraReconstructViewPosition(cb.camera, directions.viewDirection, linearViewZ)) * kmPerWorldUnit;
  }

  const float planetRadiusKm = atmosphere.planetRadius;
  const float limitKm = min(sceneDistanceKm, cloud.maxMarchKm);
  const ReferenceTrace cameraRay = traceCloudRay(cloud.cameraPositionKm, dirYUp, limitKm,
    cloud.referenceExactBounces > 0u, true, false, cloud, planetRadiusKm, rng);
  const float collisionT = cameraRay.collisionKm;
  if (collisionT < 0.0f) {
    return false;
  }

  // The air in front of the collision, as the march composites its samples: its transmittance carried in the
  // throughput, its in-scattering the path's first radiance.
  vec2 apUv = cloudDirectionToSkyUv(dirYUp);
  apUv.y = cloudClampToTexelCentres(apUv.y, float(CLOUD_SKY_AP_LUT_HEIGHT));
  const CloudAirSegment air = cloudSampleSkyAp(apUv, collisionT, cloud);

  path.positionKm = advance(cloud.cameraPositionKm, dirYUp, collisionT, planetRadiusKm);
  path.collision = 0.0f;
  path.direction = dirYUp;
  path.throughput = cloud.albedoTint * air.transmittance;
  path.rouletteReference = max(path.throughput.r, max(path.throughput.g, path.throughput.b));
  path.radiance = air.inScatter;
  return true;
}

// One event of a path, a collision in the cloud or a bounce off the ground: the sun toward it, then a new
// direction and the flight to the next event. False once the path has ended (left for the sky, its environment
// added, or lost the roulette).
bool scatterPath(CloudArgs cloud, AtmosphereArgs atmosphere, inout ReferencePath path, inout ReferenceRng rng) {
  const float planetRadiusKm = atmosphere.planetRadius;
  const uint collision = uint(path.collision);
  const bool exact = collision < cloud.referenceExactBounces;
  const float groundKm = min(kGroundAltitudeKm, 0.5f * cloud.baseAltitudeKm);
  const bool ground = path.positionKm.y <= groundKm;
  const float albedo = saturate(atmosphere.groundAlbedo);
  CloudArgs medium = cloud;
  if (cloud.upperCoverage > 0.0f && path.positionKm.y >= cloud.upperBaseKm)
  {
    medium.phaseLutRow = cloud.upperPhaseRow;
    medium.truncatedAsymmetry = cloud.upperTruncatedAsymmetry;
  }

  const vec3 up = referenceUp(path.positionKm, cloud, planetRadiusKm);
  const vec3 sunDir = normalize(atmosphere.sunDirection);
  const float muSun = dot(sunDir, up);
  // Recover the position in the atmosphere's tangent frame without subtracting two planet radii.
  const vec2 rel = path.positionKm.xz - cloud.cameraPositionKm.xz;
  const float height = path.positionKm.y - dot(rel, up.xz) / (1.0f + up.y);
  const vec3 sunIrradiance = cloudSunIrradiance(vec3(rel.x, height, rel.y), atmosphere);
  if (any(sunIrradiance > vec3(0.0f)) && (!ground || muSun > 0.0f))
  {
    const float probability = ground ? 1.0f : clamp(sunTransmittanceEstimate(path.positionKm, cloud) * 64.0f, 1.0f / 32.0f, 1.0f);
    if (ground || nextRandom(rng) < probability)
    {
      const vec3 sunRay = vec3(sunDir.x, muSun, sunDir.z);
      const ReferenceTrace toSun = traceCloudRay(path.positionKm, sunRay, 1e9f, exact, false, true, cloud, planetRadiusKm, rng);
      if (toSun.transmittance > 0.0f)
      {
        vec3 phase = vec3(albedo * muSun / kPi);
        if (!ground)
        {
          const float cosSun = dot(path.direction, sunDir);
          phase = exact ? cloudMiePhase(cosSun, medium) : vec3(cloudHgPhase(cosSun, medium.truncatedAsymmetry));
        }
        path.radiance += path.throughput * sunIrradiance * phase * (toSun.transmittance / probability);
      }
    }
  }

  if (ground)
  {
    path.throughput *= albedo;
    const float u = nextRandom(rng);
    path.direction = rotateAbout(up, sqrt(max(1.0f - u, 0.0f)), 2.0f * kPi * nextRandom(rng));
  }
  else
  {
    float cosTheta;
    if (exact)
    {
      const uint channel = min(uint(nextRandom(rng) * 3.0f), 2u);
      cosTheta = samplePhaseCosine(channel, medium, rng);
      const vec3 phase = cloudMiePhase(cosTheta, medium);
      path.throughput *= phase / max((phase.r + phase.g + phase.b) * (1.0f / 3.0f), 1e-6f);
    }
    else
    {
      cosTheta = sampleHgCosine(medium.truncatedAsymmetry, nextRandom(rng));
    }
    path.direction = rotateAbout(path.direction, cosTheta, 2.0f * kPi * nextRandom(rng));
  }

  // A ray leaving one deck can hit the other deck or return through the same shell on a grazing path.
  const uint next = collision + 1u;
  const float mu = dot(path.direction, up);
  const vec3 ray = vec3(path.direction.x, mu, path.direction.z);
  const float tGround = mu < 0.0f ? cloudShellDistance(path.positionKm.y, mu, groundKm, planetRadiusKm) : -1.0f;
  const ReferenceTrace flight = traceCloudRay(path.positionKm, ray, tGround > 0.0f ? tGround : 1e9f,
    next < cloud.referenceExactBounces, false, false, cloud, planetRadiusKm, rng);
  if (flight.collisionKm >= 0.0f)
  {
    // Apply the tint once per cloud collision, including arrivals from the ground.
    path.throughput *= cloud.albedoTint;
    path.positionKm = advance(path.positionKm, ray, flight.collisionKm, planetRadiusKm);
  }
  else if (tGround > 0.0f)
  {
    path.positionKm = advance(path.positionKm, ray, tGround, planetRadiusKm);
    path.positionKm.y = groundKm;
  }
  else
  {
    path.radiance += path.throughput * environmentRadiance(path.direction);
    return false;
  }
  path.collision = float(next);

  if (next >= max(cloud.referenceMaxBounces, 1u)) {
    return false;
  }
  // Only a throughput below its start (absorption, the other channels' phase weights) plays the roulette:
  // a white cloud's paths run until they leave.
  if (next >= kRussianRouletteStart) {
    const float largest = max(path.throughput.r, max(path.throughput.g, path.throughput.b));
    const float survival = clamp(largest / max(path.rouletteReference, 1e-6f), 0.05f, 1.0f);
    if (survival < 1.0f) {
      if (nextRandom(rng) > survival) {
        return false;
      }
      path.throughput /= survival;
    }
  }
  return true;
}

void addToPixel(uint2 pixel, vec4 value) {
  // A rare non-finite path counts as one that got through untouched, keeping the count exact.
  ReferenceAccumulation[pixel] = ReferenceAccumulation[pixel] + (all(isfinite(value)) ? value : vec4(0.0f, 0.0f, 0.0f, 1.0f));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint2 tile : SV_DispatchThreadID) {
  const uint2 origin = tile * 4u;
  if (any(origin >= cb.camera.resolution)) {
    return;
  }

  const CloudArgs cloud = CloudCb.cloud;
  const AtmosphereArgs atmosphere = CloudCb.atmosphere;
  const bool restart = !passArgs.level;

  ReferencePath path;
  const vec4 position = restart ? vec4(0.0f, 0.0f, 0.0f, -1.0f) : ReferencePathPosition[tile];
  const vec4 direction = restart ? vec4(0.0f) : ReferencePathDirection[tile];
  const vec4 throughput = restart ? vec4(0.0f) : ReferencePathThroughput[tile];
  path.positionKm = position.xyz;
  path.collision = position.w;
  path.direction = direction.xyz;
  path.throughput = throughput.rgb;
  path.rouletteReference = throughput.w;
  path.radiance = restart ? vec3(0.0f) : ReferencePathRadiance[tile].rgb;
  uint finished = uint(direction.w);

  if (restart) {
    for (uint j = 0u; j < 16u; ++j) {
      const uint2 pixel = origin + uint2(j & 3u, j >> 2u);
      if (all(pixel < cb.camera.resolution)) {
        ReferenceAccumulation[pixel] = vec4(0.0f);
      }
    }
  }

  ReferenceRng rng;
  rng.state = referenceHash(tile.x + tile.y * 4099u + referenceHash(passArgs.phase)) | 1u;

  // Starting a path costs a step of the budget like a collision does.
  const uint budget = max(cloud.referenceBouncesPerFrame, 1u);
  for (uint step = 0u; step < budget; ++step) {
    const uint index = kTileOrder[finished & 15u];
    const uint2 pixel = origin + uint2(index & 3u, index >> 2u);
    if (any(pixel >= cb.camera.resolution)) {
      ++finished;
      continue;
    }
    if (path.collision < 0.0f) {
      if (!startPath(pixel, cloud, atmosphere, path, rng)) {
        addToPixel(pixel, vec4(0.0f, 0.0f, 0.0f, 1.0f));
        ++finished;
      }
      continue;
    }
    if (!scatterPath(cloud, atmosphere, path, rng)) {
      addToPixel(pixel, vec4(path.radiance, 0.0f));
      path.collision = -1.0f;
      ++finished;
    }
  }

  ReferencePathPosition[tile] = vec4(path.positionKm, path.collision);
  ReferencePathDirection[tile] = vec4(path.direction, float(finished));
  ReferencePathThroughput[tile] = vec4(path.throughput, path.rouletteReference);
  ReferencePathRadiance[tile] = vec4(path.radiance, 0.0f);

  // Every pixel of the tile: the mean of its finished paths, or the march's layer until it has one. The error
  // pools the tile's paths against the march over the same pixels, weighted alike, since a pixel's few paths
  // alone are far noisier than the difference being judged.
  vec4 pooledReference = vec4(0.0f);
  vec4 pooledMarch = vec4(0.0f);
  float pooledCount = 0.0f;
  for (uint j = 0u; j < 16u; ++j) {
    const uint2 pixel = origin + uint2(j & 3u, j >> 2u);
    if (any(pixel >= cb.camera.resolution)) {
      continue;
    }
    const uint rank = kTileRank[j];
    const float count = finished > rank ? float((finished - 1u - rank) / 16u + 1u) : 0.0f;
    const vec4 march = CloudMarchLayer[pixel];
    const vec4 sum = ReferenceAccumulation[pixel];
    const vec4 mean = count > 0.0f ? sum / count : march;
    ReferenceLayerOutput[pixel] = vec4(min(mean.rgb, vec3(float16Max)), mean.a);
    pooledReference += sum;
    pooledMarch += march * count;
    pooledCount += count;

    if (cloud.debugView == DEBUG_VIEW_CLOUD_REFERENCE) {
      CloudDebugView[pixel] = vec4(mean.rgb, 1.0f);
    }
  }

  // Tiles both see as opaque cloud (a mean transmittance below 5%) with a few paths count toward the
  // statistics: the lighting's error, which a camera's sway smearing the reference's silhouettes would bury.
  const float referenceLuminance = calcBt709Luminance(pooledReference.rgb);
  const bool cloudy = pooledCount >= 4.0f && referenceLuminance > 1e-4f &&
    pooledReference.a < 0.05f * pooledCount && pooledMarch.a < 0.05f * pooledCount;
  const float error = referenceLuminance > 1e-4f && pooledCount > 0.0f ? calcBt709Luminance(pooledMarch.rgb) / referenceLuminance - 1.0f : 0.0f;
  InterlockedAdd(ReferenceStatistics[2], finished);
  if (cloudy) {
    const float magnitude = abs(error);
    const uint bin = min(uint(magnitude * float(CLOUD_REFERENCE_ERROR_BINS) * 0.5f), uint(CLOUD_REFERENCE_ERROR_BINS - 1));
    InterlockedAdd(ReferenceStatistics[0], 1u);
    InterlockedAdd(ReferenceStatistics[1], uint(min(magnitude, 64.0f) * 1024.0f));
    InterlockedAdd(ReferenceStatistics[3], uint(min(calcBt709Luminance(pooledMarch.rgb) / pooledCount, 1024.0f) * 256.0f));
    InterlockedAdd(ReferenceStatistics[4], uint(min(referenceLuminance / pooledCount, 1024.0f) * 256.0f));
    InterlockedAdd(ReferenceStatistics[CLOUD_REFERENCE_STATISTICS_HEADER + bin], 1u);
  }

  if (cloud.debugView == DEBUG_VIEW_CLOUD_REFERENCE_ERROR) {
    // Red where the march is brighter than the reference, blue where darker.
    for (uint j = 0u; j < 16u; ++j) {
      const uint2 pixel = origin + uint2(j & 3u, j >> 2u);
      if (all(pixel < cb.camera.resolution)) {
        CloudDebugView[pixel] = vec4(max(error, 0.0f), 0.0f, max(-error, 0.0f), 1.0f);
      }
    }
  }
}
