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

// L2 spherical harmonics of the light reaching the cloud layer from everything but the sun's beam, at its base,
// middle and top: the sky (marched through the atmosphere from that altitude, so the sky above a cloud top is
// the darker, bluer sky of less air) and, below the horizon, the ground under the clouds. Upper and lower
// hemispheres project separately, since the cloud above and below a sample filter them differently.
//
// The ground's response is the atmosphere's diffuse planet ground, lit by the sun through the clouds' mean
// shadow and by the sky transmitted through both layers. Cache their ground
// responses separately so cloud motion only reweights them (level 1).
//
// Each altitude uses one workgroup to integrate 1024 Fibonacci directions.
// Separate workgroups filter the light reflected between layers.

#include "rtx/pass/clouds/cloud_binding_indices.h"
#include "rtx/pass/clouds/cloud_common.slangh"

layout(binding = CLOUD_BINDING_CONSTANTS)
ConstantBuffer<CloudConstants> constants;

layout(binding = CLOUD_BINDING_VOLUME_SAMPLER)
SamplerState volumeSampler;

layout(binding = CLOUD_BINDING_SUN_GRID)
Texture3D<float4> sunGrid;

layout(binding = CLOUD_BINDING_SUN_GRID_FAR)
Texture3D<float4> sunGridFar;

layout(binding = CLOUD_BINDING_AMBIENT_GRID)
Texture3D<float4> ambientGrid;

layout(binding = CLOUD_BINDING_AMBIENT_GRID_FAR)
Texture3D<float4> ambientGridFar;

layout(binding = CLOUD_BINDING_TRANSMITTANCE_LUT)
Texture2D transmittanceLut;

layout(binding = CLOUD_BINDING_MULTISCATTERING_LUT)
Texture2D multiscatteringLut;

layout(binding = CLOUD_BINDING_AEROSOL_PHASE_LUT)
Texture2D aerosolPhaseLut;

layout(binding = CLOUD_BINDING_BAKE_OUTPUT, rgba32f)
RWTexture2D<float4> shOutput;

// The sky's harmonics, then ground lit by the clear sun and clear sky separately.
layout(binding = CLOUD_BINDING_BAKE_OUTPUT2, rgba32f)
RWTexture2D<float4> shParts;

layout(push_constant)
ConstantBuffer<CloudPassArgs> passArgs;

static const uint kColumnSide = 16u;
static const uint kThreadCount = kColumnSide * kColumnSide;
static const uint kDirectionsPerThread = 4u;
static const uint kDirectionCount = kThreadCount * kDirectionsPerThread;
static const uint kMinReductionWidth = 32u;
static const uint kMaxWaves = kThreadCount / kMinReductionWidth;
static const uint kCoefficients = CLOUD_SKY_SH_COEFFICIENTS;
static const uint kSums = 4u * kCoefficients;

groupshared vec3 waveSums[kMaxWaves][kSums];
groupshared vec2 waveGround[kMaxWaves];
groupshared vec3 waveSky[kMaxWaves];
groupshared vec4 waveColumnLight[kMaxWaves];

// The diffuse receiver sees the illuminated upper part of the lower field.
float reflectingAltitude(CloudArgs cloud)
{
  return cloud.baseAltitudeKm + 0.75f * cloud.thicknessKm;
}

vec4 columnLightAt(vec2 xz, CloudArgs cloud, AtmosphereArgs atmosphere)
{
  const vec3 p = vec3(xz.x, reflectingAltitude(cloud), xz.y);
  const float nearWeight = cloudNearWindowWeight(xz, cloud);
  vec2 od = vec2(0.0f);
  if (nearWeight > 0.0f)
  {
    od += nearWeight * ambientGrid.SampleLevel(volumeSampler, cloudGridUvw(p, cloud), 0).xy;
  }
  if (nearWeight < 1.0f)
  {
    od += (1.0f - nearWeight) * ambientGridFar.SampleLevel(volumeSampler, cloudFarGridUvw(p, cloud), 0).xy;
  }
  // The base row stores the whole slanted path. Project the reflecting point
  // back to the base so the correct tower intercepts the direct beam.
  const vec3 sunDir = atmosphere.sunDirection;
  const float distance = min((p.y - cloud.baseAltitudeKm) / max(sunDir.y, 0.05f), 0.25f * cloud.farGridExtentKm);
  const vec2 base = xz - sunDir.xz * distance;
  const vec3 start = vec3(base.x, cloud.baseAltitudeKm, base.y);
  const float nearSun = cloudNearWindowWeight(base, cloud);
  float sunOd = 0.0f;
  if (nearSun > 0.0f)
  {
    sunOd += nearSun * sunGrid.SampleLevel(volumeSampler, cloudGridUvw(start, cloud), 0).x;
  }
  if (nearSun < 1.0f)
  {
    sunOd += (1.0f - nearSun) * sunGridFar.SampleLevel(volumeSampler, cloudFarGridUvw(start, cloud), 0).x;
  }
  const float lowerTransport = cloud.extinctionKm * (1.0f - cloud.asymmetry);
  const float lowerSun = 1.0f - cloudDiffuseTransmission(sunOd * lowerTransport);
  const float lowerSky = 1.0f - cloudDiffuseTransmission((od.x + od.y) * lowerTransport);
  const float transport = (1.0f - cloud.upperForwardPeak) * (1.0f - cloud.upperTruncatedAsymmetry);
  const float sunDepth = cloudUpperDepth(p, atmosphere.sunDirection, cloud, atmosphere.planetRadius);
  const float skyDepth = cloudUpperColumnFraction(cloudUpperCover(xz, cloud)) * cloud.upperOpticalDepth;
  const float sun = cloudDiffuseTransmission(transport * sunDepth);
  const float sky = cloudDiffuseTransmission(transport * skyDepth);
  return vec4(lowerSun * sun, lowerSky * sky, lowerSky, 1.0f - sky);
}

// The upper deck reflects a share of the upward flux back down to the lower field.
vec4 layerFlux(vec4 mean)
{
  const vec2 upward = cloudLayerReturn(mean);
  return vec4(upward, upward * mean.w);
}

// A tile shares its surrounding columns. For two horizontal patches the
// solid angle and both cosines give a kernel proportional to h² / (h² + r²)².
static const int kTileSize = CLOUD_RETURN_TILE_SIZE;
static const int kRadius = (int(kColumnSide) - kTileSize) / 2;
groupshared vec4 columns[kColumnSide][kColumnSide];

// Only the return tiles need the column array.
// Sky groups reuse it to reduce narrow waves in blocks of 32 threads.
vec4 sumWaveBlock(vec4 value, uint thread)
{
  if (WaveGetLaneCount() >= kMinReductionWidth)
  {
    return WaveActiveSum(value);
  }

  columns[thread / kColumnSide][thread % kColumnSide] = value;
  GroupMemoryBarrierWithGroupSync();
  vec4 sum = value;
  if (thread % kMinReductionWidth == 0u)
  {
    [loop]
    for (uint i = thread + 1u; i < thread + kMinReductionWidth; ++i)
    {
      sum += columns[i / kColumnSide][i % kColumnSide];
    }
  }
  GroupMemoryBarrierWithGroupSync();
  return sum;
}

void bakeReturn(uint tile, uint index, CloudArgs cloud, AtmosphereArgs atmosphere)
{
  const int tiles = CLOUD_RETURN_MAP_SIZE / kTileSize;
  const int2 origin = int2(int(tile) % tiles, int(tile) / tiles) * kTileSize;
  const int2 cell = int2(index % kColumnSide, index / kColumnSide);
  const float stepKm = cloudReturnTexelKm(cloud);
  const vec2 field = cloudReturnOriginKm(cloud)
    + (vec2(origin + cell - kRadius) + 0.5f - 0.5f * CLOUD_RETURN_MAP_SIZE) * stepKm;
  columns[cell.y][cell.x] = columnLightAt(field + cloud.windOffsetKm, cloud, atmosphere);
  GroupMemoryBarrierWithGroupSync();
  if (any(cell >= kTileSize))
  {
    return;
  }

  const float gap = (cloud.upperBaseKm - reflectingAltitude(cloud)) / stepKm;
  const float gap2 = gap * gap;
  vec4 sum = vec4(0.0f);
  float weights = 0.0f;
  for (int y = -kRadius; y <= kRadius; ++y)
  {
    for (int x = -kRadius; x <= kRadius; ++x)
    {
      const float inv = 1.0f / (gap2 + float(x * x + y * y));
      const float weight = inv * inv;
      sum += weight * columns[cell.y + kRadius + y][cell.x + kRadius + x];
      weights += weight;
    }
  }
  const int2 pixel = origin + cell + int2(0, 2 * CLOUD_SKY_SH_ALTITUDES);
  shOutput[pixel] = layerFlux(sum / weights);
}

vec3 fibonacciDirection(uint index, uint count) {
  const float goldenAngle = 2.39996323f;
  const float y = 1.0f - 2.0f * (float(index) + 0.5f) / float(count);
  const float r = sqrt(max(1.0f - y * y, 0.0f));
  const float phi = goldenAngle * float(index);
  return vec3(r * cos(phi), y, r * sin(phi));
}

[shader("compute")]
[numthreads(kThreadCount, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
  const CloudArgs cloud = constants.cloud;
  const AtmosphereArgs atmosphere = constants.atmosphere;
  const uint thread = groupThreadId.x;
  const uint altitudeIndex = groupId.x;
  if (altitudeIndex >= CLOUD_SKY_SH_ALTITUDES)
  {
    bakeReturn(altitudeIndex - CLOUD_SKY_SH_ALTITUDES, thread, cloud, atmosphere);
    return;
  }
  const uint width = max(WaveGetLaneCount(), kMinReductionWidth);
  const uint wave = thread / width;
  const uint waveCount = kThreadCount / width;
  const bool leader = WaveGetLaneCount() >= kMinReductionWidth ? WaveIsFirstLane() : thread % width == 0u;

  // The clouds' mean shadow on the ground: the sun grid's base row holds each column's whole optical depth.
  {
    const vec2 cell = (vec2(float(thread % kColumnSide), float(thread / kColumnSide)) + 0.5f) / float(kColumnSide);
    const float od = cloud.enabled ? sunGrid.SampleLevel(volumeSampler, vec3(cell.x, 0.5f / float(CLOUD_GRID_SIZE_Y), cell.y), 0).x : 0.0f;
    float transmission = exp(-od * cloud.shadowExtinctionKm);
    float sunDepth = od * cloud.extinctionKm * (1.0f - cloud.asymmetry);
    const vec2 vertical = cloud.enabled ? ambientGrid.SampleLevel(volumeSampler, vec3(cell.x, 0.5f, cell.y), 0).xy : vec2(0.0f);
    float depth = (vertical.x + vertical.y) * cloud.extinctionKm * (1.0f - cloud.asymmetry);
    vec4 reflected = vec4(0.0f);
    if (cloud.upperCoverage > 0.0f)
    {
      const float x = cloudWindowTexelToFieldKm(cell.x, cloud.gridOriginKm.x, cloud.gridExtentKm);
      const float z = cloudWindowTexelToFieldKm(cell.y, cloud.gridOriginKm.y, cloud.gridExtentKm);
      const vec3 p = vec3(x + cloud.windOffsetKm.x, cloud.baseAltitudeKm, z + cloud.windOffsetKm.y);
      const float upper = cloudUpperDepth(p, atmosphere.sunDirection, cloud, atmosphere.planetRadius)
        * (1.0f - cloud.upperForwardPeak);
      transmission *= exp(-upper);
      sunDepth += upper * (1.0f - cloud.upperTruncatedAsymmetry);
      depth += cloudUpperColumnFraction(cloudUpperCover(p.xz, cloud)) * cloud.upperOpticalDepth
        * (1.0f - cloud.upperForwardPeak) * (1.0f - cloud.upperTruncatedAsymmetry);
      reflected = columnLightAt(p.xz, cloud, atmosphere);
    }
    // Only a fraction of intercepted sunlight reaches the ground. A thick
    // deck should not transmit a fixed share at every optical depth.
    transmission += (1.0f - transmission) * cloud.groundDiffuseShare * cloudDiffuseTransmission(sunDepth);
    const vec2 groundSum = sumWaveBlock(vec4(transmission, cloudDiffuseTransmission(depth), 0.0f, 0.0f), thread).xy;
    const vec4 waveSum = sumWaveBlock(reflected, thread);
    if (leader)
    {
      waveGround[wave] = groundSum;
      waveColumnLight[wave] = waveSum;
    }
  }
  GroupMemoryBarrierWithGroupSync();
  vec2 groundTransmittance = vec2(0.0f);
  vec4 columnLight = vec4(0.0f);
  for (uint i = 0u; i < waveCount; ++i) {
    groundTransmittance += waveGround[i];
    columnLight += waveColumnLight[i];
  }
  groundTransmittance /= float(kThreadCount);
  // The first four alpha values hold the distant fallback for both directions.
  const vec4 distant = layerFlux(columnLight / float(kThreadCount));
  const float lowerReflection = distant[thread % 4u];
  // Light reflected by the ground can return repeatedly from the cloud base.
  const float albedo = saturate(atmosphere.groundAlbedo) * saturate(cloud.groundBounceStrength);
  const vec2 groundLight = groundTransmittance / max(1.0f - albedo * (1.0f - groundTransmittance.y), 1e-3f);

  const uint groundRow = 2u * CLOUD_SKY_SH_ALTITUDES + altitudeIndex;
  const uint groundSkyRow = groundRow + CLOUD_SKY_SH_ALTITUDES;
  if (passArgs.level != 0u) {
    if (thread < 2u * kCoefficients) {
      const uint row = altitudeIndex * 2u + thread / kCoefficients;
      const uint coefficient = thread % kCoefficients;
      vec3 total = shParts[uint2(coefficient, row)].rgb;
      if (thread >= kCoefficients) {
        total += groundLight.x * shParts[uint2(coefficient, groundRow)].rgb
               + groundLight.y * shParts[uint2(coefficient, groundSkyRow)].rgb;
      }
      shOutput[uint2(coefficient, row)] = vec4(total, lowerReflection);
    }
    return;
  }

  const float altitudeKm = cloud.baseAltitudeKm + cloud.thicknessKm * float(altitudeIndex) / float(CLOUD_SKY_SH_ALTITUDES - 1);
  const vec3 origin = vec3(0.0f, max(altitudeKm, kPlanetRadiusOffset), 0.0f);
  const vec3 sunDir = normalize(atmosphere.sunDirection);
  const vec3 planetCenter = getPlanetCenter(atmosphere);

  // Integrate the clear sky at ground level once per full bake. Mirroring
  // the lower half of a Fibonacci sphere gives equal solid angles above.
  vec3 skyDir = fibonacciDirection(thread, kThreadCount);
  skyDir.y = abs(skyDir.y);
  vec3 skyTransmittance;
  const vec3 skyAtGround = evalAtmosphereRadianceSegment(
    vec3(0.0f, kPlanetRadiusOffset, 0.0f), skyDir, sunDir, atmosphere, transmittanceLut,
    multiscatteringLut, aerosolPhaseLut, 24, 0.0f, 0.0f, skyTransmittance);
  const vec3 irradiance = skyAtGround * (skyDir.y * (2.0f * kPi / float(kThreadCount)));
  const vec3 waveIrradiance = sumWaveBlock(vec4(irradiance, 0.0f), thread).rgb;
  if (leader)
  {
    waveSky[wave] = waveIrradiance;
  }

  vec3 sums[kSums];
  [unroll]
  for (uint m = 0u; m < kSums; ++m) {
    sums[m] = vec3(0.0f);
  }

  const float weight = 4.0f * kPi / float(kDirectionCount);
  for (uint j = 0u; j < kDirectionsPerThread; ++j) {
    const vec3 direction = fibonacciDirection(thread * kDirectionsPerThread + j, kDirectionCount);

    float tGround0, tGround1;
    const bool hitsGround = intersectSphere(origin, direction, planetCenter, atmosphere.planetRadius, tGround0, tGround1) && tGround0 > 0.0f;

    vec3 transmittance;
    const vec3 sky = evalAtmosphereRadianceSegment(
      origin, direction, sunDir, atmosphere, transmittanceLut, multiscatteringLut, aerosolPhaseLut, 24,
      hitsGround ? tGround0 : 0.0f, 0.0f, transmittance);

    // Only directions below the horizon reach the ground, so it lies in the lower hemisphere.
    vec3 ground = vec3(0.0f);
    vec3 response = vec3(0.0f);
    if (hitsGround) {
      response = transmittance * (atmosphere.groundAlbedo * cloud.groundBounceStrength / kPi);
      const vec3 groundPosition = origin + direction * tGround0;
      const vec3 groundNormal = normalize(groundPosition - planetCenter);
      const float cosSun = dot(groundNormal, sunDir);
      if (cosSun > 0.0f) {
        const vec3 sunShadowing = evalSunShadowing(groundPosition, sunDir, transmittanceLut, atmosphere);
        ground = response * atmosphere.sunDiscIlluminance * atmosphere.sunRayBrightness * sunShadowing * cosSun;
      }
    }

    float basis[CLOUD_SKY_SH_COEFFICIENTS];
    cloudShBasis(direction, basis);
    const uint hemisphere = direction.y > 0.0f ? 0u : 1u;
    [unroll]
    for (uint m = 0u; m < kCoefficients; ++m) {
      sums[hemisphere * kCoefficients + m] += sky * (basis[m] * weight);
      sums[2u * kCoefficients + m] += ground * (basis[m] * weight);
      sums[3u * kCoefficients + m] += response * (basis[m] * weight);
    }
  }

  [unroll]
  for (uint m = 0u; m < kSums; ++m) {
    const vec3 waveSum = sumWaveBlock(vec4(sums[m], 0.0f), thread).rgb;
    if (leader)
    {
      waveSums[wave][m] = waveSum;
    }
  }
  GroupMemoryBarrierWithGroupSync();

  if (thread < 2u * kCoefficients) {
    const uint row = altitudeIndex * 2u + thread / kCoefficients;
    const uint coefficient = thread % kCoefficients;
    vec3 sky = vec3(0.0f);
    vec3 ground = vec3(0.0f);
    vec3 response = vec3(0.0f);
    vec3 skyIrradiance = vec3(0.0f);
    for (uint i = 0u; i < waveCount; ++i) {
      sky += waveSums[i][thread];
      ground += waveSums[i][2u * kCoefficients + coefficient];
      response += waveSums[i][3u * kCoefficients + coefficient];
      skyIrradiance += waveSky[i];
    }
    shParts[uint2(coefficient, row)] = vec4(sky, 0.0f);
    if (thread >= kCoefficients) {
      shParts[uint2(coefficient, groundRow)] = vec4(ground, 0.0f);
      const vec3 groundSky = response * skyIrradiance;
      shParts[uint2(coefficient, groundSkyRow)] = vec4(groundSky, 0.0f);
      sky += groundLight.x * ground + groundLight.y * groundSky;
    }
    shOutput[uint2(coefficient, row)] = vec4(sky, lowerReflection);
  }
}
