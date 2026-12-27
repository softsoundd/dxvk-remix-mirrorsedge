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

#include "rtx/pass/atmosphere/atmosphere_common.slangh"

static const float kEarthRadiusKm = 6371.0f;

float testHorizonCosine(float altitudeKm)
{
  // The tangent distance and the planet radius form a right triangle.
  const float tangentKm = sqrt(altitudeKm * (2.0f * kEarthRadiusKm + altitudeKm));
  return -tangentKm / (kEarthRadiusKm + altitudeKm);
}

bool testGeometricHorizon(float altitudeKm)
{
  const float horizon = testHorizonCosine(altitudeKm);
  const float delta = 1e-5f;
  float mu;
  const float below = atmosphereSunVisibility(altitudeKm, horizon - delta, kEarthRadiusKm, 0.0f, mu);
  const float above = atmosphereSunVisibility(altitudeKm, horizon + delta, kEarthRadiusKm, 0.0f, mu);
  return below == 0.0f && above == 1.0f && abs(mu - (horizon + delta)) < 1e-6f;
}

bool testAerialStep(Texture2D lut, vec3 sun, vec3 sky)
{
  // With unit extinction at ground level, a step of log(2) km transmits half the light.
  // The unit scattering table gives the sky full weight and the phase gives the sun a quarter.
  AtmosphereArgs args = {};
  args.planetRadius = kEarthRadiusKm;
  args.atmosphereThickness = 100.0f;
  args.rayleighScaleHeight = 8.0f;
  args.mieScaleHeight = 1.2f;
  args.mieScattering = vec3(1.0f);
  args.sunIlluminanceAerosol = vec3(1.0f);
  args.multiscatteringLutSize = 32;

  vec3 transmittance;
  const vec3 light = integrateAtmosphereStep(
    vec3(0.0f), vec3(0.0f, 0.0f, 1.0f), log(2.0f), vec3(1.0f, 0.0f, 0.0f),
    0.0f, vec3(0.25f), sun, sky, args, lut, transmittance);
  return all(abs(transmittance - 0.5f) < 1e-6f)
      && all(abs(light - 0.5f * (0.25f * sun + sky)) < 1e-6f);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void testAtmosphere(uniform Texture2D blockedSky, uniform Texture2D visibleSky, uniform RWStructuredBuffer<uint> results)
{
  const float kIntervals = 31.0f;
  results[0] = abs(multiscatteringSunCosine(0.0f) + 1.0f) < 1e-6f
            && abs(multiscatteringSunCosine(1.0f / kIntervals) + 11.0f / kIntervals) < 1e-6f
            && abs(multiscatteringSunCosine(4.0f / kIntervals) + 5.0f / kIntervals) < 1e-6f;

  // The last fourteen columns retain the linear daylight grid.
  bool daylight = true;
  for (int i = 18; i <= 31; ++i)
  {
    const float u = float(i) / kIntervals;
    daylight = daylight && abs(multiscatteringSunCosine(u) - (2.0f * u - 1.0f)) < 1e-6f;
  }
  results[1] = daylight;

  bool monotone = true;
  bool invertible = true;
  float previousMu = -2.0f;
  float previousU = -1.0f;
  const int kSamples = 512;
  for (int i = 0; i <= kSamples; ++i)
  {
    const float u = float(i) / float(kSamples);
    const float mu = 2.0f * u - 1.0f;
    const float mappedMu = multiscatteringSunCosine(u);
    const float mappedU = multiscatteringSunU(mu);
    monotone = monotone && mappedMu > previousMu && mappedU > previousU;
    invertible = invertible && abs(multiscatteringSunU(mappedMu) - u) < 1e-6f
                            && abs(multiscatteringSunCosine(mappedU) - mu) < 1e-6f;
    previousMu = mappedMu;
    previousU = mappedU;
  }
  results[2] = monotone;
  results[3] = invertible;

  const float altitudeKm = 0.1f;
  const float radius = 0.545f * kPi / 360.0f;
  const float horizon = testHorizonCosine(altitudeKm);
  const float elevation = asin(horizon);
  float visibleMu;
  results[4] = testGeometricHorizon(altitudeKm) && testGeometricHorizon(4.1f);

  // At 100 m the sun is still fully visible when its centre is horizontal.
  const float clear = atmosphereSunVisibility(altitudeKm, 0.0f, kEarthRadiusKm, radius, visibleMu);
  results[5] = clear == 1.0f && abs(visibleMu) < 1e-6f;
  results[6] = atmosphereSunVisibility(altitudeKm, horizon - 2.0f * radius, kEarthRadiusKm, radius, visibleMu) == 0.0f;

  const float bisected = atmosphereSunVisibility(altitudeKm, horizon, kEarthRadiusKm, radius, visibleMu);
  const float centroid = sin(elevation + 4.0f * radius / (3.0f * kPi));
  results[7] = abs(bisected - 0.5f) < 1e-4f && abs(visibleMu - centroid) < 1e-5f;

  // A chord half a radius above the centre cuts off a 120 degree sector minus its triangle.
  const float lowSun = sin(elevation - 0.5f * radius);
  const float partial = atmosphereSunVisibility(altitudeKm, lowSun, kEarthRadiusKm, radius, visibleMu);
  const float capFraction = 1.0f / 3.0f - sqrt(3.0f) / (4.0f * kPi);
  results[8] = abs(partial - capFraction) < 1e-4f && visibleMu > horizon && visibleMu < lowSun + radius;

  const float upper = atmosphereSunVisibility(altitudeKm, sin(elevation - radius), kEarthRadiusKm, radius, visibleMu);
  const float lower = atmosphereSunVisibility(altitudeKm, sin(elevation + radius), kEarthRadiusKm, radius, visibleMu);
  results[9] = abs(upper) < 1e-4f && abs(lower - 1.0f) < 1e-4f;

  const float hiddenRay = atmosphereSunVisibility(altitudeKm, lowSun, kEarthRadiusKm, 0.0f, visibleMu);
  const float highSun = sin(elevation + 0.5f * radius);
  const float clearRay = atmosphereSunVisibility(altitudeKm, highSun, kEarthRadiusKm, 0.0f, visibleMu);
  results[10] = hiddenRay == 0.0f && clearRay == 1.0f && abs(visibleMu - highSun) < 1e-6f;

  const float air = SunRefraction::kStandardRefractivity;
  const float degree = kPi / 180.0f;
  const SunRefraction::Disc straight = SunRefraction::refractDisc(kEarthRadiusKm, altitudeKm, 0.0f, elevation, radius);
  results[11] = straight.elevation == elevation && straight.verticalScale == 1.0f && abs(straight.horizon - elevation) < 1e-6f;

  // Independent integration of dh/ds = sin(e), de/ds = cos(e) (1/r + n'/n)
  // through the exponential atmosphere, with e measured from each local horizontal.
  const SunRefraction::Disc sea = SunRefraction::refractDisc(kEarthRadiusKm, altitudeKm, air, 0.0f, radius);
  const SunRefraction::Disc mountain = SunRefraction::refractDisc(kEarthRadiusKm, 4.1f, air, -2.0f * degree, radius);
  results[12] = abs(sea.horizon / degree + 0.28915f) < 0.0001f && abs(mountain.horizon / degree + 1.890765f) < 0.0001f;
  results[13] = abs(sea.elevation / degree - 0.467606f) < 0.003f && abs(0.545f * sea.verticalScale - 0.465238f) < 0.001f;
  const SunRefraction::Disc last = SunRefraction::refractDisc(kEarthRadiusKm, altitudeKm, air, -1.196303f * degree, radius);
  const SunRefraction::Disc highLast = SunRefraction::refractDisc(kEarthRadiusKm, 4.1f, air, -3.105065f * degree, radius);
  results[14] = abs(last.elevation + radius * last.verticalScale - last.horizon) < 1e-5f
             && abs(highLast.elevation + radius * highLast.verticalScale - highLast.horizon) < 1e-5f;
  const SunRefraction::Disc day = SunRefraction::refractDisc(kEarthRadiusKm, 4.1f, air, 0.7f, radius);
  results[15] = day.elevation == 0.7f && day.verticalScale == 1.0f;

  bool invertChord = true;
  for (int i = 0; i < 100; ++i)
  {
    const float h = 0.01f * float(i * i);
    const float m = SunRefraction::opticalHeight(kEarthRadiusKm, h, air);
    const SunRefraction::Sample sample = SunRefraction::sampleChord(kEarthRadiusKm, m, air);
    invertChord = invertChord && abs(sample.altitude - h) < 1e-5f && sample.distanceScale >= 1.0f;
  }
  results[16] = invertChord;

  bool setting = true;
  float previousTop = 1.0f;
  for (int i = 0; i <= 400; ++i)
  {
    const SunRefraction::Disc disc = SunRefraction::refractDisc(kEarthRadiusKm, 4.1f, air, -float(i) * 0.01f * degree, radius);
    const float limb = disc.elevation + radius * disc.verticalScale;
    setting = setting && limb < previousTop && (i == 0 || previousTop - limb < 0.03f * degree);
    previousTop = limb;
  }
  results[17] = setting;

  AtmosphereArgs args = {};
  args.airRefractivity = air;
  args.planetRadius = kEarthRadiusKm;
  args.atmosphereThickness = 100.0f;
  args.atmosphereRadius = kEarthRadiusKm + args.atmosphereThickness;
  args.sunAngularRadius = radius;
  args.transmittanceLutWidth = 512;
  args.transmittanceLutHeight = 128;
  bool mapped = true;
  for (int i = 0; i <= 40; ++i)
  {
    const float mu = sin((float(i) - 4.0f) * degree);
    float recoveredMu;
    float recoveredAltitude;
    const vec2 uv = transmittanceLutParamsToUv(4.1f, mu, args);
    uvToTransmittanceLutParams(uv, args, recoveredMu, recoveredAltitude);
    mapped = mapped && abs(mu - recoveredMu) < 1e-5f && abs(recoveredAltitude - 4.1f) < 1e-5f;
  }
  results[18] = mapped;

  bool aligned = true;
  bool split = true;
  for (int i = 0; i < 4; ++i)
  {
    const float eye = i == 0 ? 0.01f : i == 1 ? 0.1f : i == 2 ? 4.1f : 50.0f;
    const float limb = asin(SunRefraction::horizonCosine(kEarthRadiusKm, eye, air));
    aligned = aligned && skyViewLutElevationToV(limb, limb) == 0.5f;
    for (int j = 0; j < 256; ++j)
    {
      const float v = (float(j) + 0.5f) / 256.0f;
      const float angle = skyViewLutVToElevation(v, limb);
      aligned = aligned && abs(skyViewLutElevationToV(angle, limb) - v) < 1e-5f;
    }
    // At the innermost samples the sky bake offsets the apparent angle by the dip difference.
    for (int signY = -1; signY <= 1; signY += 2)
    {
      const float angle = skyViewLutVToElevation(0.5f + float(signY) * 0.5f / 256.0f, limb);
      const float traceAngle = angle + asin(testHorizonCosine(eye)) - limb;
      float nearT;
      float farT;
      const bool ground = intersectSphere(vec3(0.0f, eye, 0.0f), vec3(cos(traceAngle), sin(traceAngle), 0.0f),
        vec3(0.0f, -kEarthRadiusKm, 0.0f), kEarthRadiusKm, nearT, farT);
      split = split && ground == (signY < 0);
    }
  }
  results[19] = aligned;
  results[20] = split;

  const float dense = SunRefraction::groundRefractivity(1000.0f, 100.0f);
  const float large = SunRefraction::groundRefractivity(7600.0f, 100.0f);
  const SunRefraction::Disc smallPlanet = SunRefraction::refractDisc(1000.0f, 50.0f, dense, -24.0f * degree, 0.0f);
  const SunRefraction::Disc largePlanet = SunRefraction::refractDisc(7600.0f, 75.0f, large, -10.7f * degree, 0.0f);
  results[21] = SunRefraction::groundRefractivity(kEarthRadiusKm, 0.0f) == 0.0f
             && SunRefraction::groundRefractivity(kEarthRadiusKm, 1.0f) == air
             && dense == 2.0f * air && large < dense
             && smallPlanet.verticalScale > 0.1f && largePlanet.verticalScale > 0.1f;

  const AerosolProfile::Weights ground = AerosolProfile::evaluate(0.0f, 1.2f, 0.05f, 0.05f, 0.0f, 20.0f);
  results[22] = ground.density == 1.0f && ground.humidity == 0.0f;
  const AerosolProfile::Weights moist = AerosolProfile::evaluate(0.25f, 1.2f, 0.5f, 0.1f, 0.05f, 2.0f);
  const AerosolProfile::Weights dry = AerosolProfile::evaluate(0.25f, 1.2f, 0.5f, 0.1f, 0.05f, -2.0f);
  results[23] = moist.density == 1.0f && dry.density == 1.0f && moist.humidity == 0.25f && dry.humidity == 0.75f;
  const AerosolProfile::Weights tail = AerosolProfile::evaluate(1.7f, 1.2f, 0.5f, 0.1f, 0.05f, 2.0f);
  results[24] = abs(tail.density - 0.05f * exp(-1.0f)) < 1e-6f && tail.humidity == 0.0f;

  AtmosphereArgs layer = {};
  layer.mieBoundaryLayerHeight = 0.5f;
  layer.mieBoundaryLayerTransition = 0.1f;
  layer.mieHumidityInvHeight = -2.0f;
  layer.mieScaleHeight = 1.2f;
  layer.rayleighScaleHeight = 8.0f;
  layer.mieScattering = vec3(0.25f);
  layer.mieAbsorption = vec3(0.125f);
  layer.mieScatteringChange = vec3(-0.125f);
  layer.mieAbsorptionChange = vec3(0.0625f);
  layer.aerialPerspectiveAerosolScale = 2.0f;
  const AtmosphereMedium haze = sampleAtmosphereMedium(0.25f, aerialPerspectiveMediumArgs(layer));
  results[25] = all(haze.mieScattering == vec3(0.3125f)) && all(haze.extinction == vec3(0.65625f));
  const AerosolProfile::Weights manual = AerosolProfile::evaluate(1.2f, 1.2f, 0.0f, 0.0f, 1.0f, 0.0f);
  results[26] = abs(manual.density - exp(-1.0f)) < 1e-6f && manual.humidity == 0.0f;

  // With no tail, a symmetric smooth top has the same integral as a sharp cap.
  const AerosolProfile::SolarMarch march = AerosolProfile::solarMarch(kEarthRadiusKm, 0.01f,
    kEarthRadiusKm + 0.01f, 99.99f, 0.45f);
  int layerIndex = 0;
  float column = 0.0f;
  float previous = 0.0f;
  for (int i = 0; i < AerosolProfile::kSolarSteps + march.extraSteps; ++i)
  {
    const AerosolProfile::SolarStep step = AerosolProfile::nextStep(march, i, layerIndex);
    layerIndex += step.layerStep;
    const float z = 0.01f + 0.5f * (previous + step.end) * 99.99f;
    column += (step.end - previous) * 99.99f * AerosolProfile::evaluate(z, 1.2f, 0.35f, 0.1f, 0.0f, 0.0f).density;
    previous = step.end;
  }
  results[27] = abs(column - 0.34f) < 0.001f && previous == 1.0f && layerIndex == march.extraSteps;
  const AerosolProfile::SolarMarch grazing = AerosolProfile::solarMarch(kEarthRadiusKm, 1.0f, -100.0f, 1200.0f, 0.45f);
  bool ordered = true;
  bool entered = false;
  bool exited = false;
  previous = 0.0f;
  layerIndex = 0;
  for (int i = 0; i < AerosolProfile::kSolarSteps + grazing.extraSteps; ++i)
  {
    const AerosolProfile::SolarStep step = AerosolProfile::nextStep(grazing, i, layerIndex);
    ordered = ordered && step.end >= previous;
    entered = entered || abs(step.end - grazing.entry) < 1e-6f;
    exited = exited || abs(step.end - (grazing.entry + grazing.length)) < 1e-6f;
    layerIndex += step.layerStep;
    previous = step.end;
  }
  results[28] = ordered && entered && exited && previous == 1.0f && layerIndex == grazing.extraSteps
             && grazing.entry > 0.0f && grazing.length > 0.0f && grazing.entry + grazing.length < 1.0f
             && abs(grazing.entry + 0.5f * grazing.length - 100.0f / 1200.0f) < 1e-6f;
  results[29] = AerosolProfile::solarMarch(kEarthRadiusKm, 1.0f, 0.0f, 1200.0f, 0.45f).extraSteps == 0
             && AerosolProfile::solarMarch(kEarthRadiusKm, 0.0f, 0.0f, 1200.0f, 0.0f).extraSteps == 0;

  // On the top row only outward rays share d = 0. Inward rays still traverse air.
  args.atmosphereThickness = 10.0f;
  args.atmosphereRadius = kEarthRadiusKm + args.atmosphereThickness;
  const float shallow = sin(-degree);
  const vec2 topUv = transmittanceLutParamsToUv(args.atmosphereThickness, shallow, args);
  float topCosine;
  float topAltitude;
  uvToTransmittanceLutParams(topUv, args, topCosine, topAltitude);
  results[30] = abs(topCosine - shallow) < 1e-5f && abs(topAltitude - args.atmosphereThickness) < 1e-5f;

  // A ray from 20 km misses a 10 km atmosphere at -3 degrees and enters it at -4.
  args.viewAltitude = 20.0f;
  const float down = sin(-4.0f * degree);
  const float entryMu = sunCosineAtAtmosphereEntry(down, args);
  const SunRefraction::Disc entryDisc = SunRefraction::refractDisc(kEarthRadiusKm, args.atmosphereThickness,
    air, asin(entryMu), 0.0f);
  const float eyeRadius = kEarthRadiusKm + SunRefraction::opticalHeight(kEarthRadiusKm, args.viewAltitude, air);
  const float topRadius = kEarthRadiusKm + SunRefraction::opticalHeight(kEarthRadiusKm, args.atmosphereThickness, air);
  results[31] = sunCosineAtAtmosphereEntry(sin(-3.0f * degree), args) == 1.0f
             && sunCosineAtAtmosphereEntry(-down, args) == 1.0f && entryMu < 0.0f
             && abs(eyeRadius * cos(4.0f * degree) - topRadius * cos(entryDisc.elevation)) < 0.002f;
  args.airRefractivity = 0.0f;
  const float straightEntry = sunCosineAtAtmosphereEntry(down, args);
  results[32] = straightEntry < 0.0f && abs((kEarthRadiusKm + args.viewAltitude) * cos(4.0f * degree)
             - args.atmosphereRadius * sqrt(1.0f - straightEntry * straightEntry)) < 0.002f;
  results[33] = SunRefraction::projectedArea(-degree, degree, 0.8f) == 0.0f
             && abs(SunRefraction::projectedArea(0.0f, degree, 0.8f) - 0.4f) < 1e-6f
             && abs(SunRefraction::projectedArea(degree, degree, 0.8f) - 0.8f) < 1e-6f;

  const vec3 blocked = vec3(0.0f);
  const vec3 red = vec3(0.25f, 0.0f, 0.0f);
  results[34] = testAerialStep(blockedSky, blocked, blocked);
  results[35] = testAerialStep(blockedSky, red, blocked);
  results[36] = testAerialStep(visibleSky, blocked, red);
  results[37] = testAerialStep(visibleSky, red, vec3(0.0f, 0.5f, 0.75f));
  results[38] = testAerialStep(visibleSky, blocked, vec3(0.0f, 0.0f, 1e-5f));
}
