/*
* Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

// Transmittance LUT computation for Hillaire atmospheric scattering
// Precomputes transmittance from any point in atmosphere looking in any direction

#include "rtx/pass/atmosphere/atmosphere_common.slangh"

layout(binding = 0)
ConstantBuffer<AtmosphereArgs> atmosphereArgs;

layout(binding = 1, rgba16f)
RWTexture2D<float4> transmittanceLutOutput;

// The table is indexed by geometric solar direction. Trace the corresponding curved
// ray once here, so a scattering step still needs just one filtered lookup.
vec4 computeTransmittance(float altitude, float mu, AtmosphereArgs args)
{
  altitude = clamp(altitude, 0.0f, args.atmosphereThickness);
  const float radius = args.planetRadius;
  const float refractivity = args.airRefractivity;
  float projectedArea = 1.0f;
  if (refractivity > 0.0f)
  {
    const SunRefraction::Disc disc = SunRefraction::refractDisc(
      radius, altitude, refractivity, asin(clamp(mu, -1.0f, 1.0f)), args.sunAngularRadius);

    // Resolved disc pixels use RGB directly, so keep it continuous across the tangent.
    projectedArea = SunRefraction::projectedArea(disc.elevation - disc.horizon, args.sunAngularRadius, disc.verticalScale);
    mu = sin(max(disc.elevation, disc.horizon));
  }

  // March the optical chord. Its signed coordinate starts negative when looking
  // down, and the tangent is crossed without splitting the integration interval.
  const float eye = SunRefraction::opticalHeight(radius, altitude, refractivity);
  const float top = SunRefraction::opticalHeight(radius, args.atmosphereThickness, refractivity);
  const float m = radius + eye;
  const float start = m * mu;
  const float span = sqrt(max(0.0f, start * start + (top - eye) * (m + radius + top))) - start;
  const AerosolProfile::SolarMarch march = AerosolProfile::solarMarch(radius, eye, start, span, args.mieLayerOpticalTop);
  vec3 opticalDepth = vec3(0.0f);
  float segmentStart = 0.0f;
  int layerIndex = 0;
  for (int i = 0; i < AerosolProfile::kSolarSteps + march.extraSteps; ++i)
  {
    const AerosolProfile::SolarStep step = AerosolProfile::nextStep(march, i, layerIndex);
    layerIndex += step.layerStep;
    const float segmentEnd = step.end;
    const float du = (segmentEnd - segmentStart) * span;
    const float t = (segmentStart + segmentEnd) * 0.5f * span;
    segmentStart = segmentEnd;

    const float delta = t * (2.0f * start + t);
    const float height = eye + delta / (sqrt(m * m + delta) + m);
    const SunRefraction::Sample point = SunRefraction::sampleChord(radius, height, refractivity);
    opticalDepth += sampleAtmosphereMedium(point.altitude, args).extinction * (du * point.distanceScale);
  }

  return vec4(exp(-min(opticalDepth, vec3(1e3f))), saturate(projectedArea));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 threadId : SV_DispatchThreadID)
{
  AtmosphereArgs args = atmosphereArgs;

  if (threadId.x >= args.transmittanceLutWidth || threadId.y >= args.transmittanceLutHeight)
  {
    return;
  }

  vec2 uv = (vec2(threadId) + 0.5f) / vec2(args.transmittanceLutWidth, args.transmittanceLutHeight);

  float viewZenithCosAngle;
  float altitude;
  uvToTransmittanceLutParams(uv, args, viewZenithCosAngle, altitude);

  transmittanceLutOutput[threadId] = computeTransmittance(altitude, viewZenithCosAngle, args);
}
