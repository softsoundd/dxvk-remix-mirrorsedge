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

// Sky View LUT computation for Hillaire atmospheric scattering
// Precomputes sky appearance for different view directions from camera position

#include "rtx/pass/atmosphere/atmosphere_common.slangh"

layout(binding = 0)
ConstantBuffer<AtmosphereArgs> atmosphereArgs;

layout(binding = 1)
Texture2D<float4> transmittanceLutInput;

layout(binding = 2)
Texture2D<float4> multiscatteringLutInput;

layout(binding = 3, rgba16f)
RWTexture2D<float4> skyViewLutOutput;

layout(binding = 4)
Texture2D<float4> aerosolPhaseLutInput;

vec3 computeSkyView(vec2 uv, AtmosphereArgs args) {
  // Camera on the local vertical at the configured altitude, in Y-up space.
  const vec3 cameraPos = vec3(0.0f, max(args.viewAltitude, kPlanetRadiusOffset), 0.0f);

  // uv.x maps linearly to azimuth; uv.y uses the paper's Section 5.3 latitude compression, which
  // concentrates texels near the horizon where the sky has its highest visual frequency.
  const float azimuth = uv.x * 2.0f * kPi;
  const float horizon = asin(args.horizonCosine);
  const float apparent = skyViewLutVToElevation(uv.y, horizon);
  float elevation = apparent;
  if (args.airRefractivity > 0.0f) {
    // Put the virtual ground edge at the same apparent horizon as the disc. Keep
    // the straight sky march away from the limb and leave scene geometry alone.
    const float h = cameraPos.y;
    const float tangent = -sqrt(h * (2.0f * args.planetRadius + h)) / (args.planetRadius + h);
    const float weight = 1.0f - smoothstep(0.0f, 0.08726646f, abs(elevation - horizon));
    elevation += (asin(tangent) - horizon) * weight;
  }

  const vec3 horizontal = vec3(cos(azimuth), 0.0f, sin(azimuth));
  const vec3 viewDir = horizontal * cos(elevation) + vec3(0.0f, sin(elevation), 0.0f);
  const vec3 apparentDir = horizontal * cos(apparent) + vec3(0.0f, sin(apparent), 0.0f);

  return evalAtmosphereRadiance(
    cameraPos,
    viewDir,
    args.sunDirection,
    args,
    transmittanceLutInput,
    multiscatteringLutInput,
    aerosolPhaseLutInput,
    int(args.skyViewStepCount),
    clamp(dot(apparentDir, args.sunDirection), -1.0f, 1.0f)
  );
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 threadId : SV_DispatchThreadID) {
  AtmosphereArgs args = atmosphereArgs;

  if (threadId.x >= args.skyViewLutWidth || threadId.y >= args.skyViewLutHeight) {
    return;
  }

  vec2 uv = (vec2(threadId) + 0.5f) / vec2(args.skyViewLutWidth, args.skyViewLutHeight);
  vec3 skyColor = computeSkyView(uv, args);
  // The lat-long exporter needs the baked horizon, including any camera height.
  skyViewLutOutput[threadId] = float4(skyColor, args.horizonCosine);
}
