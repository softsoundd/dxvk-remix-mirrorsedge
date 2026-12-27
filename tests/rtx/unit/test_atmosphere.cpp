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
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>

#include "atmosphere_cpu.h"

namespace {
  struct ScatteringLut final : ITexture {
    bool m_wasRead = false;

    void Load(const int32_t*, void* pData, size_t) override {
      m_wasRead = true;
      *static_cast<float4*>(pData) = float4(1.0f);
    }

    TextureDimensions GetDimensions(int) override { std::exit(EXIT_FAILURE); }
    void Sample(SamplerState, const float*, void*, size_t) override { std::exit(EXIT_FAILURE); }
    void SampleLevel(SamplerState, const float*, float, void*, size_t) override { std::exit(EXIT_FAILURE); }
  };
}

int main() {
  constexpr const char* kCases[] = {
    "Keep the multiple scattering grid anchored at the twilight boundaries",
    "Keep daylight samples at their original solar elevations",
    "Map the multiple scattering grid monotonically in both directions",
    "Recover the solar cosine and texture coordinate between grid points",
    "Resolve the geometric horizon at street and cloud altitudes",
    "Keep the whole sun visible above the local horizon",
    "Hide the whole disc below the local horizon",
    "Place the light of a bisected solar disc at the semicircle centroid",
    "Account for the visible circular segment when only the upper limb remains",
    "Handle both tangencies of the solar disc to the horizon",
    "Keep individual rays unfiltered across a partially visible disc",
    "Turn off refraction for straight rays",
    "Match the refracted horizon at rooftop and mountain altitudes",
    "Lift and flatten the setting sun at 100 m",
    "Place the last sliver on the refracted horizon at both altitudes",
    "Preserve high-sun directions and disc shape",
    "Recover the physical altitude and path length scale along the optical chord",
    "Keep the upper limb moving continuously through sunset",
    "Round-trip the extended solar transmittance coordinates",
    "Anchor the centre row boundary of the sky view at the apparent horizon",
    "Sample sky and ground on opposite sides of the limb at all camera heights",
    "Bound ray curvature under extreme artistic densities on custom planets",
    "Preserve the ground visibility of a shallow aerosol layer",
    "Concentrate water uptake at the humid end for either humidity gradient",
    "Keep free troposphere aerosol independent of the humidity change",
    "Scale both aerosol endpoints together in aerial perspective",
    "Preserve the exponential aerosol profile in Manual mode",
    "Resolve a shallow inversion along the direct solar ray",
    "Visit both aerosol boundaries in order along a descending solar ray",
    "Skip the extra solar samples above the layer and in Manual mode",
    "Preserve shallow inward solar rays at the atmosphere top",
    "Clip refracted rays from space to the shell and preserve their optical impact parameter",
    "Preserve the straight chord for solar rays from space with refraction disabled",
    "Clip the projected area of a flattened solar disc at the apparent horizon",
    "Keep extinction when both sun and sky are blocked",
    "Keep direct sunlight when the sky is blocked",
    "Keep red sky light when the sun is blocked",
    "Combine independently tinted sunlight and sky light",
    "Keep faint sky light transmitted through a single blue channel",
  };

  uint32_t results[std::size(kCases)] = {};
  ScatteringLut blockedSky;
  ScatteringLut visibleSky;
  ComputeVaryingInput dispatch = {};
  dispatch.endGroupID = uint3(1, 1, 1);
  struct {
    Texture2D<float4> blockedSky;
    Texture2D<float4> visibleSky;
    RWStructuredBuffer<uint32_t> results;
  } params = { { &blockedSky }, { &visibleSky }, { results, std::size(results) } };
  testAtmosphere(&dispatch, &params, nullptr);

  if (blockedSky.m_wasRead) {
    std::cerr << "FAILED: The blocked sky triggered a multiple scattering lookup\n";
    return -1;
  }
  if (!visibleSky.m_wasRead) {
    std::cerr << "FAILED: The visible sky skipped the multiple scattering lookup\n";
    return -1;
  }

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
