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
#include <iostream>
#include <iterator>

extern "C" void testAtmosphere(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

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
  };

  uint32_t results[std::size(kCases)] = {};
  struct {
    uint32_t startGroup[3];
    uint32_t endGroup[3];
  } dispatch = { { 0, 0, 0 }, { 1, 1, 1 } };
  struct {
    uint32_t* pData;
    size_t count;
  } params = { results, std::size(results) };
  testAtmosphere(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
