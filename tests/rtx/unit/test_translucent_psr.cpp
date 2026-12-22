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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>

extern "C" void testTranslucentPsr(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

int main() {
  struct Expectation {
    const char* pName;
    float values[4];
  };

  // A clear thin wall at normal incidence includes all internal reflections.
  constexpr float kFresnel = 0.04f;
  constexpr float kReflection = 2.0f * kFresnel / (1.0f + kFresnel);
  constexpr float kTransmission = 1.0f - kReflection;
  constexpr float kLayer = 0.75f;
  constexpr Expectation kExpected[] = {
    { "Thin wall", { kReflection, kTransmission, 1, -1 } },
    { "Thin wall medium and disocclusion", { 0, 1, 1, 0 } },
    { "Reflection selected", { 1, 1, 0, kFresnel } },
    { "Transmission selected", { 1, 1, 1, 1.0f - kFresnel } },
    { "Reflection disabled", { 0, 1, 1, 1 } },
    { "Transmission disabled", { 1, 0, 1, 1 } },
    { "Outside PSR range", { 0, 0, 1, 1 } },
    { "Incident lobe selection", { 1, 0.0498304f, 1, 1 } },
    { "Solid refraction", { -0.4714045f, 0, -0.8819171f, 0.7071068f } },
    { "Total internal reflection", { 1, 0, 1, 0 } },
    { "Exiting a solid", { kFresnel, (1.0f - kFresnel) * kLayer, (1.0f - kFresnel) * 0.25f, 0 } },
    { "Two layer crossings", { kReflection * kLayer * kLayer, kTransmission * kLayer * kLayer,
      0.25f * (1.0f + kReflection * kLayer), 0 } },
    { "Degenerate direction", { 0, 0, 0.25f, 1 } },
    { "Animated water history", { 0, 0, 1, 1 } },
  };

  float results[std::size(kExpected)][4] = {};
  struct {
    uint32_t startGroup[3];
    uint32_t endGroup[3];
  } dispatch = { { 0, 0, 0 }, { 1, 1, 1 } };
  struct {
    float (*pData)[4];
    size_t count;
  } params = { results, std::size(results) };
  testTranslucentPsr(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kExpected); ++i) {
    for (size_t j = 0; j < std::size(results[i]); ++j) {
      const float actual = results[i][j];
      const float expected = kExpected[i].values[j];
      if (!std::isfinite(actual) || std::abs(actual - expected) > 1.0e-5f) {
        std::cerr << kExpected[i].pName << " [" << j << "]: expected " << expected << ", got " << actual << '\n';
        return -1;
      }
    }
  }
  return 0;
}
