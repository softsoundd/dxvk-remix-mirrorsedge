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

extern "C" void testCloudMarch(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

int main() {
  constexpr const char* kCases[] = {
    "Keep the span with horizon bias off",
    "Keep the span when the horizon shift is zero",
    "Skip a span ending at the near fade limit",
    "Keep a span crossing the near fade limit",
    "Count samples even in a fully faded span",
    "Keep nearby clouds at partial positive bias",
    "Skip a span starting at the far fade limit",
    "Keep a span crossing the far fade limit",
    "Keep distant clouds at partial negative bias",
    "Stop before the cloud base",
    "Stop exactly at the cloud base",
    "Enter the cloud layer",
    "Respect the maximum march distance",
    "Skip a disabled layer",
    "Clip the far side of the layer against the planet",
    "Stop at the eye inside the layer",
    "Start inside the layer looking down",
    "Allow history when the entire crossing fades out",
    "Skip the march when the scene clips the crossing at the fade limit",
    "Count the clipped sample in the debug view",
    "March when the scene leaves part of the crossing visible",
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
  testCloudMarch(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
