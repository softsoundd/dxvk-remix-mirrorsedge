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

extern "C" void testIndirectLightSampling(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

int main() {
  constexpr const char* kCases[] = {
    "Skip visibility for a dark sample",
    "Preserve ReSTIR GI hit distance",
    "Preserve height map debug output",
    "Select the only contributing light on a zero draw",
    "Keep triangle 65535 distinct from an invalid light",
    "Light from a retained triangle without cache feedback",
    "Keep the analytical light and its feedback",
    "Use a fresh triangle without an analytical light",
    "Skip visibility for a zero PDF",
    "Preserve dim single-channel lighting without a feedback ID",
    "Reject a pair with no weight",
    "Select the correct cached triangle at both ends of every slot",
    "Keep an empty cache slot's PDF at zero",
    "Preserve a small positive PDF in a retained sample",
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
  testIndirectLightSampling(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
