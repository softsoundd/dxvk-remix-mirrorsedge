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

extern "C" void testHairCard(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

int main() {
  constexpr const char* kCases[] = {
    "Align local Y with the strand on stretched, mirrored UVs",
    "Reduce anisotropy when adjacent strands disagree",
    "Fall back to the ordinary frame for degenerate tangents",
    "Round-trip every hair angle and level without disturbing adjacent fields",
    "Preserve signed anisotropy for ordinary opaque materials",
    "Retain the strand angle under a partial decal",
    "Clear the hair frame when a decal covers the hair or cancels its anisotropy",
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
  testHairCard(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
