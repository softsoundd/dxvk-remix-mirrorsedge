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
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>

#include "pom_trace_cpu.h"

namespace {
  struct HeightMap final : ITexture {
    static constexpr int kMipCount = 5;
    const bool m_isRamp;

    explicit HeightMap(bool isRamp) : m_isRamp(isRamp) { }

    TextureDimensions GetDimensions(int mip) override {
      const int level = std::clamp(mip, 0, kMipCount - 1);
      TextureDimensions dims = {};
      dims.numberOfLevels = kMipCount;
      dims.width = 16u >> level;
      dims.height = 28u >> level;
      return dims;
    }

    void SampleLevel(SamplerState, const float* pUv, float level, void* pData, size_t) override {
      if (!std::isfinite(pUv[0]) || !std::isfinite(pUv[1]) || !(level >= 0 && level < kMipCount)) {
        std::cerr << "Invalid height sample at " << pUv[0] << ", " << pUv[1] << " mip " << level << '\n';
        std::exit(EXIT_FAILURE);
      }

      // Each mip stores a texel's maximum height, which the ramp reaches at its right edge.
      const float width = float(GetDimensions(int(level)).width);
      const float height = m_isRamp ? (std::floor(pUv[0] * width) + 1.0f) / width : 0.5f;
      *static_cast<float4*>(pData) = float4(height);
    }

    void Load(const int32_t*, void*, size_t) override { std::exit(EXIT_FAILURE); }
    void Sample(SamplerState, const float*, void*, size_t) override { std::exit(EXIT_FAILURE); }
  };
}

int main() {
  struct ExpectedHit {
    const char* pName;
    float u;
    float height;
    bool sampled = true;
  };

  constexpr uint32_t kMaxIterations = 64;
  constexpr float kBackwardU = 8.0f - 0.00005f * 0.5f;

  // On the ramp, U = U0 + t * dU and the height is 1 - t.
  constexpr float kCoarseRampHit = (0.1875f + 0.3125f) / (1.0f + 0.3125f);

  constexpr ExpectedHit kExpected[] = {
    { "Normal incidence", 0.5f, 0.5f },
    { "Parallel to V plane", 0.625f, 0.5f },
    { "First coarse cell", 0.5f, 0.5f },
    { "Coarse cell boundary", 0.625f, 0.5f },
    { "Footprint larger than the map", 0.5f, 0.5f },
    { "Wrapped coordinates", 0.3125f, 0.5f },
    { "Oblique ray with a one-texel footprint", 0.437f, 0.5f },
    { "Oblique ray with a two-texel footprint", 0.437f, 0.5f },
    { "Ramp at normal incidence", 0.40625f, 0.40625f },
    { "Ramp across texels", 0.4f, 0.4f },
    { "Ramp across texels in reverse", 1.0f / 3.0f, 1.0f / 3.0f },
    { "Ramp across coarse cells", kCoarseRampHit, kCoarseRampHit },
    { "Backward from a repeat boundary", kBackwardU, 0.5f },
    { "Backward from a coarse repeat boundary", kBackwardU, 0.5f },
    { "Backward across non-power-of-two rows", 0.5f, 0.5f },
    { "Outward ray", 0.6875f, 1.0f, false },
    { "Tangent ray", 0.5f, 0.25f, false },
    { "Degenerate tangent frame", 0.5f, 0.25f, false },
  };

  float4 hits[std::size(kExpected)] = {};
  HeightMap pane(false);
  HeightMap ramp(true);
  ComputeVaryingInput dispatch = {};
  dispatch.endGroupID = uint3(1, 1, 1);
  struct {
    Texture2D<float4> pane;
    Texture2D<float4> ramp;
    SamplerState sampler;
    RWStructuredBuffer<float4> hits;
    uint32_t maxIterations;
  } params = { { &pane }, { &ramp }, {}, { hits, std::size(hits) }, kMaxIterations };
  testPomTrace(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(hits); ++i) {
    const auto& expected = kExpected[i];
    const auto& hit = hits[i];
    const bool validCount = expected.sampled ? hit.w > 0 && hit.w < kMaxIterations : hit.w == 0;
    if (!(std::abs(hit.x - expected.u) < 1e-6f && std::abs(hit.y - 0.5f) < 1e-6f &&
          std::abs(hit.z - expected.height) < 1e-6f && validCount)) {
      std::cerr << expected.pName << ": expected " << expected.u << ", 0.5, " << expected.height
                << ", got " << hit.x << ", " << hit.y << ", " << hit.z
                << " after " << hit.w << " samples\n";
      return -1;
    }
  }
  return 0;
}
