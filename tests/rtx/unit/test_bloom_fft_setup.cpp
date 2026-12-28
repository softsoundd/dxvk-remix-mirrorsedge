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
#include <cstdlib>
#include <iostream>

#include "bloom_fft_setup_cpu.h"

namespace {
  constexpr int kImageSize = 8;
  constexpr int kBufferSize = 16;

  struct Impulse final : IRWTexture {
    int m_x = 0;
    int m_y = 0;
    int m_inset = 0;
    float4 m_output[kBufferSize][kBufferSize] = {};

    void Load(const int32_t* p, void* pData, size_t) override {
      if (p[0] < m_inset || p[1] < m_inset || p[0] >= kImageSize - m_inset || p[1] >= kImageSize - m_inset) {
        std::cerr << "Read outside the active bloom image\n";
        std::exit(EXIT_FAILURE);
      }
      *static_cast<float4*>(pData) = float4(p[0] == m_x && p[1] == m_y ? 1.0f : 0.0f);
    }

    void* refAt(const uint32_t* p) override { return &m_output[p[1]][p[0]]; }
    TextureDimensions GetDimensions(int) override { std::exit(EXIT_FAILURE); }
    void Sample(SamplerState, const float*, void*, size_t) override { std::exit(EXIT_FAILURE); }
    void SampleLevel(SamplerState, const float*, float, void*, size_t) override { std::exit(EXIT_FAILURE); }
  };
}

int main() {
  ComputeVaryingInput dispatch = {};
  dispatch.endGroupID = uint3(1, 1, 1);

  // Sweep a single bright pixel past the texel centres at the near and coarse buffers' fractional scales.
  struct Case {
    float scale;
    int inset;
  };
  constexpr Case kCases[] = {
    { 0.7f * 1024 / 1080, 0 },
    { 0.7f * 1024 / 2160, 0 },
    { 0.7f * 2048 / 1080, 0 },
    { 0.125f / 0.7f, 1 },
    // At minimum padding, the tent has one texel on either side before the phase shift.
    { float(kBufferSize - 2) / kImageSize, 0 },
  };
  for (const auto& [scale, inset] : kCases) {
    Impulse image;
    image.m_inset = inset;

    for (int i = 0; i < 32; i++) {
      image.m_x = (i & 1) ? image.m_inset : kImageSize / 2;
      image.m_y = (i & 1) ? kImageSize - 1 - image.m_inset : kImageSize / 2;
      const float phase = float(i) / 32.0f - 0.5f;
      const float offset = 0.5f * (kBufferSize - kImageSize * scale);
      const float2 origin(offset + phase, offset - phase);
      BloomFftSetupArgs_0 args = { uint2(kBufferSize), uint2(kImageSize), scale, 1.0f, origin, uint2(image.m_inset) };
      GlobalParams_0 params = { { &image }, { &image }, &args };
      testBloomFftSetup(&dispatch, nullptr, &params);

      double flux = 0.0;
      double dx = 0.0;
      double dy = 0.0;
      for (int y = 0; y < kBufferSize; y++) {
        for (int x = 0; x < kBufferSize; x++) {
          const double value = image.m_output[y][x].x;
          flux += value;
          dx += value * (x + 0.5 - origin.x - (image.m_x + 0.5) * scale);
          dy += value * (y + 0.5 - origin.y - (image.m_y + 0.5) * scale);
        }
      }

      // One source pixel covers scale squared buffer texels and its centroid stays at the mapped pixel centre.
      if (!(std::abs(flux / (scale * scale) - 1.0) < 1e-5 && std::abs(dx / flux) < 1e-5 && std::abs(dy / flux) < 1e-5)) {
        std::cerr << "Bloom impulse drifted at scale " << scale << " and phase " << phase
                  << " with flux " << flux << " and offset (" << dx / flux << ", " << dy / flux << ")\n";
        return EXIT_FAILURE;
      }
    }
  }
  return EXIT_SUCCESS;
}
