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
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "rtx/pass/hdr_analysis/hdr_analysis_constants.h"

// Holds the HDR analysis overlay's colour science and scales, which need no device, so the unit tests can cover them.
// See documentation/Hdr.md, "Analysis".
namespace dxvk::hdrAnalysis {

  struct Chromaticity {
    float x = 0.0f;
    float y = 0.0f;
  };

  // Holds a matrix's rows.
  using Matrix3x3 = std::array<float, 9>;
  using Rgb = std::array<float, 3>;

  struct Primaries {
    Chromaticity red;
    Chromaticity green;
    Chromaticity blue;
    Chromaticity white;
  };

  inline constexpr Chromaticity kD65 = { 0.3127f, 0.3290f };
  inline constexpr Primaries kBt709Primaries = { { 0.640f, 0.330f }, { 0.300f, 0.600f }, { 0.150f, 0.060f }, kD65 };
  inline constexpr Primaries kDciP3Primaries = { { 0.680f, 0.320f }, { 0.265f, 0.690f }, { 0.150f, 0.060f }, kD65 };
  inline constexpr Primaries kBt2020Primaries = { { 0.708f, 0.292f }, { 0.170f, 0.797f }, { 0.131f, 0.046f }, kD65 };

  inline constexpr float kSpectralLocusFirstNm = 380.0f;
  inline constexpr float kSpectralLocusStepNm = 5.0f;

  // The shaders read the same table, so the diagram's fill and its outline agree.
  inline constexpr std::array<Chromaticity, HDR_ANALYSIS_SPECTRAL_LOCUS_COUNT> kSpectralLocus = { {
    HDR_ANALYSIS_SPECTRAL_LOCUS_XY
  } };

  // Returns the locus at a wavelength between two of its points, interpolated linearly.
  // Wavelengths outside the locus are clamped to it.
  inline Chromaticity spectralLocusAt(float wavelengthNm) {
    const float lastIndex = float(kSpectralLocus.size() - 1);
    const float position = std::clamp((wavelengthNm - kSpectralLocusFirstNm) / kSpectralLocusStepNm, 0.0f, lastIndex);
    const size_t index = std::min(size_t(position), kSpectralLocus.size() - 2);
    const float fraction = position - float(index);
    const Chromaticity& a = kSpectralLocus[index];
    const Chromaticity& b = kSpectralLocus[index + 1];
    return { a.x + (b.x - a.x) * fraction, a.y + (b.y - a.y) * fraction };
  }

  inline Chromaticity xyToUv(Chromaticity xy) {
    const float denominator = -2.0f * xy.x + 12.0f * xy.y + 3.0f;
    return { 4.0f * xy.x / denominator, 9.0f * xy.y / denominator };
  }

  inline Matrix3x3 multiply(const Matrix3x3& a, const Matrix3x3& b) {
    Matrix3x3 product = { };
    for (size_t row = 0; row < 3; row++) {
      for (size_t column = 0; column < 3; column++) {
        for (size_t k = 0; k < 3; k++) {
          product[row * 3 + column] += a[row * 3 + k] * b[k * 3 + column];
        }
      }
    }
    return product;
  }

  inline Rgb transform(const Matrix3x3& m, const Rgb& v) {
    return { m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
             m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
             m[6] * v[0] + m[7] * v[1] + m[8] * v[2] };
  }

  inline Matrix3x3 inverse(const Matrix3x3& m) {
    const float determinant = m[0] * (m[4] * m[8] - m[5] * m[7])
                            - m[1] * (m[3] * m[8] - m[5] * m[6])
                            + m[2] * (m[3] * m[7] - m[4] * m[6]);
    const float scale = 1.0f / determinant;
    return { (m[4] * m[8] - m[5] * m[7]) * scale, (m[2] * m[7] - m[1] * m[8]) * scale, (m[1] * m[5] - m[2] * m[4]) * scale,
             (m[5] * m[6] - m[3] * m[8]) * scale, (m[0] * m[8] - m[2] * m[6]) * scale, (m[2] * m[3] - m[0] * m[5]) * scale,
             (m[3] * m[7] - m[4] * m[6]) * scale, (m[1] * m[6] - m[0] * m[7]) * scale, (m[0] * m[4] - m[1] * m[3]) * scale };
  }

  // Returns the matrix from linear RGB in a gamut to CIE XYZ, which puts the gamut's white at Y = 1.
  inline Matrix3x3 rgbToXyz(const Primaries& primaries) {
    const auto xyz = [](Chromaticity c) {
      return Rgb { c.x / c.y, 1.0f, (1.0f - c.x - c.y) / c.y };
    };

    const Rgb r = xyz(primaries.red);
    const Rgb g = xyz(primaries.green);
    const Rgb b = xyz(primaries.blue);
    const Matrix3x3 unscaled = { r[0], g[0], b[0],
                                 r[1], g[1], b[1],
                                 r[2], g[2], b[2] };

    const Rgb scale = transform(inverse(unscaled), xyz(primaries.white));
    Matrix3x3 result = unscaled;
    for (size_t row = 0; row < 3; row++) {
      for (size_t column = 0; column < 3; column++) {
        result[row * 3 + column] *= scale[column];
      }
    }
    return result;
  }

  inline constexpr Matrix3x3 kBt709ToXyz = { HDR_ANALYSIS_BT709_TO_XYZ };
  inline constexpr Matrix3x3 kBt2020ToXyz = { HDR_ANALYSIS_BT2020_TO_XYZ };
  inline constexpr Matrix3x3 kXyzToBt709 = { HDR_ANALYSIS_XYZ_TO_BT709 };
  inline constexpr Matrix3x3 kBt2020ToBt709 = { HDR_ANALYSIS_BT2020_TO_BT709 };
  inline constexpr Matrix3x3 kBt2020ToDciP3 = { HDR_ANALYSIS_BT2020_TO_DCI_P3 };

  // Returns the narrowest of BT.709, DCI-P3 and BT.2020 that holds a linear BT.2020 colour, as the shaders decide it.
  inline uint32_t classifyGamut(const Rgb& bt2020) {
    const float tolerance = -HDR_ANALYSIS_GAMUT_TOLERANCE * std::max({ bt2020[0], bt2020[1], bt2020[2] });
    const auto inside = [tolerance](const Rgb& rgb) {
      return rgb[0] >= tolerance && rgb[1] >= tolerance && rgb[2] >= tolerance;
    };

    if (inside(transform(kBt2020ToBt709, bt2020))) {
      return HDR_ANALYSIS_GAMUT_BT709;
    }
    if (inside(transform(kBt2020ToDciP3, bt2020))) {
      return HDR_ANALYSIS_GAMUT_DCI_P3;
    }
    return HDR_ANALYSIS_GAMUT_BT2020;
  }

  // Returns the SMPTE ST 2084 code for a luminance in nits.
  inline float pqEncode(float nits) {
    const float m1 = 2610.0f / 16384.0f;
    const float m2 = 128.0f * (2523.0f / 4096.0f);
    const float c1 = 3424.0f / 4096.0f;
    const float c2 = 32.0f * (2413.0f / 4096.0f);
    const float c3 = 32.0f * (2392.0f / 4096.0f);

    const float y = std::clamp(nits / 10000.0f, 0.0f, 1.0f);
    const float ym1 = std::pow(y, m1);
    return std::pow((c1 + c2 * ym1) / (1.0f + c3 * ym1), m2);
  }

  // Returns the luminance in nits for a SMPTE ST 2084 code.
  inline float pqDecode(float code) {
    const float m1 = 2610.0f / 16384.0f;
    const float m2 = 128.0f * (2523.0f / 4096.0f);
    const float c1 = 3424.0f / 4096.0f;
    const float c2 = 32.0f * (2413.0f / 4096.0f);
    const float c3 = 32.0f * (2392.0f / 4096.0f);

    const float e = std::pow(std::clamp(code, 0.0f, 1.0f), 1.0f / m2);
    return 10000.0f * std::pow(std::max(e - c1, 0.0f) / (c2 - c3 * e), 1.0f / m1);
  }

  // These convert between percent of SDR white and the gamma 2.2 code an SDR swap chain holds.
  inline float sdrCode(float percent) {
    return std::pow(std::clamp(percent / 100.0f, 0.0f, 1.0f), 1.0f / 2.2f);
  }

  inline float sdrPercent(float code) {
    return std::pow(std::clamp(code, 0.0f, 1.0f), 2.2f) * 100.0f;
  }

  // Lists the waveform's and the heatmap's cutoffs, in the order their options number them.
  inline constexpr std::array<float, 4> kCutoffNits = { 10000.0f, 4000.0f, 2000.0f, 1000.0f };

  inline float cutoffNits(int index) {
    return kCutoffNits[size_t(std::clamp(index, 0, int(kCutoffNits.size()) - 1))];
  }

  // These hold the heatmap's levels below its top, in nits for HDR and in percent of white for SDR.
  inline constexpr std::array<float, 4> kHdrHeatmapLevels = { 100.0f, 203.0f, 400.0f, 1000.0f };
  inline constexpr std::array<float, 4> kSdrHeatmapLevels = { 18.0f, 50.0f, 75.0f, 90.0f };
  inline constexpr float kSdrHeatmapTop = 100.0f;

  // Returns the heatmap's levels, with its top last. SDR ignores the cutoff.
  // A cutoff at or below the last HDR level moves that level to the geometric mean of its neighbours,
  // so the levels keep ascending.
  inline std::array<float, 5> heatmapLevels(bool hdr, float cutoffNits) {
    if (!hdr) {
      return { kSdrHeatmapLevels[0], kSdrHeatmapLevels[1], kSdrHeatmapLevels[2], kSdrHeatmapLevels[3], kSdrHeatmapTop };
    }

    const float top = std::max(cutoffNits, kHdrHeatmapLevels[2] * 1.5f);
    const float last = top > kHdrHeatmapLevels[3] ? kHdrHeatmapLevels[3] : std::sqrt(kHdrHeatmapLevels[2] * top);
    return { kHdrHeatmapLevels[0], kHdrHeatmapLevels[1], kHdrHeatmapLevels[2], last, top };
  }

  // These are the waveform scale's ticks, in nits for HDR and in percent of white for SDR.
  inline constexpr std::array<float, 16> kHdrWaveformTicks = { 0.0f, 0.05f, 0.25f, 1.0f, 2.5f, 5.0f, 10.0f, 25.0f,
                                                               50.0f, 100.0f, 203.0f, 400.0f, 1000.0f, 2000.0f,
                                                               4000.0f, 10000.0f };
  inline constexpr std::array<float, 14> kSdrWaveformTicks = { 0.0f, 0.25f, 1.0f, 2.5f, 5.0f, 10.0f, 18.0f,
                                                               25.0f, 35.0f, 50.0f, 60.0f, 75.0f, 87.5f, 100.0f };

}
