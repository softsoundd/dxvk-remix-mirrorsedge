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

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

// These dependency-free helpers of the HDR pipeline are kept apart so unit tests can check them.
namespace dxvk::hdr {

  namespace detail {
    constexpr std::array<uint32_t, 256> makeCrc32Table() {
      std::array<uint32_t, 256> table = { };

      for (uint32_t i = 0; i < 256; i++) {
        uint32_t value = i;

        for (uint32_t bit = 0; bit < 8; bit++) {
          value = (value & 1u) ? (0xEDB88320u ^ (value >> 1)) : (value >> 1);
        }

        table[i] = value;
      }

      return table;
    }

    inline constexpr std::array<uint32_t, 256> kCrc32Table = makeCrc32Table();
  }

  // Returns the CRC-32 that RenoDX names replacement shaders by, which is zlib's over the whole bytecode.
  inline uint32_t crc32(const void* data, size_t size) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;

    for (size_t i = 0; i < size; i++) {
      crc = detail::kCrc32Table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }

    return crc ^ 0xFFFFFFFFu;
  }

  constexpr float kFallbackPeakNits = 1000.0f;
  // Peaks reported below this are not plausible for an HDR display and are ignored.
  constexpr float kMinimumReportedPeakNits = 100.0f;

  // Returns the peak the output rolls off toward, which is the option when it is set.
  // Returns the display's peak when the option is not set and the display reports a plausible one.
  // Returns the fallback otherwise.
  inline float resolvePeakNits(float option, bool displayHdrActive, float displayMaxLuminance) {
    if (option > 0.0f) {
      return option;
    }

    if (displayHdrActive && displayMaxLuminance >= kMinimumReportedPeakNits) {
      return displayMaxLuminance;
    }

    return kFallbackPeakNits;
  }

  // Holds CIE 1931 xy chromaticities.
  struct HdrPrimaries {
    float red[2] = { 0.0f, 0.0f };
    float green[2] = { 0.0f, 0.0f };
    float blue[2] = { 0.0f, 0.0f };
    float white[2] = { 0.0f, 0.0f };
  };

  // Holds the values HDR metadata sends, in nits and xy chromaticities.
  struct HdrMasteringValues {
    HdrPrimaries primaries;
    float maxLuminance = 0.0f;
    float minLuminance = 0.0f;
    float maxContentLightLevel = 0.0f;
    float maxFrameAverageLightLevel = 0.0f;
  };

  // Describes the picture as mastered on the display it is tone mapped for, since highlights roll off at its peak.
  // A display that reports no primaries is described with BT.709, the content's own gamut, and one that reports
  // no full-frame luminance with its peak.
  inline HdrMasteringValues buildMasteringValues(const HdrPrimaries& displayPrimaries,
                                                 float displayMinLuminance,
                                                 float displayMaxFullFrameLuminance,
                                                 float peakNits) {
    const HdrPrimaries& p = displayPrimaries;
    const bool reported = p.red[0] > 0.0f && p.red[1] > 0.0f && p.green[0] > 0.0f && p.green[1] > 0.0f &&
                          p.blue[0] > 0.0f && p.blue[1] > 0.0f && p.white[0] > 0.0f && p.white[1] > 0.0f;

    HdrMasteringValues values;

    if (reported) {
      values.primaries = p;
    } else {
      values.primaries.red[0] = 0.640f;
      values.primaries.red[1] = 0.330f;
      values.primaries.green[0] = 0.300f;
      values.primaries.green[1] = 0.600f;
      values.primaries.blue[0] = 0.150f;
      values.primaries.blue[1] = 0.060f;
      values.primaries.white[0] = 0.3127f;
      values.primaries.white[1] = 0.3290f;
    }

    values.maxLuminance = peakNits;
    values.minLuminance = std::fmax(displayMinLuminance, 0.0f);
    values.maxContentLightLevel = peakNits;
    values.maxFrameAverageLightLevel = displayMaxFullFrameLuminance > 0.0f
      ? std::fmin(displayMaxFullFrameLuminance, peakNits)
      : peakNits;

    return values;
  }

}
