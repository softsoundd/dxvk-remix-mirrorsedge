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
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../test_utils.h"
#include "../../../src/dxvk/rtx_render/rtx_hdr_analysis_helpers.h"

using namespace dxvk;

namespace {

  constexpr double kPi = 3.14159265358979323846;

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void expectNear(double actual, double expected, double tolerance, const std::string& label) {
    if (std::abs(actual - expected) > tolerance) {
      std::ostringstream message;
      message << label << ": expected " << expected << ", got " << actual;
      throw std::runtime_error(message.str());
    }
  }

  void expectMatrixNear(const hdrAnalysis::Matrix3x3& actual, const hdrAnalysis::Matrix3x3& expected,
                        double tolerance, const std::string& label) {
    for (size_t i = 0; i < actual.size(); i++) {
      expectNear(actual[i], expected[i], tolerance, label + " element " + std::to_string(i));
    }
  }

  // Returns the linear BT.2020 colour of a chromaticity at a luminance of 1.
  hdrAnalysis::Rgb bt2020Of(hdrAnalysis::Chromaticity c) {
    const hdrAnalysis::Rgb xyz = { c.x / c.y, 1.0f, (1.0f - c.x - c.y) / c.y };
    return hdrAnalysis::transform(hdrAnalysis::inverse(hdrAnalysis::kBt2020ToXyz), xyz);
  }

  // Returns whether a point is inside the locus, which the line of purples closes.
  bool insideLocus(hdrAnalysis::Chromaticity p) {
    bool inside = false;
    const size_t count = hdrAnalysis::kSpectralLocus.size();
    for (size_t i = 0, j = count - 1; i < count; j = i++) {
      const hdrAnalysis::Chromaticity& a = hdrAnalysis::kSpectralLocus[i];
      const hdrAnalysis::Chromaticity& b = hdrAnalysis::kSpectralLocus[j];
      if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) {
        inside = !inside;
      }
    }
    return inside;
  }

  // BT.2020's primaries are monochromatic, at 630, 532 and 467 nm, so they lie on the locus.
  void testSpectralLocus() {
    expect(hdrAnalysis::kSpectralLocus.size() == 65, "The locus has a point every 5 nm from 380 to 700 nm");

    const struct {
      float wavelengthNm;
      hdrAnalysis::Chromaticity primary;
      const char* label;
    } monochromatic[] = {
      { 630.0f, hdrAnalysis::kBt2020Primaries.red, "BT.2020 red" },
      { 532.0f, hdrAnalysis::kBt2020Primaries.green, "BT.2020 green" },
      { 467.0f, hdrAnalysis::kBt2020Primaries.blue, "BT.2020 blue" },
    };
    for (const auto& m : monochromatic) {
      const hdrAnalysis::Chromaticity onLocus = hdrAnalysis::spectralLocusAt(m.wavelengthNm);
      expectNear(onLocus.x, m.primary.x, 0.0015, std::string(m.label) + " x on the locus");
      expectNear(onLocus.y, m.primary.y, 0.0015, std::string(m.label) + " y on the locus");
    }

    // Wavelengths past the ends land on the ends.
    expectNear(hdrAnalysis::spectralLocusAt(300.0f).x, hdrAnalysis::kSpectralLocus.front().x, 0.0, "Clamped below");
    expectNear(hdrAnalysis::spectralLocusAt(800.0f).x, hdrAnalysis::kSpectralLocus.back().x, 0.0, "Clamped above");

    // The locus winds one way around white, so the polygon the line of purples closes is simple.
    const hdrAnalysis::Chromaticity white = hdrAnalysis::kD65;
    for (size_t i = 1; i < hdrAnalysis::kSpectralLocus.size(); i++) {
      const hdrAnalysis::Chromaticity& a = hdrAnalysis::kSpectralLocus[i - 1];
      const hdrAnalysis::Chromaticity& b = hdrAnalysis::kSpectralLocus[i];
      const double turn = std::atan2(b.y - white.y, b.x - white.x) - std::atan2(a.y - white.y, a.x - white.x);
      const double wrapped = std::remainder(turn, 2.0 * kPi);
      expect(wrapped <= 1e-6, "The locus turns one way around D65 at " + std::to_string(380 + 5 * i) + " nm");
    }

    expect(insideLocus(white), "D65 is inside the locus");
    expect(insideLocus(hdrAnalysis::kDciP3Primaries.green), "DCI-P3 green is inside the locus");
    expect(!insideLocus({ 0.7f, 0.7f }), "Yellow beyond the locus is outside it");
    expect(!insideLocus({ 0.4f, 0.05f }), "Below the line of purples is outside the locus");
  }

  void testUv() {
    const hdrAnalysis::Chromaticity whiteUv = hdrAnalysis::xyToUv(hdrAnalysis::kD65);
    expectNear(whiteUv.x, 0.1978, 1e-4, "D65 u'");
    expectNear(whiteUv.y, 0.4683, 1e-4, "D65 v'");

    const hdrAnalysis::Chromaticity redUv = hdrAnalysis::xyToUv(hdrAnalysis::kBt709Primaries.red);
    expectNear(redUv.x, 0.4507, 1e-4, "BT.709 red u'");
    expectNear(redUv.y, 0.5229, 1e-4, "BT.709 red v'");
  }

  // The shaders' matrices are constants, so they must agree with the primaries they stand for.
  void testMatricesFollowPrimaries() {
    const hdrAnalysis::Matrix3x3 bt709 = hdrAnalysis::rgbToXyz(hdrAnalysis::kBt709Primaries);
    const hdrAnalysis::Matrix3x3 dciP3 = hdrAnalysis::rgbToXyz(hdrAnalysis::kDciP3Primaries);
    const hdrAnalysis::Matrix3x3 bt2020 = hdrAnalysis::rgbToXyz(hdrAnalysis::kBt2020Primaries);

    expectMatrixNear(bt709, hdrAnalysis::kBt709ToXyz, 1e-5, "BT.709 to XYZ");
    expectMatrixNear(bt2020, hdrAnalysis::kBt2020ToXyz, 1e-5, "BT.2020 to XYZ");
    expectMatrixNear(hdrAnalysis::inverse(bt709), hdrAnalysis::kXyzToBt709, 1e-4, "XYZ to BT.709");
    expectMatrixNear(hdrAnalysis::multiply(hdrAnalysis::inverse(bt709), bt2020), hdrAnalysis::kBt2020ToBt709, 1e-4,
                     "BT.2020 to BT.709");
    expectMatrixNear(hdrAnalysis::multiply(hdrAnalysis::inverse(dciP3), bt2020), hdrAnalysis::kBt2020ToDciP3, 1e-4,
                     "BT.2020 to DCI-P3");

    // The Y rows are the luminance coefficients BT.709 and BT.2020 publish.
    expectNear(hdrAnalysis::kBt709ToXyz[3], 0.2126, 1e-4, "BT.709 red luminance");
    expectNear(hdrAnalysis::kBt709ToXyz[4], 0.7152, 1e-4, "BT.709 green luminance");
    expectNear(hdrAnalysis::kBt709ToXyz[5], 0.0722, 1e-4, "BT.709 blue luminance");
    expectNear(hdrAnalysis::kBt2020ToXyz[3], 0.2627, 1e-4, "BT.2020 red luminance");
    expectNear(hdrAnalysis::kBt2020ToXyz[4], 0.6780, 1e-4, "BT.2020 green luminance");
    expectNear(hdrAnalysis::kBt2020ToXyz[5], 0.0593, 1e-4, "BT.2020 blue luminance");
  }

  void testGamutClassification() {
    const auto gamutOf = [](hdrAnalysis::Chromaticity c) {
      return hdrAnalysis::classifyGamut(bt2020Of(c));
    };

    expect(gamutOf(hdrAnalysis::kD65) == HDR_ANALYSIS_GAMUT_BT709, "D65 is in BT.709");
    expect(gamutOf(hdrAnalysis::kBt709Primaries.red) == HDR_ANALYSIS_GAMUT_BT709, "BT.709 red is in BT.709");
    expect(gamutOf(hdrAnalysis::kBt709Primaries.green) == HDR_ANALYSIS_GAMUT_BT709, "BT.709 green is in BT.709");
    expect(gamutOf(hdrAnalysis::kBt709Primaries.blue) == HDR_ANALYSIS_GAMUT_BT709, "BT.709 blue is in BT.709");

    expect(gamutOf(hdrAnalysis::kDciP3Primaries.red) == HDR_ANALYSIS_GAMUT_DCI_P3, "DCI-P3 red needs DCI-P3");
    expect(gamutOf(hdrAnalysis::kDciP3Primaries.green) == HDR_ANALYSIS_GAMUT_DCI_P3, "DCI-P3 green needs DCI-P3");
    // DCI-P3 shares BT.709's blue.
    expect(gamutOf(hdrAnalysis::kDciP3Primaries.blue) == HDR_ANALYSIS_GAMUT_BT709, "DCI-P3 blue is in BT.709");

    expect(gamutOf(hdrAnalysis::kBt2020Primaries.red) == HDR_ANALYSIS_GAMUT_BT2020, "BT.2020 red needs BT.2020");
    expect(gamutOf(hdrAnalysis::kBt2020Primaries.green) == HDR_ANALYSIS_GAMUT_BT2020, "BT.2020 green needs BT.2020");
    expect(gamutOf(hdrAnalysis::kBt2020Primaries.blue) == HDR_ANALYSIS_GAMUT_BT2020, "BT.2020 blue needs BT.2020");

    expect(hdrAnalysis::classifyGamut({ 0.0f, 0.0f, 0.0f }) == HDR_ANALYSIS_GAMUT_BT709, "Black is in BT.709");
  }

  void testCodes() {
    expectNear(hdrAnalysis::pqEncode(0.0f), 0.0, 1e-5, "PQ of black");
    expectNear(hdrAnalysis::pqEncode(10000.0f), 1.0, 1e-5, "PQ of 10000 nits");
    expectNear(hdrAnalysis::pqEncode(100.0f), 0.5081, 1e-3, "PQ of 100 nits");
    expectNear(hdrAnalysis::pqEncode(1000.0f), 0.7518, 1e-3, "PQ of 1000 nits");

    for (const float nits : { 0.1f, 1.0f, 100.0f, 203.0f, 1000.0f, 4000.0f }) {
      expectNear(hdrAnalysis::pqDecode(hdrAnalysis::pqEncode(nits)), nits, nits * 1e-3,
                 "PQ round trip at " + std::to_string(nits) + " nits");
    }

    expectNear(hdrAnalysis::sdrCode(100.0f), 1.0, 1e-6, "SDR code of white");
    expectNear(hdrAnalysis::sdrCode(18.0f), 0.4587, 1e-3, "SDR code of mid grey");
    expectNear(hdrAnalysis::sdrPercent(hdrAnalysis::sdrCode(42.0f)), 42.0, 1e-3, "SDR round trip");
  }

  void testHeatmapLevels() {
    for (size_t index = 0; index < hdrAnalysis::kCutoffNits.size(); index++) {
      const float cutoff = hdrAnalysis::cutoffNits(int(index));
      const std::array<float, 5> levels = hdrAnalysis::heatmapLevels(true, cutoff);
      for (size_t i = 1; i < levels.size(); i++) {
        expect(levels[i] > levels[i - 1], "HDR heatmap levels ascend below a cutoff of " + std::to_string(cutoff));
      }
      expectNear(levels.back(), cutoff, 0.0, "The heatmap's top is the cutoff");
    }

    const std::array<float, 5> sdr = hdrAnalysis::heatmapLevels(false, 10000.0f);
    for (size_t i = 1; i < sdr.size(); i++) {
      expect(sdr[i] > sdr[i - 1], "SDR heatmap levels ascend");
    }
    expectNear(sdr.back(), 100.0, 0.0, "The SDR heatmap's top is white");

    expectNear(hdrAnalysis::cutoffNits(-1), 10000.0, 0.0, "An index below the list takes its first cutoff");
    expectNear(hdrAnalysis::cutoffNits(9), 1000.0, 0.0, "An index past the list takes its last cutoff");
  }

  void testWaveformTicks() {
    for (size_t i = 1; i < hdrAnalysis::kHdrWaveformTicks.size(); i++) {
      expect(hdrAnalysis::pqEncode(hdrAnalysis::kHdrWaveformTicks[i]) > hdrAnalysis::pqEncode(hdrAnalysis::kHdrWaveformTicks[i - 1]),
             "HDR waveform ticks ascend");
    }
    for (size_t i = 1; i < hdrAnalysis::kSdrWaveformTicks.size(); i++) {
      expect(hdrAnalysis::sdrCode(hdrAnalysis::kSdrWaveformTicks[i]) > hdrAnalysis::sdrCode(hdrAnalysis::kSdrWaveformTicks[i - 1]),
             "SDR waveform ticks ascend");
    }
  }

}

int main() {
  try {
    std::cout << std::endl << "Begin HDR analysis helper tests" << std::endl;
    testSpectralLocus();
    testUv();
    testMatricesFollowPrimaries();
    testGamutClassification();
    testCodes();
    testHeatmapLevels();
    testWaveformTicks();
    std::cout << "All HDR analysis helper tests passed" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}
