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
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rtx/pass/tonemap/tonemapping_ue3_exposure.h"

namespace {
  using namespace dxvk;

  // Is the ceiling of the Prologue's interior volume, whose Scene_ExposureHigh is 1.65.
  constexpr float kCeiling = 1.65f * 1.65f;

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void expectNear(float actual, float expected, float tolerance, const std::string& message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
      std::cerr << message << ": expected " << expected << ", got " << actual << ".\n";
      throw std::runtime_error(message);
    }
  }

  void testShippedCeiling() {
    expectNear(calcUe3MeterTarget(1.0f, kCeiling, 0.0f), 1.0f, 1e-6f, "An exposure under the ceiling must pass through");
    expectNear(calcUe3MeterTarget(kCeiling, kCeiling, 0.0f), kCeiling, 1e-6f, "An exposure at the ceiling must pass through");
    expectNear(calcUe3MeterTarget(12.5f, kCeiling, 0.0f), kCeiling, 1e-6f, "Without headroom the ceiling must clamp as shipped");
    expectNear(calcUe3MeterTarget(12.5f, kCeiling, -1.0f), kCeiling, 1e-6f, "Negative headroom must clamp as shipped");
    expectNear(calcUe3MeterExtendedCeiling(kCeiling, 0.0f), kCeiling, 1e-6f, "Without headroom the ceiling must not move");
    expectNear(calcUe3MeterExtendedCeiling(kCeiling, -1.0f), kCeiling, 1e-6f, "Negative headroom must not lower the ceiling");
  }

  void testHeadroom() {
    expectNear(calcUe3MeterTarget(1.97f, kCeiling, 1.0f), 1.97f, 1e-6f, "Headroom must not change an exposure under the ceiling");

    // The target leaves the ceiling with the meter's own slope, so a small excess is followed almost in full.
    const float smallExcessStops = 0.01f;
    const float followedStops = std::log2(calcUe3MeterTarget(kCeiling * std::exp2(smallExcessStops), kCeiling, 1.0f) / kCeiling);
    expectNear(followedStops, smallExcessStops, 1e-4f, "Just past the ceiling the target must follow the meter");

    const float extendedCeiling = calcUe3MeterExtendedCeiling(kCeiling, 1.0f);
    expectNear(extendedCeiling, 2.0f * kCeiling, 1e-5f, "One stop of headroom must double the ceiling");
    const float farTarget = calcUe3MeterTarget(kCeiling * 1048576.0f, kCeiling, 1.0f);
    expect(farTarget <= extendedCeiling, "The target must not pass the extended ceiling");
    expectNear(farTarget, extendedCeiling, extendedCeiling * 1e-4f, "A very dark scene must approach the extended ceiling");

    float previousTarget = kCeiling;
    for (float excessStops = 0.25f; excessStops <= 8.0f; excessStops += 0.25f) {
      const float target = calcUe3MeterTarget(kCeiling * std::exp2(excessStops), kCeiling, 1.0f);
      expect(target > previousTarget, "The target must rise with the exposure the key asks for");
      previousTarget = target;
    }
  }

  // Checks the worked examples of "Interior compensation" in UE3Compatibility.md, at the default headroom of one stop.
  void testDocumentedExamples() {
    expectNear(calcUe3MeterTarget(0.25f / 0.02f, kCeiling, 1.0f), 5.04f, 0.01f, "A windowless room at L 0.02");

    // Averages a room at 0.03 and a window clamped at 1.0 over a tenth of the view with a power mean of exponent 0.5.
    const float luminosity = std::pow(0.1f + 0.9f * std::sqrt(0.03f), 2.0f);
    expectNear(luminosity, 0.0655f, 0.0001f, "The power mean of the room with a window");
    expectNear(calcUe3MeterTarget(0.25f / luminosity, kCeiling, 1.0f), 3.56f, 0.01f, "The room with a window");
  }
}

int main() {
  try {
    testShippedCeiling();
    testHeadroom();
    testDocumentedExamples();
    std::cout << "UE3 exposure meter ceiling, headroom and documented example checks passed.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "UE3 exposure meter test failed: " << error.what() << "\n";
    return -1;
  }
}
