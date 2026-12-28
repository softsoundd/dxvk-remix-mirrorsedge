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

#include "rtx/pass/tonemap/auto_exposure.h"

namespace {
  using namespace dxvk;

  void expectNear(float actual, float expected, const char* message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-5f) {
      std::cerr << message << " (expected " << expected << ", got " << actual << ")\n";
      throw std::runtime_error(message);
    }
  }

  ToneMappingAutoExposureArgs getMeterArgs() {
    ToneMappingAutoExposureArgs args = {};
    args.targetLuminance = 0.18f;
    args.minExposureStops = -2.f;
    args.maxExposureStops = 3.f;
    return args;
  }

  void testTrimmedHistogram() {
    expectNear(calcExposureBinWeight(100.f, 100.f, 60.25f, 95.75f), 35.5f, "A flat frame contains both cuts in one bin");
    expectNear(calcExposureBinWeight(50.f, 0.f, 10.f, 90.f), 0.f, "Empty bins carry no weight");
    expectNear(calcExposureBinWeight(4.f, 4.f, 10.f, 90.f), 0.f, "Deep shadows below the low cut must drop out");
    expectNear(calcExposureBinWeight(100.f, 4.f, 10.f, 90.f), 0.f, "Small highlights above the high cut must drop out");

    // Between the two cuts, 60 samples at 1/32 and 20 at 8 give a geometric mean of 1/8.
    const float dark = calcExposureBinWeight(70.f, 66.f, 10.f, 90.f);
    const float bright = calcExposureBinWeight(96.f, 26.f, 10.f, 90.f);
    expectNear(dark, 60.f, "The low cut must retain the upper part of its bin");
    expectNear(bright, 20.f, "The high cut must retain the lower part of its bin");
    const float meanLogLuminance = (-5.f * dark + 3.f * bright) / (dark + bright);
    auto args = getMeterArgs();
    args.targetLuminance = 0.25f;
    expectNear(calcTrimmedExposure(std::exp2(meanLogLuminance), 1.f, 0.f, 0.f, args), 2.f, "The meter must map the geometric mean to the target");
  }

  void testExposureRange() {
    auto args = getMeterArgs();
    const float target = args.targetLuminance;
    expectNear(calcTrimmedExposure(target, target, 0.f, 0.f, args), 1.f, "A frame at the target needs unit exposure");
    expectNear(calcTrimmedExposure(2.f * target, target, 0.f, 0.f, args), 0.5f, "Doubling the light must halve the exposure");
    expectNear(calcTrimmedExposure(0.5f * target, target, 0.f, 0.f, args), 2.f, "Halving the light must double the exposure");
    expectNear(calcTrimmedExposure(8.f, 1.f, 0.f, 0.f, args), 0.25f, "Bright frames must respect the lower limit");
    expectNear(calcTrimmedExposure(0.01f, 0.01f, 0.f, 0.f, args), 8.f, "Dark frames must respect the upper limit");

    args.targetLuminance = 1.f;
    args.minAverageLuminance = 0.3f;
    expectNear(calcTrimmedExposure(4.f, 0.5f, 0.f, 0.f, args), 0.6f, "Backlighting must respect the scene average floor");
    expectNear(calcTrimmedExposure(4.f, 0.01f, 0.f, 0.f, args), 8.f, "The scene average must respect the exposure ceiling");
    expectNear(calcTrimmedExposure(0.5f, 0.3f, 0.f, 0.f, args), 2.f, "A bright enough scene must keep its metered exposure");

    args.skyMeteringKey = 0.25f;
    expectNear(calcTrimmedExposure(4.f, 0.5f, 0.5f, 0.18f, args), 0.5f, "Skylight must take precedence over the scene average floor");
    expectNear(calcTrimmedExposure(4.f, 0.5f, 0.5f, 1.f, args), 0.25f, "Skylight must respect the minimum exposure");
    args.minExposureStops = args.maxExposureStops = -1.f;
    expectNear(calcTrimmedExposure(0.01f, 0.01f, 0.f, 0.f, args), 0.5f, "Equal limits must fix exposure");
  }

  void testSkyMetering() {
    constexpr float kKey = 0.25f;
    expectNear(limitExposureBySkylight(2.f, 0.5f, 0.f, kKey), 2.f, "An enclosed room must keep the histogram exposure");
    expectNear(limitExposureBySkylight(1.25f, 0.5f, 0.025f, kKey), 1.25f, "Weak window light must not darken the room");
    expectNear(limitExposureBySkylight(2.f, 0.5f, 0.18f, kKey), 0.5f, "Outdoor midtones must expose to the reflected key");
    expectNear(limitExposureBySkylight(2.f, 0.5f, 0.18f, 0.f), 2.f, "A disabled probe must have no effect");
    expectNear(limitExposureBySkylight(0.4f, 0.5f, 0.18f, kKey), 0.4f, "The sky limit must never increase exposure");
    expectNear(limitExposureBySkylight(8.f, 0.f, 0.06f, kKey), 3.f, "Dark glass must not drive exposure above the sky limit");
    expectNear(limitExposureBySkylight(8.f, 0.01f, 0.12f, kKey), 1.5f, "Doubling sky light must halve the glass exposure limit");
    expectNear(limitExposureBySkylight(2.f, 0.5f, 0.045f, kKey), 1.f, "Partial sky access must relax the reflected key");
  }

  void testAdaptation() {
    expectNear(adaptExposure(0.25f, 4.f, 0.f), 0.25f, "Zero elapsed time must hold the previous exposure");
    expectNear(adaptExposure(0.25f, 4.f, 1.f), 1.f, "One half-life must close half the gap in stops");
    expectNear(adaptExposure(4.f, 0.25f, 1.f), 1.f, "Adaptation must be symmetric in stops");
    const float firstFrame = adaptExposure(0.25f, 4.f, 0.5f);
    expectNear(adaptExposure(firstFrame, 4.f, 1.5f), adaptExposure(0.25f, 4.f, 2.f), "Frame subdivision must preserve adaptation");
  }
}

int main() {
  try {
    testTrimmedHistogram();
    testExposureRange();
    testSkyMetering();
    testAdaptation();
    std::cout << "Auto exposure histogram, range and adaptation checks passed.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Auto exposure test failed: " << error.what() << "\n";
    return -1;
  }
}
