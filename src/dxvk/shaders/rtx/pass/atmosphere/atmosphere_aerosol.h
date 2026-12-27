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

// Shared by the CPU sun, the atmosphere bakes and aerial perspective. Distances are in km.
#ifdef __cplusplus
#include <algorithm>
#include <cmath>
#endif

namespace AerosolProfile {
#ifdef __cplusplus
  using std::abs;
  using std::clamp;
  using std::exp;
  using std::max;
  using std::min;
  using std::sqrt;
#endif

  struct Weights {
    float density;
    float humidity;
  };

  // The humidity term multiplies the difference between the cap and ground coefficients.
  // It vanishes in the free troposphere, whose loading is relative to the ground.
  inline Weights evaluate(float altitude, float scaleHeight, float height, float halfWidth,
                          float tailScale, float signedInvHeight) {
    Weights weights;
    const float h = max(altitude, 0.0f);
    if (height <= 0.0f) {
      weights.density = exp(-h / scaleHeight);
      weights.humidity = 0.0f;
      return weights;
    }

    const float above = h - height;
    const float tail = tailScale * exp(-max(above, 0.0f) / scaleHeight);
    const float t = clamp(0.5f + 0.5f * above / halfWidth, 0.0f, 1.0f);
    const float blend = t * t * (3.0f - 2.0f * t);
    weights.density = 1.0f + (tail - 1.0f) * blend;

    // Water uptake accelerates at the humid end of the layer, whichever end that is.
    const float q = min(h * abs(signedInvHeight), 1.0f);
    weights.humidity = (1.0f - blend) * q * (signedInvHeight < 0.0f ? 2.0f - q : q);
    return weights;
  }

  // Merge a short uniform march through the layer with the regular quadratic solar
  // march. This keeps the same samples aloft even when the cap is only 50 m high.
  static const int kSolarSteps = 40;
  static const int kLayerSteps = 12;

  struct SolarMarch {
    float entry;
    float length;
    int extraSteps;
  };

  inline SolarMarch solarMarch(float radius, float eye, float b, float span, float cap) {
    SolarMarch march;
    march.entry = 0.0f;
    march.length = 0.0f;
    march.extraSteps = 0;
    const float c = (cap - eye) * (2.0f * radius + eye + cap);
    const float discriminant = b * b + c;
    if (cap > 0.0f && discriminant > 0.0f && (c > 0.0f || b < 0.0f)) {
      const float root = sqrt(discriminant);
      const float exitDistance = b > 0.0f ? c / (root + b) : root - b;
      march.entry = max(-root - b, 0.0f) / span;
      march.length = min(exitDistance / span, 1.0f) - march.entry;
      march.extraSteps = kLayerSteps + (march.entry > 0.0f ? 1 : 0);
    }
    return march;
  }

  // Return the next endpoint and whether to advance the layer index.
  struct SolarStep {
    float end;
    int layerStep;
  };

  inline SolarStep nextStep(SolarMarch march, int index, int layerIndex) {
    const float u = float(index - layerIndex + 1) / float(kSolarSteps);
    const float layerU = float(layerIndex + kLayerSteps + 1 - march.extraSteps) / float(kLayerSteps);
    const float layerEnd = march.entry + march.length * layerU;
    const bool inLayer = layerIndex < march.extraSteps && layerEnd < u * u;
    SolarStep step;
    step.end = inLayer ? layerEnd : u * u;
    step.layerStep = inLayer ? 1 : 0;
    return step;
  }
}
