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
#include <iostream>

#include "../../../src/dxvk/rtx_render/rtx_lens_iris.h"
#include "../../../src/util/log/log.h"

using namespace dxvk;

namespace dxvk {
  Logger Logger::s_instance("test_lens_iris.log");
}

namespace {
  constexpr double kPi = 3.14159265358979323846;
  constexpr float kRotation = float(kPi / 12.0);

  bool closeTo(double actual, double expected) {
    return std::abs(actual - expected) < 1e-4;
  }

  struct Reference {
    uint32_t blades;
    float curvature;
    float distanceJitter;
    float angleJitter;
    uint32_t exposedMask;
    double area;
    double reach;
    double inradius;
    double perimeter;
  };

  // Intersect radial rays with the packed blade equations used by the shaders. The reference cases
  // contain the origin, so the first positive root on each ray gives the edge of the opening.
  double calculatePackedArea(const LensApertureData& aperture) {
    constexpr uint32_t kSamples = 4096;
    double sum = 0.0;
    for (uint32_t i = 0; i < kSamples; i++) {
      const double angle = 2.0 * kPi * double(i) / double(kSamples);
      const double x = std::cos(angle);
      const double y = std::sin(angle);
      double radius = aperture.reach;
      for (uint32_t j = 0; j < aperture.count; j++) {
        const auto& edge = aperture.edges[j];
        const double b = edge.x * x + edge.y * y;
        const double denominator = b + std::sqrt(b * b - 4.0 * aperture.curvature * edge.z);
        if (denominator > 0.0) {
          radius = std::min(radius, -2.0 * edge.z / denominator);
        }
      }
      sum += radius * radius;
    }
    return kPi * sum / double(kSamples);
  }

  bool checkIris(const Reference& ref, float rotation) {
    const LensIris iris = LensIris::calculate({ ref.blades, ref.curvature, rotation, ref.distanceJitter, ref.angleJitter });
    const auto& aperture = iris.aperture;
    if (aperture.count > ref.blades || !closeTo(iris.area, ref.area) ||
        !closeTo(aperture.reach, ref.reach) || !closeTo(aperture.inradius, ref.inradius)) {
      return false;
    }

    if (!closeTo(calculatePackedArea(aperture), ref.area)) {
      return false;
    }
    if (ref.distanceJitter == 0.0f && !closeTo(iris.areaRadius, std::sqrt(ref.area / kPi))) {
      return false;
    }

    uint32_t exposed = 0;
    double perimeter = 0.0;
    double sumX = 0.0;
    double sumY = 0.0;
    for (uint32_t i = 0; i < aperture.count; i++) {
      const auto& side = iris.sides[i];
      if (side.blade >= ref.blades || (exposed & (1u << side.blade)) ||
          !(side.length > 0.0f && side.halfRange >= 0.0f && side.halfRange <= 0.5 * kPi + 1e-6)) {
        return false;
      }

      // The chords of all exposed edges must close, including arcs crossing the angle wrap.
      const double half = side.halfRange;
      const double chord = half > 0.0 ? side.length * std::sin(half) / half : side.length;
      sumX -= chord * std::sin(side.centerAngle);
      sumY += chord * std::cos(side.centerAngle);
      perimeter += side.length;
      exposed |= 1u << side.blade;
    }

    return exposed == ref.exposedMask && closeTo(perimeter, ref.perimeter) && std::hypot(sumX, sumY) < 1e-5;
  }
}

int main() {
  // The ultra-wide at f/4 with 5% blade tolerance. Reference values come from intersecting radial rays
  // with all the blades at 262144 azimuths and integrating the resulting polar contour.
  constexpr float kJitter = 0.05f * 5.7565f / 3.9492f;
  const Reference cases[] = {
    { 0, 0.0f, 0.0f, 0.0f, 0, kPi, 1.0, 1.0, 0.0 },
    { 6, 1.0f, kJitter, 0.05f, 0, kPi, 1.0, 1.0, 0.0 },
    { 6, 0.0f, 0.0f, 0.0f, 0x3f, 1.5 * std::sqrt(3.0), 1.0, 0.5 * std::sqrt(3.0), 6.0 },
    { 6, 0.7f, kJitter, 0.05f, 0x3f, 2.769835, 1.058231, 0.830942, 5.950648 },
    { 8, 0.7f, kJitter, 0.05f, 0xf5, 2.678918, 1.057644, 0.845623, 5.861749 },
    { 6, 0.175f, 4.0f * kJitter, 0.05f, 0x37, 1.865057, 1.247961, 0.410490, 5.319088 },
    { 16, 0.0f, kJitter, 0.05f, 0xdff5, 2.915527, 1.104601, 0.848598, 6.207544 },
    { 16, 0.7f, kJitter, 0.05f, 0x58b5, 2.835618, 1.040055, 0.860245, 6.011007 },
    { 16, 0.999f, kJitter, 0.05f, 0xb292, 2.636269, 0.985041, 0.865206, 5.758563 },
  };
  for (const auto& ref : cases) {
    if (!checkIris(ref, kRotation) || !checkIris(ref, kRotation + float(kPi))) {
      std::cerr << "Invalid iris boundary for " << ref.blades << " blades at curvature " << ref.curvature << "\n";
      return -1;
    }
  }

  // A rotated, straight hexagon has a corner at the rotation angle and a flat side 30 degrees further round.
  const auto hexagon = LensIris::calculate({ 6, 0.0f, kRotation, 0.0f, 0.0f }).aperture;
  const auto& edge = hexagon.edges[0];
  if (!closeTo(edge.x * std::cos(kRotation) + edge.y * std::sin(kRotation) + edge.z, 0.0) ||
      !closeTo(edge.x, std::sqrt(2.0)) || !closeTo(edge.y, std::sqrt(2.0))) {
    std::cerr << "Invalid rotated iris coefficients\n";
    return -1;
  }

  // With a small stop the optical axis can be obscured while an opening remains off centre.
  const LensIris offset = LensIris::calculate({ 6, 0.7f, kRotation, 0.6f, 0.1f });
  const LensIris closed = LensIris::calculate({ 6, 0.7f, kRotation, 1.0f, 0.1f });
  if (!(offset.aperture.inradius <= 0.0f && closeTo(offset.area, 0.482110) && closeTo(offset.aperture.reach, 1.00757)) ||
      closed.aperture.count || closed.area != 0.0f) {
    std::cerr << "Invalid displaced or closed iris\n";
    return -1;
  }
  return 0;
}
