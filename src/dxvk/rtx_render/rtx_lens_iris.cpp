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
#include <limits>

#include "rtx_lens_iris.h"

namespace dxvk {

  namespace {
    constexpr double kPiDouble = 3.14159265358979323846;
    using Point = Vector2Base<double>;

    Point direction(double angle) {
      return Point(std::cos(angle), std::sin(angle));
    }

    // The regular iris has unit inradius. Find where two adjacent blades meet.
    double calculateCornerRadius(double halfSector, double q) {
      const double straightness = 1.0 - q;
      const double sine = straightness * std::sin(halfSector);
      return (2.0 - q) / (std::sqrt(1.0 - sine * sine) + straightness * std::cos(halfSector));
    }

    float calculateAreaRadius(uint32_t blades, double halfSector, double corner, double radius) {
      // Each blade adds a circular segment to the triangle between its corners and the optical axis.
      double segmentArea = 0.0;
      if (radius > 0.0) {
        const double angle = 2.0 * std::atan2(corner * std::sin(halfSector), corner * std::cos(halfSector) + radius - 1.0);
        segmentArea = 0.5 * radius * radius * (angle - std::sin(angle));
      }
      const double area = double(blades) * (0.5 * corner * corner * std::sin(2.0 * halfSector) + segmentArea);
      return float(std::sqrt(area / (corner * corner * kPiDouble)));
    }

    struct Blade {
      Point normal;
      Point center;
      double angle;
      double distance;
    };

    // Intersect a blade's line or circle with the interior of every other blade.
    // Only the part that bounds the opening can contribute to the diffraction pattern.
    struct Interval {
      double low = -std::numeric_limits<double>::infinity();
      double high = std::numeric_limits<double>::infinity();
      double anchor = 0.0;

      bool clipLine(const Blade& blade, const Blade& other, const Point& tangent) {
        const double slope = dot(tangent, other.normal);
        const double offset = other.distance - dot(blade.center, other.normal);
        if (std::abs(slope) < 1e-14) {
          return offset >= 0.0;
        }
        if (slope > 0.0) {
          high = std::min(high, offset / slope);
        } else {
          low = std::max(low, offset / slope);
        }
        return high > low;
      }

      bool clipArc(const Point& gap, double radius, bool firstOfPair) {
        const double distance = std::hypot(gap.x, gap.y);
        if (distance == 0.0) {
          return firstOfPair;
        }
        if (distance >= 2.0 * radius) {
          return false;
        }

        // Two equal discs leave at most half a turn facing the other centre. Unwrap each interval
        // around the first one's midpoint so the cut at ±pi cannot split the surviving arc.
        const double angle = std::atan2(gap.y, gap.x);
        if (!std::isfinite(low)) {
          anchor = angle;
        }
        const double middle = anchor + std::remainder(angle - anchor, 2.0 * kPiDouble);
        const double half = std::acos(0.5 * distance / radius);
        low = std::max(low, middle - half);
        high = std::min(high, middle + half);
        return high > low;
      }
    };
  }

  float LensIris::hashUnit(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return float(value) / 4294967295.0f;
  }

  LensIris LensIris::calculate(const Settings& settings) {
    LensIris result;
    const uint32_t blades = std::min(settings.blades, uint32_t(LENS_APERTURE_MAX_BLADES));
    if (blades < 3 || settings.curvature >= 1.0f) {
      result.aperture.inradius = 1.0f;
      result.aperture.reach = 1.0f;
      result.area = float(kPiDouble);
      return result;
    }

    // Treat nearly flat arcs as lines to avoid subtracting large, nearly equal radii.
    constexpr double kMinCurvature = 1e-4;
    const double q = settings.curvature > kMinCurvature ? double(settings.curvature) : 0.0;
    const double radius = q > 0.0 ? 1.0 / q : 0.0;
    const double sector = 2.0 * kPiDouble / double(blades);
    const double corner = calculateCornerRadius(0.5 * sector, q);
    result.areaRadius = calculateAreaRadius(blades, 0.5 * sector, corner, radius);
    double inradius = std::numeric_limits<double>::infinity();

    // Work in units of the regular inradius. Each blade has fixed triangular placement errors of unit variance.
    std::array<Blade, LENS_APERTURE_MAX_BLADES> placed;
    const auto spread = [](uint32_t seed) {
      return (double(hashUnit(seed)) + double(hashUnit(seed + 1u)) - 1.0) * std::sqrt(6.0);
    };
    for (uint32_t i = 0; i < blades; i++) {
      Blade& b = placed[i];
      b.angle = settings.rotation + (double(i) + 0.5) * sector + spread(i * 4u + 1u) * settings.angleJitter;
      b.distance = 1.0 + spread(i * 4u + 3u) * settings.distanceJitter;
      b.normal = direction(b.angle);
      b.center = b.normal * (b.distance - radius);
      inradius = std::min(inradius, q > 0.0 ? radius - std::abs(radius - b.distance) : b.distance);
    }

    double twiceArea = 0.0;
    double reach = 0.0;
    for (uint32_t i = 0; i < blades; i++) {
      const Blade& b = placed[i];
      const Point tangent(-b.normal.y, b.normal.x);
      Interval interval;
      bool visible = true;
      for (uint32_t j = 0; j < blades && visible; j++) {
        if (i != j) {
          visible = q > 0.0
            ? interval.clipArc(placed[j].center - b.center, radius, i < j)
            : interval.clipLine(b, placed[j], tangent);
        }
      }
      if (!visible || !std::isfinite(interval.high - interval.low)) {
        continue;
      }

      const double span = interval.high - interval.low;
      const double middle = 0.5 * (interval.low + interval.high);
      Point start;
      Point end;
      if (q > 0.0) {
        start = b.center + direction(interval.low) * radius;
        end = b.center + direction(interval.high) * radius;
        twiceArea += radius * radius * (span - std::sin(span));

        // A displaced arc can reach its greatest distance from the origin between its corners.
        const double outward = std::atan2(b.center.y, b.center.x);
        if (std::abs(std::remainder(outward - middle, 2.0 * kPiDouble)) <= 0.5 * span) {
          reach = std::max(reach, radius + std::hypot(b.center.x, b.center.y));
        }
      } else {
        start = b.center + tangent * interval.low;
        end = b.center + tangent * interval.high;
      }
      twiceArea += start.x * end.y - start.y * end.x;
      reach = std::max({ reach, std::hypot(start.x, start.y), std::hypot(end.x, end.y) });

      const uint32_t index = result.aperture.count++;
      Side& side = result.sides[index];
      side.blade = i;
      side.centerAngle = float(q > 0.0 ? middle : b.angle);
      side.halfRange = float(q > 0.0 ? 0.5 * span : 0.0);
      side.length = float((q > 0.0 ? radius * span : span) / corner);

      // The quadratic term is common to every blade. Store only the linear and constant terms per side.
      const Point linear = b.normal * (2.0 * (1.0 - q * b.distance));
      const double constant = b.distance * (q * b.distance - 2.0) / corner;
      result.aperture.edges[index] = vec4(float(linear.x), float(linear.y), float(constant), 0.0f);
    }

    if (twiceArea <= 0.0) {
      result.aperture = {};
      return result;
    }
    result.area = float(0.5 * twiceArea / (corner * corner));
    result.aperture.curvature = float(q * corner);
    result.aperture.reach = float(reach / corner);
    result.aperture.inradius = float(inradius / corner);
    return result;
  }

}
