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

// Shared by the CPU sun and the transmittance bake. Distances are in km, angles in radians.
#ifdef __cplusplus
#include <algorithm>
#include <cmath>
#endif

namespace SunRefraction {
#ifdef __cplusplus
  using std::abs;
  using std::acos;
  using std::asin;
  using std::clamp;
  using std::cos;
  using std::exp;
  using std::max;
  using std::min;
  using std::sin;
  using std::sqrt;
#endif

  // A smooth dry-air profile giving 34 arcminutes of horizontal refraction on Earth.
  static const float kScaleHeight = 9.3f;
  static const float kStandardRefractivity = 0.000277f;

  // Air can be set to 100 for artistic extinction. Limit only the optical profile
  // to twice standard density and keep d(n r)/dr above 0.68 for large planets.
  // Stronger gradients can fold the transfer curve near a grazing ray.
  inline float groundRefractivity(float radius, float airDensity) {
    const float limit = min(2.0f * kStandardRefractivity, 0.32f * kScaleHeight / radius);
    return clamp(airDensity * kStandardRefractivity, 0.0f, limit);
  }

  // Snell's invariant for a spherical atmosphere is b = n r cos(elevation). In the
  // optical radius m = n r, a curved ray becomes a chord with coordinate u = m sin(elevation).
  // Represent m relative to the planet radius to preserve metre-scale height differences.
  inline float opticalHeight(float radius, float altitude, float refractivity) {
    return altitude + (radius + altitude) * refractivity * exp(-altitude / kScaleHeight);
  }

  inline float horizonCosine(float radius, float altitude, float refractivity) {
    const float ground = radius * refractivity;
    const float eye = opticalHeight(radius, altitude, refractivity);
    return -sqrt(max(0.0f, (eye - ground) * (2.0f * radius + eye + ground))) / (radius + eye);
  }

  struct Sample {
    float altitude;
    float distanceScale;
    float bend;
  };

  inline Sample sampleChord(float radius, float height, float refractivity) {
    // Invert m(r) with three Newton steps. Along the ray ds/du = 1 / (n + r dn/dr).
    float h = max(0.0f, height - radius * refractivity);
    float excess = 0.0f;
    float scale = 1.0f;
    if (refractivity > 0.0f) {
      for (int i = 0; i < 3; ++i) {
        excess = refractivity * exp(-h / kScaleHeight);
        scale = 1.0f / (1.0f + excess * (1.0f - (radius + h) / kScaleHeight));
        h = max(0.0f, h + (height - h - (radius + h) * excess) * scale);
      }
    }
    Sample result;
    result.altitude = h;
    result.distanceScale = scale;
    result.bend = excess * scale / ((1.0f + excess) * kScaleHeight);
    return result;
  }

  // Integrate -(dn/dr) cos(elevation) / n along the ray. Signed u runs smoothly through
  // the tangent point, including the air below an elevated observer looking down.
  inline float bending(float radius, float eye, float apparent, float refractivity) {
    const float m = radius + eye;
    const float start = m * sin(apparent);
    const float impact = m * cos(apparent);
    const float top = 12.0f * kScaleHeight;
    const float end = sqrt(max(0.0f, start * start + (top - eye) * (2.0f * radius + top + eye)));
    const float halfSpan = 0.5f * (end - start);

    // Integrate with twelve-point Gauss-Legendre quadrature.
    static const float nodes[6] = { 0.12523341f, 0.36783150f, 0.58731795f, 0.76990267f, 0.90411726f, 0.98156063f };
    static const float weights[6] = { 0.24914705f, 0.23349254f, 0.20316743f, 0.16007833f, 0.10693933f, 0.04717534f };
    float sum = 0.0f;
    for (int i = 0; i < 12; ++i) {
      const float x = (i < 6 ? -1.0f : 1.0f) * nodes[i % 6];
      const float t = (1.0f + x) * halfSpan;
      const float delta = t * (2.0f * start + t);
      const float height = eye + delta / (sqrt(m * m + delta) + m);
      const Sample sample = sampleChord(radius, height, refractivity);
      sum += weights[i % 6] * sample.bend / (radius + height);
    }
    return sum * halfSpan * impact;
  }

  // Invert true = apparent - bending by the secant method, staying above the limb.
  inline float apparentElevation(float radius, float eye, float refractivity,
                                float horizon, float limit, float elevation) {
    float previous = horizon;
    float previousError = limit - elevation;
    float apparent = max(horizon + 0.001f, elevation);
    for (int i = 0; i < 5; ++i) {
      const float error = apparent - elevation - bending(radius, eye, apparent, refractivity);
      if (abs(error) < 1e-7f || abs(error - previousError) < 1e-7f) {
        break;
      }
      const float slope = (apparent - previous) / (error - previousError);
      previous = apparent;
      previousError = error;
      apparent = max(horizon, apparent - error * slope);
    }
    return apparent;
  }

  struct Disc {
    float elevation;
    float verticalScale;
    float horizon;
  };

  // Visible area of the apparent ellipse relative to the full geometric disc.
  inline float projectedArea(float clearance, float sunRadius, float verticalScale) {
    const float x = clamp(clearance / max(sunRadius * verticalScale, 1e-7f), -1.0f, 1.0f);
    const float area = acos(-x) + x * sqrt(max(0.0f, 1.0f - x * x));
    return verticalScale * clamp(area / 3.14159265f, 0.0f, 1.0f);
  }

  inline Disc refractDisc(float radius, float altitude, float refractivity, float elevation, float sunRadius) {
    Disc disc;
    disc.horizon = asin(horizonCosine(radius, altitude, refractivity));
    disc.elevation = elevation;
    disc.verticalScale = 1.0f;

    // Fade to the geometric direction between 5 and 12 degrees.
    const float fade = clamp((0.20943951f - elevation) / 0.12217305f, 0.0f, 1.0f);
    if (refractivity <= 0.0f || fade == 0.0f) {
      return disc;
    }

    const float eye = opticalHeight(radius, altitude, refractivity);
    const float limit = disc.horizon - bending(radius, eye, disc.horizon, refractivity);
    // Below last contact only the phase functions and distant clouds need a direction.
    // Return smoothly to the geometric direction over the next two degrees.
    const float twilight = clamp(1.0f + (elevation + sunRadius - limit) / 0.03490659f, 0.0f, 1.0f);
    if (twilight == 0.0f) {
      return disc;
    }
    // Fit the ellipse to the visible interval. Once the lower limb is hidden, use the
    // horizon as the lower anchor and extend the same slope across the hidden part.
    const float halfWidth = max(sunRadius, 0.0001f);
    const float lower = max(limit, elevation - halfWidth);
    const float upper = max(lower + 0.0001f, elevation + halfWidth);
    const float bottom = lower == limit ? disc.horizon : apparentElevation(radius, eye, refractivity, disc.horizon, limit, lower);
    const float top = apparentElevation(radius, eye, refractivity, disc.horizon, limit, upper);
    const float scale = clamp((top - bottom) / (upper - lower), 1e-4f, 1.0f);
    const float t = fade * twilight;
    const float weight = t * t * (3.0f - 2.0f * t);
    disc.verticalScale += weight * (scale - 1.0f);
    disc.elevation += weight * (bottom + (elevation - lower) * scale - elevation);
    return disc;
  }
}
