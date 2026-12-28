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
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>

#include "../../../src/dxvk/rtx_render/rtx_lens_system.h"
#include "../../../src/util/log/log.h"

using namespace dxvk;

namespace dxvk {
  Logger Logger::s_instance("test_lens_system.log");
}

namespace {
  constexpr uint32_t kMiddle = LENS_FLARE_WAVELENGTHS / 2;

  bool checkGhost(const LensSystem& lens, const LensSystem::Ghost& ghost, double irisRadius, double degrees) {
    const double slope = std::tan(degrees * 3.14159265358979323846 / 180.0);
    const RayTransferMatrix& stop = ghost.toStop[kMiddle];
    const double center = -stop.b * slope / stop.a;
    const double radius = irisRadius / std::abs(stop.a);
    double low = center - radius;
    double high = center + radius;
    for (const auto& aperture : ghost.apertures) {
      if (std::abs(aperture.a) > 1e-9) {
        const double x = -aperture.b * slope / aperture.a;
        const double r = aperture.radius / std::abs(aperture.a);
        low = std::max(low, x - r);
        high = std::min(high, x + r);
      }
    }

    std::array<LensSystem::GhostMap, LENS_FLARE_WAVELENGTHS> maps;
    const double halfWidth = 0.5 * (high - low);
    const double survival = lens.mapGhost(ghost, slope, 0.5 * (low + high), halfWidth, irisRadius, maps);
    if (!(survival > 0.0 && survival <= 1.0)) {
      return false;
    }
    for (const auto& map : maps) {
      if (!std::isfinite(map.sensorCenter) || !std::isfinite(map.scaleX * map.scaleY) ||
          !std::isfinite(map.radial) || map.radial < 0.0) {
        return false;
      }
    }

    const auto& map = maps[kMiddle];
    if (ghost.first == 0 && degrees > 0.0) {
      // At 14 degrees the centre is blocked, but the far side of the pupil still casts a visible crescent.
      return ghost.pupil.radius > 0.0 && map.sensorCenter > 2.5 && map.sensorCenter < 3.5;
    }
    if (degrees == 0.0) {
      // The front element's reflection reaches about 20.5 mm on the sensor in a dense meridian trace.
      const double edge = ghost.pupil.radius;
      const double reach = edge * std::abs(map.scaleX) / std::sqrt(1.0 - map.radial * edge * edge);
      return std::abs(map.sensorCenter) < 1e-6 && std::abs(map.scaleX - map.scaleY) < 1e-6 &&
             reach > 19.0 && reach < 22.0 && stop.a + ghost.pupil.stopRadial * edge * edge < 0.0;
    }

    // At the meridional and sagittal folds the traced bundles still span several tenths of a millimetre.
    const double x = halfWidth * std::abs(map.scaleX);
    const double y = halfWidth * std::abs(map.scaleY);
    if (degrees == 19.5) {
      return map.sensorCenter > 3.5 && map.sensorCenter < 4.0 && y > 0.045;
    }
    return x > 0.15 && x < 1.0 && y > 0.08 && y < 1.1;
  }
}

int main() {
  LensSystem lens;
  constexpr uint32_t kUltraWide18mm = 2;
  lens.update(kUltraWide18mm, LensCoating::SingleLayer, 550.0f, 0.02f);
  const double pupil = lens.getFocalLength() / 8.0;
  const double stop = pupil * lens.getStopFromPupil();
  // The regular six-bladed f/4 iris has a corner radius of about 4.06 mm.
  constexpr double kIrisRadius = 4.06;
  auto ghosts = lens.traceGhosts(0.005 * 10.125 / pupil);

  struct Case {
    uint32_t first;
    uint32_t second;
    std::initializer_list<double> angles;
  };
  const Case cases[] = {
    { 0, 1, { 0.0, 14.0 } },
    { 2, 11, { 8.5, 8.8, 14.0, 16.7, 17.0 } },
    { 2, 12, { 8.5, 8.8, 14.0, 16.7, 17.0, 19.5 } }
  };
  for (const auto& pair : cases) {
    const auto it = std::find_if(ghosts.begin(), ghosts.end(), [&](const auto& ghost) {
      return ghost.first == pair.first && ghost.second == pair.second;
    });
    if (it == ghosts.end()) {
      std::cerr << "Missing ghost " << pair.first << "-" << pair.second << "\n";
      return -1;
    }

    lens.fitGhostPupil(*it, stop);
    for (const double angle : pair.angles) {
      if (!checkGhost(lens, *it, kIrisRadius, angle)) {
        std::cerr << "Invalid footprint for ghost " << it->first << "-" << it->second << " at " << angle << " degrees\n";
        return -1;
      }
    }
  }
  return 0;
}
