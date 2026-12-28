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
#include <cstdint>

#include "rtx/utility/lens_aperture.h"

namespace dxvk {

  // The same exposed edges define the aperture mask and its far-field diffraction.
  struct LensIris {
    struct Settings {
      uint32_t blades;
      float curvature;
      float rotation;
      float distanceJitter;
      float angleJitter;

      bool operator==(const Settings& other) const {
        return blades == other.blades && curvature == other.curvature && rotation == other.rotation &&
               distanceJitter == other.distanceJitter && angleJitter == other.angleJitter;
      }
    };

    struct Side {
      // The blade keeps its streak pattern when another blade disappears behind its neighbours.
      uint32_t blade;
      float centerAngle;
      float halfRange;
      float length;
    };

    LensApertureData aperture = {};
    std::array<Side, LENS_APERTURE_MAX_BLADES> sides = {};
    float area = 0.0f;
    // The f-number sets the radius of a circle with the same area as the regular iris, before placement errors.
    float areaRadius = 1.0f;

    static float hashUnit(uint32_t value);
    static LensIris calculate(const Settings& settings);
  };

}
