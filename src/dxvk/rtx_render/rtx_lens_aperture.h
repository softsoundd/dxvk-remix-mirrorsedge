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

#include <cstdint>

#include "rtx_option.h"
#include "rtx_lens_iris.h"
#include "rtx_lens_system.h"

namespace dxvk {

  // What sees the image. The human eye replaces the camera's lens altogether.
  enum class LensObserver : int {
    Camera = 0,
    Eye,
  };

  // The lens prescriptions of rtx_lens_prescriptions.h.
  enum class LensDesign : int {
    DoubleGauss50mm = 0,
    WideAngle22mm,
    UltraWide18mm,
  };

  // The camera's lens, its iris, prescription and coatings and the format it images onto, shared by the convolution
  // bloom and the lens flare. The iris's GPU counterpart is rtx/utility/lens_aperture.slangh.
  struct LensAperture {
    RTX_OPTION("rtx.lens", LensObserver, observer, LensObserver::Camera,
               "What sees the image: 0: Camera (this lens's diffraction, scatter and ghosts), 1: Eye (the human eye's\n"
               "diffraction and scatter, rtx.lens.eye.*, in place of the camera's lens, with no ghosts).");
    RTX_OPTION_ARGS("rtx.lens", float, fNumber, 4.0f,
                    "Aperture of the camera's lens. Stopping down grows the diffraction starburst and, past\n"
                    "rtx.lens.apertureCircularFNumber, makes the iris more polygonal. The lens flare is limited to its lens's widest\n"
                    "aperture.",
                    args.minValue = 1.0f, args.maxValue = 32.0f);
    RTX_OPTION_ARGS("rtx.lens", int, apertureBlades, 6,
                    "Number of iris blades, 3 to 16. Below 3 the iris is circular. A regular iris with straight blades gives one\n"
                    "diffraction spike per blade for even counts and two for odd counts. Only exposed edges contribute to the\n"
                    "starburst and shape the lens flare's ghosts.",
                    args.minValue = 0, args.maxValue = LENS_APERTURE_MAX_BLADES);
    RTX_OPTION_ARGS("rtx.lens", float, apertureCircularFNumber, 2.8f,
                    "f-number down to which the curved iris blades form a circle. Stopped down past it they leave a polygon with\n"
                    "arcs for sides, which straighten as the iris closes and bring out the starburst. 0 for straight blades.",
                    args.minValue = 0.0f, args.maxValue = 32.0f);
    RTX_OPTION("rtx.lens", float, apertureRotation, 15.0f, "Rotation of the iris in degrees.");
    RTX_OPTION("rtx.lens", LensDesign, prescription, LensDesign::UltraWide18mm,
               "Lens prescription, on a full frame sensor: 0: Double Gauss 50mm f/2 (Tronnier, US 2,673,491), 1: Wide Angle\n"
               "22mm f/2.8 (Nakamura), 2: Ultra Wide 18mm f/2.8 (Fujie, US 4,690,517), which matches a 90 degree horizontal view.\n"
               "The lens flare traces its ghosts, and the bloom spreads the light they carry as the lens's veil.");
    RTX_OPTION("rtx.lens", LensCoating, coating, LensCoating::SingleLayer,
               "Anti-reflection coating of the lens's air to glass surfaces, which sets the ghosts' brightness and colour and the\n"
               "veil they leave: 0: None (bare glass), 1: Single Layer (a quarter wave of MgF2), 2: Multilayer (quarter, half and\n"
               "quarter waves of MgF2, ZrO2 and an oxide whose index is matched to each glass).");
    RTX_OPTION_ARGS("rtx.lens", float, coatingWavelengthNm, 550.0f,
                    "Wavelength the coating's layers are a quarter (or half) wave thick at. The ghosts take the colour of the\n"
                    "wavelengths furthest from it.",
                    args.minValue = 380.0f, args.maxValue = 780.0f);
    RTX_OPTION_ARGS("rtx.lens", float, sensorReflectance, 0.02f,
                    "Reflectance of the sensor, which reflects light back into the lens and adds the ghosts between the sensor and\n"
                    "the rear elements. 0 disables them.",
                    args.minValue = 0.0f, args.maxValue = 1.0f);
    RTX_OPTION_ARGS("rtx.lens", float, surfaceRoughnessNm, 1.5f,
                    "RMS roughness of the lens's polished surfaces in nm. Each scatters (2 pi sigma dn / lambda)^2 of the light into\n"
                    "a narrow halo, more in blue.",
                    args.minValue = 0.0f, args.maxValue = 20.0f);
    RTX_OPTION_ARGS("rtx.lens", float, mechanicalScatter, 0.012f,
                    "Share of the light the barrel, mount, element edges, dust and camera body scatter into a wide veil. With the\n"
                    "coatings' inter-reflections it makes up the lens's veiling glare index, about 1.5% for a modern multicoated\n"
                    "lens, 2-6% for a single coated one and 10% or more uncoated (Kondo et al., JCII, 1981).",
                    args.minValue = 0.0f, args.maxValue = 0.5f);
    RTX_OPTION_ARGS("rtx.lens", float, apertureBladeTolerance, 0.01f,
                    "RMS placement error of the blades as a fraction of the widest opening's radius. As the iris closes, some\n"
                    "blades can disappear behind their neighbours. Set to 0 for a regular iris.",
                    args.minValue = 0.0f, args.maxValue = 0.1f);
    RTX_OPTION_ARGS("rtx.lens", float, apertureEdgeRoughness, 0.5f,
                    "RMS contrast of the streaks the iris blades' rough edges leave along the diffraction spikes. The sun's disc\n"
                    "blurs them away near the sun. 0 for perfectly smooth blades.",
                    args.minValue = 0.0f, args.maxValue = 2.0f);

    // Returns the blade count the shaders use, 0 for a circular iris.
    static uint32_t getBladeCount() {
      const int blades = apertureBlades();
      return blades >= 3 ? static_cast<uint32_t>(blades) : 0u;
    }

    static bool isEye() {
      return observer() == LensObserver::Eye;
    }

    // Use the effective f-number and physical stop radius after allowing for the lens's clear apertures.
    static LensIris::Settings getIrisSettings(float fNumber, double stopRadius, double maxStopRadius);

    // One of the waves that make up the streaks a blade's rough edge leaves across its spike, fixed for the blade: its
    // angular frequency in radians^-1, for a period between the given ones in degrees spread evenly on a log scale,
    // and its phase.
    static void getStreakWave(uint32_t side, uint32_t wave, float shortestPeriodDegrees, float longestPeriodDegrees,
                              float& frequency, float& phase);

    // Half the height, in mm, of the full frame (36 by 24 mm) sensor cropped to the screen's aspect ratio, as a
    // camera crops it for video.
    static float getSensorHalfHeightMm(float aspectRatio);

    // Half the height, in mm, of the image the screen shows: the full frame crop cropped further to the game's field of
    // view while the lens covers it, so that rays enter at their true angles, and otherwise the whole crop.
    static float getImageHalfHeightMm(float aspectRatio, float focalLengthMm, float tanHalfFovY);

    // Brings the shared lens system up to date with the options. Returns whether its ghosts changed.
    static bool updateLensSystem(LensSystem& lensSystem);

    static void showImguiSettings();
  };

}
