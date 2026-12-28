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

#include "rtx_lens_aperture.h"
#include "rtx_eye_model.h"
#include "rtx_lens_prescriptions.h"
#include "rtx_imgui.h"

namespace dxvk {

  namespace {
    constexpr double kPiDouble = 3.14159265358979323846;

    // The full frame format.
    constexpr double kSensorWidthMm = 36.0;
    constexpr double kSensorHeightMm = 24.0;

    RemixGui::ComboWithKey<LensObserver> observerCombo {
      "Observer##lens",
      RemixGui::ComboWithKey<LensObserver>::ComboEntries { {
        { LensObserver::Camera, "Camera" },
        { LensObserver::Eye, "Eye" },
      } }
    };

    RemixGui::ComboWithKey<LensDesign> prescriptionCombo {
      "Lens##lens",
      RemixGui::ComboWithKey<LensDesign>::ComboEntries { {
        { LensDesign::DoubleGauss50mm, kLensPrescriptions[0].name },
        { LensDesign::WideAngle22mm, kLensPrescriptions[1].name },
        { LensDesign::UltraWide18mm, kLensPrescriptions[2].name },
      } }
    };

    RemixGui::ComboWithKey<LensCoating> coatingCombo {
      "Coating##lens",
      RemixGui::ComboWithKey<LensCoating>::ComboEntries { {
        { LensCoating::None, "None" },
        { LensCoating::SingleLayer, "Single Layer (MgF2)" },
        { LensCoating::Multilayer, "Multilayer (MgF2, ZrO2, matched oxide)" },
      } }
    };
  }

  bool LensAperture::updateLensSystem(LensSystem& lensSystem) {
    return lensSystem.update(static_cast<uint32_t>(prescription()), coating(), coatingWavelengthNm(), sensorReflectance());
  }

  LensIris::Settings LensAperture::getIrisSettings(float fNumber, double stopRadius, double maxStopRadius) {
    // The curvature is the inradius divided by the blade radius, from 0 for straight blades to 1 for a circle.
    const float curvature = std::clamp(apertureCircularFNumber() / std::max(fNumber, 0.5f), 0.0f, 1.0f);
    const float rotation = apertureRotation() * (float(kPiDouble) / 180.0f);

    // Placement errors are fixed in mm, so their size relative to the opening grows as the iris closes.
    const double tolerance = std::max(double(apertureBladeTolerance()), 0.0);
    const float distanceJitter = float(tolerance * maxStopRadius / std::max(stopRadius, 1e-6));
    return { getBladeCount(), curvature, rotation, distanceJitter, float(tolerance) };
  }

  void LensAperture::getStreakWave(uint32_t side, uint32_t wave, float shortestPeriodDegrees, float longestPeriodDegrees,
                                   float& frequency, float& phase) {
    const uint32_t key = side * 64u + wave * 4u;
    const double shortest = double(shortestPeriodDegrees) * kPiDouble / 180.0;
    const double period = shortest * std::pow(double(longestPeriodDegrees) / double(shortestPeriodDegrees), double(LensIris::hashUnit(key + 101u)));
    frequency = float(2.0 * kPiDouble / period);
    phase = float(2.0 * kPiDouble * double(LensIris::hashUnit(key + 102u)));
  }

  float LensAperture::getSensorHalfHeightMm(float aspectRatio) {
    const double aspect = std::max(double(aspectRatio), 1e-3);
    return float(0.5 * std::min(kSensorHeightMm, kSensorWidthMm / aspect));
  }

  float LensAperture::getImageHalfHeightMm(float aspectRatio, float focalLengthMm, float tanHalfFovY) {
    return std::min(focalLengthMm * tanHalfFovY, getSensorHalfHeightMm(aspectRatio));
  }

  void LensAperture::showImguiSettings() {
    ImGui::Text("Lens (shared by the bloom and the lens flare):");
    ImGui::Indent();
    observerCombo.getKey(&observerObject());
    RemixGui::SetTooltipToLastWidgetOnHover("Camera: this lens's diffraction, scatter and ghosts. Eye: the human eye's, with no ghosts.");

    if (!isEye()) {
      prescriptionCombo.getKey(&prescriptionObject());
      RemixGui::DragFloat("f-number##lens", &fNumberObject(), 0.05f, 1.0f, 32.0f, "f/%.1f");
      RemixGui::SetTooltipToLastWidgetOnHover("Stopping down grows the diffraction starburst and makes the iris more polygonal.");
      RemixGui::SliderInt("Iris Blades", &apertureBladesObject(), 0, LENS_APERTURE_MAX_BLADES);
      RemixGui::SetTooltipToLastWidgetOnHover("Below 3 the iris is circular. A regular iris with straight blades gives one diffraction spike per blade\nfor even counts and two for odd counts.");
      RemixGui::DragFloat("Iris Circular Down To", &apertureCircularFNumberObject(), 0.05f, 0.0f, 32.0f, "f/%.1f");
      RemixGui::SetTooltipToLastWidgetOnHover("The curved blades form a circle down to this f-number, and a polygon with arcs for sides past it.\n0 for straight blades, which give a starburst at any aperture.");
      RemixGui::DragFloat("Iris Rotation", &apertureRotationObject(), 0.5f, -180.0f, 180.0f, "%.1f deg");
      RemixGui::DragFloat("Iris Blade Tolerance", &apertureBladeToleranceObject(), 0.0005f, 0.0f, 0.1f, "%.4f");
      RemixGui::SetTooltipToLastWidgetOnHover("How far each blade sits off its regular place, RMS, as a share of the widest opening.\nAs the iris closes, some blades can disappear behind their neighbours. 0 for a regular iris.");
      RemixGui::DragFloat("Iris Edge Roughness", &apertureEdgeRoughnessObject(), 0.01f, 0.0f, 2.0f, "%.2f");
      RemixGui::SetTooltipToLastWidgetOnHover("The streaks the blades' rough edges leave along the diffraction spikes, as their RMS contrast.\n0 for perfectly smooth blades.");
      coatingCombo.getKey(&coatingObject());
      RemixGui::DragFloat("Coating Wavelength##lens", &coatingWavelengthNmObject(), 1.0f, 380.0f, 780.0f, "%.0f nm");
      RemixGui::SetTooltipToLastWidgetOnHover("The coating's layers are a quarter or half wave thick here. The ghosts take the colour of the\nwavelengths furthest from it.");
      RemixGui::DragFloat("Sensor Reflectance##lens", &sensorReflectanceObject(), 0.005f, 0.0f, 1.0f, "%.3f");
      RemixGui::DragFloat("Surface Roughness##lens", &surfaceRoughnessNmObject(), 0.05f, 0.0f, 20.0f, "%.2f nm");
      RemixGui::DragFloat("Mechanical Scatter##lens", &mechanicalScatterObject(), 0.001f, 0.0f, 0.5f, "%.3f");
      RemixGui::SetTooltipToLastWidgetOnHover("Light the barrel, mount, edges, dust and camera body scatter into a wide veil.");
    } else {
      RemixGui::DragFloat("Age##eye", &EyeModel::ageObject(), 0.5f, 1.0f, 100.0f, "%.0f years");
      RemixGui::SetTooltipToLastWidgetOnHover("Older eyes have smaller pupils and scatter more light.");
      RemixGui::DragFloat("Pigmentation##eye", &EyeModel::pigmentationObject(), 0.01f, 0.0f, 1.2f, "%.2f");
      RemixGui::SetTooltipToLastWidgetOnHover("0 for very dark eyes, 0.5 brown, 1 blue-green, 1.2 very light blue.");
      RemixGui::DragFloat("Fixed Pupil##eye", &EyeModel::pupilDiameterMmObject(), 0.05f, 0.0f, 8.0f, "%.2f mm");
      RemixGui::SetTooltipToLastWidgetOnHover("0 follows the field's luminance.");
      RemixGui::DragFloat("Luminance Scale##eye", &EyeModel::luminanceScaleObject(), 10.0f, 0.0f, 1e6f, "%.0f cd/m^2");
      RemixGui::SetTooltipToLastWidgetOnHover("Candela per square metre per unit of radiance. 0 takes it from the Physical Atmosphere's sun.");
      RemixGui::DragFloat("Constriction Time##eye", &EyeModel::constrictionSecondsObject(), 0.01f, 0.0f, 10.0f, "%.2f s");
      RemixGui::DragFloat("Dilation Time##eye", &EyeModel::dilationSecondsObject(), 0.05f, 0.0f, 60.0f, "%.2f s");
      RemixGui::DragFloat("Hippus##eye", &EyeModel::hippusObject(), 0.01f, 0.0f, 4.0f, "%.2f");
      RemixGui::SetTooltipToLastWidgetOnHover("The pupil's unrest, which makes the glare pulse.");
      RemixGui::SliderInt("Eyelashes##eye", &EyeModel::lashesObject(), 0, 16);
      RemixGui::DragFloat("Particle Density##eye", &EyeModel::particleDensityObject(), 0.01f, 0.0f, 8.0f, "%.2f");
      RemixGui::SetTooltipToLastWidgetOnHover("The lens and vitreous particles that cast the ciliary corona's needles.");
      RemixGui::DragFloat("Halo Strength##eye", &EyeModel::haloStrengthObject(), 0.01f, 0.0f, 10.0f, "%.2f");
      RemixGui::SetTooltipToLastWidgetOnHover("The lenticular halo, the coloured ring the lens fibres diffract around lights.");
      RemixGui::DragFloat("Update Rate##eye", &EyeModel::updateRateHzObject(), 0.1f, 1.0f, 60.0f, "%.1f Hz");
    }

    ImGui::Unindent();
  }

}
