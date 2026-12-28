/*
* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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

#include "dxvk_context.h"
#include "rtx_options.h"
#include "rtx_resources.h"
#include "rtx/pass/tonemap/tonemapping.h"

namespace dxvk {

  class DxvkDevice;

  class DxvkAutoExposure : public CommonDeviceObject {
  public:
    explicit DxvkAutoExposure(DxvkDevice* device);
    ~DxvkAutoExposure();

    void dispatch(
      Rc<DxvkContext> ctx,
      const Resources::RaytracingOutput& rtOutput,
      const float frameTimeMilliseconds,
      bool resetHistory);

    void showImguiSettings();

    void createResources(Rc<DxvkContext> ctx);
    const Resources::Resource& getExposureTexture() const { return m_exposure; }

  private:

    Resources::Resource m_exposure;
    Resources::Resource m_exposureHistogram;

    bool m_resetState = true;
    ExposureAverageMode m_previousMode = ExposureAverageMode::Median;

    RTX_OPTION("rtx.autoExposure", bool, enabled, true, "Automatically adjusts exposure so that the image won't be too bright or too dark.");

    RTX_OPTION_ARGS("rtx.autoExposure", float, autoExposureSpeed, 5.f,
                    "Number of times per second the remaining exposure difference halves. Trimmed Mean adapts in stops. Zero holds exposure between resets.",
                    args.minValue = 0.f, args.maxValue = 100.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, evMinValue, -2.f, "Lower bound of the luminance histogram in EV100 for Mean and Median.",
                    args.minValue = -24.f, args.maxValue = 24.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, evMaxValue, 5.f, "Upper bound of the luminance histogram in EV100 for Mean and Median.",
                    args.minValue = -24.f, args.maxValue = 24.f);
    RTX_OPTION("rtx.autoExposure", bool, exposureCenterMeteringEnabled, false, "Gives higher weight to pixels around the screen center.");
    RTX_OPTION_ARGS("rtx.autoExposure", float, centerMeteringSize, 0.5f,
                    "Radius of the metering area as a fraction of the image width. Weight falls linearly from the center to zero at this radius.",
                    args.minValue = 0.01f, args.maxValue = 1.f);
    RTX_OPTION("rtx.autoExposure", ExposureAverageMode, exposureAverageMode, ExposureAverageMode::Median,
               "Valid values: <Mean=0, Median=1, TrimmedMean=2>. Mean and Median use the EV100 bounds. "
               "Trimmed Mean averages log luminance between two percentiles of the full HDR histogram and limits exposure in stops.");
    RTX_OPTION_ARGS("rtx.autoExposure", float, lowPercentile, 10.f,
                    "Trimmed Mean excludes the darkest samples below this percentile.",
                    args.minValue = 0.f, args.maxValue = 99.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, highPercentile, 90.f,
                    "Trimmed Mean excludes the brightest samples above this percentile. Keep it at least one percentage point above the low percentile.",
                    args.minValue = 1.f, args.maxValue = 100.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, targetLuminance, 0.18f,
                    "Linear luminance to which Trimmed Mean exposes the selected band before tonemapping. "
                    "Use 0.18 for middle grey or a higher target when metering bright surfaces.",
                    args.minValue = 0.001f, args.maxValue = 2.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, minAverageLuminance, 0.f,
                    "Protects midtones when bright surfaces dominate the selected band. "
                    "Trimmed Mean tries to keep the exposed geometric mean of all samples at or above this value. Zero disables this limit.",
                    args.minValue = 0.f, args.maxValue = 2.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, skyMeteringKey, 0.f,
                    "Limits exposure in outdoor shade using skylight at the camera and the brightness of the image. "
                    "Lower positive values darken the image. Zero skips the probe. Requires Trimmed Mean and Physical Atmosphere.",
                    args.minValue = 0.f, args.maxValue = 1.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, minExposureStops, -2.f, "Minimum exposure in stops for Trimmed Mean. Zero gives a multiplier of one.",
                    args.minValue = -12.f, args.maxValue = 12.f);
    RTX_OPTION_ARGS("rtx.autoExposure", float, maxExposureStops, 3.f, "Maximum exposure in stops for Trimmed Mean. Each stop doubles the multiplier.",
                    args.minValue = -12.f, args.maxValue = 12.f);
    RTX_OPTION("rtx.autoExposure", bool, useExposureCompensation, false, "Uses a curve to determine the importance of different exposure levels when calculating average exposure.");
    RTX_OPTION("rtx.autoExposure", float, exposureWeightCurve0, 1.f, "Curve control point 0.");
    RTX_OPTION("rtx.autoExposure", float, exposureWeightCurve1, 1.f, "Curve control point 1.");
    RTX_OPTION("rtx.autoExposure", float, exposureWeightCurve2, 1.f, "Curve control point 2.");
    RTX_OPTION("rtx.autoExposure", float, exposureWeightCurve3, 1.f, "Curve control point 3.");
    RTX_OPTION("rtx.autoExposure", float, exposureWeightCurve4, 1.f, "Curve control point 4.");
  };

}
