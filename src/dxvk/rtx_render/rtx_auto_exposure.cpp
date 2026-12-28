/*
* Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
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

#include <rtx_shaders/auto_exposure.h>
#include <rtx_shaders/auto_exposure_histogram.h>
#include <rtx_shaders/auto_exposure_sky.h>

#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_auto_exposure.h"
#include "rtx_context.h"
#include "rtx_debug_view.h"
#include "rtx_imgui.h"
#include "rtx_shader_manager.h"
#include "rtx/pass/common_binding_indices.h"
#include "rtx/utility/debug_view_indices.h"

namespace dxvk {
  namespace {
    constexpr VkClearColorValue kNeutralExposure = { { 1.f } };
    constexpr float kMinPercentileGap = 1.f;

    class AutoExposureHistogramShader : public ManagedShader {
      SHADER_SOURCE(AutoExposureHistogramShader, VK_SHADER_STAGE_COMPUTE_BIT, auto_exposure_histogram)

      PUSH_CONSTANTS(ToneMappingAutoExposureArgs)

      BEGIN_PARAMETER()
        RW_TEXTURE2D(AUTO_EXPOSURE_COLOR_INPUT)
        RW_TEXTURE1D(AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(AutoExposureHistogramShader);

    class AutoExposureShader : public ManagedShader {
      SHADER_SOURCE(AutoExposureShader, VK_SHADER_STAGE_COMPUTE_BIT, auto_exposure)

      PUSH_CONSTANTS(ToneMappingAutoExposureArgs)

      BEGIN_PARAMETER()
        RW_TEXTURE1D(AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT)
        RW_TEXTURE1D(AUTO_EXPOSURE_EXPOSURE_INPUT_OUTPUT)
        RW_TEXTURE2D(AUTO_EXPOSURE_DEBUG_VIEW_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(AutoExposureShader);

    class AutoExposureSkyShader : public ManagedShader {
      SHADER_SOURCE(AutoExposureSkyShader, VK_SHADER_STAGE_COMPUTE_BIT, auto_exposure_sky)
      BINDLESS_ENABLED()
      BEGIN_PARAMETER()
        COMMON_RAYTRACING_BINDINGS
        RW_TEXTURE1D(AUTO_EXPOSURE_SKY_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(AutoExposureSkyShader);

    // A non-finite setting must not contaminate exposure history.
    float getMeterSetting(const RtxOption<float>& option) {
      const float value = option.get();
      return std::isfinite(value) ? value : option.getDefaultValue();
    }

    std::array<RtxOption<float>*, kExposureCurvePoints> getWeightCurve() {
      using Meter = DxvkAutoExposure;
      return { &Meter::exposureWeightCurve0, &Meter::exposureWeightCurve1, &Meter::exposureWeightCurve2,
               &Meter::exposureWeightCurve3, &Meter::exposureWeightCurve4 };
    }

    void showMeterSetting(const char* label, RtxOption<float>& option, float step, const char* format) {
      RemixGui::DragFloat(label, &option, step, option.getMinValue().value(), option.getMaxValue().value(), format, ImGuiSliderFlags_AlwaysClamp);
    }

    void showMeterRange(const char* lowLabel, RtxOption<float>& low, const char* highLabel, RtxOption<float>& high,
                        float step, const char* format, float gap = 0.f) {
      const float lower = low.getMinValue().value();
      const float upper = high.getMaxValue().value();
      const float highMin = getMeterSetting(low) + gap;
      const float lowMax = std::max(highMin, getMeterSetting(high)) - gap;

      // ImGui treats equal drag bounds as unbounded.
      ImGui::BeginDisabled(lowMax <= lower);
      RemixGui::DragFloat(lowLabel, &low, step, lower, lowMax, format, ImGuiSliderFlags_AlwaysClamp);
      ImGui::EndDisabled();
      ImGui::BeginDisabled(highMin >= upper);
      RemixGui::DragFloat(highLabel, &high, step, highMin, upper, format, ImGuiSliderFlags_AlwaysClamp);
      ImGui::EndDisabled();
    }
  }

  DxvkAutoExposure::DxvkAutoExposure(DxvkDevice* device)
  : CommonDeviceObject(device) {
  }

  DxvkAutoExposure::~DxvkAutoExposure() = default;

  void DxvkAutoExposure::showImguiSettings() {
    RemixGui::Checkbox("Eye Adaptation", &enabledObject());
    if (!enabled()) {
      return;
    }

    ImGui::Indent();
    RemixGui::Combo("Average Mode", &exposureAverageModeObject(), "Mean\0Median\0Trimmed Mean\0");
    showMeterSetting("Adaptation Speed", autoExposureSpeed, 0.001f, "%.3f");

    const bool trimmed = exposureAverageMode() == ExposureAverageMode::TrimmedMean;
    if (trimmed) {
      showMeterRange("Low Percentile", lowPercentile, "High Percentile", highPercentile, 0.1f, "%.1f", kMinPercentileGap);
      showMeterSetting("Target Luminance", targetLuminance, 0.001f, "%.3f");
      showMeterSetting("Min Average Luminance", minAverageLuminance, 0.001f, "%.3f");
      ImGui::BeginDisabled(RtxOptions::skyMode() != SkyMode::PhysicalAtmosphere);
      showMeterSetting("Sky Metering Key", skyMeteringKey, 0.001f, "%.3f");
      ImGui::EndDisabled();
      showMeterRange("Min Exposure (stops)", minExposureStops, "Max Exposure (stops)", maxExposureStops, 0.01f, "%.2f");
    } else {
      showMeterSetting("Min (EV100)", evMinValue, 0.01f, "%.2f");
      showMeterSetting("Max (EV100)", evMaxValue, 0.01f, "%.2f");
    }

    RemixGui::Checkbox("Center Weighted Metering", &exposureCenterMeteringEnabledObject());
    ImGui::BeginDisabled(!exposureCenterMeteringEnabled());
    showMeterSetting("Center Metering Size", centerMeteringSize, 0.01f, "%.2f");
    ImGui::EndDisabled();

    RemixGui::Checkbox("Exposure Compensation", &useExposureCompensationObject());
    if (useExposureCompensation()) {
      ImGui::Indent();
      const auto points = getWeightCurve();
      float values[kExposureCurvePoints];
      for (uint32_t i = 0; i < kExposureCurvePoints; i++) {
        values[i] = std::clamp(getMeterSetting(*points[i]), 0.f, 1.f);
      }

      ImGui::PlotLines("##ExposureWeights", values, kExposureCurvePoints, 0, "", 0.f, 1.f, ImVec2(0, 150.f));
      ImGui::Columns(kExposureCurvePoints, "splineControls");
      for (uint32_t i = 0; i < kExposureCurvePoints; i++) {
        ImGui::SetColumnWidth(i, 45);
        ImGui::PushID(i);
        if (ImGui::VSliderFloat("##Weight", ImVec2(25, 72), &values[i], 0.f, 1.f, "")) {
          points[i]->setDeferred(values[i]);
        }
        ImGui::PopID();

        const float ev = Lerp(trimmed ? kExposureMinEV : evMinValue(), trimmed ? kExposureMaxEV : evMaxValue(),
                              float(i) / (kExposureCurvePoints - 1));
        ImGui::Text("%.1f EV", ev);
        ImGui::NextColumn();
      }
      ImGui::Columns(1);

      if (ImGui::Button("Reset")) {
        for (auto* pPoint : points) {
          pPoint->setDeferred(1.f);
        }
      }
      ImGui::Unindent();
    }

    RemixGui::Separator();
    ImGui::Unindent();
  }

  void DxvkAutoExposure::createResources(Rc<DxvkContext> ctx) {
    if (m_exposure.image != nullptr) {
      return;
    }

    // Upscalers can sample the exposure before the first histogram dispatch.
    m_exposure = Resources::createImageResource(ctx, "autoexposure", { 1, 1, 1 }, VK_FORMAT_R32_SFLOAT,
      1, VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D, 0, VK_IMAGE_USAGE_STORAGE_BIT, kNeutralExposure);
    m_exposureHistogram = Resources::createImageResource(ctx, "autoexposure histogram", { EXPOSURE_HISTOGRAM_TEXELS, 1, 1 }, VK_FORMAT_R32_UINT,
      1, VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D);
  }

  void DxvkAutoExposure::dispatch(
    Rc<DxvkContext> ctx,
    const Resources::RaytracingOutput& rtOutput,
    const float frameTimeMilliseconds,
    bool resetHistory) {

    ScopedGpuProfileZone(ctx, "Auto Exposure");
    createResources(ctx);
    if (!enabled()) {
      if (!m_resetState) {
        const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        ctx->clearColorImage(m_exposure.image, kNeutralExposure, range);
      }
      m_resetState = true;
      return;
    }

    RtxContext& rtx = *static_cast<RtxContext*>(ctx.ptr());
    const ExposureAverageMode mode = exposureAverageMode();
    const float skyKey = mode == ExposureAverageMode::TrimmedMean && RtxOptions::skyMode() == SkyMode::PhysicalAtmosphere
      ? getMeterSetting(skyMeteringKey)
      : 0.f;

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    rtx.setFramePassStage(RtxFramePassStage::AutoExposure_Histogram);
    if (skyKey > 0.f) {
      ScopedGpuProfileZone(ctx, "Meter Skylight");
      rtx.bindCommonRayTracingResources(rtOutput);
      ctx->bindResourceView(AUTO_EXPOSURE_SKY_OUTPUT, m_exposureHistogram.view, nullptr);
      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, AutoExposureSkyShader::getShader());
      ctx->dispatch(1, 1, 1);
    }
    {
      ScopedGpuProfileZone(ctx, "Histogram");

      ToneMappingAutoExposureArgs pushArgs = {};
      pushArgs.averageMode = mode;
      pushArgs.skyMeteringKey = skyKey;
      pushArgs.resetHistory = resetHistory || m_resetState || m_previousMode != mode;
      m_resetState = false;
      m_previousMode = mode;

      // Keep fractional votes in the uint histogram without overflowing even for a uniform frame.
      const uint32_t numPixels = rtOutput.m_finalOutputExtent.width * rtOutput.m_finalOutputExtent.height;
      constexpr uint32_t kMaxVotes = 256;
      pushArgs.histogramScale = float(std::min(kMaxVotes, UINT32_MAX / std::max(numPixels, 1u)));

      // Use the deterministic frame interval (or 60 FPS) when time is paused.
      const float fallbackMs = RtxOptions::timeDeltaBetweenFrames() > 0.f ? RtxOptions::timeDeltaBetweenFrames() : 16.6f;
      const float effectiveFrameTimeMs = frameTimeMilliseconds > 0.f ? frameTimeMilliseconds : fallbackMs;
      pushArgs.autoExposureSpeed = getMeterSetting(autoExposureSpeed) * (0.001f * effectiveFrameTimeMs);
      if (mode == ExposureAverageMode::TrimmedMean) {
        pushArgs.evMinValue = kExposureMinEV;
        pushArgs.evRange = kExposureMaxEV - kExposureMinEV;
        const float low = getMeterSetting(lowPercentile);
        pushArgs.lowPercentile = low * 0.01f;
        pushArgs.highPercentile = std::max(getMeterSetting(highPercentile), low + kMinPercentileGap) * 0.01f;
        pushArgs.minExposureStops = getMeterSetting(minExposureStops);
        pushArgs.maxExposureStops = std::max(getMeterSetting(maxExposureStops), pushArgs.minExposureStops);
        pushArgs.targetLuminance = getMeterSetting(targetLuminance);
        pushArgs.minAverageLuminance = getMeterSetting(minAverageLuminance);
      } else {
        pushArgs.evMinValue = getMeterSetting(evMinValue);
        pushArgs.evRange = std::max(0.001f, getMeterSetting(evMaxValue) - pushArgs.evMinValue);
      }
      pushArgs.debugMode = ctx->getCommonObjects()->metaDebugView().debugViewIdx() == DEBUG_VIEW_EXPOSURE_HISTOGRAM;
      pushArgs.enableCenterMetering = exposureCenterMeteringEnabled();
      pushArgs.centerMeteringSize = getMeterSetting(centerMeteringSize);
      pushArgs.useExposureCompensation = useExposureCompensation();
      if (pushArgs.useExposureCompensation) {
        const auto points = getWeightCurve();
        for (uint32_t i = 0; i < kExposureCurvePoints; i++) {
          pushArgs.curve[i] = std::clamp(getMeterSetting(*points[i]), 0.f, 1.f);
        }
      }
      ctx->pushConstants(0, sizeof(pushArgs), &pushArgs);

      ctx->bindResourceView(AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT, m_exposureHistogram.view, nullptr);
      ctx->bindResourceView(AUTO_EXPOSURE_COLOR_INPUT, rtOutput.m_finalOutput.view(Resources::AccessType::Read), nullptr);
      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, AutoExposureHistogramShader::getShader());
      constexpr VkExtent3D kGroupSize = { EXPOSURE_HISTOGRAM_GROUP_WIDTH, EXPOSURE_HISTOGRAM_GROUP_WIDTH, 1 };
      const VkExtent3D workgroups = util::computeBlockCount(rtOutput.m_finalOutputExtent, kGroupSize);
      ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
    }

    {
      ScopedGpuProfileZone(ctx, "Exposure");
      rtx.setFramePassStage(RtxFramePassStage::AutoExposure_Exposure);
      DebugView& debugView = ctx->getDevice()->getCommon()->metaDebugView();

      ctx->bindResourceView(AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT, m_exposureHistogram.view, nullptr);
      ctx->bindResourceView(AUTO_EXPOSURE_EXPOSURE_INPUT_OUTPUT, m_exposure.view, nullptr);
      ctx->bindResourceView(AUTO_EXPOSURE_DEBUG_VIEW_OUTPUT, debugView.getDebugOutput(), nullptr);
      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, AutoExposureShader::getShader());
      ctx->dispatch(1, 1, 1);
    }
  }
}
