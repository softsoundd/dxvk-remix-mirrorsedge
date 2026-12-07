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
#include "rtx_hdr_analysis.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "dxvk_context.h"
#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "imgui/implot.h"
#include "imgui/imgui_impl_dxvk.hpp"
#include "rtx/pass/hdr/hdr_output_args.h"
#include "rtx_hdr.h"
#include "rtx_hdr_analysis_helpers.h"
#include "rtx_imgui.h"
#include "rtx_options.h"
#include "rtx_render/rtx_shader_manager.h"
#include "rtx_utils.h"

#include <rtx_shaders/hdr_analysis_measure.h>
#include <rtx_shaders/hdr_analysis_peak.h>
#include <rtx_shaders/hdr_analysis_reduce.h>
#include <rtx_shaders/hdr_analysis_render_cie.h>
#include <rtx_shaders/hdr_analysis_render_waveform.h>
#include <rtx_shaders/hdr_analysis_view.h>

namespace ImGui {
  void TextSeparator(const char* text, float pre_width = 10.0f);
}

namespace dxvk {

  namespace {

    constexpr uint32_t kCieHistogramElements = HDR_ANALYSIS_CIE_PEAK_INDEX + 1;
    constexpr uint32_t kWaveformHistogramElements = HDR_ANALYSIS_WAVEFORM_ELEMENTS;

    // The shaders read the args with std140 rules, which put each vec4 on a 16-byte boundary.
    static_assert(offsetof(HdrAnalysisArgs, heatmapLevels) % 16 == 0);
    static_assert(offsetof(HdrAnalysisArgs, highlightColour) % 16 == 0);

    // The CIE diagram and the waveform are never smaller than this along an axis.
    // It also sets their size before the panels first report theirs.
    constexpr uint32_t kGraphMinSize = 64;

    constexpr ImGuiWindowFlags kOverlayWindowFlags =
      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

    // The panels' default places keep this far from the screen's edges, in pixels.
    constexpr float kPanelMargin = 12.0f;

    // These colour the CIE diagram's outlines, before the panel brightness scales them.
    const ImVec4 kLocusColour = ImVec4(0.7f, 0.7f, 0.7f, 1.0f);
    const ImVec4 kBt709Colour = ImVec4(1.0f, 1.0f, 1.0f, 1.0f);
    const ImVec4 kDciP3Colour = ImVec4(1.0f, 0.7f, 0.2f, 1.0f);
    const ImVec4 kBt2020Colour = ImVec4(0.4f, 0.75f, 1.0f, 1.0f);
    constexpr float kOutlineWeight = 1.5f;

    // These colour the waveform's level grid and lines, before the panel brightness scales them.
    // ImPlot's default grid colour is too faint to show over the waveform, so the grid gets a brighter one.
    const ImVec4 kGridColour = ImVec4(0.8f, 0.8f, 0.8f, 0.4f);
    const ImVec4 kMaxLineColour = ImVec4(1.0f, 0.31f, 0.31f, 1.0f);
    const ImVec4 kMinLineColour = ImVec4(0.31f, 0.7f, 1.0f, 1.0f);
    const ImVec4 kGameWhiteLineColour = ImVec4(1.0f, 1.0f, 1.0f, 0.8f);
    const ImVec4 kPeakLineColour = ImVec4(1.0f, 0.0f, 1.0f, 0.8f);

    // This colours the highlight view in BT.709, and sets how far it replaces the picture.
    const vec4 kHighlightColour = vec4(1.0f, 1.0f, 0.0f, 0.5f);
    constexpr double kHighlightPulseSeconds = 1.0;

    class HdrAnalysisMeasureShader : public ManagedShader {
      SHADER_SOURCE(HdrAnalysisMeasureShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_analysis_measure)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(HDR_ANALYSIS_BINDING_ARGS)
        TEXTURE2D(HDR_ANALYSIS_BINDING_SOURCE)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_PARTIALS)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_CIE_HISTOGRAM)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM)
      END_PARAMETER()
    };

    class HdrAnalysisPeakShader : public ManagedShader {
      SHADER_SOURCE(HdrAnalysisPeakShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_analysis_peak)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(HDR_ANALYSIS_BINDING_ARGS)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_CIE_HISTOGRAM)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM)
      END_PARAMETER()
    };

    class HdrAnalysisReduceShader : public ManagedShader {
      SHADER_SOURCE(HdrAnalysisReduceShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_analysis_reduce)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(HDR_ANALYSIS_BINDING_ARGS)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_PARTIALS)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_STATS)
      END_PARAMETER()
    };

    class HdrAnalysisRenderCieShader : public ManagedShader {
      SHADER_SOURCE(HdrAnalysisRenderCieShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_analysis_render_cie)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(HDR_ANALYSIS_BINDING_ARGS)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_CIE_HISTOGRAM)
        RW_TEXTURE2D(HDR_ANALYSIS_BINDING_CIE_IMAGE)
      END_PARAMETER()
    };

    class HdrAnalysisRenderWaveformShader : public ManagedShader {
      SHADER_SOURCE(HdrAnalysisRenderWaveformShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_analysis_render_waveform)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(HDR_ANALYSIS_BINDING_ARGS)
        RW_STRUCTURED_BUFFER(HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM)
        RW_TEXTURE2D(HDR_ANALYSIS_BINDING_WAVEFORM_IMAGE)
      END_PARAMETER()
    };

    class HdrAnalysisViewShader : public ManagedShader {
      SHADER_SOURCE(HdrAnalysisViewShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_analysis_view)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(HDR_ANALYSIS_BINDING_ARGS)
        TEXTURE2D(HDR_ANALYSIS_BINDING_SOURCE)
        RW_TEXTURE2D(HDR_ANALYSIS_BINDING_VIEW_OUTPUT)
      END_PARAMETER()
    };

    Rc<DxvkBuffer> createDeviceBuffer(DxvkDevice* pDevice, VkDeviceSize size, const char* name) {
      DxvkBufferCreateInfo info = { };
      info.size = size;
      info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      return pDevice->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, name);
    }

    Rc<DxvkBuffer> createArgsBuffer(DxvkDevice* pDevice) {
      DxvkBufferCreateInfo info = { };
      info.size = sizeof(HdrAnalysisArgs);
      info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access = VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      return pDevice->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "HDR analysis args");
    }

    Rc<DxvkImageView> createStorageView(DxvkDevice* pDevice, const Rc<DxvkImage>& image) {
      DxvkImageViewCreateInfo viewInfo = { };
      viewInfo.type = VK_IMAGE_VIEW_TYPE_2D;
      viewInfo.format = image->info().format;
      viewInfo.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      viewInfo.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
      viewInfo.minLevel = 0;
      viewInfo.numLevels = 1;
      viewInfo.minLayer = 0;
      viewInfo.numLayers = 1;
      return pDevice->createImageView(image, viewInfo);
    }

    Rc<DxvkImage> createAnalysisImage(DxvkDevice* pDevice, VkExtent3D extent, VkFormat format, const char* name) {
      DxvkImageCreateInfo desc = { };
      desc.type = VK_IMAGE_TYPE_2D;
      desc.format = format;
      desc.extent = extent;
      desc.numLayers = 1;
      desc.mipLevels = 1;
      desc.sampleCount = VK_SAMPLE_COUNT_1_BIT;
      desc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                 | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      desc.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      desc.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                  | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      desc.tiling = VK_IMAGE_TILING_OPTIMAL;
      desc.layout = VK_IMAGE_LAYOUT_UNDEFINED;
      return pDevice->createImage(desc, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXRenderTarget, name);
    }

    uint32_t cropPixels(float percent, uint32_t size) {
      return uint32_t(float(size) * std::clamp(percent, 0.0f, 49.0f) / 100.0f);
    }

    // Formats nits or percent with fewer decimals as the value grows, so each keeps about four significant digits.
    std::string formatLevel(float value) {
      char text[32];
      const float magnitude = std::abs(value);
      if (magnitude < 1.0f) {
        std::snprintf(text, sizeof(text), "%.4f", value);
      } else if (magnitude < 100.0f) {
        std::snprintf(text, sizeof(text), "%.2f", value);
      } else {
        std::snprintf(text, sizeof(text), "%.1f", value);
      }
      return text;
    }

    // Formats a scale tick with only the decimals it needs, as 0.05, 2.5 or 203.
    std::string formatTick(float value) {
      char text[16];
      if (value == std::floor(value)) {
        std::snprintf(text, sizeof(text), "%.0f", value);
      } else if (value * 10.0f == std::floor(value * 10.0f)) {
        std::snprintf(text, sizeof(text), "%.1f", value);
      } else {
        std::snprintf(text, sizeof(text), "%.2f", value);
      }
      return text;
    }

    const char* gamutName(uint32_t gamut) {
      switch (gamut) {
      case HDR_ANALYSIS_GAMUT_BT709: return "BT.709";
      case HDR_ANALYSIS_GAMUT_DCI_P3: return "DCI-P3";
      default: return "BT.2020";
      }
    }

    ImVec4 scaleColour(const ImVec4& colour, float brightness) {
      return ImVec4(colour.x * brightness, colour.y * brightness, colour.z * brightness, colour.w);
    }

    void plotGamutTriangle(const char* label, const hdrAnalysis::Primaries& primaries, int cieSpace, const ImVec4& colour) {
      std::array<hdrAnalysis::Chromaticity, 4> points = {
        primaries.red, primaries.green, primaries.blue, primaries.red,
      };

      std::array<double, 4> xs = { };
      std::array<double, 4> ys = { };
      for (size_t i = 0; i < points.size(); i++) {
        hdrAnalysis::Chromaticity c = points[i];
        if (cieSpace == HDR_ANALYSIS_CIE_SPACE_UV) {
          c = hdrAnalysis::xyToUv(c);
        }
        xs[i] = c.x;
        ys[i] = c.y;
      }
      ImPlot::SetNextLineStyle(colour, kOutlineWeight);
      ImPlot::PlotLine(label, xs.data(), ys.data(), int(xs.size()));
    }

    void plotLocusLines(int cieSpace, const ImVec4& colour) {
      std::vector<double> xs;
      std::vector<double> ys;
      xs.reserve(hdrAnalysis::kSpectralLocus.size() + 1);
      ys.reserve(hdrAnalysis::kSpectralLocus.size() + 1);
      for (const hdrAnalysis::Chromaticity& point : hdrAnalysis::kSpectralLocus) {
        hdrAnalysis::Chromaticity c = point;
        if (cieSpace == HDR_ANALYSIS_CIE_SPACE_UV) {
          c = hdrAnalysis::xyToUv(c);
        }
        xs.push_back(c.x);
        ys.push_back(c.y);
      }
      // Returning to the first point draws the line of purples, which closes the horseshoe.
      xs.push_back(xs.front());
      ys.push_back(ys.front());
      ImPlot::SetNextLineStyle(colour, kOutlineWeight);
      ImPlot::PlotLine("##locus", xs.data(), ys.data(), int(xs.size()));
    }

  }

  RtxHdrAnalysis::RtxHdrAnalysis(DxvkDevice* pDevice)
    : CommonDeviceObject(pDevice) {
    m_readbackFence = new sync::Fence();

    // The panels' images have a texel for each pixel they cover, so nearest keeps every cell sharp.
    DxvkSamplerCreateInfo samplerInfo = { };
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    m_panelSampler = pDevice->createSampler(samplerInfo);
  }

  bool RtxHdrAnalysis::enabled() const {
    return enable();
  }

  void RtxHdrAnalysis::ensureResources(DxvkContext* pCtx, const VkExtent3D& extent) {
    // These have fixed sizes, so they are created once, and the ImGui textures of the graph images stay valid.
    if (m_argsBuffer == nullptr) {
      m_argsBuffer = createArgsBuffer(m_device);
      m_statsBuffer = createDeviceBuffer(m_device, sizeof(HdrAnalysisStats), "HDR analysis stats");
      m_cieHistogramBuffer = createDeviceBuffer(m_device, VkDeviceSize(kCieHistogramElements) * sizeof(uint32_t), "HDR analysis CIE histogram");
      m_waveformHistogramBuffer = createDeviceBuffer(m_device, VkDeviceSize(kWaveformHistogramElements) * sizeof(uint32_t), "HDR analysis waveform histogram");

      for (uint32_t slot = 0; slot < kReadbackSlots; slot++) {
        DxvkBufferCreateInfo readbackInfo = { };
        readbackInfo.size = sizeof(HdrAnalysisStats);
        readbackInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        readbackInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
        readbackInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT;
        m_statsReadbackBuffers[slot] = m_device->createBuffer(
          readbackInfo,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          DxvkMemoryStats::Category::RTXBuffer,
          str::format("HDR analysis stats readback ", slot).c_str());
      }

      const VkExtent3D cieExtent = { HDR_ANALYSIS_CIE_MAX_SIZE, HDR_ANALYSIS_CIE_MAX_SIZE, 1 };
      m_cieImage = createAnalysisImage(m_device, cieExtent, VK_FORMAT_R8G8B8A8_UNORM, "HDR analysis CIE image");
      m_cieImageView = createStorageView(m_device, m_cieImage);
      pCtx->changeImageLayout(m_cieImage, VK_IMAGE_LAYOUT_GENERAL);

      const VkExtent3D waveformExtent = { HDR_ANALYSIS_WAVEFORM_MAX_COLUMNS, HDR_ANALYSIS_WAVEFORM_MAX_LEVELS, 1 };
      m_waveformImage = createAnalysisImage(m_device, waveformExtent, VK_FORMAT_R8G8B8A8_UNORM, "HDR analysis waveform image");
      m_waveformImageView = createStorageView(m_device, m_waveformImage);
      pCtx->changeImageLayout(m_waveformImage, VK_IMAGE_LAYOUT_GENERAL);
    }

    if (extent.width == m_extent.width && extent.height == m_extent.height) {
      return;
    }

    // The partials and the per-pixel view image follow the back buffer's size.
    m_extent = extent;

    // The element after the most tiles the back buffer can hold is the probe's.
    const uint32_t maxGroupsX = (extent.width + HDR_ANALYSIS_TILE_SIZE - 1) / HDR_ANALYSIS_TILE_SIZE;
    const uint32_t maxGroupsY = (extent.height + HDR_ANALYSIS_TILE_SIZE - 1) / HDR_ANALYSIS_TILE_SIZE;
    const VkDeviceSize partialBytes = (VkDeviceSize(maxGroupsX) * maxGroupsY + 1) * sizeof(HdrAnalysisPartial);
    m_partialsBuffer = createDeviceBuffer(m_device, partialBytes, "HDR analysis partials");

    m_viewImage = createAnalysisImage(m_device, extent, VK_FORMAT_R16G16B16A16_SFLOAT, "HDR analysis view image");
    m_viewImageView = createStorageView(m_device, m_viewImage);
    pCtx->changeImageLayout(m_viewImage, VK_IMAGE_LAYOUT_GENERAL);

    // A new back buffer size usually comes with a new screen size, which the panels' default places follow.
    m_layoutReset = true;
  }

  void RtxHdrAnalysis::registerPanelTextures() {
    // The ImGui DXVK backend may not exist yet when the images are created, so their textures are registered from the overlay.
    if (m_cieImageView == nullptr || m_waveformImageView == nullptr) {
      return;
    }

    if (m_cieTextureId == nullptr) {
      m_cieTextureId = ImGui_ImplDxvk::AddTexture(m_panelSampler, m_cieImageView);
    }
    if (m_waveformTextureId == nullptr) {
      m_waveformTextureId = ImGui_ImplDxvk::AddTexture(m_panelSampler, m_waveformImageView);
    }
  }

  HdrAnalysisArgs RtxHdrAnalysis::buildArgs(const RtxHdr& hdr, const VkExtent3D& extent, const VkRect2D& srcRect, ReadbackFrame& frame) const {
    const bool hdrOutput = hdr.isOutputHdr();
    const bool pq = hdrOutput && hdr.outputSurfaceFormat().colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
    const float cutoff = hdrAnalysis::cutoffNits(waveformCutoff());
    const auto levels = hdrAnalysis::heatmapLevels(hdrOutput, cutoff);

    // The statistics and graphs cover the part of the back buffer the game presents, less the crops.
    const uint32_t shownLeft = std::min(uint32_t(std::max(srcRect.offset.x, 0)), extent.width - 1);
    const uint32_t shownTop = std::min(uint32_t(std::max(srcRect.offset.y, 0)), extent.height - 1);
    const uint32_t shownWidth = std::clamp(srcRect.extent.width, 1u, extent.width - shownLeft);
    const uint32_t shownHeight = std::clamp(srcRect.extent.height, 1u, extent.height - shownTop);

    const uint32_t left = cropPixels(cropLeft(), shownWidth);
    const uint32_t right = cropPixels(cropRight(), shownWidth);
    const uint32_t top = cropPixels(cropTop(), shownHeight);
    const uint32_t bottom = cropPixels(cropBottom(), shownHeight);
    const uint32_t areaWidth = std::max(1u, shownWidth - left - right);
    const uint32_t areaHeight = std::max(1u, shownHeight - top - bottom);

    // The probe reads the pixel under the cursor while the Remix menu is open, and the centre of the picture otherwise.
    // The presented part of the back buffer fills the screen, so the cursor maps onto it.
    int32_t probeX = int32_t(shownLeft + shownWidth / 2);
    int32_t probeY = int32_t(shownTop + shownHeight / 2);
    bool probeFollowsCursor = false;
    if (RtxOptions::showUI() != UIType::None && ImGui::GetCurrentContext() != nullptr) {
      const ImGuiIO& io = ImGui::GetIO();
      if (io.DisplaySize.x > 0.0f && io.DisplaySize.y > 0.0f && ImGui::IsMousePosValid(&io.MousePos)) {
        const float cursorX = std::clamp(io.MousePos.x / io.DisplaySize.x, 0.0f, 1.0f);
        const float cursorY = std::clamp(io.MousePos.y / io.DisplaySize.y, 0.0f, 1.0f);
        probeX = int32_t(shownLeft) + int32_t(cursorX * float(shownWidth));
        probeY = int32_t(shownTop) + int32_t(cursorY * float(shownHeight));
        probeFollowsCursor = true;
      }
    }
    probeX = std::clamp(probeX, int32_t(shownLeft), int32_t(shownLeft + shownWidth) - 1);
    probeY = std::clamp(probeY, int32_t(shownTop), int32_t(shownTop + shownHeight) - 1);

    frame.probePixel = { probeX, probeY };
    frame.probeFollowsCursor = probeFollowsCursor;
    frame.hdr = hdrOutput;

    uint32_t views = 0;
    if (viewHeatmap()) {
      views |= HDR_ANALYSIS_VIEW_HEATMAP;
    }
    if (viewGamutMap() && hdrOutput) {
      views |= HDR_ANALYSIS_VIEW_GAMUT_MAP;
    }
    if (viewHighlight()) {
      views |= HDR_ANALYSIS_VIEW_HIGHLIGHT;
    }
    if (viewBlackAbove()) {
      views |= HDR_ANALYSIS_VIEW_BLACK_ABOVE;
    }
    if (viewBlackBelow()) {
      views |= HDR_ANALYSIS_VIEW_BLACK_BELOW;
    }

    uint32_t histograms = 0;
    if (showCie()) {
      histograms |= HDR_ANALYSIS_HISTOGRAM_CIE;
    }
    if (showWaveform()) {
      histograms |= HDR_ANALYSIS_HISTOGRAM_WAVEFORM;
    }

    const uint32_t measureGroupsX = (areaWidth + HDR_ANALYSIS_TILE_SIZE - 1) / HDR_ANALYSIS_TILE_SIZE;
    const uint32_t measureGroupsY = (areaHeight + HDR_ANALYSIS_TILE_SIZE - 1) / HDR_ANALYSIS_TILE_SIZE;

    // The panels report the sizes the graphs cover on screen, so each cell lands on one pixel.
    // Until they have, the graphs use the smallest size.
    const int space = std::clamp(cieSpace(), 0, 1);
    VkExtent2D cieExtent = m_cieTargetExtent;
    cieExtent.width = std::clamp(cieExtent.width, kGraphMinSize, uint32_t(HDR_ANALYSIS_CIE_MAX_SIZE));
    cieExtent.height = std::clamp(cieExtent.height, kGraphMinSize, uint32_t(HDR_ANALYSIS_CIE_MAX_SIZE));

    // The waveform has no more columns than the area has sampled columns, so none of them is empty.
    const uint32_t sampledColumns = (areaWidth + 1) / 2;
    VkExtent2D waveformExtent = m_waveformTargetExtent;
    waveformExtent.width = std::clamp(waveformExtent.width, kGraphMinSize, uint32_t(HDR_ANALYSIS_WAVEFORM_MAX_COLUMNS));
    waveformExtent.width = std::max(std::min(waveformExtent.width, sampledColumns), 1u);
    waveformExtent.height = std::clamp(waveformExtent.height, kGraphMinSize, uint32_t(HDR_ANALYSIS_WAVEFORM_MAX_LEVELS));

    HdrAnalysisArgs args = { };
    args.sourceExtent = { extent.width, extent.height };
    args.areaOffset = { shownLeft + left, shownTop + top };
    args.areaExtent = { areaWidth, areaHeight };
    args.probePixel = { probeX, probeY };
    args.cieExtent = { cieExtent.width, cieExtent.height };
    args.waveformExtent = { waveformExtent.width, waveformExtent.height };
    args.hdr = hdrOutput;
    args.encoding = pq ? HDR_OUTPUT_ENCODING_PQ : HDR_OUTPUT_ENCODING_SCRGB;
    args.uiWhiteNits = hdr.uiNits();
    args.peakNits = hdr.peakNits();
    args.measureGroupsX = measureGroupsX;
    args.partialCount = measureGroupsX * measureGroupsY;
    args.histograms = histograms;
    args.cieSpace = uint32_t(space);
    args.waveformMode = uint32_t(std::clamp(waveformMode(), 0, 3));
    args.waveformTopCode = hdrOutput
      ? hdrAnalysis::pqEncode(cutoff)
      : hdrAnalysis::sdrCode(100.0f);
    args.waveformHeatmap = waveformHeatmap();
    args.waveformOutline = waveformOutline();
    args.views = views;
    args.viewWhite = std::clamp(brightness(), 0.0f, 1.0f);
    args.highlightMin = highlightMin();
    args.highlightMax = highlightMax();
    args.blackAbove = blackAbove();
    args.blackBelow = blackBelow();
    args.heatmapTop = levels[4];
    args.heatmapLevels = vec4(levels[0], levels[1], levels[2], levels[3]);
    args.highlightColour = kHighlightColour;

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const double pulsePhase = std::fmod(seconds, kHighlightPulseSeconds) / kHighlightPulseSeconds;
    args.highlightPulse = 0.5f - 0.5f * std::cos(2.0f * kPi * float(pulsePhase));
    return args;
  }

  void RtxHdrAnalysis::dispatchMeasure(DxvkContext* pCtx, const HdrAnalysisArgs& args, const Rc<DxvkImageView>& sourceView) {
    ScopedGpuProfileZone(pCtx, "HDR Analysis Measure");

    pCtx->bindResourceView(HDR_ANALYSIS_BINDING_SOURCE, sourceView, nullptr);
    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_PARTIALS,
      DxvkBufferSlice(m_partialsBuffer, 0, m_partialsBuffer->info().size));
    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_CIE_HISTOGRAM,
      DxvkBufferSlice(m_cieHistogramBuffer, 0, m_cieHistogramBuffer->info().size));
    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM,
      DxvkBufferSlice(m_waveformHistogramBuffer, 0, m_waveformHistogramBuffer->info().size));
    pCtx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrAnalysisMeasureShader::getShader());

    const VkExtent3D workgroups = util::computeBlockCount(
      VkExtent3D { args.areaExtent.x, args.areaExtent.y, 1 },
      VkExtent3D { HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1 });
    pCtx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxHdrAnalysis::dispatchPeak(DxvkContext* pCtx, const HdrAnalysisArgs& args) {
    const uint32_t cieCells = (args.histograms & HDR_ANALYSIS_HISTOGRAM_CIE) != 0
      ? args.cieExtent.x * args.cieExtent.y
      : 0;
    const uint32_t waveformCells = (args.histograms & HDR_ANALYSIS_HISTOGRAM_WAVEFORM) != 0
      ? HDR_ANALYSIS_WAVEFORM_CHANNELS * args.waveformExtent.x * args.waveformExtent.y
      : 0;
    const uint32_t cells = cieCells + waveformCells;
    if (cells == 0) {
      return;
    }

    ScopedGpuProfileZone(pCtx, "HDR Analysis Peak");

    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_CIE_HISTOGRAM,
      DxvkBufferSlice(m_cieHistogramBuffer, 0, m_cieHistogramBuffer->info().size));
    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM,
      DxvkBufferSlice(m_waveformHistogramBuffer, 0, m_waveformHistogramBuffer->info().size));
    pCtx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrAnalysisPeakShader::getShader());
    pCtx->dispatch((cells + HDR_ANALYSIS_PEAK_THREADS - 1) / HDR_ANALYSIS_PEAK_THREADS, 1, 1);
  }

  void RtxHdrAnalysis::dispatchReduce(DxvkContext* pCtx) {
    ScopedGpuProfileZone(pCtx, "HDR Analysis Reduce");

    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_PARTIALS,
      DxvkBufferSlice(m_partialsBuffer, 0, m_partialsBuffer->info().size));
    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_STATS,
      DxvkBufferSlice(m_statsBuffer, 0, m_statsBuffer->info().size));
    pCtx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrAnalysisReduceShader::getShader());
    pCtx->dispatch(1, 1, 1);
  }

  void RtxHdrAnalysis::dispatchRenderCie(DxvkContext* pCtx, const HdrAnalysisArgs& args) {
    ScopedGpuProfileZone(pCtx, "HDR Analysis Render CIE");

    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_CIE_HISTOGRAM,
      DxvkBufferSlice(m_cieHistogramBuffer, 0, m_cieHistogramBuffer->info().size));
    pCtx->bindResourceView(HDR_ANALYSIS_BINDING_CIE_IMAGE, m_cieImageView, nullptr);
    pCtx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrAnalysisRenderCieShader::getShader());

    const VkExtent3D workgroups = util::computeBlockCount(
      VkExtent3D { args.cieExtent.x, args.cieExtent.y, 1 },
      VkExtent3D { HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1 });
    pCtx->dispatch(workgroups.width, workgroups.height, 1);

    m_cieRenderedExtent = { args.cieExtent.x, args.cieExtent.y };
  }

  void RtxHdrAnalysis::dispatchRenderWaveform(DxvkContext* pCtx, const HdrAnalysisArgs& args) {
    ScopedGpuProfileZone(pCtx, "HDR Analysis Render Waveform");

    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_WAVEFORM_HISTOGRAM,
      DxvkBufferSlice(m_waveformHistogramBuffer, 0, m_waveformHistogramBuffer->info().size));
    pCtx->bindResourceView(HDR_ANALYSIS_BINDING_WAVEFORM_IMAGE, m_waveformImageView, nullptr);
    pCtx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrAnalysisRenderWaveformShader::getShader());

    const VkExtent3D workgroups = util::computeBlockCount(
      VkExtent3D { args.waveformExtent.x, args.waveformExtent.y, 1 },
      VkExtent3D { HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1 });
    pCtx->dispatch(workgroups.width, workgroups.height, 1);

    m_waveformRenderedExtent = { args.waveformExtent.x, args.waveformExtent.y };
  }

  void RtxHdrAnalysis::dispatchView(DxvkContext* pCtx, const Rc<DxvkImageView>& sourceView) {
    ScopedGpuProfileZone(pCtx, "HDR Analysis View");

    pCtx->bindResourceView(HDR_ANALYSIS_BINDING_SOURCE, sourceView, nullptr);
    pCtx->bindResourceView(HDR_ANALYSIS_BINDING_VIEW_OUTPUT, m_viewImageView, nullptr);
    pCtx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrAnalysisViewShader::getShader());

    const VkExtent3D workgroups = util::computeBlockCount(
      m_extent, VkExtent3D { HDR_ANALYSIS_TILE_SIZE, HDR_ANALYSIS_TILE_SIZE, 1 });
    pCtx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxHdrAnalysis::blitViewToSwap(DxvkContext* pCtx, const Rc<DxvkImage>& swapImage) {
    const DxvkFormatInfo* srcFormatInfo = imageFormatInfo(m_viewImage->info().format);
    const DxvkFormatInfo* dstFormatInfo = imageFormatInfo(swapImage->info().format);

    VkImageBlit blitInfo = { };
    blitInfo.srcSubresource = { srcFormatInfo->aspectMask, 0, 0, 1 };
    blitInfo.dstSubresource = { dstFormatInfo->aspectMask, 0, 0, 1 };
    blitInfo.srcOffsets[0] = { 0, 0, 0 };
    blitInfo.srcOffsets[1] = { int32_t(m_extent.width), int32_t(m_extent.height), 1 };
    blitInfo.dstOffsets[0] = { 0, 0, 0 };
    blitInfo.dstOffsets[1] = { int32_t(m_extent.width), int32_t(m_extent.height), 1 };

    const VkComponentMapping identityMap = {
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
    };

    pCtx->blitImage(swapImage, identityMap, m_viewImage, identityMap, blitInfo, VK_FILTER_NEAREST);
  }

  void RtxHdrAnalysis::refreshCachedStats(bool hdrOutput) {
    const auto now = std::chrono::steady_clock::now();
    const auto interval = std::chrono::milliseconds(std::max(updateIntervalMs(), 1));
    if (hasStats(hdrOutput) && now - m_lastStatsUpdate < interval) {
      return;
    }

    const uint64_t completed = m_readbackFence->value();
    int bestSlot = -1;
    uint64_t bestValue = 0;
    for (uint32_t slot = 0; slot < kReadbackSlots; slot++) {
      const uint64_t slotValue = m_readbackFenceValues[slot];
      if (slotValue != 0 && slotValue <= completed && slotValue >= bestValue) {
        bestValue = slotValue;
        bestSlot = int(slot);
      }
    }

    if (bestSlot < 0) {
      return;
    }

    const Rc<DxvkBuffer>& readback = m_statsReadbackBuffers[size_t(bestSlot)];
    void* mapped = readback->mapPtr(0);
    if (mapped != nullptr) {
      std::memcpy(&m_cachedStats.values, mapped, sizeof(HdrAnalysisStats));
      m_cachedStats.frame = m_readbackFrames[size_t(bestSlot)];
      m_cachedStats.valid = true;
      m_lastStatsUpdate = now;
    }
  }

  bool RtxHdrAnalysis::hasStats(bool hdrOutput) const {
    return m_cachedStats.valid && m_cachedStats.frame.hdr == hdrOutput;
  }

  void RtxHdrAnalysis::process(DxvkContext* pCtx,
                               const Rc<DxvkImage>& swapImage,
                               const Rc<DxvkImageView>& swapImageView,
                               const VkRect2D& srcRect) {
    if (!enabled() || pCtx == nullptr || swapImage == nullptr || swapImageView == nullptr) {
      return;
    }

    const VkExtent3D extent = swapImage->info().extent;
    ensureResources(pCtx, extent);

    RtxHdr& hdr = m_device->getCommon()->metaHdr();
    ReadbackFrame frame;
    const HdrAnalysisArgs args = buildArgs(hdr, extent, srcRect, frame);

    // Only the cells the graphs use this frame, and their peaks, need clearing.
    const VkDeviceSize cieCellBytes = VkDeviceSize(args.cieExtent.x) * args.cieExtent.y * sizeof(uint32_t);
    const VkDeviceSize waveformCellBytes =
      VkDeviceSize(HDR_ANALYSIS_WAVEFORM_CHANNELS) * args.waveformExtent.x * args.waveformExtent.y * sizeof(uint32_t);
    pCtx->clearBuffer(m_cieHistogramBuffer, 0, cieCellBytes, 0);
    pCtx->clearBuffer(m_cieHistogramBuffer, VkDeviceSize(HDR_ANALYSIS_CIE_PEAK_INDEX) * sizeof(uint32_t), sizeof(uint32_t), 0);
    pCtx->clearBuffer(m_waveformHistogramBuffer, 0, waveformCellBytes, 0);
    pCtx->clearBuffer(m_waveformHistogramBuffer, VkDeviceSize(HDR_ANALYSIS_WAVEFORM_PEAK_INDEX) * sizeof(uint32_t),
      VkDeviceSize(HDR_ANALYSIS_WAVEFORM_ELEMENTS - HDR_ANALYSIS_WAVEFORM_PEAK_INDEX) * sizeof(uint32_t), 0);
    const VkDeviceSize probeOffset = VkDeviceSize(args.partialCount) * sizeof(HdrAnalysisPartial);
    pCtx->clearBuffer(m_partialsBuffer, probeOffset, sizeof(HdrAnalysisPartial), 0);

    pCtx->updateBuffer(m_argsBuffer, 0, sizeof(args), &args);
    pCtx->bindResourceBuffer(HDR_ANALYSIS_BINDING_ARGS, DxvkBufferSlice(m_argsBuffer, 0, m_argsBuffer->info().size));

    dispatchMeasure(pCtx, args, swapImageView);
    dispatchPeak(pCtx, args);
    dispatchReduce(pCtx);

    if (showCie()) {
      dispatchRenderCie(pCtx, args);
    }

    if (showWaveform()) {
      dispatchRenderWaveform(pCtx, args);
    }

    if (args.views != 0) {
      dispatchView(pCtx, swapImageView);
      blitViewToSwap(pCtx, swapImage);
    }

    const uint32_t slot = m_readbackWriteSlot;
    m_readbackWriteSlot = (m_readbackWriteSlot + 1) % kReadbackSlots;
    pCtx->copyBuffer(m_statsReadbackBuffers[slot], 0, m_statsBuffer, 0, sizeof(HdrAnalysisStats));
    const uint64_t fenceValue = ++m_readbackCounter;
    m_readbackFenceValues[slot] = fenceValue;
    m_readbackFrames[slot] = frame;
    pCtx->signal(m_readbackFence, fenceValue);
  }

  float RtxHdrAnalysis::panelBrightness() const {
    return std::clamp(brightness(), 0.05f, 1.0f);
  }

  bool RtxHdrAnalysis::beginPanel(const char* name, bool* pOpen, int extraFlags) const {
    ImGuiWindowFlags flags = kOverlayWindowFlags | extraFlags;
    if (RtxOptions::showUI() == UIType::None) {
      flags |= ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoMove;
    }

    // The opacity applies to the window background only, so the game never shows through the graphs or text.
    ImGui::SetNextWindowBgAlpha(std::clamp(backgroundOpacity(), 0.0f, 1.0f));
    const bool visible = ImGui::Begin(name, pOpen, flags);

    // The Remix menu never comes to the front when clicked, so the panels go behind it instead.
    ImGui::BringWindowToDisplayBack(ImGui::GetCurrentWindow());

    if (!visible) {
      ImGui::End();
      return false;
    }

    ImGui::SetWindowFontScale(std::max(textSize(), 0.5f));
    ImGui::PushStyleColor(ImGuiCol_Text, scaleColour(ImGui::GetStyleColorVec4(ImGuiCol_Text), panelBrightness()));
    return true;
  }

  void RtxHdrAnalysis::endPanel() const {
    ImGui::PopStyleColor();
    ImGui::End();
  }

  void RtxHdrAnalysis::syncPanelOption(bool& open, RtxOption<bool>& showOption) {
    if (open) {
      return;
    }

    // The option changes at the end of the frame, so the panel stays closed until it has.
    if (showOption()) {
      showOption.setDeferred(false);
    } else {
      open = true;
    }
  }

  void RtxHdrAnalysis::showOverlay() {
    if (!enabled()) {
      return;
    }

    registerPanelTextures();

    RtxHdr& hdr = m_device->getCommon()->metaHdr();
    const bool hdrOutput = hdr.isOutputHdr();
    refreshCachedStats(hdrOutput);

    const bool applyLayout = m_layoutReset;
    m_layoutReset = false;
    if (applyLayout) {
      const float screenHeight = ImGui::GetMainViewport()->Size.y;
      m_cieWidth = std::max(320.0f, screenHeight * 0.36f);
      m_cieHeight = m_cieWidth;
      m_waveformWidth = std::max(360.0f, screenHeight * 0.42f);
      m_waveformHeight = std::max(220.0f, screenHeight * 0.24f);
    }

    if (showStats() && m_statsOpen) {
      drawStatsPanel(hdr, hdrOutput, applyLayout);
    }
    if (showCie() && m_cieOpen) {
      drawCiePanel(hdrOutput, applyLayout);
    }
    if (showWaveform() && m_waveformOpen) {
      drawWaveformPanel(hdr, hdrOutput, applyLayout);
    }

    syncPanelOption(m_statsOpen, showStatsObject());
    syncPanelOption(m_cieOpen, showCieObject());
    syncPanelOption(m_waveformOpen, showWaveformObject());
  }

  void RtxHdrAnalysis::drawStatsPanel(const RtxHdr& hdr, bool hdrOutput, bool applyLayout) {
    // Changing the side moves the panel straight away, as a layout reset does.
    const bool onRight = statsOnRight();
    const bool sideChanged = onRight != m_statsOnRight;
    m_statsOnRight = onRight;

    // The panel fits its contents, so its default place anchors a corner rather than setting a size.
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const ImGuiCond cond = applyLayout || sideChanged ? ImGuiCond_Always : ImGuiCond_FirstUseEver;
    const float top = viewport->Pos.y + kPanelMargin;
    if (onRight) {
      ImGui::SetNextWindowPos(ImVec2(viewport->Pos.x + viewport->Size.x - kPanelMargin, top), cond, ImVec2(1.0f, 0.0f));
    } else {
      ImGui::SetNextWindowPos(ImVec2(viewport->Pos.x + kPanelMargin, top), cond);
    }

    // The part after ### is the window's ID, so it keeps its place when the title changes with the output.
    const char* title = hdrOutput ? "HDR Analysis Stats###HdrAnalysisStats" : "SDR Analysis Stats###HdrAnalysisStats";
    if (!beginPanel(title, &m_statsOpen, ImGuiWindowFlags_AlwaysAutoResize)) {
      return;
    }

    // Peak, game white and UI white only shape HDR output.
    if (hdrOutput) {
      const char* encodingName = hdr.outputSurfaceFormat().colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT ? "HDR10 PQ" : "scRGB";
      ImGui::Text("%s, peak %.0f nits, game white %.0f nits, UI white %.0f nits",
        encodingName, hdr.peakNits(), hdr.gameNits(), hdr.uiNits());
    } else {
      ImGui::TextUnformatted("SDR gamma 2.2, in percent of white");
    }

    if (!hasStats(hdrOutput)) {
      ImGui::TextUnformatted("Waiting for measurement...");
      endPanel();
      return;
    }

    const HdrAnalysisStats& stats = m_cachedStats.values;
    const float invCount = stats.counts.x > 0 ? 1.0f / float(stats.counts.x) : 0.0f;
    const vec4 avg = vec4(stats.sumValues.x * invCount, stats.sumValues.y * invCount,
                          stats.sumValues.z * invCount, stats.sumValues.w * invCount);
    const bool probed = stats.probeInfo.x != 0;
    const bool rgbColumns = showRgbColumns();

    constexpr ImGuiTableFlags tableFlags = ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("hdr_analysis_stats", rgbColumns ? 5 : 3, tableFlags)) {
      ImGui::TableSetupColumn("");
      ImGui::TableSetupColumn(hdrOutput ? "Luminance (nits)" : "Luminance (%)");
      if (rgbColumns) {
        ImGui::TableSetupColumn("R");
        ImGui::TableSetupColumn("G");
        ImGui::TableSetupColumn("B");
      } else {
        ImGui::TableSetupColumn(hdrOutput ? "CLL (nits)" : "Max RGB (%)");
      }
      ImGui::TableHeadersRow();

      // The CLL column is each pixel's max(R, G, B), taken before the row's max, average or min.
      // The R, G and B columns take the row's max, average or min of each channel on its own.
      const auto row = [&](const char* label, float luminance, float cll, const vec4& channels) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(label);
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(formatLevel(luminance).c_str());
        if (rgbColumns) {
          ImGui::TableSetColumnIndex(2);
          ImGui::TextUnformatted(formatLevel(channels.x).c_str());
          ImGui::TableSetColumnIndex(3);
          ImGui::TextUnformatted(formatLevel(channels.y).c_str());
          ImGui::TableSetColumnIndex(4);
          ImGui::TextUnformatted(formatLevel(channels.z).c_str());
        } else {
          ImGui::TableSetColumnIndex(2);
          ImGui::TextUnformatted(formatLevel(cll).c_str());
        }
      };

      row("Max", stats.maxValues.w, stats.cllValues.x, stats.maxValues);
      row("Avg", avg.w, stats.cllValues.z * invCount, avg);
      row("Min", stats.minValues.w, stats.cllValues.y, stats.minValues);
      if (probed) {
        const vec4& probe = stats.probeValues;
        row("Probe", probe.w, std::max(std::max(probe.x, probe.y), probe.z), probe);
      }
      ImGui::EndTable();
    }

    if (probed) {
      const ReadbackFrame& frame = m_cachedStats.frame;
      const char* place = frame.probeFollowsCursor ? "under the cursor" : "the centre of the screen";
      ImGui::Text("Probe at %d, %d, %s", frame.probePixel.x, frame.probePixel.y, place);
      // The encode clamps HDR output to the peak, and SDR output can't pass white.
      if (stats.probeInfo.z) {
        ImGui::TextUnformatted(hdrOutput ? "The probe is at the peak, so it may be clipped"
                                         : "The probe is at white, so it may be clipped");
      }
    } else {
      ImGui::TextUnformatted("The probe is outside the measured area");
    }

    if (hdrOutput && stats.counts.x > 0) {
      const float total = float(stats.counts.x);
      ImGui::Text("Gamut: BT.709 %.1f%%, DCI-P3 %.1f%%, BT.2020 %.1f%%",
        100.0f * float(stats.counts.y) / total,
        100.0f * float(stats.counts.z) / total,
        100.0f * float(stats.counts.w) / total);
      if (probed) {
        ImGui::Text("Probe gamut: %s", gamutName(stats.probeInfo.y));
      }
    }

    endPanel();
  }

  void RtxHdrAnalysis::drawCiePanel(bool hdrOutput, bool applyLayout) {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const ImGuiCond cond = applyLayout ? ImGuiCond_Always : ImGuiCond_FirstUseEver;
    ImGui::SetNextWindowPos(
      ImVec2(viewport->Pos.x + kPanelMargin, viewport->Pos.y + viewport->Size.y - m_cieHeight - kPanelMargin), cond);
    ImGui::SetNextWindowSize(ImVec2(m_cieWidth, m_cieHeight), cond);

    const char* title = hdrOutput ? "HDR Analysis CIE###HdrAnalysisCie" : "SDR Analysis CIE###HdrAnalysisCie";
    if (!beginPanel(title, &m_cieOpen, 0)) {
      return;
    }

    const int space = std::clamp(cieSpace(), 0, 1);
    const double rangeX = space == HDR_ANALYSIS_CIE_SPACE_UV ? HDR_ANALYSIS_CIE_UV_RANGE_U : HDR_ANALYSIS_CIE_XY_RANGE_X;
    const double rangeY = space == HDR_ANALYSIS_CIE_SPACE_UV ? HDR_ANALYSIS_CIE_UV_RANGE_V : HDR_ANALYSIS_CIE_XY_RANGE_Y;

    // Both axes get the same scale, so the diagram keeps its shape.
    // The spare room goes above and to the right of it, where the locus leaves the diagram empty.
    double limitX = rangeX;
    double limitY = rangeY;
    if (m_ciePlotWidth > 0.0f && m_ciePlotHeight > 0.0f) {
      const double unitsPerPixel = std::max(rangeX / m_ciePlotWidth, rangeY / m_ciePlotHeight);
      limitX = unitsPerPixel * m_ciePlotWidth;
      limitY = unitsPerPixel * m_ciePlotHeight;
    }

    const float brightness = panelBrightness();
    constexpr ImPlotFlags plotFlags = ImPlotFlags_NoMouseText | ImPlotFlags_NoInputs | ImPlotFlags_NoBoxSelect;
    constexpr ImPlotAxisFlags axisFlags = ImPlotAxisFlags_Lock;

    if (ImPlot::BeginPlot("##cie", ImVec2(-1, -1), plotFlags)) {
      ImPlot::SetupAxes(space == HDR_ANALYSIS_CIE_SPACE_UV ? "u'" : "x",
                        space == HDR_ANALYSIS_CIE_SPACE_UV ? "v'" : "y",
                        axisFlags, axisFlags);
      ImPlot::SetupAxesLimits(0.0, limitX, 0.0, limitY, ImPlotCond_Always);
      ImPlot::SetupLegend(ImPlotLocation_NorthEast, ImPlotLegendFlags_NoButtons);
      ImPlot::SetupFinish();

      const ImVec2 plotSize = ImPlot::GetPlotSize();
      m_ciePlotWidth = plotSize.x;
      m_ciePlotHeight = plotSize.y;

      // The next frame renders the diagram with a cell for each pixel it covers here.
      const ImVec2 imageTopLeft = ImPlot::PlotToPixels(0.0, rangeY);
      const ImVec2 imageBottomRight = ImPlot::PlotToPixels(rangeX, 0.0);
      m_cieTargetExtent = {
        uint32_t(std::max(std::lround(imageBottomRight.x - imageTopLeft.x), 1L)),
        uint32_t(std::max(std::lround(imageBottomRight.y - imageTopLeft.y), 1L)),
      };

      if (m_cieTextureId != nullptr && m_cieRenderedExtent.width > 0) {
        const ImVec2 uvMax(float(m_cieRenderedExtent.width) / float(HDR_ANALYSIS_CIE_MAX_SIZE),
                           float(m_cieRenderedExtent.height) / float(HDR_ANALYSIS_CIE_MAX_SIZE));
        ImPlot::PlotImage("##cie_image", reinterpret_cast<ImTextureID>(m_cieTextureId),
          ImPlotPoint(0.0, 0.0), ImPlotPoint(rangeX, rangeY),
          ImVec2(0.0f, 0.0f), uvMax, ImVec4(brightness, brightness, brightness, 1.0f));
      }

      if (showLocus()) {
        plotLocusLines(space, scaleColour(kLocusColour, brightness));
      }
      if (showBt709()) {
        plotGamutTriangle("BT.709", hdrAnalysis::kBt709Primaries, space, scaleColour(kBt709Colour, brightness));
      }

      // SDR output holds BT.709 colours only, so the wider gamuts only show in HDR.
      if (hdrOutput && showDciP3()) {
        plotGamutTriangle("DCI-P3", hdrAnalysis::kDciP3Primaries, space, scaleColour(kDciP3Colour, brightness));
      }
      if (hdrOutput && showBt2020()) {
        plotGamutTriangle("BT.2020", hdrAnalysis::kBt2020Primaries, space, scaleColour(kBt2020Colour, brightness));
      }

      if (hasStats(hdrOutput) && m_cachedStats.values.probeInfo.w) {
        const vec4 chroma = m_cachedStats.values.probeChromaticity;
        const bool uv = space == HDR_ANALYSIS_CIE_SPACE_UV;
        const double x = uv ? chroma.z : chroma.x;
        const double y = uv ? chroma.w : chroma.y;

        // A white cross over a wider black one stays visible over any colour.
        ImPlot::SetNextMarkerStyle(ImPlotMarker_Plus, 9.0f, IMPLOT_AUTO_COL, 4.0f, ImVec4(0.0f, 0.0f, 0.0f, 1.0f));
        ImPlot::PlotScatter("##probe_outline", &x, &y, 1);
        ImPlot::SetNextMarkerStyle(ImPlotMarker_Plus, 9.0f, IMPLOT_AUTO_COL, 2.0f, scaleColour(ImVec4(1.0f, 1.0f, 1.0f, 1.0f), brightness));
        ImPlot::PlotScatter("##probe", &x, &y, 1);
      }

      ImPlot::EndPlot();
    }

    endPanel();
  }

  void RtxHdrAnalysis::drawWaveformPanel(const RtxHdr& hdr, bool hdrOutput, bool applyLayout) {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    const ImGuiCond cond = applyLayout ? ImGuiCond_Always : ImGuiCond_FirstUseEver;
    ImGui::SetNextWindowPos(
      ImVec2(viewport->Pos.x + viewport->Size.x - m_waveformWidth - kPanelMargin,
             viewport->Pos.y + viewport->Size.y - m_waveformHeight - kPanelMargin),
      cond);
    ImGui::SetNextWindowSize(ImVec2(m_waveformWidth, m_waveformHeight), cond);

    const char* title = hdrOutput ? "HDR Analysis Waveform###HdrAnalysisWaveform" : "SDR Analysis Waveform###HdrAnalysisWaveform";
    if (!beginPanel(title, &m_waveformOpen, 0)) {
      return;
    }

    const float brightness = panelBrightness();
    const float cutoff = hdrAnalysis::cutoffNits(waveformCutoff());
    const float topCode = hdrOutput ? hdrAnalysis::pqEncode(cutoff) : hdrAnalysis::sdrCode(100.0f);

    // The level grid draws over the waveform, so each level can be read across it.
    constexpr ImPlotFlags plotFlags = ImPlotFlags_NoMouseText | ImPlotFlags_NoInputs | ImPlotFlags_NoBoxSelect;
    constexpr ImPlotAxisFlags xFlags = ImPlotAxisFlags_Lock | ImPlotAxisFlags_NoGridLines;
    constexpr ImPlotAxisFlags yFlags = ImPlotAxisFlags_Lock | ImPlotAxisFlags_Foreground;
    // The legend sits above the plot, so it never covers the waveform.
    constexpr ImPlotLegendFlags legendFlags =
      ImPlotLegendFlags_NoButtons | ImPlotLegendFlags_Outside | ImPlotLegendFlags_Horizontal;

    std::vector<double> tickCodes;
    std::vector<const char*> tickLabels;
    std::vector<std::string> tickStorage;
    if (hdrOutput) {
      for (float nits : hdrAnalysis::kHdrWaveformTicks) {
        if (nits > cutoff) {
          break;
        }
        tickCodes.push_back(hdrAnalysis::pqEncode(nits));
        tickStorage.push_back(formatTick(nits));
      }
    } else {
      for (float percent : hdrAnalysis::kSdrWaveformTicks) {
        tickCodes.push_back(hdrAnalysis::sdrCode(percent));
        tickStorage.push_back(formatTick(percent) + "%");
      }
    }
    tickLabels.reserve(tickStorage.size());
    for (const std::string& label : tickStorage) {
      tickLabels.push_back(label.c_str());
    }

    ImPlot::PushStyleColor(ImPlotCol_AxisGrid, scaleColour(kGridColour, brightness));
    if (ImPlot::BeginPlot("##waveform", ImVec2(-1, -1), plotFlags)) {
      // The scale is PQ in HDR and gamma 2.2 in SDR, with ticks in the units the statistics use.
      const char* xLabel = waveformMode() == HDR_ANALYSIS_WAVEFORM_PARADE ? "Screen, for R, G and B" : "Screen";
      ImPlot::SetupAxes(xLabel, hdrOutput ? "Nits (PQ scale)" : "% of white (gamma 2.2 scale)", xFlags, yFlags);
      ImPlot::SetupAxesLimits(0.0, 1.0, 0.0, topCode, ImPlotCond_Always);
      if (!tickCodes.empty()) {
        ImPlot::SetupAxisTicks(ImAxis_Y1, tickCodes.data(), int(tickCodes.size()), tickLabels.data(), false);
      }
      ImPlot::SetupLegend(ImPlotLocation_North, legendFlags);
      ImPlot::SetupFinish();

      // The next frame renders the waveform with a cell for each pixel it covers here.
      const ImVec2 imageTopLeft = ImPlot::PlotToPixels(0.0, topCode);
      const ImVec2 imageBottomRight = ImPlot::PlotToPixels(1.0, 0.0);
      m_waveformTargetExtent = {
        uint32_t(std::max(std::lround(imageBottomRight.x - imageTopLeft.x), 1L)),
        uint32_t(std::max(std::lround(imageBottomRight.y - imageTopLeft.y), 1L)),
      };

      if (m_waveformTextureId != nullptr && m_waveformRenderedExtent.width > 0) {
        // The texture's first row holds the top of the scale, which ImPlot draws at the top.
        const ImVec2 uvMax(float(m_waveformRenderedExtent.width) / float(HDR_ANALYSIS_WAVEFORM_MAX_COLUMNS),
                           float(m_waveformRenderedExtent.height) / float(HDR_ANALYSIS_WAVEFORM_MAX_LEVELS));
        ImPlot::PlotImage("##waveform_image", reinterpret_cast<ImTextureID>(m_waveformTextureId),
          ImPlotPoint(0.0, 0.0), ImPlotPoint(1.0, topCode),
          ImVec2(0.0f, 0.0f), uvMax, ImVec4(brightness, brightness, brightness, 1.0f));
      }

      const auto drawLine = [&](const char* label, float value, const ImVec4& colour) {
        const float code = hdrOutput ? hdrAnalysis::pqEncode(value) : hdrAnalysis::sdrCode(value);
        const double xs[2] = { 0.0, 1.0 };
        const double ys[2] = { code, code };
        ImPlot::SetNextLineStyle(scaleColour(colour, brightness));
        ImPlot::PlotLine(label, xs, ys, 2);
      };

      if (hasStats(hdrOutput)) {
        drawLine("Max", m_cachedStats.values.maxValues.w, kMaxLineColour);
        drawLine("Min", m_cachedStats.values.minValues.w, kMinLineColour);
      }

      // In SDR, white is the top of the scale and there is no peak, so neither needs a line.
      if (hdrOutput) {
        drawLine("Game white", hdr.gameNits(), kGameWhiteLineColour);
        drawLine("Peak", hdr.peakNits(), kPeakLineColour);
      }

      ImPlot::EndPlot();
    }
    ImPlot::PopStyleColor();

    endPanel();
  }

  void RtxHdrAnalysis::showImguiSettings() {
    RemixGui::Checkbox("Enable HDR Analysis", &enableObject());
    ImGui::BeginDisabled(!enable());

    ImGui::TextSeparator("Panels");
    RemixGui::SliderFloat("Text size", &textSizeObject(), 0.5f, 2.0f, "%.2f");
    RemixGui::SliderFloat("Background opacity", &backgroundOpacityObject(), 0.05f, 1.0f, "%.2f");
    RemixGui::SliderFloat("Brightness", &brightnessObject(), 0.05f, 1.0f, "%.2f");
    RemixGui::SliderInt("Update interval (ms)", &updateIntervalMsObject(), 50, 5000);
    if (ImGui::Button("Reset panel layout")) {
      m_layoutReset = true;
    }

    ImGui::TextSeparator("Statistics");
    RemixGui::Checkbox("Statistics panel", &showStatsObject());
    RemixGui::Checkbox("Statistics on right", &statsOnRightObject());
    RemixGui::Checkbox("RGB columns", &showRgbColumnsObject());

    ImGui::TextSeparator("CIE diagram");
    RemixGui::Checkbox("CIE diagram", &showCieObject());
    RemixGui::Combo("CIE space", &cieSpaceObject(), "CIE 1931 xy\0CIE 1976 u'v'\0");
    RemixGui::Checkbox("Show locus", &showLocusObject());
    RemixGui::Checkbox("Show BT.709", &showBt709Object());
    RemixGui::Checkbox("Show DCI-P3 (HDR)", &showDciP3Object());
    RemixGui::Checkbox("Show BT.2020 (HDR)", &showBt2020Object());

    ImGui::TextSeparator("Waveform");
    RemixGui::Checkbox("Waveform", &showWaveformObject());
    RemixGui::Combo("Waveform mode", &waveformModeObject(), "Luminance\0Max channel\0RGB overlay\0RGB parade\0");
    // Each name is its own literal, because "\0" followed by a digit would read as an octal escape.
    RemixGui::Combo("Cutoff (HDR)", &waveformCutoffObject(), "10000 nits\0" "4000 nits\0" "2000 nits\0" "1000 nits\0");
    RemixGui::Checkbox("Waveform heatmap", &waveformHeatmapObject());
    RemixGui::Checkbox("Per-column outline", &waveformOutlineObject());

    ImGui::TextSeparator("Per-pixel views");
    RemixGui::Checkbox("Heatmap", &viewHeatmapObject());
    RemixGui::Checkbox("Gamut map (HDR)", &viewGamutMapObject());

    // The levels hold nits in HDR and percent of white in SDR.
    const bool hdrOutput = m_device->getCommon()->metaHdr().isOutputHdr();
    const float levelMax = hdrOutput ? 10000.0f : 100.0f;
    const char* levelFormat = hdrOutput ? "%.3f nits" : "%.3f%%";
    constexpr ImGuiSliderFlags levelFlags = ImGuiSliderFlags_Logarithmic;
    RemixGui::Checkbox("Highlight range", &viewHighlightObject());
    RemixGui::SliderFloat("Highlight min", &highlightMinObject(), 0.0f, levelMax, levelFormat, levelFlags);
    RemixGui::SliderFloat("Highlight max", &highlightMaxObject(), 0.0f, levelMax, levelFormat, levelFlags);
    RemixGui::Checkbox("Black above level", &viewBlackAboveObject());
    RemixGui::SliderFloat("Above level", &blackAboveObject(), 0.0f, levelMax, levelFormat, levelFlags);
    RemixGui::Checkbox("Black below level", &viewBlackBelowObject());
    RemixGui::SliderFloat("Below level", &blackBelowObject(), 0.0f, levelMax, levelFormat, levelFlags);

    ImGui::TextSeparator("Active area");
    RemixGui::SliderFloat("Crop left %", &cropLeftObject(), 0.0f, 49.0f, "%.1f");
    RemixGui::SliderFloat("Crop right %", &cropRightObject(), 0.0f, 49.0f, "%.1f");
    RemixGui::SliderFloat("Crop top %", &cropTopObject(), 0.0f, 49.0f, "%.1f");
    RemixGui::SliderFloat("Crop bottom %", &cropBottomObject(), 0.0f, 49.0f, "%.1f");

    ImGui::EndDisabled();
  }

}