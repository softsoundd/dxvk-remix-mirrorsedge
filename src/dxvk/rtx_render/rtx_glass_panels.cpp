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
#include "rtx_glass_panels.h"

#include <algorithm>

#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_constants.h"
#include "rtx_imgui.h"
#include "rtx_options.h"
#include "rtx_shader_manager.h"

#include <rtx_shaders/glass_pane_map_bake.h>

namespace dxvk {

  namespace {

    class GlassPaneMapBakeShader : public ManagedShader {
      SHADER_SOURCE(GlassPaneMapBakeShader, VK_SHADER_STAGE_COMPUTE_BIT, glass_pane_map_bake)

      PUSH_CONSTANTS(GlassPaneMapBakeArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(GLASS_PANE_MAP_BAKE_ROUGHNESS_INPUT)
        RW_TEXTURE2D(GLASS_PANE_MAP_BAKE_OUTPUT)
      END_PARAMETER()
    };
    PREWARM_SHADER_PIPELINE(GlassPaneMapBakeShader);

    constexpr VkFormat kPaneMapFormat = VK_FORMAT_R16G16B16A16_UNORM;
    constexpr VkDeviceSize kPaneMapTexelBytes = 8;

    // Spreads the bakes a level's first frames bring over a few frames.
    constexpr uint32_t kMaxBakesPerFrame = 4;

    // A request waits up to this long for its roughness texture to stream in the mips that its pane map is baked from.
    // A level's first frames then do not bake from coarse mips and bake again moments later.
    constexpr uint32_t kMipWaitFrames = 120;

    // A request whose roughness texture never loads is dropped once no material has asked for it this long.
    constexpr uint32_t kRequestTimeoutFrames = 600;

    // A scene clear, such as a level load or a camera cut, recreates every material.
    // The maps that no material has asked for this long after it belong to an earlier scene.
    constexpr uint32_t kReleaseAfterClearFrames = 600;

    // Returns rtx.glassPanels.speckSize within the range the bake accepts.
    uint32_t getSpeckSize() {
      return uint32_t(std::clamp(GlassPanels::speckSize(), 0, GLASS_PANE_MAP_MAX_SPECK_SIZE));
    }

    RemixGui::ComboWithKey<GlassPanelRollerWaveAxis> rollerWaveAxisCombo {
      "Roller Wave Crests##glassPanels",
      RemixGui::ComboWithKey<GlassPanelRollerWaveAxis>::ComboEntries { {
        { GlassPanelRollerWaveAxis::Horizontal, "Horizontal" },
        { GlassPanelRollerWaveAxis::Vertical, "Vertical" },
      } }
    };

  }

  GlassPanels::PaneMapLayout GlassPanels::getPaneMapLayout(const DxvkImageView& roughnessView) {
    const DxvkImageViewCreateInfo& viewInfo = roughnessView.info();
    const Rc<DxvkImage>& image = roughnessView.image();
    const uint32_t maxSize = uint32_t(std::clamp(paneMapResolution(), 1, GLASS_PANE_MAP_MAX_SIZE));
    const uint32_t levelCount = std::max(viewInfo.numLevels, 1u);

    uint32_t mapLevel = levelCount - 1;
    for (uint32_t level = 0; level < levelCount; ++level) {
      const VkExtent3D extent = image->mipLevelExtent(viewInfo.minLevel + level);
      if (std::max(extent.width, extent.height) <= maxSize) {
        mapLevel = level;
        break;
      }
    }

    // The level above the pane map's, where the view has one, is read 2x2 texels to a pane map texel.
    // A frame thinner than a pane map texel then still separates its panes.
    PaneMapLayout layout;
    layout.extent = image->mipLevelExtent(viewInfo.minLevel + mapLevel);
    layout.sourceMip = mapLevel > 0 ? mapLevel - 1 : 0;
    layout.sourceFootprint = mapLevel > 0 ? 2 : 1;
    layout.sourceExtent = image->mipLevelExtent(viewInfo.minLevel + layout.sourceMip);

    // A view without a level small enough covers more of its texels with each pane map texel.
    while (std::max(layout.extent.width, layout.extent.height) > maxSize) {
      layout.extent.width = std::max(layout.extent.width / 2, 1u);
      layout.extent.height = std::max(layout.extent.height / 2, 1u);
      layout.sourceFootprint *= 2;
    }
    layout.extent.depth = 1;
    return layout;
  }

  // Returns whether a roughness texture has streamed in the mips that its pane map is baked from at full resolution.
  // Returns true for a texture that does not stream.
  bool GlassPanels::hasBakeMips(const TextureRef& roughnessTexture) {
    const Rc<ManagedTexture>& managedTexture = roughnessTexture.getManagedTexture();
    if (managedTexture == nullptr || managedTexture->m_assetData == nullptr) {
      return true;
    }

    const VkExtent3D& assetExtent = managedTexture->m_assetData->info().extent;
    const uint32_t maxSize = uint32_t(std::clamp(paneMapResolution(), 1, GLASS_PANE_MAP_MAX_SIZE));
    uint32_t mapLevel = 0;
    while (mapLevel + 1 < managedTexture->m_assetMipLevels &&
           std::max(std::max(assetExtent.width >> mapLevel, 1u), std::max(assetExtent.height >> mapLevel, 1u)) > maxSize) {
      ++mapLevel;
    }
    const uint32_t sourceLevel = mapLevel > 0 ? mapLevel - 1 : 0;
    return managedTexture->m_currentMip_begin <= sourceLevel;
  }

  bool GlassPanels::isBakeOutdated(const Entry& entry, const PaneMapLayout& layout) {
    const uint64_t area = uint64_t(layout.extent.width) * layout.extent.height;
    const uint64_t entryArea = uint64_t(entry.extent.width) * entry.extent.height;
    // A finer level above the pane map's, which separates thinner frames, also counts.
    return entry.roughnessThreshold != roughnessThreshold() || entry.speckSize != getSpeckSize() || area > entryArea ||
           (area == entryArea && layout.sourceFootprint > entry.sourceFootprint);
  }

  TextureRef GlassPanels::getPaneMap(const TextureRef& roughnessTexture, const uint32_t frame) {
    const XXH64_hash_t key = roughnessTexture.getImageHash();
    if (key == kEmptyHash) {
      return TextureRef();
    }

    // onFrameEnd bakes an outdated map again, while the material keeps this one.
    const auto entryIter = m_entries.find(key);
    if (entryIter != m_entries.end()) {
      entryIter->second.lastRequestClearCount = m_clearCount;
      return entryIter->second.texture;
    }

    const auto [requestIter, inserted] = m_requests.try_emplace(key);
    Request& request = requestIter->second;
    if (inserted) {
      request.roughnessTexture = roughnessTexture;
      request.firstRequestedFrame = frame;
    }
    request.lastRequestedFrame = frame;
    return TextureRef();
  }

  void GlassPanels::bake(Rc<DxvkContext>& ctx, const XXH64_hash_t key, const Request& request) {
    const Rc<DxvkImageView> roughnessView = request.roughnessTexture.getImageView();
    const PaneMapLayout layout = getPaneMapLayout(*roughnessView);

    const auto existingIter = m_entries.find(key);
    if (existingIter != m_entries.end() && !isBakeOutdated(existingIter->second, layout)) {
      return;
    }

    ScopedGpuProfileZone(ctx, "Glass Pane Map Bake");

    Entry entry;
    entry.paneMap = Resources::createImageResource(ctx, "glass pane map", layout.extent, kPaneMapFormat);
    // Each bake gets a hash of its own, so that the materials cached on the pane map's hash pick up a new bake.
    const uint64_t generation = s_generation.fetch_add(1, std::memory_order_relaxed) + 1;
    entry.paneMap.image->setHash(XXH3_64bits_withSeed(&generation, sizeof(generation), key));
    entry.texture = TextureRef(entry.paneMap.view);
    entry.roughnessTexture = request.roughnessTexture;
    entry.extent = layout.extent;
    entry.sourceFootprint = layout.sourceFootprint;
    entry.roughnessThreshold = roughnessThreshold();
    entry.speckSize = getSpeckSize();
    entry.bytes = VkDeviceSize(layout.extent.width) * layout.extent.height * kPaneMapTexelBytes;
    entry.lastRequestClearCount = m_clearCount;

    GlassPaneMapBakeArgs args = {};
    args.resolution = { layout.extent.width, layout.extent.height };
    args.sourceResolution = { layout.sourceExtent.width, layout.sourceExtent.height };
    args.sourceMip = layout.sourceMip;
    args.sourceFootprint = layout.sourceFootprint;
    args.roughnessThreshold = entry.roughnessThreshold;
    args.speckSize = entry.speckSize;

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx->bindResourceView(GLASS_PANE_MAP_BAKE_ROUGHNESS_INPUT, roughnessView, nullptr);
    ctx->bindResourceView(GLASS_PANE_MAP_BAKE_OUTPUT, entry.paneMap.view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, GlassPaneMapBakeShader::getShader());

    // Each pass reads what the passes before it wrote to the pane map.
    const GlassPaneMapBakePass firstPass = args.speckSize > 0 ? GlassPaneMapBakePass::RowSpecks : GlassPaneMapBakePass::RowRuns;
    for (uint32_t pass = uint32_t(firstPass); pass <= uint32_t(GlassPaneMapBakePass::ColumnRuns); ++pass) {
      args.pass = GlassPaneMapBakePass(pass);
      const bool rowPass = args.pass == GlassPaneMapBakePass::RowSpecks || args.pass == GlassPaneMapBakePass::RowRuns;
      ctx->pushConstants(0, sizeof(args), &args);
      ctx->dispatch(rowPass ? layout.extent.height : layout.extent.width, 1, 1);
    }

    Logger::info(str::format("[RTX-GlassPanels] Baked a ", layout.extent.width, "x", layout.extent.height,
                             " pane map from roughness texture 0x", std::hex, key, std::dec,
                             " (", layout.sourceExtent.width, "x", layout.sourceExtent.height, " source level)."));

    if (existingIter != m_entries.end()) {
      m_totalBytes -= existingIter->second.bytes;
    }
    m_totalBytes += entry.bytes;
    m_entries[key] = std::move(entry);
  }

  void GlassPanels::onFrameEnd(Rc<DxvkContext> ctx, const uint32_t frame) {
    ScopedCpuProfileZone();

    if (s_rebakeRequested.exchange(false, std::memory_order_relaxed)) {
      // The tagged draws translate again with the new generation, and request their maps again.
      m_entries.clear();
      m_totalBytes = 0;
      s_generation.fetch_add(1, std::memory_order_relaxed);
    }

    // A map the current scene uses bakes again once its texture has streamed in finer mips or a setting has changed.
    for (const auto& [key, entry] : m_entries) {
      if (entry.lastRequestClearCount != m_clearCount || m_requests.count(key) != 0) {
        continue;
      }
      const DxvkImageView* roughnessView = entry.roughnessTexture.getImageView();
      if (roughnessView != nullptr && isBakeOutdated(entry, getPaneMapLayout(*roughnessView))) {
        Request& request = m_requests[key];
        request.roughnessTexture = entry.roughnessTexture;
        request.firstRequestedFrame = frame;
        request.lastRequestedFrame = frame;
      }
    }

    uint32_t bakeCount = 0;
    for (auto iter = m_requests.begin(); iter != m_requests.end();) {
      const Request& request = iter->second;
      if (frame - request.lastRequestedFrame > kRequestTimeoutFrames) {
        iter = m_requests.erase(iter);
        continue;
      }
      const bool waitsForMips = frame - request.firstRequestedFrame < kMipWaitFrames && !hasBakeMips(request.roughnessTexture);
      if (bakeCount >= kMaxBakesPerFrame || request.roughnessTexture.getImageView() == nullptr || waitsForMips) {
        ++iter;
        continue;
      }
      bake(ctx, iter->first, request);
      ++bakeCount;
      iter = m_requests.erase(iter);
    }

    // The scene clear emptied the texture cache, so a map that no material has asked for since then has no other reference.
    if (m_releaseUnrequestedPending && frame - m_lastClearFrame >= kReleaseAfterClearFrames) {
      m_releaseUnrequestedPending = false;
      for (auto iter = m_entries.begin(); iter != m_entries.end();) {
        if (iter->second.lastRequestClearCount != m_clearCount) {
          m_totalBytes -= iter->second.bytes;
          iter = m_entries.erase(iter);
        } else {
          ++iter;
        }
      }
    }

    publishStatus();
  }

  void GlassPanels::clear(const uint32_t frame) {
    // The next scene's materials ask for their maps again, so the pending requests are left to them.
    m_requests.clear();
    ++m_clearCount;
    m_lastClearFrame = frame;
    m_releaseUnrequestedPending = true;
    publishStatus();
  }

  void GlassPanels::publishStatus() const {
    std::lock_guard<std::mutex> lock(s_statusMutex);
    s_status.paneMapCount = uint32_t(m_entries.size());
    s_status.pendingCount = uint32_t(m_requests.size());
    s_status.bytes = m_totalBytes;
  }

  void GlassPanels::fillShaderParams(GlassPanelArgs& args) {
    const float meterToWorld = RtxOptions::getMeterToWorldUnitScale();
    const float millimeterToWorld = 0.001f * meterToWorld;
    const float strength = GlassPanels::strength();

    args.enable = enable() && strength > 0.0f;
    args.roughnessThreshold = roughnessThreshold();
    args.pillowDepth = pillowDepthMillimeters() * millimeterToWorld * strength;
    args.pillowOutwardFraction = pillowOutwardFraction();
    args.paneTilt = paneTiltMilliradians() * 0.001f * strength;
    args.rollerWaveAmplitude = rollerWaveAmplitudeMillimeters() * millimeterToWorld * strength;
    args.rollerWaveLength = rollerWaveLengthMeters() * meterToWorld;
    args.rollerWaveAxis = rollerWaveAxis();
    args.waviness = wavinessMilliradians() * 0.001f * strength;
    args.wavinessScale = wavinessScaleMeters() * meterToWorld;
    args.interiorBrightness = interiorBrightness();
  }

  void GlassPanels::showImguiSettings() {
    const ImGuiSliderFlags sliderFlags = ImGuiSliderFlags_AlwaysClamp;

    ImGui::TextWrapped("Materials tagged \"Glass Panels\" in the texture list distort the reflections in their mirror-like glass "
                       "with each pane's bow, tilt, roller waves and waviness. The panes are the areas of the roughness texture "
                       "below the glass roughness threshold.");
    RemixGui::Checkbox("Enable##glassPanels", &enableObject());
    ImGui::BeginDisabled(!enable());

    RemixGui::DragFloat("Strength##glassPanels", &strengthObject(), 0.01f, 0.0f, 10.0f, "%.2f", sliderFlags);
    RemixGui::DragFloat("Glass Roughness Threshold##glassPanels", &roughnessThresholdObject(), 0.001f, 0.001f, 1.0f, "%.3f", sliderFlags);

    RemixGui::Separator();
    RemixGui::DragFloat("Pillow Depth (mm)##glassPanels", &pillowDepthMillimetersObject(), 0.05f, 0.0f, 100.0f, "%.2f", sliderFlags);
    RemixGui::DragFloat("Outward Pillow Share##glassPanels", &pillowOutwardFractionObject(), 0.01f, 0.0f, 1.0f, "%.2f", sliderFlags);
    RemixGui::DragFloat("Pane Tilt (mrad)##glassPanels", &paneTiltMilliradiansObject(), 0.05f, 0.0f, 50.0f, "%.2f", sliderFlags);

    RemixGui::Separator();
    RemixGui::DragFloat("Roller Wave Amplitude (mm)##glassPanels", &rollerWaveAmplitudeMillimetersObject(), 0.005f, 0.0f, 10.0f, "%.3f", sliderFlags);
    RemixGui::DragFloat("Roller Wave Length (m)##glassPanels", &rollerWaveLengthMetersObject(), 0.01f, 0.01f, 10.0f, "%.2f", sliderFlags);
    rollerWaveAxisCombo.getKey(&rollerWaveAxisObject());

    RemixGui::Separator();
    RemixGui::DragFloat("Waviness (mrad)##glassPanels", &wavinessMilliradiansObject(), 0.05f, 0.0f, 50.0f, "%.2f", sliderFlags);
    RemixGui::DragFloat("Waviness Scale (m)##glassPanels", &wavinessScaleMetersObject(), 0.05f, 0.01f, 100.0f, "%.2f", sliderFlags);

    RemixGui::Separator();
    RemixGui::DragFloat("Interior Brightness##glassPanels", &interiorBrightnessObject(), 0.01f, 0.0f, 100.0f, "%.2f", sliderFlags);

    RemixGui::Separator();
    RemixGui::DragInt("Pane Map Resolution##glassPanels", &paneMapResolutionObject(), 1.0f, 64, GLASS_PANE_MAP_MAX_SIZE, "%d", sliderFlags);
    RemixGui::DragInt("Speck Size##glassPanels", &speckSizeObject(), 0.1f, 0, GLASS_PANE_MAP_MAX_SPECK_SIZE, "%d", sliderFlags);
    Status status;
    {
      std::lock_guard<std::mutex> lock(s_statusMutex);
      status = s_status;
    }
    ImGui::Text("Pane maps: %u, %.1f MB, %u waiting", status.paneMapCount, double(status.bytes) / (1024.0 * 1024.0), status.pendingCount);
    if (ImGui::Button("Rebake Pane Maps##glassPanels")) {
      s_rebakeRequested.store(true, std::memory_order_relaxed);
    }
    RemixGui::SetTooltipToLastWidgetOnHover("Releases every pane map at the end of the frame. Each bakes again when its material is next drawn.");

    ImGui::EndDisabled();
  }

}
