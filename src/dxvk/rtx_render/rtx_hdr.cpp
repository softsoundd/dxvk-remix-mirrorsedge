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
#include "rtx_hdr.h"

#include <algorithm>
#include <cmath>
#include <iterator>

#include "dxvk_context.h"
#include "dxvk_device.h"
#include "dxvk_instance.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_dlfg.h"
#include "rtx_hdr_helpers.h"
#include "rtx_imgui.h"
#include "rtx_render/rtx_shader_manager.h"
#include "rtx/pass/hdr/hdr_output_args.h"

#include <rtx_shaders/hdr_output_vertex.h>
#include <rtx_shaders/hdr_output_fragment.h>
#include <rtx_shaders/hdr_output_compute.h>
#include <rtx_shaders/hdr_sdr_bridge.h>

namespace ImGui {
  void TextSeparator(const char* text, float pre_width = 10.0f);
}

namespace dxvk {

  namespace {

    // The vertex stage writes only its position, and the fragment stage writes one render target.
    class HdrOutputVertexShader : public ManagedShader {
      SHADER_SOURCE(HdrOutputVertexShader, VK_SHADER_STAGE_VERTEX_BIT, hdr_output_vertex)

      BEGIN_PARAMETER()
      END_PARAMETER()

      INTERFACE_INPUT_SLOTS(0);
      INTERFACE_OUTPUT_SLOTS(0);
    };

    class HdrOutputFragmentShader : public ManagedShader {
      SHADER_SOURCE(HdrOutputFragmentShader, VK_SHADER_STAGE_FRAGMENT_BIT, hdr_output_fragment)

      PUSH_CONSTANTS(HdrOutputPushConstants)

      BEGIN_PARAMETER()
        SAMPLER2D(HDR_OUTPUT_SOURCE_INPUT)
        TEXTURE2D(HDR_OUTPUT_OVERLAY_INPUT)
      END_PARAMETER()

      INTERFACE_INPUT_SLOTS(0);
      INTERFACE_OUTPUT_SLOTS(0b1);
    };

    class HdrOutputComputeShader : public ManagedShader {
      SHADER_SOURCE(HdrOutputComputeShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_output_compute)

      PUSH_CONSTANTS(HdrOutputPushConstants)

      BEGIN_PARAMETER()
        TEXTURE2D(HDR_OUTPUT_COMPUTE_INPUT)
        RW_TEXTURE2D(HDR_OUTPUT_COMPUTE_OUTPUT)
      END_PARAMETER()
    };

    class HdrSdrBridgeShader : public ManagedShader {
      SHADER_SOURCE(HdrSdrBridgeShader, VK_SHADER_STAGE_COMPUTE_BIT, hdr_sdr_bridge)

      PUSH_CONSTANTS(HdrSdrBridgePushConstants)

      BEGIN_PARAMETER()
        TEXTURE2D(HDR_SDR_BRIDGE_ORIGINAL_INPUT)
        RW_TEXTURE2D(HDR_SDR_BRIDGE_INPUT_OUTPUT)
      END_PARAMETER()
    };

    // These are the values of rtx.hdr.outputFormat.
    constexpr int kOutputFormatScRgb = 0;
    constexpr int kOutputFormatHdr10 = 1;

    bool isHdrColorSpace(VkColorSpaceKHR colorSpace) {
      return colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
          || colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
    }

    bool isTenBitFormat(VkFormat format) {
      return format == VK_FORMAT_A2B10G10R10_UNORM_PACK32
          || format == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    }

    const char* outputName(VkColorSpaceKHR colorSpace) {
      switch (colorSpace) {
      case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT: return "scRGB (16-bit float)";
      case VK_COLOR_SPACE_HDR10_ST2084_EXT: return "HDR10 (10-bit PQ)";
      default: return "SDR";
      }
    }

    const char* launchStateText(HdrLaunchState state) {
      switch (state) {
      case HdrLaunchState::Active: return "HDR is on.";
      case HdrLaunchState::NoContent: return "HDR is not available for this game.";
      case HdrLaunchState::Disabled: return "HDR was turned off when the game started.";
      case HdrLaunchState::DisplayNotHdr: return "The display was not in HDR mode when the game started.";
      case HdrLaunchState::NoColorSpaceSupport: return "The graphics driver does not offer HDR swap chains.";
      default: return "HDR has not been set up yet.";
      }
    }

  }

  RtxHdr::RtxHdr(DxvkDevice* device)
    : CommonDeviceObject(device) {
  }

  bool RtxHdr::decideLaunch(HWND window, bool hasContent) {
    HdrLaunchState state = HdrLaunchState::Active;

    if (!hasContent) {
      state = HdrLaunchState::NoContent;
    } else {
      const HdrDisplayInfo display = m_displayCache.get(window, true);

      if (!enable()) {
        state = HdrLaunchState::Disabled;
      } else if (!display.hdrActive) {
        state = HdrLaunchState::DisplayNotHdr;
      } else if (!m_device->instance()->extensions().extSwapchainColorSpace) {
        state = HdrLaunchState::NoColorSpaceSupport;
      }

      Logger::info(str::format("[RTX HDR] Display: ", display.valid ? "described" : "not described by DXGI",
                               ", HDR ", display.hdrActive ? "on" : (display.hdrSupported ? "supported but off" : "not supported"),
                               ", peak ", display.maxLuminance, " nits, full frame ", display.maxFullFrameLuminance,
                               " nits, minimum ", display.minLuminance, " nits, SDR white ", display.sdrWhiteNits, " nits."));
    }

    m_launchState.store(state);
    m_lastWantsHdr.store(wantsHdrOutput());
    m_lastOutputFormatOption.store(outputFormat());

    if (hasContent) {
      Logger::info(str::format("[RTX HDR] ", launchStateText(state)));
    }

    return state == HdrLaunchState::Active;
  }

  bool RtxHdr::updateDisplay(HWND window) {
    m_displayCache.get(window);

    const bool wants = wantsHdrOutput();
    const bool wantsChanged = m_lastWantsHdr.exchange(wants) != wants;

    // The encoding option changes the swap chain format too.
    const int encoding = outputFormat();
    const bool encodingChanged = m_lastOutputFormatOption.exchange(encoding) != encoding;

    return wantsChanged || (wants && encodingChanged);
  }

  bool RtxHdr::wantsHdrOutput() const {
    return pipelineActive() && enable() && m_displayCache.last().hdrActive;
  }

  uint32_t RtxHdr::getHdrSurfaceFormats(VkSurfaceFormatKHR* pFormats, bool displayReferredOnly) const {
    if (!wantsHdrOutput()) {
      return 0;
    }

    const VkSurfaceFormatKHR scRgb = { VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT };
    const VkSurfaceFormatKHR hdr10 = { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT };
    const VkSurfaceFormatKHR hdr10Bgr = { VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT };

    uint32_t count = 0;

    if (outputFormat() == kOutputFormatHdr10 || displayReferredOnly) {
      pFormats[count++] = hdr10;
      pFormats[count++] = hdr10Bgr;
      pFormats[count++] = scRgb;
    } else {
      pFormats[count++] = scRgb;
      pFormats[count++] = hdr10;
      pFormats[count++] = hdr10Bgr;
    }

    return count;
  }

  void RtxHdr::setOutputSurfaceFormat(const VkSurfaceFormatKHR& format) {
    const bool wasHdr = isOutputHdr();

    m_outputFormat.store(format.format);
    m_outputColorSpace.store(format.colorSpace);

    if (wasHdr != isOutputHdr() || pipelineActive()) {
      Logger::info(str::format("[RTX HDR] Swap chain output: ", outputName(format.colorSpace), ", format ", format.format, "."));
    }
  }

  VkSurfaceFormatKHR RtxHdr::outputSurfaceFormat() const {
    return { m_outputFormat.load(), m_outputColorSpace.load() };
  }

  bool RtxHdr::isOutputHdr() const {
    return isHdrColorSpace(m_outputColorSpace.load());
  }

  float RtxHdr::peakNits() const {
    const HdrDisplayInfo display = m_displayCache.last();
    return hdr::resolvePeakNits(peakBrightness(), display.hdrActive, display.maxLuminance);
  }

  float RtxHdr::gameNits() const {
    return std::min(gameBrightness(), peakNits());
  }

  float RtxHdr::uiNits() const {
    return std::min(uiBrightness(), peakNits());
  }

  VkHdrMetadataEXT RtxHdr::buildMetadata() const {
    const HdrDisplayInfo display = m_displayCache.last();

    hdr::HdrPrimaries primaries;
    std::copy(std::begin(display.redPrimary), std::end(display.redPrimary), primaries.red);
    std::copy(std::begin(display.greenPrimary), std::end(display.greenPrimary), primaries.green);
    std::copy(std::begin(display.bluePrimary), std::end(display.bluePrimary), primaries.blue);
    std::copy(std::begin(display.whitePoint), std::end(display.whitePoint), primaries.white);

    const hdr::HdrMasteringValues values =
      hdr::buildMasteringValues(primaries, display.minLuminance, display.maxFullFrameLuminance, peakNits());

    VkHdrMetadataEXT metadata = { };
    metadata.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
    metadata.displayPrimaryRed = { values.primaries.red[0], values.primaries.red[1] };
    metadata.displayPrimaryGreen = { values.primaries.green[0], values.primaries.green[1] };
    metadata.displayPrimaryBlue = { values.primaries.blue[0], values.primaries.blue[1] };
    metadata.whitePoint = { values.primaries.white[0], values.primaries.white[1] };
    metadata.maxLuminance = values.maxLuminance;
    metadata.minLuminance = values.minLuminance;
    metadata.maxContentLightLevel = values.maxContentLightLevel;
    metadata.maxFrameAverageLightLevel = values.maxFrameAverageLightLevel;

    return metadata;
  }

  void RtxHdr::setContentStatus(const HdrContentStatus& status) {
    std::lock_guard<dxvk::mutex> lock(m_statusMutex);
    m_contentStatus = status;
  }

  void RtxHdr::createOverlay(VkExtent2D extent) {
    DxvkImageCreateInfo info;
    info.type = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.flags = 0;
    info.sampleCount = VK_SAMPLE_COUNT_1_BIT;
    info.extent = { extent.width, extent.height, 1 };
    info.numLayers = 1;
    info.mipLevels = 1;
    info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    info.stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    info.access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    m_overlayImage = m_device->createImage(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                           DxvkMemoryStats::Category::RTXRenderTarget, "HDR overlay");

    DxvkImageViewCreateInfo viewInfo;
    viewInfo.type = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = info.format;
    viewInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    viewInfo.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.minLevel = 0;
    viewInfo.numLevels = 1;
    viewInfo.minLayer = 0;
    viewInfo.numLayers = 1;

    m_overlayView = m_device->createImageView(m_overlayImage, viewInfo);
  }

  void RtxHdr::beginOverlay(DxvkContext* ctx, VkExtent2D extent) {
    if (m_overlayImage == nullptr ||
        m_overlayImage->info().extent.width != extent.width ||
        m_overlayImage->info().extent.height != extent.height) {
      createOverlay(extent);

      const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
      ctx->initImage(m_overlayImage, range, VK_IMAGE_LAYOUT_UNDEFINED);
    }

    DxvkRenderTargets renderTargets;
    renderTargets.color[0].view = m_overlayView;
    renderTargets.color[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ctx->bindRenderTargets(renderTargets);

    VkClearValue clearValue = { };
    ctx->clearRenderTarget(m_overlayView, VK_IMAGE_ASPECT_COLOR_BIT, clearValue);
  }

  void RtxHdr::encode(DxvkContext* ctx,
                      const Rc<DxvkImageView>& dstView, VkRect2D dstRect,
                      const Rc<DxvkImageView>& srcView, VkRect2D srcRect,
                      bool useOverlay) {
    ScopedGpuProfileZone(ctx, "HDR Encode");

    const VkExtent3D dstExtent = dstView->mipLevelExtent(0);
    const VkExtent3D srcExtent = srcView->mipLevelExtent(0);

    if (!dstRect.extent.width || !dstRect.extent.height) {
      dstRect = { { 0, 0 }, { dstExtent.width, dstExtent.height } };
    }

    if (!srcRect.extent.width || !srcRect.extent.height) {
      srcRect = { { 0, 0 }, { srcExtent.width, srcExtent.height } };
    }

    DxvkInputAssemblyState iaState;
    iaState.primitiveTopology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    iaState.primitiveRestart = VK_FALSE;
    iaState.patchVertexCount = 0;
    ctx->setInputAssemblyState(iaState);
    ctx->setInputLayout(0, nullptr, 0, nullptr);

    DxvkRasterizerState rsState;
    rsState.polygonMode = VK_POLYGON_MODE_FILL;
    rsState.cullMode = VK_CULL_MODE_NONE;
    rsState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsState.depthClipEnable = VK_FALSE;
    rsState.depthBiasEnable = VK_FALSE;
    rsState.conservativeMode = VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
    rsState.sampleCount = VK_SAMPLE_COUNT_1_BIT;
    ctx->setRasterizerState(rsState);

    DxvkMultisampleState msState;
    msState.sampleMask = 0xffffffff;
    msState.enableAlphaToCoverage = VK_FALSE;
    ctx->setMultisampleState(msState);

    VkStencilOpState stencilOp;
    stencilOp.failOp = VK_STENCIL_OP_KEEP;
    stencilOp.passOp = VK_STENCIL_OP_KEEP;
    stencilOp.depthFailOp = VK_STENCIL_OP_KEEP;
    stencilOp.compareOp = VK_COMPARE_OP_ALWAYS;
    stencilOp.compareMask = 0xFFFFFFFF;
    stencilOp.writeMask = 0xFFFFFFFF;
    stencilOp.reference = 0;

    DxvkDepthStencilState dsState;
    dsState.enableDepthTest = VK_FALSE;
    dsState.enableDepthWrite = VK_FALSE;
    dsState.enableStencilTest = VK_FALSE;
    dsState.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    dsState.stencilOpFront = stencilOp;
    dsState.stencilOpBack = stencilOp;
    ctx->setDepthStencilState(dsState);

    DxvkLogicOpState loState;
    loState.enableLogicOp = VK_FALSE;
    loState.logicOp = VK_LOGIC_OP_NO_OP;
    ctx->setLogicOpState(loState);

    DxvkBlendMode blendMode;
    blendMode.enableBlending = VK_FALSE;
    blendMode.colorSrcFactor = VK_BLEND_FACTOR_ONE;
    blendMode.colorDstFactor = VK_BLEND_FACTOR_ZERO;
    blendMode.colorBlendOp = VK_BLEND_OP_ADD;
    blendMode.alphaSrcFactor = VK_BLEND_FACTOR_ONE;
    blendMode.alphaDstFactor = VK_BLEND_FACTOR_ZERO;
    blendMode.alphaBlendOp = VK_BLEND_OP_ADD;
    blendMode.writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    ctx->setBlendMode(0, blendMode);

    VkViewport viewport;
    viewport.x = float(dstRect.offset.x);
    viewport.y = float(dstRect.offset.y);
    viewport.width = float(dstRect.extent.width);
    viewport.height = float(dstRect.extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    ctx->setViewports(1, &viewport, &dstRect);

    DxvkRenderTargets renderTargets;
    renderTargets.color[0].view = dstView;
    renderTargets.color[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ctx->bindRenderTargets(renderTargets);

    // Areas outside the destination rectangle are cleared to black, as the SDR blitter does.
    if (dstRect.extent.width == dstExtent.width && dstRect.extent.height == dstExtent.height) {
      ctx->discardImageView(dstView, VK_IMAGE_ASPECT_COLOR_BIT);
    } else {
      ctx->clearRenderTarget(dstView, VK_IMAGE_ASPECT_COLOR_BIT, VkClearValue());
    }

    const Rc<DxvkSampler> linearSampler = m_device->getCommon()->getResources().getSampler(
      VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    ctx->bindResourceView(HDR_OUTPUT_SOURCE_INPUT, srcView, nullptr);
    ctx->bindResourceSampler(HDR_OUTPUT_SOURCE_INPUT, linearSampler);
    ctx->bindResourceView(HDR_OUTPUT_OVERLAY_INPUT, useOverlay ? m_overlayView : nullptr, nullptr);

    ctx->bindShader(VK_SHADER_STAGE_VERTEX_BIT, HdrOutputVertexShader::getShader());
    ctx->bindShader(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_GEOMETRY_BIT, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_FRAGMENT_BIT, HdrOutputFragmentShader::getShader());

    const VkColorSpaceKHR colorSpace = m_outputColorSpace.load();
    const bool pq = colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;

    HdrOutputPushConstants args = { };
    args.sourceOffset = vec2(float(srcRect.offset.x), float(srcRect.offset.y));
    args.sourceExtent = vec2(float(srcRect.extent.width), float(srcRect.extent.height));
    args.sourceInverseSize = vec2(1.0f / float(srcExtent.width), 1.0f / float(srcExtent.height));
    args.destOffset = vec2(float(dstRect.offset.x), float(dstRect.offset.y));
    args.destExtent = vec2(float(dstRect.extent.width), float(dstRect.extent.height));
    args.uiWhiteNits = uiNits();
    args.peakNits = peakNits();
    args.encoding = pq ? HDR_OUTPUT_ENCODING_PQ : HDR_OUTPUT_ENCODING_SCRGB;
    args.useOverlay = useOverlay && m_overlayView != nullptr;
    args.dither = pq && isTenBitFormat(dstView->info().format);

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx->pushConstants(0, sizeof(args), &args);

    ctx->draw(3, 1, 0, 0);
  }

  void RtxHdr::encodeCompute(DxvkContext* ctx, const Rc<DxvkImageView>& dstView, const Rc<DxvkImageView>& srcView) {
    ScopedGpuProfileZone(ctx, "HDR Encode");

    const VkExtent3D extent = dstView->mipLevelExtent(0);
    const bool pq = m_outputColorSpace.load() == VK_COLOR_SPACE_HDR10_ST2084_EXT;

    HdrOutputPushConstants args = { };
    args.sourceExtent = vec2(float(extent.width), float(extent.height));
    args.sourceInverseSize = vec2(1.0f / float(extent.width), 1.0f / float(extent.height));
    args.destExtent = args.sourceExtent;
    args.uiWhiteNits = uiNits();
    args.peakNits = peakNits();
    args.encoding = pq ? HDR_OUTPUT_ENCODING_PQ : HDR_OUTPUT_ENCODING_SCRGB;
    args.dither = pq && isTenBitFormat(dstView->info().format);

    ctx->bindResourceView(HDR_OUTPUT_COMPUTE_INPUT, srcView, nullptr);
    ctx->bindResourceView(HDR_OUTPUT_COMPUTE_OUTPUT, dstView, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrOutputComputeShader::getShader());

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(
      extent, VkExtent3D { HDR_OUTPUT_COMPUTE_TILE_SIZE, HDR_OUTPUT_COMPUTE_TILE_SIZE, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
  }

  void RtxHdr::prepareSdrPass(DxvkContext* ctx, const Rc<DxvkImageView>& view) {
    ScopedGpuProfileZone(ctx, "HDR SDR Pass Prepare");
    dispatchSdrBridge(ctx, view, nullptr);
  }

  void RtxHdr::restoreSdrPass(DxvkContext* ctx, const Rc<DxvkImageView>& view, const Rc<DxvkImageView>& original) {
    ScopedGpuProfileZone(ctx, "HDR SDR Pass Restore");
    dispatchSdrBridge(ctx, view, original);
  }

  void RtxHdr::dispatchSdrBridge(DxvkContext* ctx, const Rc<DxvkImageView>& view, const Rc<DxvkImageView>& original) {
    const VkExtent3D extent = view->mipLevelExtent(0);

    HdrSdrBridgePushConstants args = { };
    args.extent = { extent.width, extent.height };
    // The intermediate scales the scene by game over UI brightness, then encodes it with gamma 2.2.
    args.gameWhite = std::pow(gameNits() / uiNits(), 1.0f / 2.2f);
    args.restore = original != nullptr;
    args.recoveryEnd = dlssNrHighlightRecoveryEnd();
    args.recovery = dlssNrHighlightRecovery();

    ctx->bindResourceView(HDR_SDR_BRIDGE_ORIGINAL_INPUT, original, nullptr);
    ctx->bindResourceView(HDR_SDR_BRIDGE_INPUT_OUTPUT, view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HdrSdrBridgeShader::getShader());

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(
      extent, VkExtent3D { HDR_SDR_BRIDGE_TILE_SIZE, HDR_SDR_BRIDGE_TILE_SIZE, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
  }

  void RtxHdr::showImguiUserSettings() {
    const HdrLaunchState state = m_launchState.load();
    const HdrDisplayInfo display = m_displayCache.last();

    ImGui::TextWrapped("HDR presents the game's own picture with its highlights extended to your display, "
                       "instead of clipped at white. These settings calibrate it to your display and room.");
    ImGui::Dummy(ImVec2(0.0f, 5.0f));

    ImGui::TextSeparator("Status");

    if (state == HdrLaunchState::Active) {
      if (isOutputHdr()) {
        ImGui::TextWrapped(str::format("HDR is on, presenting ", outputName(m_outputColorSpace.load()), ".").c_str());

        if (m_outputColorSpace.load() == VK_COLOR_SPACE_HDR10_ST2084_EXT && outputFormat() == kOutputFormatScRgb && DxvkDLFG::enable()) {
          ImGui::TextWrapped("DLSS Frame Generation does not take scRGB, so HDR10 is used while it is on.");
        }
      } else if (!enable()) {
        ImGui::TextWrapped("HDR is turned off. The game shows its SDR picture until HDR is turned on again.");
      } else {
        ImGui::TextWrapped("The display is not in HDR mode. The game shows its SDR picture until Windows turns HDR back on.");
      }
    } else {
      ImGui::TextWrapped(launchStateText(state));

      const bool couldRun = state == HdrLaunchState::Disabled || state == HdrLaunchState::DisplayNotHdr;
      if (couldRun && enable() && display.hdrActive) {
        ImGui::TextWrapped("Restart the game to turn HDR on.");
      }
    }

    if (display.valid && display.hdrActive) {
      ImGui::TextWrapped(str::format("Display peak: ", display.maxLuminance, " nits. Windows SDR content brightness: ",
                                     display.sdrWhiteNits, " nits.").c_str());
    }

    {
      std::lock_guard<dxvk::mutex> lock(m_statusMutex);

      if (state == HdrLaunchState::Active && !m_contentStatus.look.empty()) {
        ImGui::TextWrapped(str::format("Look: ", m_contentStatus.look, ".").c_str());
      }
    }

    ImGui::Dummy(ImVec2(0.0f, 3.0f));
    ImGui::TextSeparator("Calibration");
    showImguiCalibration();
  }

  void RtxHdr::showImguiCalibration() {
    RemixGui::Checkbox("Use HDR When Available", &enableObject());

    ImGui::BeginDisabled(m_launchState.load() != HdrLaunchState::Active);

    float peak = peakNits();
    if (ImGui::SliderFloat("Peak Brightness", &peak, 250.0f, 4000.0f, "%.0f nits", ImGuiSliderFlags_Logarithmic)) {
      peakBrightnessObject().setDeferred(peak);
    }
    RemixGui::SetTooltipToLastWidgetOnHover("The brightest your display can show. Highlights roll off toward it.\n"
                                            "Defaults to the peak the display reports, which includes the Windows HDR Calibration result.");

    if (peakBrightness() > 0.0f) {
      if (ImGui::Button("Use Display Value")) {
        peakBrightnessObject().setDeferred(0.0f);
      }
    }

    RemixGui::SliderFloat("Game Brightness", &gameBrightnessObject(), 80.0f, 500.0f, "%.0f nits");
    RemixGui::SetTooltipToLastWidgetOnHover("Brightness of the game's white (paper white). The whole scene scales with it.\n"
                                            "203 nits is the HDR reference white.");

    RemixGui::SliderFloat("UI Brightness", &uiBrightnessObject(), 80.0f, 500.0f, "%.0f nits");
    RemixGui::SetTooltipToLastWidgetOnHover("Brightness of the HUD and menus, and of this menu.\n"
                                            "The default matches the game's white, as in the SDR original.");

    if (ImGui::Button("Reset HDR Calibration")) {
      peakBrightnessObject().resetToDefault();
      gameBrightnessObject().resetToDefault();
      uiBrightnessObject().resetToDefault();
    }

    ImGui::EndDisabled();
  }

  void RtxHdr::showImguiSettings() {
    const HdrLaunchState state = m_launchState.load();
    const HdrDisplayInfo display = m_displayCache.last();
    const VkHdrMetadataEXT metadata = buildMetadata();

    HdrContentStatus content;
    {
      std::lock_guard<dxvk::mutex> lock(m_statusMutex);
      content = m_contentStatus;
    }

    const auto statRow = [](const char* label, const std::string& value, const char* tooltip = nullptr) {
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      ImGui::TextUnformatted(label);
      if (tooltip != nullptr) {
        RemixGui::SetTooltipToLastWidgetOnHover(tooltip);
      }
      ImGui::TableSetColumnIndex(1);
      ImGui::TextUnformatted(value.c_str());
    };

    const auto beginStatTable = [](const char* id) {
      const ImGuiTableFlags flags = ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg | ImGuiTableFlags_PadOuterX;
      if (!ImGui::BeginTable(id, 2, flags)) {
        return false;
      }
      ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed);
      ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
      return true;
    };

    const auto nits = [](float value) {
      return str::format(value, " nits");
    };

    ImGui::TextSeparator("Status");
    if (beginStatTable("##hdr_status")) {
      statRow("Session", launchStateText(state));
      statRow("Swap chain", outputName(m_outputColorSpace.load()),
              "HDR10 unless HDR Output Encoding asks for scRGB, which needs the display to offer it and DLSS Frame Generation to be off.");
      statRow("Format", str::format(m_outputFormat.load()));
      ImGui::EndTable();
    }

    ImGui::TextSeparator("Calibration");
    showImguiCalibration();

    ImGui::TextSeparator("Display");
    if (beginStatTable("##hdr_display")) {
      if (!display.valid) {
        statRow("HDR", "Not described by DXGI");
      } else if (display.hdrActive) {
        statRow("HDR", "On");
      } else {
        statRow("HDR", display.hdrSupported ? "Supported, off" : "Not supported");
      }
      statRow("Peak", nits(display.maxLuminance),
              "The peak the display reports, which includes the Windows HDR Calibration result.");
      statRow("Full frame", nits(display.maxFullFrameLuminance));
      statRow("Minimum", nits(display.minLuminance));
      statRow("SDR content brightness", nits(display.sdrWhiteNits),
              "The Windows setting, shown for reference. Game Brightness and UI Brightness set the game's whites.");
      ImGui::EndTable();
    }

    ImGui::TextSeparator("Output");
    if (beginStatTable("##hdr_output")) {
      statRow("Peak", nits(peakNits()), "The peak the highlights roll off toward.");
      statRow("Game white", nits(gameNits()));
      statRow("UI white", nits(uiNits()));
      statRow("Mastering luminance", str::format(metadata.minLuminance, " to ", metadata.maxLuminance, " nits"),
              "The HDR metadata describes the display as the mastering display, since the picture is tone mapped for it.");
      statRow("MaxCLL", nits(metadata.maxContentLightLevel));
      statRow("MaxFALL", nits(metadata.maxFrameAverageLightLevel));
      ImGui::EndTable();
    }

    ImGui::TextSeparator("Content");
    if (beginStatTable("##hdr_content")) {
      statRow("Look", content.look.empty() ? "None" : content.look);
      statRow("Faithful Luma shaders", content.faithfulLumaDetected ? "Detected" : "Not detected");
      statRow("Replaced shaders", str::format(content.replacedShaders));
      statRow("Upgraded render targets", str::format(content.upgradedTargets),
              "The 8-bit render targets the game renders in 16-bit float.");
      ImGui::EndTable();
    }

    ImGui::TextSeparator("Overrides");
    RemixGui::Combo("HDR Output Encoding", &outputFormatObject(), "scRGB\0HDR10\0");
    RemixGui::Checkbox("SDR Reference", &HdrMirrorsEdgeOptions::sdrReferenceObject());
    RemixGui::Combo("Look Model", &HdrMirrorsEdgeOptions::lookModelObject(), "Auto\0Vanilla\0Faithful Luma\0");
    RemixGui::Combo("Exposure Model", &HdrMirrorsEdgeOptions::exposureModelObject(), "Auto\0Vanilla\0Faithful Luma\0");
    RemixGui::Combo("Bloom Model", &HdrMirrorsEdgeOptions::bloomModelObject(), "Auto\0Vanilla\0Faithful Luma\0");
    RemixGui::Checkbox("HDR Reflections", &HdrMirrorsEdgeOptions::hdrReflectionsObject());
    RemixGui::Checkbox("Paint HDR Reflections", &HdrMirrorsEdgeOptions::showReflectionHighlightsObject());
    RemixGui::Checkbox("DLSS-NR Highlight Recovery", &dlssNrHighlightRecoveryObject());
    ImGui::BeginDisabled(!dlssNrHighlightRecovery());
    RemixGui::SliderFloat("DLSS-NR Highlight Recovery End", &dlssNrHighlightRecoveryEndObject(), 1.01f, 4.0f, "%.2f");
    ImGui::EndDisabled();
    RemixGui::Checkbox("Log Pixel Shader Hashes", &HdrMirrorsEdgeOptions::logShaderHashesObject());
  }

}
