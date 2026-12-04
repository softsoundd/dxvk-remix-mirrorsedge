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
#include "d3d9_hdr.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>

#include "d3d9_common_texture.h"
#include "d3d9_device.h"
#include "d3d9_format.h"
#include "../dxso/dxso_ctab.h"
#include "../dxvk/rtx_render/rtx_hdr.h"
#include "../dxvk/rtx_render/rtx_hdr_helpers.h"

#include "d3d9_hdr_shaders.h"

namespace dxvk {

  namespace {

    // These are the pixel shaders the game compiles from the Faithful Luma sources, as RenoDX recognizes them.
    constexpr uint32_t kFaithfulLumaShaders[] = {
      0xACEE32AC, // TdToneMappingPixelShader
      0xB0241043, // TdToneMappingPixelShader, without the sign-matched secant step
      0x9E378457, // TdToneMapExposurePixelShader
      0xC7EFBFAE, // DOFAndBloomGatherPixelShader, 16 samples
      0xBAE6E7E9, // DOFAndBloomGatherPixelShader, 4 samples
      0xEA2A4332, // TdCalibrationShader
      0xC24CAFBD, // GammaCorrectionPixelShader
      0x1EAAAADF, // GammaCorrectionPixelShader, without the output dither
    };

    // These are TdToneMappingPixelShader and GammaCorrectionPixelShader, as shipped and as both Faithful Luma releases compile them.
    constexpr uint32_t kToneMapShaders[] = { 0x999CAA6B, 0xB0241043, 0xACEE32AC };
    constexpr uint32_t kGammaCorrectionShaders[] = { 0x1702E5F1, 0x1EAAAADF, 0xC24CAFBD };

    template <size_t N>
    bool contains(const uint32_t (&crcs)[N], uint32_t crc) {
      return std::find(std::begin(crcs), std::end(crcs), crc) != std::end(crcs);
    }

    bool isFaithfulLumaShader(uint32_t crc) {
      return contains(kFaithfulLumaShaders, crc);
    }

    hdr::ReplacementRole roleOf(uint32_t crc) {
      if (contains(kToneMapShaders, crc)) {
        return hdr::ReplacementRole::ToneMap;
      }
      if (contains(kGammaCorrectionShaders, crc)) {
        return hdr::ReplacementRole::GammaCorrection;
      }
      return hdr::ReplacementRole::Other;
    }

    // Returns whether the format is one of the D3D9 float formats, which can hold the extended highlights of a scene capture.
    bool isFloatFormat(VkFormat format) {
      switch (format) {
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
          return true;
        default:
          return false;
      }
    }

    const hdr_shaders::CompiledShader* findCompiledShader(uint32_t crc) {
      for (const hdr_shaders::CompiledShader& shader : hdr_shaders::kShaders) {
        if (shader.crc32 == crc) {
          return &shader;
        }
      }

      return nullptr;
    }

    std::string hexCrc(uint32_t crc) {
      char text[16];
      std::snprintf(text, sizeof(text), "0x%08X", crc);
      return text;
    }

    // Returns the letter of a CTAB register set, whose sets are bool, int4, float4 and sampler in that order.
    char registerPrefix(uint16_t registerSet) {
      constexpr char kPrefixes[] = { 'b', 'i', 'c', 's' };
      return registerSet < std::size(kPrefixes) ? kPrefixes[registerSet] : '?';
    }

    hdr::MirrorsEdgeModel toModel(int value) {
      return hdr::MirrorsEdgeModel(std::clamp(value, 0, 2));
    }

    RtxHdr& rtxHdr(D3D9DeviceEx* parent) {
      return parent->GetDXVKDevice()->getCommon()->metaHdr();
    }

  }

  D3D9Hdr::D3D9Hdr(D3D9DeviceEx* parent)
    : m_parent(parent) {
  }

  void D3D9Hdr::decideLaunch(HWND window) {
    m_active = rtxHdr(m_parent).decideLaunch(window, HdrMirrorsEdgeOptions::enable());

    if (m_active) {
      Logger::info("[RTX HDR] Mirror's Edge: the post-processing shaders are replaced, and 8-bit render targets render in 16-bit float.");
      updateInjection();
    }
  }

  bool D3D9Hdr::upgradeRenderTarget(const D3D9_COMMON_TEXTURE_DESC& desc, D3D9_VK_FORMAT_MAPPING& mapping) {
    // Lockable render targets are read back by the CPU and keep their format. The back buffer is upgraded
    // even when lockable, since it carries the HDR image. UE3 makes it lockable for screenshots, and a lock
    // converts it to its 8-bit format.
    if (!m_active || desc.Pool != D3DPOOL_DEFAULT || !(desc.Usage & D3DUSAGE_RENDERTARGET) ||
        (desc.Usage & D3DUSAGE_DYNAMIC) || (desc.IsLockable && !desc.IsBackBuffer) ||
        (desc.Format != D3D9Format::A8R8G8B8 && desc.Format != D3D9Format::X8R8G8B8)) {
      return false;
    }

    // The float format has no sRGB variant, so sRGB views read and write it linearly.
    mapping.FormatColor = VK_FORMAT_R16G16B16A16_SFLOAT;
    mapping.FormatSrgb = VK_FORMAT_R16G16B16A16_SFLOAT;

    m_upgradedTargets++;
    return true;
  }

  D3D9HdrReplacement D3D9Hdr::findReplacement(const void* bytecode, uint32_t size, const DxsoCtab& ctab) {
    const bool logShaders = HdrMirrorsEdgeOptions::logShaderHashes();

    if (!HdrMirrorsEdgeOptions::enable() && !logShaders) {
      return {};
    }

    const uint32_t crc = hdr::crc32(bytecode, size);
    const hdr_shaders::CompiledShader* replacement = m_active ? findCompiledShader(crc) : nullptr;

    // Faithful Luma is noted in SDR sessions too, so the developer menu reports it whatever the output.
    if (isFaithfulLumaShader(crc) && !m_faithfulLumaDetected.exchange(true)) {
      Logger::info("[RTX HDR] Faithful Luma shaders detected.");
    }

    if (logShaders) {
      std::string constants;

      for (const DxsoCtab::Constant& constant : ctab.m_constantData) {
        constants += str::format(constants.empty() ? "" : ", ", constant.name, " ",
                                 registerPrefix(constant.registerSet), constant.registerIndex);
      }

      Logger::info(str::format("[RTX HDR] Pixel shader ", hexCrc(crc),
                               replacement != nullptr ? str::format(" (replaced by ", replacement->name, ")") : "",
                               ": ", constants.empty() ? "no constant table" : constants));
    }

    if (!m_active) {
      return {};
    }

    if (replacement == nullptr) {
      const auto hasConstant = [&](const char* name) {
        return std::any_of(ctab.m_constantData.begin(), ctab.m_constantData.end(),
                           [&](const DxsoCtab::Constant& constant) { return constant.name == name; });
      };

      if (hasConstant("InverseGamma") && hasConstant("ColorScale")) {
        std::lock_guard<dxvk::mutex> lock(m_logMutex);
        if (m_loggedUnreplacedGammaShaders.insert(crc).second) {
          Logger::warn(str::format("[RTX HDR] Pixel shader ", hexCrc(crc), " has the gamma correction pass's constants but no "
                                   "replacement, so it writes the back buffer and scene captures as the game does."));
        }
      }

      return {};
    }

    m_replacedShaders++;
    Logger::info(str::format("[RTX HDR] Pixel shader ", hexCrc(crc), " is replaced by ", replacement->name, "."));
    return { replacement->code, roleOf(crc) };
  }

  float D3D9Hdr::renderToTexture(D3D9CommonTexture* target, hdr::ReplacementRole role, bool exposureAvailable) const {
    if (target == nullptr || target->Desc()->IsBackBuffer) {
      return hdr::kRenderToBackBuffer;
    }

    // Only a float target holds highlights above SDR white, and only HDR output shows them.
    const bool extendHighlights = role == hdr::ReplacementRole::GammaCorrection && exposureAvailable &&
                                  HdrMirrorsEdgeOptions::hdrReflections() &&
                                  m_injection.tone_map_type != float(hdr::MirrorsEdgeToneMapType::Sdr) &&
                                  isFloatFormat(target->GetFormatMapping().FormatColor);

    if (!extendHighlights) {
      return hdr::kRenderToTexture;
    }

    return HdrMirrorsEdgeOptions::showReflectionHighlights() ? hdr::kRenderToFloatTexturePainted : hdr::kRenderToFloatTexture;
  }

  void D3D9Hdr::logSceneCapture(D3D9CommonTexture* target, float renderToTexture, float inverseGamma,
                                bool sourceToneMapped, bool exposureAvailable) {
    std::lock_guard<dxvk::mutex> lock(m_logMutex);

    if (m_loggedCaptures.size() >= 64 || !m_loggedCaptures.insert({ target, renderToTexture }).second) {
      return;
    }

    const D3D9_COMMON_TEXTURE_DESC& desc = *target->Desc();
    const VkFormat format = target->GetFormatMapping().FormatColor;

    const char* highlights = "kept as shipped";
    if (renderToTexture == hdr::kRenderToFloatTexturePainted) {
      highlights = "extended and painted";
    } else if (renderToTexture == hdr::kRenderToFloatTexture) {
      highlights = "extended";
    } else if (!isFloatFormat(format)) {
      highlights = "kept as shipped, since the target is fixed point";
    } else if (!HdrMirrorsEdgeOptions::hdrReflections()) {
      highlights = "kept as shipped, since HDR reflections are off";
    } else if (m_injection.tone_map_type == float(hdr::MirrorsEdgeToneMapType::Sdr)) {
      highlights = "kept as shipped, since the output is SDR";
    } else if (!exposureAvailable) {
      highlights = "kept as shipped, since the main view's exposure isn't known yet";
    }

    const char* kind = "texture";
    if (target->GetType() == D3DRTYPE_CUBETEXTURE) {
      kind = "cube texture";
    } else if (target->GetType() == D3DRTYPE_SURFACE) {
      kind = "surface";
    }

    Logger::info(str::format("[RTX HDR] Scene capture: gamma correction writes a ", desc.Width, "x", desc.Height, " ", format, " ", kind,
                             target->IsFormatUpgraded() ? " upgraded from 8-bit" : "",
                             desc.IsLockable ? ", lockable" : "",
                             desc.MultiSample != D3DMULTISAMPLE_NONE ? ", multisampled" : "",
                             ", from ", sourceToneMapped ? "tone-mapped colour" : "scene colour",
                             ", InverseGamma ", inverseGamma, ". Highlights ", highlights, "."));
  }

  bool D3D9Hdr::updateInjection() {
    if (!m_active) {
      reportContentStatus();
      return false;
    }

    const RtxHdr& hdr = rtxHdr(m_parent);

    hdr::MirrorsEdgeInjectionInputs inputs;
    inputs.hdrOutput = hdr.isOutputHdr();
    inputs.pqEncoding = hdr.outputSurfaceFormat().colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT;
    inputs.sdrReference = HdrMirrorsEdgeOptions::sdrReference();
    inputs.faithfulLumaDetected = m_faithfulLumaDetected.load();
    inputs.look = toModel(HdrMirrorsEdgeOptions::lookModel());
    inputs.exposure = toModel(HdrMirrorsEdgeOptions::exposureModel());
    inputs.bloom = toModel(HdrMirrorsEdgeOptions::bloomModel());
    inputs.peakNits = hdr.peakNits();
    inputs.gameNits = hdr.gameNits();
    inputs.uiNits = hdr.uiNits();

    const ShaderInjectData injection = hdr::buildMirrorsEdgeInjection(inputs);
    const bool changed = !m_injectionBuilt || std::memcmp(&injection, &m_injection, sizeof(injection)) != 0;

    m_injection = injection;
    m_injectionBuilt = true;

    reportContentStatus();

    return changed;
  }

  void D3D9Hdr::reportContentStatus() {
    const uint32_t replacedShaders = m_replacedShaders.load();
    const uint32_t upgradedTargets = m_upgradedTargets.load();
    const bool faithfulLuma = m_faithfulLumaDetected.load();
    const float look = m_injection.tone_map_look;

    if (replacedShaders == m_reportedReplacedShaders && upgradedTargets == m_reportedUpgradedTargets &&
        faithfulLuma == m_reportedFaithfulLuma && look == m_reportedLook) {
      return;
    }

    if (upgradedTargets != m_reportedUpgradedTargets && upgradedTargets != 0) {
      Logger::info(str::format("[RTX HDR] ", upgradedTargets, " render targets render in 16-bit float."));
    }

    m_reportedReplacedShaders = replacedShaders;
    m_reportedUpgradedTargets = upgradedTargets;
    m_reportedFaithfulLuma = faithfulLuma;
    m_reportedLook = look;

    const hdr::MirrorsEdgeModel lookModel = toModel(int(look));
    const bool faithfulLumaLook = lookModel == hdr::MirrorsEdgeModel::FaithfulLuma ||
                                  (lookModel == hdr::MirrorsEdgeModel::Auto && faithfulLuma);

    HdrContentStatus status;

    // Nothing is replaced in an SDR session, so no look applies.
    if (m_active) {
      status.look = faithfulLumaLook ? "Faithful Luma" : "Vanilla";
    }

    status.faithfulLumaDetected = faithfulLuma;
    status.replacedShaders = replacedShaders;
    status.upgradedTargets = upgradedTargets;
    rtxHdr(m_parent).setContentStatus(status);
  }

}
