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

#include <atomic>
#include <cstdint>
#include <set>
#include <utility>

#include "d3d9_include.h"
#include "d3d9_hdr_injection.h"
#include "../util/thread.h"

namespace dxvk {

  class D3D9CommonTexture;
  class D3D9DeviceEx;
  class DxsoCtab;
  struct D3D9_COMMON_TEXTURE_DESC;
  struct D3D9_VK_FORMAT_MAPPING;

  // Describes the replacement of a pixel shader and what the device treats it as.
  struct D3D9HdrReplacement {
    const void* bytecode = nullptr;
    hdr::ReplacementRole role = hdr::ReplacementRole::Other;
  };

  /**
   * \brief Mirror's Edge HDR content
   *
   * Supplies the HDR pipeline's content for Mirror's Edge: it replaces the game's post-processing
   * pixel shaders with the RenoDX Mirror's Edge shaders, renders its 8-bit render targets in
   * 16-bit float, and gives the replacements their settings. All of it only runs when RtxHdr
   * decides at device creation that the session is HDR. See documentation/Hdr.md.
   */
  class D3D9Hdr {
  public:
    explicit D3D9Hdr(D3D9DeviceEx* parent);

    // Decides whether this session runs the HDR pipeline. The device calls it before the game creates any resource.
    void decideLaunch(HWND window);

    bool active() const {
      return m_active;
    }

    // Switches the format mapping of an 8-bit render target to 16-bit float, and returns whether it did.
    bool upgradeRenderTarget(const D3D9_COMMON_TEXTURE_DESC& desc, D3D9_VK_FORMAT_MAPPING& mapping);

    // Returns the replacement for a pixel shader, whose bytecode is nullptr to keep the game's.
    // Also notes Faithful Luma's shaders, and logs every pixel shader when asked to.
    D3D9HdrReplacement findReplacement(const void* bytecode, uint32_t size, const DxsoCtab& ctab);

    // Returns render_to_texture for a draw of a replacement into the target. exposureAvailable tells
    // whether the device has the main view's exposure to bind for a float scene capture.
    float renderToTexture(D3D9CommonTexture* target, hdr::ReplacementRole role, bool exposureAvailable) const;

    // Logs a gamma correction draw into a texture the first time it writes that texture with a given render_to_texture.
    void logSceneCapture(D3D9CommonTexture* target, float renderToTexture, float inverseGamma,
                         bool sourceToneMapped, bool exposureAvailable);

    // Rebuilds the replacements' settings for the next frame. Returns true when they changed.
    bool updateInjection();

    const ShaderInjectData& injection() const {
      return m_injection;
    }

  private:
    D3D9DeviceEx* m_parent;
    bool m_active = false;

    std::atomic<bool> m_faithfulLumaDetected = { false };
    std::atomic<uint32_t> m_replacedShaders = { 0 };
    std::atomic<uint32_t> m_upgradedTargets = { 0 };

    ShaderInjectData m_injection = { };
    bool m_injectionBuilt = false;

    std::set<std::pair<const D3D9CommonTexture*, float>> m_loggedCaptures;
    std::set<uint32_t> m_loggedUnreplacedGammaShaders;
    dxvk::mutex m_logMutex;
    uint32_t m_reportedReplacedShaders = UINT32_MAX;
    uint32_t m_reportedUpgradedTargets = UINT32_MAX;
    bool m_reportedFaithfulLuma = false;
    float m_reportedLook = -1.0f;

    void reportContentStatus();
  };

}
