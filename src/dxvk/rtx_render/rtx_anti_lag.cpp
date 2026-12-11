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
#include "rtx_anti_lag.h"

#include "../dxvk_device.h"
#include "../dxvk_objects.h"

namespace dxvk {

  namespace {

    void updateAntiLag(const vk::DeviceFn& vkd, VkAntiLagModeAMD mode, VkAntiLagStageAMD stage, std::uint64_t frameId) {
      VkAntiLagPresentationInfoAMD presentationInfo = {};
      presentationInfo.sType = VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD;
      presentationInfo.stage = stage;
      presentationInfo.frameIndex = frameId;

      VkAntiLagDataAMD data = {};
      data.sType = VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD;
      data.mode = mode;
      data.maxFPS = 0; // Zero leaves the frame rate to the game's own limiter.
      data.pPresentationInfo = &presentationInfo;

      vkd.vkAntiLagUpdateAMD(vkd.device(), &data);
    }

  } // namespace

  RtxAntiLag::RtxAntiLag(DxvkDevice* device) : CommonDeviceObject(device) {
    m_supported =
      device->features().amdAntiLag.antiLag &&
      device->vkd()->vkAntiLagUpdateAMD != nullptr &&
      !device->getCommon()->metaReflex().reflexInitialized();

    if (m_supported) {
      Logger::info("AMD Radeon Anti-Lag 2 initialized successfully.");
    }
  }

  void RtxAntiLag::markInput(std::uint64_t frameId) {
    if (!m_supported) {
      return;
    }

    // The input call also goes out while Anti-Lag is off, so the driver can tell that the game has it switched off.
    const bool enabled = enable();

    m_enabledAtInput[frameId % m_enabledAtInput.size()].store(enabled, std::memory_order_relaxed);

    ScopedCpuProfileZoneN("AntiLag_Input");
    updateAntiLag(*m_device->vkd(), enabled ? VK_ANTI_LAG_MODE_ON_AMD : VK_ANTI_LAG_MODE_OFF_AMD, VK_ANTI_LAG_STAGE_INPUT_AMD, frameId);
  }

  void RtxAntiLag::markPresent(std::uint64_t frameId) {
    if (!m_supported || !m_enabledAtInput[frameId % m_enabledAtInput.size()].load(std::memory_order_relaxed)) {
      return;
    }

    updateAntiLag(*m_device->vkd(), VK_ANTI_LAG_MODE_ON_AMD, VK_ANTI_LAG_STAGE_PRESENT_AMD, frameId);
  }

}
