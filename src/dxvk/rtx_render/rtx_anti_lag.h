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

#include <array>
#include <atomic>
#include <cstdint>

#include "rtx_common_object.h"
#include "rtx_option.h"

namespace dxvk {

  class DxvkDevice;

  /**
   * \brief AMD Radeon Anti-Lag 2
   *
   * Drives VK_AMD_anti_lag, which delays the start of each frame so that less rendering waits on the GPU.
   * It only runs where Reflex could not initialize.
   */
  class RtxAntiLag : public CommonDeviceObject {
  public:
    explicit RtxAntiLag(DxvkDevice* device);

    // Returns whether the device enabled VK_AMD_anti_lag while Reflex could not initialize.
    bool isSupported() const {
      return m_supported;
    }

    // Tells the driver that the game is about to sample input for the frame.
    // While Anti-Lag is on, the driver delays the game in this call.
    // Call this at the end of the game's Present, after which the game starts the frame.
    void markInput(std::uint64_t frameId);

    // Tells the driver that the frame is about to be presented.
    // Call this right before the presenter presents the frame.
    void markPresent(std::uint64_t frameId);

    RTX_OPTION_ARGS("rtx.antiLag", bool, enable, true,
                    "Enables AMD Radeon Anti-Lag 2, which reduces input latency by delaying the start of each frame so that less rendering waits on the GPU.\n"
                    "It needs a GPU and driver that support VK_AMD_anti_lag, such as an AMD RDNA GPU with Adrenalin 24.9.1 or newer.\n"
                    "Reflex is used instead where it is available.",
                    args.flags = RtxOptionFlags::UserSetting);

  private:
    bool m_supported = false;

    // Holds whether Anti-Lag was on at each recent frame's input call, which decides whether the frame gets a present call.
    // The game's thread writes a frame's entry before submitting the frame's present, and the locked queues that carry the present make the write visible to the submission thread.
    // Each Present waits for the previous present to be processed, so a frame's entry is not overwritten before the frame is presented.
    std::array<std::atomic<bool>, 8> m_enabledAtInput = {};
  };

}
