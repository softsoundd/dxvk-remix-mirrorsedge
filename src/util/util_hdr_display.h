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

#include <chrono>

#include "./com/com_include.h"
#include "./thread.h"

namespace dxvk {

  /**
   * \brief HDR state of a display, as Windows reports it
   *
   * Luminance values are in nits and are 0 when the display does not report them.
   */
  struct HdrDisplayInfo {
    HMONITOR monitor = nullptr;
    // Set when DXGI described the monitor. Every other field is default when it is not.
    bool valid = false;
    // The display can show HDR.
    bool hdrSupported = false;
    // Windows has HDR turned on for the display, so it composes in HDR and takes HDR swap chains as they are.
    bool hdrActive = false;
    float maxLuminance = 0.0f;
    float minLuminance = 0.0f;
    float maxFullFrameLuminance = 0.0f;
    // Holds the Windows "SDR content brightness" setting, which is 0 while HDR is off.
    float sdrWhiteNits = 0.0f;
    float redPrimary[2] = { 0.0f, 0.0f };
    float greenPrimary[2] = { 0.0f, 0.0f };
    float bluePrimary[2] = { 0.0f, 0.0f };
    float whitePoint[2] = { 0.0f, 0.0f };

    bool operator==(const HdrDisplayInfo& other) const;
    bool operator!=(const HdrDisplayInfo& other) const {
      return !(*this == other);
    }
  };

  /**
   * \brief Queries the HDR state of a monitor
   *
   * Uses the system's DXGI and the display configuration API, so it works whatever
   * graphics API the caller presents with. Takes several milliseconds.
   * \param [in] monitor The monitor to query
   * \returns The monitor's HDR state
   */
  HdrDisplayInfo queryHdrDisplay(HMONITOR monitor);

  /**
   * \brief Checks whether the display configuration changed since the last query
   *
   * Cheap enough to call every frame. Windows turning HDR on or off counts as a change.
   * \returns \c false when a new query could return a different state
   */
  bool isHdrDisplayStateCurrent();

  /**
   * \brief Throttled HDR state of the monitor a window is on
   *
   * Requeries when the window moves to another monitor or the display configuration changes,
   * and otherwise at most once per interval. Thread safe.
   */
  class HdrDisplayCache {
  public:
    explicit HdrDisplayCache(std::chrono::milliseconds interval = std::chrono::milliseconds(5000))
      : m_interval(interval) { }

    // Returns the cached state, refreshed first when it is stale or the window changed monitors.
    HdrDisplayInfo get(HWND window, bool forceRefresh = false);

    // Returns the last state without querying.
    HdrDisplayInfo last() const;

  private:
    mutable dxvk::mutex m_mutex;
    std::chrono::milliseconds m_interval;
    std::chrono::steady_clock::time_point m_lastQuery = { };
    HdrDisplayInfo m_info;
    bool m_queried = false;
  };

}
