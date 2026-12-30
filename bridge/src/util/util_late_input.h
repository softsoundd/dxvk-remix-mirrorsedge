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

#include <charconv>
#include <cstdint>
#include <string_view>

namespace bridge_util {

  // The first DirectInput call in each mouse read marks the start of a game tick.
  // Extend the message pump only while the game keeps a steady pace.
  class LateInput {
  public:
    static constexpr int kAutoFps = -1;

    static bool supports(int fps) {
      return fps >= 60 && fps <= 240;
    }

    static int parseFps(std::string_view value) {
      if (value == "auto" || value == "Auto" || value == "AUTO") {
        return kAutoFps;
      }
      if (value.empty()) {
        return 0;
      }
      int fps = 0;
      const auto end = value.data() + value.size();
      const auto parsed = std::from_chars(value.data(), end, fps);
      return parsed.ec == std::errc() && parsed.ptr == end && supports(fps) ? fps : 0;
    }

    // The last empty PeekMessage marks the end of UE3's message pump, including any bridge wait.
    void onPumpEnd(int64_t now) {
      m_pumpEnd = now;
    }

    int detectedFps() const {
      return m_detectedFps;
    }

    void onRead(int64_t now, int64_t frequency, int fps) {
      if (fps != kAutoFps && !supports(fps)) {
        *this = {};
        return;
      }

      // UE3 can drain one event per call. A batch can take over 1 ms in total,
      // but only its first call sets the tick's timing reference.
      const int64_t gap = now - m_lastCall;
      m_lastCall = now;
      if (m_read && gap >= 0 && gap <= frequency / 1000) {
        return;
      }

      const int64_t interval = m_read ? now - m_read : 0;
      const int64_t idle = m_pumpEnd > m_read ? now - m_pumpEnd : 0;
      m_pumpEnd = 0;
      m_read = now;
      m_deadline = 0;

      const int64_t tolerance = frequency / 2500;
      if (fps == kAutoFps) {
        detectRate(interval, idle, frequency, tolerance);
        if (!m_detectedFps) {
          return;
        }
        fps = m_detectedFps;
      } else {
        const int64_t period = frequency / fps;
        if (interval < period - tolerance || interval > period + tolerance) {
          m_matches = 0;
        } else if (m_matches < kRequiredIntervals) {
          ++m_matches;
        }
        if (m_matches < kRequiredIntervals) {
          return;
        }
      }

      // Leave 1.5 ms for the rest of the game loop and the engine's own limiter.
      m_deadline = now + frequency / fps - frequency * 15 / 10000;
    }

    int64_t deadline() const {
      return m_deadline;
    }

    // The high-resolution timer normally wakes us. Bound the backup timeout
    // to the remaining time rounded up to milliseconds, plus 1 ms of slack.
    uint32_t timeoutMs(int64_t now, int64_t frequency) const {
      if (now >= m_deadline) {
        return 0;
      }
      return static_cast<uint32_t>(((m_deadline - now) * 1000 + frequency - 1) / frequency + 1);
    }

    void finish() {
      m_deadline = 0;
    }

  private:
    void detectRate(int64_t interval, int64_t idle, int64_t frequency, int64_t tolerance) {
      // A steady GPU bottleneck can look like a cap. Require 2 ms after the pump before
      // extending it, and at least 0.5 ms of the 1.5 ms reserve while the wait is active.
      const int64_t minIdle = m_detectedFps ? frequency / 2000 : frequency / 500;
      if (idle < minIdle || interval < frequency / 240 - tolerance || interval > frequency / 60 + tolerance) {
        resetRate();
        return;
      }

      // Compare natural ticks to their running average. Never learn a new rate from our own waits.
      int64_t period = interval;
      if (m_detectedFps) {
        period = frequency / m_detectedFps;
      } else if (m_matches) {
        period = m_total / m_matches;
      }
      if (interval < period - tolerance || interval > period + tolerance) {
        resetRate();
        return;
      }

      // A small change such as 62 to 63 FPS can fall within the per-tick tolerance.
      // Check the locked rate over a longer window so jitter at high rates averages out.
      const unsigned window = m_detectedFps ? kVerifyIntervals : kRequiredIntervals;
      m_total += interval;
      if (++m_matches < window) {
        return;
      }

      // UE3 smooths a higher cap into the running average of the work before its limiter.
      // Waiting during that ramp slows it down. Require two steady windows within 0.04 ms.
      if (!m_detectedFps) {
        const int64_t drift = frequency * window / 25000;
        if (!m_candidate || m_total < m_candidate - drift || m_total > m_candidate + drift) {
          m_candidate = m_total;
          m_matches = 0;
          m_total = 0;
          return;
        }
      }

      const int64_t ticks = m_total + m_candidate;
      const unsigned samples = m_candidate ? 2 * window : window;
      const int fps = static_cast<int>((frequency * samples + ticks / 2) / ticks);
      if (supports(fps) && (!m_detectedFps || fps == m_detectedFps)) {
        m_detectedFps = fps;
      } else {
        m_detectedFps = 0;
      }
      m_matches = 0;
      m_total = 0;
      m_candidate = 0;
    }

    void resetRate() {
      m_detectedFps = 0;
      m_matches = 0;
      m_total = 0;
      m_candidate = 0;
    }

    static constexpr unsigned kRequiredIntervals = 8;
    static constexpr unsigned kVerifyIntervals = 32;
    unsigned m_matches = 0;
    int m_detectedFps = 0;
    int64_t m_total = 0;
    int64_t m_candidate = 0;
    int64_t m_pumpEnd = 0;
    int64_t m_lastCall = 0;
    int64_t m_read = 0;
    int64_t m_deadline = 0;
  };

}
