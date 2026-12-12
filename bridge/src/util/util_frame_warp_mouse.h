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
#ifndef UTIL_FRAME_WARP_MOUSE_H_
#define UTIL_FRAME_WARP_MOUSE_H_

#include <algorithm>
#include <atomic>
#include <cstdint>

// The runtime's Frame Warp turns each frame by the mouse movement the game had not read when it drew the frame.
// Windows hands the mouse to a process in the background only in coarse batches, and the server is one,
// so the client follows the mouse in the game's own process and shares it with the server here.
// See documentation/FrameWarp.md in the runtime, "Following the mouse".

namespace bridge_util {

  // Holds the mouse's cumulative counts at one moment, and that moment as QPC ticks.
  // For a report, the moment is when the game's process took it, and the counts are those after it.
  // For one of the game's reads, the counts are those of the reports the game had taken by then, and zero ticks stand for no read.
  struct FrameWarpMouseCounts {
    int64_t ticks = 0;
    int64_t x = 0;
    int64_t y = 0;
  };

  // Holds the game's latest read of the mouse and the read before it. Each present carries them to the server.
  struct FrameWarpMouseReads {
    FrameWarpMouseCounts latest;
    FrameWarpMouseCounts previous;
    // Set once the track holds the mouse's reports, which is when the reads' counts mean anything.
    // It stays clear for a game whose mouse input does not pass the client's raw input hook.
    int64_t tracked = 0;
  };

  // Holds the newest reports of the mouse, in memory the client and the server share.
  // The client is a 32-bit process, so every member has the same size and place in both.
  struct FrameWarpMouseTrack {
    static constexpr uint32_t kCapacity = 4096;

    // Holds how many reports were ever added. A report sits at its number modulo the capacity.
    std::atomic<uint64_t> count;
    FrameWarpMouseCounts reports[kCapacity];
  };

  static_assert(std::atomic<uint64_t>::is_always_lock_free);
  static_assert(sizeof(FrameWarpMouseCounts) == 3 * sizeof(int64_t));
  static_assert(sizeof(FrameWarpMouseReads) == 7 * sizeof(int64_t));
  static_assert(sizeof(FrameWarpMouseTrack) == sizeof(uint64_t) + FrameWarpMouseTrack::kCapacity * sizeof(FrameWarpMouseCounts));

  // Names the shared memory that holds the track.
  constexpr const char* kFrameWarpMouseTrackName = "FrameWarpMouse";

  // Adds a report to the track. Only one thread at a time may add.
  inline void addFrameWarpMouseReport(FrameWarpMouseTrack& track, const FrameWarpMouseCounts& report) {
    const uint64_t count = track.count.load(std::memory_order_relaxed);
    track.reports[count % FrameWarpMouseTrack::kCapacity] = report;
    // A reader only looks at reports below the count, so the report is whole by the time it can be seen.
    track.count.store(count + 1, std::memory_order_release);
  }

  // Copies the track's reports from *pNext onward into pReports, oldest first, as many as fit, and moves *pNext past them.
  // A reader that has fallen more than half the track behind starts from there, and misses the reports before.
  // Returns how many it copied, which is fewer than the capacity once the reader has caught up.
  inline uint32_t readFrameWarpMouseTrack(const FrameWarpMouseTrack& track, uint64_t* pNext,
                                          FrameWarpMouseCounts* pReports, uint32_t capacity) {
    while (true) {
      const uint64_t end = track.count.load(std::memory_order_acquire);
      // Only the newer half of the track is read, so the writer cannot come round to a report while it is copied.
      const uint64_t oldest = end - std::min<uint64_t>(end, FrameWarpMouseTrack::kCapacity / 2);
      const uint64_t first = std::max(std::min(*pNext, end), oldest);
      const uint64_t last = std::min<uint64_t>(end, first + capacity);
      for (uint64_t index = first; index < last; index++) {
        pReports[index - first] = track.reports[index % FrameWarpMouseTrack::kCapacity];
      }

      // The report being written is the one a whole capacity past the oldest still held.
      if (track.count.load(std::memory_order_acquire) - first >= FrameWarpMouseTrack::kCapacity) {
        continue;
      }

      *pNext = last;
      return uint32_t(last - first);
    }
  }

  // Follows the mouse in the game's process, from the reports DirectInput takes and the counts the game's reads take out of it,
  // and says which of the reports the game had taken by each read. It is not synchronized.
  class FrameWarpMouseFollower {
  public:
    // A report this fresh may not have reached DirectInput's buffer by the time the game read the mouse.
    static constexpr int64_t kReportOnItsWayUs = 200;

    explicit FrameWarpMouseFollower(int64_t ticksPerSecond)
      : m_reportOnItsWayTicks(ticksPerSecond * kReportOnItsWayUs / 1000000) { }

    // Adds a report DirectInput took, as the mouse's movement.
    // Returns the mouse's cumulative counts after the report.
    FrameWarpMouseCounts addReport(int64_t ticks, int64_t x, int64_t y) {
      m_reportedX += x;
      m_reportedY += y;
      m_newestX = x;
      m_newestY = y;
      m_newestTicks = ticks;
      m_hasReports = true;
      return { ticks, m_reportedX, m_reportedY };
    }

    // Notes a read of the mouse by the game.
    // x and y hold the counts the read took out of DirectInput, and countsKnown is cleared when the read does not say.
    // emptied is set when the read left nothing buffered.
    // Returns the cumulative counts of the reports the game had taken by the read.
    FrameWarpMouseCounts addRead(int64_t ticks, int64_t x, int64_t y, bool countsKnown, bool emptied) {
      m_readX += x;
      m_readY += y;

      if (!countsKnown) {
        m_hasAhead = false;
      } else if (emptied) {
        // With nothing buffered, the reports are ahead of the reads by the counts DirectInput never passed on to the game.
        const int64_t aheadX = m_reportedX - m_readX;
        const int64_t aheadY = m_reportedY - m_readY;
        const bool moved = aheadX != m_aheadX || aheadY != m_aheadY;
        // When they are ahead by exactly the newest report, the game takes that one with its next read.
        const bool newestOnItsWay = m_hasAhead && moved && ticks - m_newestTicks < m_reportOnItsWayTicks &&
                                    aheadX - m_aheadX == m_newestX && aheadY - m_aheadY == m_newestY;
        if (!newestOnItsWay) {
          m_aheadX = aheadX;
          m_aheadY = aheadY;
          m_hasAhead = true;
        }
      }

      // The game has taken the reports its reads took out, and those DirectInput never passed on.
      return { ticks, m_hasAhead ? m_readX + m_aheadX : m_reportedX, m_hasAhead ? m_readY + m_aheadY : m_reportedY };
    }

    // Returns whether any report was added, which is whether the game's mouse input can be followed here.
    bool hasReports() const {
      return m_hasReports;
    }

  private:
    int64_t m_reportOnItsWayTicks;

    // These hold the mouse's cumulative counts over the reports, and the newest report's counts and time.
    int64_t m_reportedX = 0;
    int64_t m_reportedY = 0;
    int64_t m_newestX = 0;
    int64_t m_newestY = 0;
    int64_t m_newestTicks = 0;
    bool m_hasReports = false;

    // These hold the cumulative counts the reads took out of DirectInput,
    // and how far the reports were ahead of them the last time a read left nothing buffered.
    int64_t m_readX = 0;
    int64_t m_readY = 0;
    int64_t m_aheadX = 0;
    int64_t m_aheadY = 0;
    bool m_hasAhead = false;
  };

}

#endif // UTIL_FRAME_WARP_MOUSE_H_
