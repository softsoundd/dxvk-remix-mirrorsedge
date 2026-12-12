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
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "util_frame_warp_mouse.h"

using namespace bridge_util;

namespace {

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw message;
    }
  }

  // Returns a track as the shared memory holds it at first, which is all zero.
  FrameWarpMouseTrack* newTrack() {
    return static_cast<FrameWarpMouseTrack*>(std::calloc(1, sizeof(FrameWarpMouseTrack)));
  }

  // Adds reports whose times and X counts are their own numbers, starting from the given one.
  void addNumbered(FrameWarpMouseTrack& track, uint64_t first, uint64_t count) {
    for (uint64_t number = first; number < first + count; number++) {
      addFrameWarpMouseReport(track, { int64_t(number), int64_t(number), -int64_t(number) });
    }
  }

  void testTrack() {
    std::cout << "  testTrack" << std::endl;

    FrameWarpMouseTrack* pTrack = newTrack();
    std::vector<FrameWarpMouseCounts> reports(FrameWarpMouseTrack::kCapacity);
    uint64_t next = 0;
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 8) == 0 && next == 0, "an empty track gave a report");

    // A reader gets each report once, oldest first.
    addNumbered(*pTrack, 0, 3);
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 8) == 3 && next == 3, "three reports were not read");
    expect(reports[0].x == 0 && reports[1].x == 1 && reports[2].x == 2 && reports[2].y == -2 && reports[2].ticks == 2,
           "the reports read are not the reports added");
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 8) == 0 && next == 3, "a report was read twice");

    // When more have come than fit, the reader gets the oldest of them, and the rest with its next reads.
    addNumbered(*pTrack, 3, 10);
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 4) == 4 && next == 7, "the first four of ten reports were not read");
    expect(reports[0].x == 3 && reports[3].x == 6, "the reports that fit are not the oldest");
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 4) == 4 && next == 11 && reports[0].x == 7, "the next four reports were not read");
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 4) == 2 && next == 13 && reports[1].x == 12, "the last two reports were not read");

    // A reader that is ahead of the track, as after the client started again, starts from the track's end.
    next = 500;
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 8) == 0 && next == 13, "a reader ahead of the track was given reports");

    // The track keeps its newest reports, and a reader that fell far behind starts half the track back.
    addNumbered(*pTrack, 13, FrameWarpMouseTrack::kCapacity + 100);
    const uint64_t end = 13 + FrameWarpMouseTrack::kCapacity + 100;
    const uint32_t half = FrameWarpMouseTrack::kCapacity / 2;
    next = 0;
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), 8) == 8 && next == end - half + 8 && reports[0].x == int64_t(end - half),
           "a reader far behind did not start half the track back");
    next = 0;
    expect(readFrameWarpMouseTrack(*pTrack, &next, reports.data(), FrameWarpMouseTrack::kCapacity) == half && next == end,
           "a full track did not give half its reports");
    for (uint32_t i = 0; i < half; i++) {
      expect(reports[i].x == int64_t(end - half + i), "a full track gave its reports out of order");
    }

    std::free(pTrack);
  }

  // The client adds reports while the server reads them, each on a thread of its own process.
  void testTrackWhileWritten() {
    std::cout << "  testTrackWhileWritten" << std::endl;

    FrameWarpMouseTrack* pTrack = newTrack();
    constexpr uint64_t kReports = 3000000;
    std::atomic<bool> written = { false };

    std::thread writer([&] {
      addNumbered(*pTrack, 0, kReports);
      written = true;
    });

    std::vector<FrameWarpMouseCounts> reports(256);
    uint64_t next = 0;
    uint64_t read = 0;
    int64_t lastNumber = -1;
    std::string failure;
    while (failure.empty()) {
      const bool done = written.load();
      const uint32_t count = readFrameWarpMouseTrack(*pTrack, &next, reports.data(), uint32_t(reports.size()));
      for (uint32_t i = 0; i < count && failure.empty(); i++) {
        // A report that was written over while it was copied would not match its own number, or would not come in order.
        if (reports[i].x != reports[i].ticks || reports[i].y != -reports[i].x) {
          failure = "a report was read while it was being written";
        } else if (reports[i].x <= lastNumber || (i > 0 && reports[i].x != reports[i - 1].x + 1)) {
          failure = "the reports were read out of order";
        }
        lastNumber = reports[i].x;
      }
      read += count;
      if (done && count == 0) {
        break;
      }
    }

    writer.join();
    std::free(pTrack);
    expect(failure.empty(), failure);
    expect(next == kReports && lastNumber == int64_t(kReports) - 1, "the reader did not reach the track's end");
    expect(read > 0, "the reader read nothing");
  }

  void testFollower() {
    std::cout << "  testFollower" << std::endl;

    // The runtime's documentation/FrameWarp.md, "Following the mouse", gives this time, so a change to it needs the document changed too.
    expect(FrameWarpMouseFollower::kReportOnItsWayUs == 200, "documentation/FrameWarp.md gives another age for a report on its way");

    // The follower's times are in microseconds here.
    FrameWarpMouseFollower follower(1000000);
    expect(!follower.hasReports(), "a new follower has reports");

    // The reports add up to the mouse's cumulative counts.
    FrameWarpMouseCounts counts = follower.addReport(1000, 3, -1);
    expect(counts.ticks == 1000 && counts.x == 3 && counts.y == -1 && follower.hasReports(), "the first report's counts");
    counts = follower.addReport(2000, 7, 2);
    expect(counts.x == 10 && counts.y == 1, "the second report's counts");

    // A read that takes everything out of DirectInput has taken every report.
    counts = follower.addRead(2500, 10, 1, true, true);
    expect(counts.ticks == 2500 && counts.x == 10 && counts.y == 1, "a read that took every report");

    // A read that leaves reports buffered has taken only what it took out, and the next read takes the rest.
    follower.addReport(3000, 4, 0);
    follower.addReport(4000, 4, 0);
    counts = follower.addRead(4500, 4, 0, true, false);
    expect(counts.x == 14, "a read that left a report buffered");
    counts = follower.addRead(4510, 4, 0, true, true);
    expect(counts.x == 18, "the read that took the buffered report");

    // A report that had not reached DirectInput's buffer when the game read the mouse is taken by the next read.
    follower.addReport(5000, 5, 2);
    counts = follower.addRead(5050, 0, 0, true, true);
    expect(counts.x == 18 && counts.y == 1, "a report on its way was counted as taken");
    counts = follower.addRead(21000, 5, 2, true, true);
    expect(counts.x == 23 && counts.y == 3, "a report that was on its way was not taken by the next read");

    // A report that DirectInput never passes on is counted as taken, so the warp does not wait for the game to turn by it.
    follower.addReport(30000, 6, 0);
    counts = follower.addRead(31000, 0, 0, true, true);
    expect(counts.x == 29, "a report DirectInput never passed on");
    follower.addReport(32000, 2, 0);
    counts = follower.addRead(33000, 2, 0, true, true);
    expect(counts.x == 31, "the read after a report DirectInput never passed on");

    // The same holds when the report that is missing is not the newest one.
    follower.addReport(40000, 3, 0);
    follower.addReport(40100, 4, 0);
    counts = follower.addRead(40150, 4, 0, true, true);
    expect(counts.x == 38, "a missing report older than the newest was taken for a report on its way");

    // A read that does not say what it took out has taken every report so far.
    follower.addReport(50000, 9, 9);
    counts = follower.addRead(50010, 0, 0, false, true);
    expect(counts.x == 47, "a read whose counts are not known");
  }

}

int main() {
  try {
    std::cout << std::endl << "Begin Frame Warp mouse track tests" << std::endl;
    testTrack();
    testTrackWhileWritten();
    testFollower();
    std::cout << "All Frame Warp mouse track tests passed" << std::endl;
  } catch (const std::string& message) {
    std::cerr << "FAILED: " << message << std::endl;
    return -1;
  }

  return 0;
}
