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
#include <cstdint>
#include <iostream>
#include <string>

#include "util_late_input.h"

using namespace bridge_util;

namespace {

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw message;
    }
  }

  void testSettings() {
    std::cout << "  testSettings" << std::endl;
    for (const char* invalid : { "", "0", "-1", "-62", "+62", "59", "241", "62.5", "62fps", "4294967358" }) {
      expect(!LateInput::parseFps(invalid), std::string("accepted invalid rate ") + invalid);
    }
    expect(LateInput::parseFps("auto") == LateInput::kAutoFps, "automatic rate detection");
    for (int fps : { 60, 62, 120, 240 }) {
      expect(LateInput::parseFps(std::to_string(fps)) == fps, "failed to parse " + std::to_string(fps));
    }
  }

  struct GameClock {
    static constexpr int64_t kFrequency = 10000000;
    int64_t now = kFrequency;
    LateInput input;

    GameClock() {
      input.onRead(now, kFrequency, LateInput::kAutoFps);
    }

    void tick(int64_t period, int64_t idle) {
      input.finish();
      if (idle) {
        input.onPumpEnd(now + period - idle);
      }
      now += period;
      input.onRead(now, kFrequency, LateInput::kAutoFps);
      input.onRead(now + 5000, kFrequency, LateInput::kAutoFps);
    }

    void learn(int fps) {
      const int64_t period = kFrequency / fps;
      for (int i = 0; i < 16; ++i) {
        tick(period + (i % 2 ? 200 : -200), 20000);
        expect(input.deadline() == (i < 15 ? 0 : now + period - 15000), "automatic wait at " + std::to_string(fps));
      }
      expect(input.detectedFps() == fps, "wrong detected rate");
    }
  };

  void testAutomaticRate() {
    std::cout << "  testAutomaticRate" << std::endl;
    GameClock clock;
    clock.learn(62);
    for (int i = 0; i < 64; ++i) {
      clock.tick(161290, 14000);
      expect(clock.input.deadline() == clock.now + 146290, "steady rate lost its wait");
    }

    // When the cap is raised, the game's next read can immediately follow our last wait.
    clock.tick(146500, 210);
    expect(!clock.input.deadline(), "old wait kept pacing the game");
    for (int i = 0; i < 240; ++i) {
      clock.tick(143333 - i * 250, 60000);
      expect(!clock.input.deadline(), "the wait slowed UE3's frame rate ramp");
    }
    clock.learn(120);
    clock.tick(166667, 90000);
    expect(!clock.input.deadline(), "lowering the cap retained a stale wait");
    clock.learn(60);
    clock.tick(500000, 400000);
    expect(!clock.input.deadline(), "long pause kept the wait");
    clock.learn(240);

    // Even changes smaller than the jitter tolerance must eventually be detected.
    for (int i = 0; i < 32; ++i) {
      clock.tick(10000000 / 239, 15000);
    }
    expect(!clock.input.detectedFps(), "missed a small change in the cap");
    clock.learn(239);
    clock.tick(10000000 / 239, 4999);
    expect(!clock.input.deadline(), "missing idle time must cancel a wait even at the same rate");
  }

  void testAutomaticRejection() {
    std::cout << "  testAutomaticRejection" << std::endl;
    GameClock clock;
    for (int i = 0; i < 32; ++i) {
      clock.tick(161290, 0);
      expect(!clock.input.deadline(), "no message pump");
    }
    for (int i = 0; i < 32; ++i) {
      clock.tick(161290, 19999);
      expect(!clock.input.deadline(), "steady rendering with too little idle time");
    }
    for (int fps : { 30, 59, 241, 300 }) {
      for (int i = 0; i < 32; ++i) {
        clock.tick(10000000 / fps, 20000);
        expect(!clock.input.deadline(), "rate outside the automatic range");
      }
    }
    for (int i = 0; i < 32; ++i) {
      clock.tick(i % 2 ? 140000 : 160000, 50000);
      expect(!clock.input.deadline(), "unstable rate");
    }
    clock.tick(500000, 0);
    clock.learn(62);
    clock.tick(161290, 0);
    expect(!clock.input.deadline(), "reused the previous tick's empty check");
  }

  void testCappedReads(int64_t frequency, int64_t period, int64_t waitTicks) {
    std::cout << "  testCappedReads at " << frequency << " Hz" << std::endl;
    LateInput input;
    int64_t now = 1LL << 40;
    expect(!input.deadline(), "a new clock has a deadline");

    // Nine reads establish eight intervals. The buffered calls in each read all belong to the same tick.
    for (int tick = 0; tick < 16; ++tick) {
      const int64_t expected = tick < 8 ? 0 : now + waitTicks;
      input.onRead(now, frequency, 62);
      expect(input.deadline() == expected, "wrong deadline at tick " + std::to_string(tick));
      input.onRead(now + frequency * 7 / 10000, frequency, 62);
      expect(input.deadline() == expected, "a buffered call changed the deadline");
      const int64_t tail = now + frequency * 13 / 10000;
      input.onRead(tail, frequency, 62);
      expect(input.deadline() == expected, "a long buffered read lost the first call's deadline");

      input.finish();
      expect(!input.deadline(), "finish left a pending wait");
      input.onRead(tail + frequency / 1000, frequency, 62);
      expect(!input.deadline(), "a buffered call reopened a finished tick");
      now += period;
    }
  }

  void testTimeout() {
    std::cout << "  testTimeout" << std::endl;
    constexpr int64_t kFrequency = 1000000;
    LateInput input;
    int64_t now = kFrequency;
    expect(!input.timeoutMs(now, kFrequency), "an idle pump can wait");
    for (int tick = 0; tick < 9; ++tick) {
      now += kFrequency / 62;
      input.onRead(now, kFrequency, 62);
    }
    const int64_t deadline = input.deadline();
    expect(input.timeoutMs(now, kFrequency) == 16, "bad initial timeout");
    expect(input.timeoutMs(deadline - 1001, kFrequency) == 3, "timeout lost a fractional millisecond");
    expect(input.timeoutMs(deadline - 1000, kFrequency) == 2, "timeout drifted after a wake");
    expect(input.timeoutMs(deadline - 1, kFrequency) == 2, "timeout lost the last tick");
    expect(!input.timeoutMs(deadline, kFrequency), "waiting at the deadline");
    expect(!input.timeoutMs(deadline + 1000, kFrequency), "waiting past the deadline");
    input.finish();
    expect(!input.timeoutMs(now, kFrequency), "a finished wait left a timeout");
  }

  void testOtherRates() {
    std::cout << "  testOtherRates" << std::endl;
    constexpr int64_t kFrequency = 10000000;
    for (int fps : { 30, 60, 64, 90, 120, 144, 240 }) {
      LateInput input;
      for (int tick = 1; tick <= 20; ++tick) {
        input.onRead(tick * kFrequency / fps, kFrequency, 62);
        expect(!input.deadline(), "late input activated at " + std::to_string(fps) + " FPS");
      }
    }
    for (int fps : { 0, 30, 59, 60, 120, 144, 240, 241 }) {
      LateInput input;
      const int64_t period = kFrequency / (fps ? fps : 62);
      for (int tick = 1; tick <= 20; ++tick) {
        input.onRead(tick * period, kFrequency, fps);
      }
      const int64_t expected = fps >= 60 && fps <= 240 ? 21 * period - 15000 : 0;
      expect(input.deadline() == expected, "unexpected wait for configured rate " + std::to_string(fps));
    }
  }

  void testRecovery() {
    std::cout << "  testRecovery" << std::endl;
    constexpr int64_t kFrequency = 1000000;
    constexpr int64_t kPeriod = 16129;
    LateInput input;
    int64_t now = kFrequency;
    input.onRead(now, kFrequency, 62);

    // The allowed jitter extends 400 microseconds to either side of the cap.
    for (int outlier : { 401, -401, 16129, 500000 }) {
      for (int interval = 1; interval <= 8; ++interval) {
        now += kPeriod + (interval % 2 ? 400 : -400);
        input.onRead(now, kFrequency, 62);
        expect(input.deadline() == (interval < 8 ? 0 : now + 14629), "wrong deadline while recovering from an outlier");
      }

      now += kPeriod + outlier;
      input.onRead(now, kFrequency, 62);
      expect(!input.deadline(), "an outlier left the previous deadline active");
    }
  }

}

int main() {
  try {
    std::cout << std::endl << "Begin late input tests" << std::endl;
    testSettings();
    testAutomaticRate();
    testAutomaticRejection();
    testCappedReads(10000000, 161290, 146290);
    testCappedReads(3579545, 57734, 52365);
    testCappedReads(1000000000, 16129032, 14629032);
    testTimeout();
    testOtherRates();
    testRecovery();
    std::cout << "All late input tests passed" << std::endl;
  } catch (const std::string& message) {
    std::cerr << "FAILED: " << message << std::endl;
    return -1;
  }

  return 0;
}
