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
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "rtx/pass/glass_panels/glass_pane_map.h"

namespace {
  using namespace dxvk;

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void expectNear(float actual, float expected, const std::string& message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-5f) {
      std::cerr << message << ": expected " << expected << ", got " << actual << ".\n";
      throw std::runtime_error(message);
    }
  }

  // Builds a line from a pattern, with '#' for glass and '.' for frame texels.
  GlassPaneLine makeLine(const std::string& pattern) {
    GlassPaneLine line = {};
    line.count = uint32_t(pattern.size());
    for (uint32_t i = 0; i < line.count; ++i) {
      if (pattern[i] == '#') {
        line.words[i >> 5u] |= 1u << (i & 31u);
      }
    }
    return line;
  }

  // Checks every texel of a line against the run it should belong to.
  // runStart and runLength apply to the texels of `pattern` marked '#', and every other texel must have no run.
  // The run length without a limit must match the run.
  void expectRun(const std::string& pattern, uint32_t runStart, uint32_t runLength, const std::string& name) {
    const GlassPaneLine line = makeLine(pattern);
    for (uint32_t i = 0; i < line.count; ++i) {
      const GlassPaneRun run = glassPaneFindRun(line, i);
      const std::string where = name + ", texel " + std::to_string(i);
      if (pattern[i] == '#') {
        expect(run.start == runStart, where + ": wrong run start " + std::to_string(run.start));
        expect(run.length == runLength, where + ": wrong run length " + std::to_string(run.length));
      } else {
        expect(run.length == 0, where + ": a frame texel must have no run");
      }
      expect(glassPaneFindRunLength(line, i, line.count) == run.length, where + ": the run length must match the run");
    }
  }

  void testLinesWithOneRun() {
    expectRun("................", 0, 0, "No glass");
    expectRun("...####.........", 3, 4, "Interior run");
    expectRun("###..........###", 13, 6, "Run across the line's end");
    expectRun("################", 0, 16, "Glass throughout");
    expectRun("#...............", 0, 1, "Single texel at the start");
    expectRun("...............#", 15, 1, "Single texel at the end");
    expectRun("#", 0, 1, "Line of one glass texel");
  }

  void testRunsSeparatedByThinFrames() {
    const std::string pattern = "##.####.###.....";
    const GlassPaneLine line = makeLine(pattern);
    const GlassPaneRun first = glassPaneFindRun(line, 1);
    const GlassPaneRun second = glassPaneFindRun(line, 4);
    const GlassPaneRun third = glassPaneFindRun(line, 9);
    expect(first.start == 0 && first.length == 2, "A one texel frame must end the first pane");
    expect(second.start == 3 && second.length == 4, "A one texel frame must bound the second pane on both sides");
    expect(third.start == 8 && third.length == 3, "A one texel frame must start the third pane");
  }

  void testRunsAcrossWords() {
    std::string pattern(GLASS_PANE_MAP_MAX_SIZE, '.');
    for (uint32_t i = 30; i < 70; ++i) {
      pattern[i] = '#';
    }
    for (uint32_t i = 1000; i < GLASS_PANE_MAP_MAX_SIZE; ++i) {
      pattern[i] = '#';
    }
    pattern[0] = '#';
    pattern[1] = '#';
    const GlassPaneLine line = makeLine(pattern);

    const GlassPaneRun interior = glassPaneFindRun(line, 63);
    expect(interior.start == 30 && interior.length == 40, "A run must continue across 32 texel words");

    const GlassPaneRun wrapped = glassPaneFindRun(line, 1);
    expect(wrapped.start == 1000 && wrapped.length == 26, "A run must continue from the line's last word to its first");
  }

  void testRunLengthLimits() {
    const GlassPaneLine line = makeLine("##.####.###.....");
    expect(glassPaneFindRunLength(line, 2, 8) == 0, "A texel outside a run must have length 0");
    expect(glassPaneFindRunLength(line, 4, 8) == 4, "A run shorter than the limit must have its full length");
    expect(glassPaneFindRunLength(line, 4, 3) == 3, "A run longer than the limit must stop at the limit");
    expect(glassPaneFindRunLength(line, 9, 3) == 3, "A run as long as the limit must have the limit");

    const GlassPaneLine wrapped = makeLine("###..........###");
    expect(glassPaneFindRunLength(wrapped, 14, 16) == 6, "A run must continue across the line's end");
    expect(glassPaneFindRunLength(wrapped, 0, 4) == 4, "A limited run must stop at the limit across the line's end");

    const GlassPaneLine full = makeLine("################");
    expect(glassPaneFindRunLength(full, 5, 100) == 16, "A line of one run must count each texel once");
    expect(glassPaneFindRunLength(full, 5, 3) == 3, "A line of one run must stop at the limit");
  }

  void testRunCoordinates() {
    GlassPaneRun run;
    run.start = 3;
    run.length = 4;
    expectNear(glassPaneRunCoordinate(run, 16, 3.0f), 0.0f, "A run starts at 0");
    expectNear(glassPaneRunCoordinate(run, 16, 5.0f), 0.5f, "A run's middle is at 1/2");
    expectNear(glassPaneRunCoordinate(run, 16, 7.0f), 1.0f, "A run ends at 1");

    run.start = 13;
    run.length = 6;
    expectNear(glassPaneRunCoordinate(run, 16, 14.5f), 0.25f, "A wrapped run is measured from its start");
    expectNear(glassPaneRunCoordinate(run, 16, 1.5f), 0.75f, "A wrapped run continues past the line's end");

    run.start = 0;
    run.length = 16;
    expectNear(glassPaneRunCoordinate(run, 16, 8.0f), 0.5f, "A line of glass is one pane");
  }
}

int main() {
  try {
    testLinesWithOneRun();
    testRunsSeparatedByThinFrames();
    testRunsAcrossWords();
    testRunLengthLimits();
    testRunCoordinates();
    std::cout << "Glass pane map runs, run lengths, wrap-around and coordinate checks passed.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Glass pane map test failed: " << error.what() << "\n";
    return -1;
  }
}
