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

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "rtx/pass/tonemap/tonemapping_ue3.h"

namespace {
  using dxvk::calcUe3RecoveredLight;

  void expect(bool condition, const char* pMessage) {
    if (!condition) {
      throw std::runtime_error(pMessage);
    }
  }

  float recoveryAmount(float clip, float stops, float contrast = 1.f) {
    ToneMappingUe3Args args = {};
    dxvk::setUe3FaithfulLumaParams(args, clip, contrast, stops);
    return args.recoveryAmount;
  }

  void testRecoveryBudget() {
    for (float contrast : { 0.5f, 1.f, 2.f }) {
      expect(recoveryAmount(1.f, 1.f, contrast) == 0.f, "A hard clip must disable recovery at any contrast");
      expect(recoveryAmount(100.f, 0.f, contrast) == 0.f, "Zero recovery must disable the guide");
      expect(recoveryAmount(100.f, 1.f, contrast) == 0.75f, "Full recovery must use one stop of headroom");
    }
    expect(recoveryAmount(2.f, 1.f, 0.5f) == 0.f, "Contrast can remove the available headroom");
    expect(std::abs(recoveryAmount(1.25f, 1.f, 2.f) - 0.36f) < 1e-6f, "Recovery exceeded the original white clip");
    expect(recoveryAmount(100.f, -1.f) == 0.f, "Negative recovery must clamp to zero");
    expect(recoveryAmount(100.f, 2.f) == 0.75f, "Recovery must clamp to one stop");
  }

  float mapChannel(float x, float clip, float stops, float coverage = 1.f, bool useGuide = true) {
    const float cc = clip * clip;
    const float value = std::min(clip * x / std::sqrt(x * x * (cc - 1.f) + cc), 1.f);
    return calcUe3RecoveredLight(value, recoveryAmount(clip, stops) * coverage, useGuide);
  }

  // Check the neutral examples in "Highlight recovery" in UE3Compatibility.md.
  void testDocumentedExamples() {
    auto encode = [](float exposed, float stops) {
      return std::lround(255.f * std::sqrt(mapChannel(exposed, 100.f, stops)));
    };
    expect(encode(0.18f, 0.8f) == 107, "Middle grey changed");
    expect(encode(1.f, 0.8f) == 201, "The start of the highlight transition changed");
    expect(encode(2.f, 0.f) == 241 && encode(2.f, 0.8f) == 227, "The bright surface example changed");
    expect(encode(8.f, 0.8f) == 252, "The upper shoulder changed");
  }

  void testShoulder() {
    for (int i = 0; i <= 128; ++i) {
      const float channel = i / 128.f;
      expect(calcUe3RecoveredLight(channel, 0.f, true) == channel, "Zero strength must leave Faithful Luma unchanged");
      const float global = calcUe3RecoveredLight(channel, 0.75f, false);
      const float fourth = channel * channel * channel * channel;
      expect(std::abs(global - (channel - 0.75f * fourth * (1.f - fourth * fourth))) < 1e-6f, "Global mode changed");
      expect(mapChannel(channel, 1.f, 1.f) == channel, "The hard clip must stay unchanged");
      float last = channel;
      for (int j = 0; j <= 64; ++j) {
        const float result = calcUe3RecoveredLight(channel, recoveryAmount(100.f, j / 64.f), true);
        expect(result <= last && result >= 0.f, "Increasing recovery brightened the transition");
        last = result;
      }
    }
    const float grey = calcUe3RecoveredLight(0.18f, recoveryAmount(100.f, 1.f), true);
    expect(255.f * (std::sqrt(0.18f) - std::sqrt(grey)) < 1.f, "Middle grey changed by more than one code");
  }

  void testSurfaceRecovery() {
    using dxvk::calcUe3DetailVisibility;
    expect(calcUe3DetailVisibility(10.f, 200.f) == 1.f, "Foreground lost recovery");
    expect(calcUe3DetailVisibility(10.f, 1000.f) == 1.f, "Moving across a room changed recovery");
    expect(calcUe3DetailVisibility(10.f, 50000.f) == 0.f, "Sub-resolution details must keep stock lighting");
    float last = 1.f;
    for (int i = 1; i <= 500; ++i) {
      const float v = calcUe3DetailVisibility(10.f, i * 100.f);
      expect(v >= 0.f && v <= last, "Detail visibility must fade with distance");
      expect(std::abs(v - calcUe3DetailVisibility(0.1f, float(i))) < 1e-5f, "World-unit conversion changed recovery");
      last = v;
    }
    expect(mapChannel(2.f, 100.f, 0.8f) < mapChannel(2.f, 100.f, 0.f), "Flat surfaces must receive recovery");
    expect(mapChannel(2.f, 100.f, 0.8f, 0.f) == mapChannel(2.f, 100.f, 0.f), "Excluded surfaces must keep stock lighting");
  }

  void testLodChanges() {
    using dxvk::calcUe3DetailVisibility;
    using dxvk::resolveUe3RecoveryCoverage;
    auto resolvePlane = [](float depth, float previous) {
      const float v = calcUe3DetailVisibility(0.1f, depth);
      return resolveUe3RecoveryCoverage(v, v * v, v, v, previous);
    };
    auto quantize = [](float v) { return std::round(v * 255.f) / 255.f; };

    // A newly revealed surface must not inherit the previous object's recovery.
    expect(resolvePlane(60.f, 0.f) == 1.f, "Foreground inherited sky history");
    expect(resolvePlane(400.f, 1.f) == 0.f, "Far plane inherited foreground history");
    expect(resolveUe3RecoveryCoverage(0.001f, 0.001f, 0.f, 1.f, 1.f) < 0.04f, "Thin edge retained stale history");

    // At a half-covered edge, history inside the current range should keep seven eighths of its weight.
    expect(resolveUe3RecoveryCoverage(0.5f, 0.5f, 0.f, 1.f, 0.75f) == 0.71875f, "Mixed edge lost its temporal blend");

    // Alternate mesh representations at the same resolved colour, both near the camera and inside the fade.
    for (float depth : { 10.f, 80.f, 110.f, 135.f, 175.f, 240.f }) {
      const float reference = quantize(calcUe3DetailVisibility(0.1f, depth));
      float previous = reference;
      for (int i = 0; i < 64; ++i) {
        const float coverage = resolvePlane(depth * (i % 2 ? 1.01f : 0.99f), previous);
        expect(coverage == reference, "Switching LOD changed coverage at fixed radiance");
        previous = quantize(coverage);
      }
    }

    // A real camera move must still traverse the full fade without accumulating drift.
    float previous = 1.f;
    for (int i = 800; i <= 3500; ++i) {
      const float depth = i * 0.1f;
      const float coverage = resolvePlane(depth, previous);
      expect(coverage <= previous && coverage >= 0.f, "Moving away increased recovery");
      expect(std::abs(coverage - calcUe3DetailVisibility(0.1f, depth)) <= 5.01f / 255.f, "Coverage history drifted");
      previous = quantize(coverage);
    }
    expect(previous == 0.f, "Distance fade failed to reach the original curve");
  }

  void testResponse(float clip, float stops, bool useGuide) {
    float previous = 0.f;
    for (int i = -1024; i < 1024; ++i) {
      const float output = mapChannel(std::exp2(i / 64.f), clip, stops, 1.f, useGuide);
      expect(std::isfinite(output) && output >= 0.f && output <= 1.f, "Invalid display value");
      expect(output + 1e-6f >= previous, "Increasing radiance must not darken the image");
      previous = output;
    }
    expect(mapChannel(clip, clip, stops, 1.f, useGuide) >= 1.f - 1e-6f, "The white clip must reach display white");
  }

  float luma(vec3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
  }

  vec3 mapColour(vec3 input, float stops) {
    const vec3 stock(mapChannel(input.x, 100.f, 0.f), mapChannel(input.y, 100.f, 0.f), mapChannel(input.z, 100.f, 0.f));
    const float amount = recoveryAmount(100.f, stops);
    const float peak = std::max({ stock.x, stock.y, stock.z });
    const float recovered = calcUe3RecoveredLight(luma(stock), amount, true);
    const float gain = dxvk::calcUe3HighlightGain(luma(stock), recovered, calcUe3RecoveredLight(peak, amount, true));
    expect(gain >= 0.f && gain <= 1.f, "Recovery must be finite and cannot brighten a colour");
    expect(luma(stock) * gain + 1e-6f >= recovered, "Recovery undercut the neutral response");
    return stock * gain;
  }

  void testColourPreservation() {
    for (const vec3 input : { vec3(0.1f, 1.f, 2.f), vec3(2.f, 0.3f, 0.1f), vec3(0.f, 0.f, 2.f) }) {
      const vec3 stock = mapColour(input, 0.f);
      for (float stops : { 0.8f, 1.f }) {
        const vec3 result = mapColour(input, stops);
        expect(stock.x == result.x && stock.y == result.y && stock.z == result.z, "Colour with sufficient headroom must stay stock");
      }
    }

    const vec3 warm(1.5f, 1.1f, 0.75f);
    const vec3 stock = mapColour(warm, 0.f);
    const vec3 result = mapColour(warm, 0.8f);
    expect(luma(result) < luma(stock), "A pale highlight should still receive recovery");
    expect(std::abs(stock.x * result.y - stock.y * result.x) < 1e-6f &&
           std::abs(stock.z * result.y - stock.y * result.z) < 1e-6f, "Recovery must keep stock RGB ratios");

    for (float value : { 0.f, 0.18f, 0.5f, 1.f, 1.4f, 1.6f, 3.f, 100.f }) {
      const vec3 mapped = mapColour(vec3(value, value, value), 0.8f);
      expect(std::abs(mapped.x - mapChannel(value, 100.f, 0.8f)) < 1e-6f, "Neutral texture contrast changed");
    }
  }

  void testColourEdge(vec3 start, vec3 end, float stops) {
    float lastLuma = 0.f;
    for (int i = 0; i <= 512; ++i) {
      const float t = i / 512.f;
      const vec3 colour = mapColour(start * (1.f - t) + end * t, stops);
      expect(luma(colour) + 1e-6f >= lastLuma, "An increasing colour ramp must have no bright rim");
      lastLuma = luma(colour);
    }
  }

  // A monotone ramp can look like two edges if its slope collapses and then rises again.
  // Sample uniform light increments with the game's gamma of two before its LUT.
  void testPenumbra(vec3 shade, vec3 sun, float stops) {
    float previous = 0.f;
    float minStep = 1.f;
    for (int i = 0; i <= 256; ++i) {
      const float t = i / 256.f;
      const vec3 c = mapColour(shade * (1.f - t) + sun * t, stops);
      const float y = luma(vec3(std::sqrt(c.x), std::sqrt(c.y), std::sqrt(c.z)));
      if (i > 0) {
        const float step = y - previous;
        expect(step > 0.f && step <= 1.01f * minStep, "Penumbra contrast rebounded on the lit side");
        minStep = std::min(minStep, step);
      }
      previous = y;
    }
  }

  void testColourLimit() {
    // Sweep the peak through both ends of the allowed luminance range to check slope continuity.
    const float stock = 0.6f;
    const float recovered = 0.4f;
    float previous = recovered;
    float lastStep = 0.f;
    for (int i = 0; i <= 400; ++i) {
      const float peak = recovered + i * 0.001f;
      const float target = stock * dxvk::calcUe3HighlightGain(stock, recovered, peak);
      expect(target >= previous && target <= stock, "Colour limit reversed or exceeded stock luminance");
      const float step = target - previous;
      expect(std::abs(step - lastStep) < 0.00002f, "Colour limit introduced a slope discontinuity");
      previous = target;
      lastStep = step;
    }
    expect(previous == stock, "Colour limit must reach the original luminance");
  }

  // Vary reflectance in constant light independently of the penumbra test.
  float highlightContrast(float stops) {
    auto sample = [stops](float albedo) {
      return mapChannel(2.f * albedo, 100.f, stops);
    };
    return sample(0.96f) - sample(0.87f);
  }
}

int main() {
  try {
    testRecoveryBudget();
    testDocumentedExamples();
    testShoulder();
    testSurfaceRecovery();
    testLodChanges();
    testColourPreservation();
    testColourLimit();
    for (int i = 0; i <= 20; ++i) {
      const float stops = i / 20.f;
      const vec3 white(2.f, 2.f, 2.f);
      testPenumbra(vec3(0.1f, 0.1f, 0.1f), white, stops);
      testPenumbra(vec3(0.14f, 0.18f, 0.27f), white, stops);
      testColourEdge(vec3(0.1f, 1.f, 2.f), white, stops);
      testColourEdge(vec3(0.f, 2.f, 2.f), white, stops);
      testColourEdge(vec3(2.f, 0.1f, 0.2f), white, stops);
      testColourEdge(vec3(0.f, 2.f, 0.f), white, stops);
    }
    for (float clip : { 1.f, 1.25f, 2.f, 100.f }) {
      for (float stops : { 0.f, 0.8f, 1.f }) {
        testResponse(clip, stops, true);
        testResponse(clip, stops, false);
      }
    }
    expect(highlightContrast(0.8f) > 1.2f * highlightContrast(0.f), "Bright surfaces must gain contrast");
    std::cout << "UE3 Faithful Luma highlight checks passed.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "UE3 Faithful Luma test failed: " << error.what() << "\n";
    return -1;
  }
}
