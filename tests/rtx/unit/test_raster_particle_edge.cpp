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
// Check how rasterized particles sample jittered depth and blend across silhouettes.

#include <cmath>
#include <cstdio>

#include "../../../src/dxvk/shaders/rtx/pass/particles/raster_particles_edge.h"

namespace {
  int g_failures = 0;

  void expect(bool condition, const char* what) {
    if (!condition) {
      std::printf("FAILED: %s\n", what);
      ++g_failures;
    }
  }

  bool near(float a, float b) {
    return std::fabs(a - b) < 1e-5f;
  }

  void testRenderCoordinate() {
    // Without jitter at native resolution, an output pixel centre is the same render pixel centre.
    expect(near(rasterParticleRenderCoordinate(10.5f, 1920.0f, 1920.0f, 0.0f), 10.0f), "native, no jitter");
    // At half resolution, output pixels 20 and 21 straddle the center of render pixel 10.
    expect(near(rasterParticleRenderCoordinate(21.0f, 1920.0f, 960.0f, 0.0f), 10.0f), "half resolution");
    // A scene point at unjittered render coordinate u is traced at u + jitter.
    expect(near(rasterParticleRenderCoordinate(10.5f, 1920.0f, 1920.0f, 0.25f), 10.25f), "positive jitter");
    expect(near(rasterParticleRenderCoordinate(10.5f, 1920.0f, 1920.0f, -0.5f), 9.5f), "negative jitter");
  }

  void testTaggedFade() {
    expect(near(rasterTaggedParticleVisibility(10.0f, 9.0f, 0.2f), 0.5f), "half the surface fade");
    expect(near(rasterTaggedParticleVisibility(10.0f, 8.0f, 0.2f), 1.0f), "end of the fade");
    expect(near(rasterTaggedParticleVisibility(10.0f, 10.0f, 0.0f), 0.0f), "hard contact");
    expect(near(rasterTaggedParticleVisibility(10.0f, 11.0f, 0.2f), 0.0f), "occluded");
    expect(near(rasterTaggedParticleVisibility(10.0f, 9.99f, 0.0f), 1.0f), "hard visibility");

    // A 3-4-5 view direction projects a 10-unit distance along the ray onto 6 units of view Z.
    const float ray = rasterTaggedParticleVisibility(100.0f, 95.0f, 0.2f);
    const float axial = rasterTaggedParticleVisibility(60.0f, 57.0f, 0.2f);
    expect(near(ray, 0.25f) && near(axial, ray), "the fade agrees at a mirror and on linear depth");
  }

  void testSharpenEdge() {
    // Taps that agree (inside a soft fade) leave the visibility as it is.
    expect(near(rasterParticleSharpenEdge(0.37f, 0.37f, 0.37f), 0.37f), "equal taps unchanged");
    // The middle of a silhouette stays in the middle, and the ends stay at the ends.
    expect(near(rasterParticleSharpenEdge(0.5f, 0.0f, 1.0f), 0.5f), "midpoint kept");
    expect(near(rasterParticleSharpenEdge(0.0f, 0.0f, 1.0f), 0.0f), "low end kept");
    expect(near(rasterParticleSharpenEdge(1.0f, 0.0f, 1.0f), 1.0f), "high end kept");
    // The central half of the interval spans the whole visibility ramp.
    expect(near(rasterParticleSharpenEdge(0.25f, 0.0f, 1.0f), 0.0f), "quarter hidden");
    expect(near(rasterParticleSharpenEdge(0.75f, 0.0f, 1.0f), 1.0f), "three quarters visible");
    expect(near(rasterParticleSharpenEdge(0.375f, 0.0f, 1.0f), 0.25f), "twice as steep");
    // The result stays between the taps for a partial edge.
    const float v = rasterParticleSharpenEdge(0.45f, 0.2f, 0.6f);
    expect(v >= 0.2f && v <= 0.6f && near(v, 0.5f), "partial edge bounded");
    // Sharpening must preserve the order of visibility samples.
    float previous = -1.0f;
    bool monotonic = true;
    for (int i = 0; i <= 100; ++i) {
      const float r = rasterParticleSharpenEdge(float(i) / 100.0f, 0.0f, 1.0f);
      monotonic = monotonic && r >= previous;
      previous = r;
    }
    expect(monotonic, "monotonic");
  }
}

int main() {
  testRenderCoordinate();
  testTaggedFade();
  testSharpenEdge();
  if (g_failures == 0) {
    std::printf("test_raster_particle_edge: all passed\n");
    return 0;
  }
  std::printf("test_raster_particle_edge: %d failed\n", g_failures);
  return 1;
}
