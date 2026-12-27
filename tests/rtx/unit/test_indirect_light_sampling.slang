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

#define INTEGRATE_INDIRECT
#define NEE_CACHE_ENABLE 1
#define RAB_HAS_PREVIOUS_GBUFFER 1
#define RAB_HAS_RTXDI_RESERVOIRS 1
#define RAB_HAS_RESTIR_GI_RESERVOIRS 1

// Supply the integrator's constants locally so the CPU test needs no GPU resources.
#define cb unusedConstants
#include "rtx/pass/common_bindings.slangh"
#undef cb

static RaytraceArgs cb;
#include "rtx/pass/integrate/integrate_indirect_bindings.slangh"
#include "rtx/algorithm/integrator_indirect.slangh"

[shader("compute")]
[numthreads(1, 1, 1)]
void testIndirectLightSampling(uniform RWStructuredBuffer<uint> results)
{
  LightSample lamp = (LightSample)0;
  lamp.solidAnglePdf = 0.5f;
  LightSample triangle = (LightSample)0;
  triangle.solidAnglePdf = 0.25f;
  const vec3 black = vec3(0.0f);
  const vec3 white = vec3(1.0f);
  const uint16_t lampIndex = 23;

  IndirectLightSample dark = IndirectLightSample(lamp, true, lampIndex);
  results[0] = !dark.needsVisibility();
  cb.enableReSTIRGI = true;
  results[1] = dark.needsVisibility();
  cb.enableReSTIRGI = false;
  cb.debugView = DEBUG_VIEW_HEIGHT_MAP;
  results[2] = dark.needsVisibility();
  cb.debugView = DEBUG_VIEW_DISABLED;

  // A fresh triangle may have the same numeric ID as the invalid analytical light.
  dark.resampleTriangle(triangle, black, white, uint(kInvalidLightIdx), true, 0.0f);
  results[3] = dark.needsVisibility() && all(dark.specular == white) &&
    abs(dark.light.solidAnglePdf - triangle.solidAnglePdf) < 1e-6f;
  results[4] = !dark.isLightTask && dark.task == uint(kInvalidLightIdx);

  // Both candidates have weight 2. The retained triangle can win without crediting the lamp.
  IndirectLightSample first = IndirectLightSample(lamp, true, lampIndex);
  first.diffuse = white;
  IndirectLightSample retained = first;
  retained.resampleTriangle(triangle, black, white * 0.5f, 197u, false, 0.75f);
  results[5] = retained.needsVisibility() && !retained.isLightTask && retained.task == NEE_CACHE_INVALID_ID &&
    all(retained.diffuse == black) && abs(retained.light.solidAnglePdf - 0.125f) < 1e-6f;

  first.resampleTriangle(triangle, black, white * 0.5f, 197u, true, 0.25f);
  results[6] = first.needsVisibility() && first.isLightTask && first.task == lampIndex &&
    all(first.diffuse == white) && abs(first.light.solidAnglePdf - 0.25f) < 1e-6f;

  IndirectLightSample missing = IndirectLightSample(lamp, false, kInvalidLightIdx);
  missing.resampleTriangle(triangle, white, black, 197u, true, 0.0f);
  results[7] = missing.needsVisibility() && !missing.isLightTask && missing.task == 197u;

  IndirectLightSample invalid = IndirectLightSample((LightSample)0, true, lampIndex);
  invalid.diffuse = white;
  results[8] = !invalid.needsVisibility();

  IndirectLightSample dim = IndirectLightSample(lamp, true, kInvalidLightIdx);
  dim.diffuse = vec3(0.0f, 0.0f, 1e-8f);
  results[9] = dim.needsVisibility() && dim.task == NEE_CACHE_INVALID_ID;

  IndirectLightSample empty = IndirectLightSample(lamp, false, kInvalidLightIdx);
  empty.resampleTriangle(triangle, black, black, 197u, true, 0.0f);
  results[10] = !empty.valid && !empty.needsVisibility() && empty.task == NEE_CACHE_INVALID_ID;

  // Each slot includes its lower boundary and ends just before the next one.
  bool slotsMatch = true;
  for (int i = 0; i < NEE_CACHE_SAMPLES; ++i)
  {
    const float lower = float(i) / NEE_CACHE_SAMPLES;
    const float upper = float(i + 1) / NEE_CACHE_SAMPLES;
    const float last = asfloat(asuint(upper) - 1u);
    slotsMatch = slotsMatch && NEECell.calculateSampleIndex(lower) == i && NEECell.calculateSampleIndex(last) == i;
  }
  results[11] = slotsMatch;

  // First-bounce lighting uses the stored PDF to distinguish empty slots from retained samples.
  results[12] = NEESample.createEmpty().pdf == 0.0f;
  NeeCache_PackedSample cached = {};
  cached.lightInfo.z = asuint(1e-8f);
  results[13] = NEESample.createFromPacked(cached).pdf > 0.0f;
}
