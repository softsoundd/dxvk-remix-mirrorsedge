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

#define RAY_TRACING_PRIMARY_RAY

// Supply the sampler's constants locally so the CPU test needs no GPU resources.
#define cb unusedConstants
#include "rtx/pass/common_bindings.slangh"
#undef cb

static RaytraceArgs cb;
#include "rtx/pass/gbuffer/gbuffer_binding_indices.h"
#include "rtx/pass/gbuffer/gbuffer_bindings.slangh"
#include "rtx/algorithm/geometry_resolver.slangh"

struct TestSample
{
  SurfaceMaterialInteractionPSRSample reflection;
  SurfaceMaterialInteractionPSRSample transmission;
  vec3 diffuseWeight;
  float pdf;
  bool reflectionSelected;
  bool insideMedium;
  bool penetrateSurface;
};

TestSample sampleGlass(TranslucentSurfaceMaterialInteraction material, vec3 view, float random, bool inside = false)
{
  MinimalRayInteraction ray;
  ray.viewDirection = view;
  TestSample sample = (TestSample)0;
  sample.insideMedium = inside;
  translucentSurfaceMaterialInteractionCalcPSRSample(
    material, random, ray, sample.reflection, sample.transmission, sample.diffuseWeight,
    sample.reflectionSelected, sample.pdf, sample.insideMedium, sample.penetrateSurface);
  return sample;
}

vec4 selectSurface(TestSample sample, bool enablePSRR, bool enablePSTR, bool withinDistance)
{
  geometryResolverFilterPSRSamples(
    enablePSRR, enablePSTR, withinDistance, sample.reflection, sample.transmission, sample.pdf);
  GeometryFlags flags = (GeometryFlags)0;
  flags.performPSRR = sample.reflection.performPSR;
  flags.performPSTR = sample.transmission.performPSR;
  geometryResolverSelectIntegrationSurface(flags, sample.reflectionSelected);
  return vec4(flags.performPSRR, flags.performPSTR, flags.primarySelectedIntegrationSurface, sample.pdf);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void testTranslucentPsr(uniform RWStructuredBuffer<vec4> results)
{
  cb.psrrNormalDetailThreshold = 0.2f;
  cb.pstrNormalDetailThreshold = 0.3f;
  const vec3 normal = vec3(0.0f, 0.0f, 1.0f);
  TranslucentSurfaceMaterialInteraction glass = (TranslucentSurfaceMaterialInteraction)0;
  glass.shadingNormal = normal;
  glass.normalDetail = 0.25f;
  glass.refractiveIndex = 1.5f;
  glass.baseReflectivity = 0.04f;
  glass.thicknessOrMeasurementDistance = -1.0f;
  glass.transmittanceColor = vec3(1.0f);

  const TestSample thin = sampleGlass(glass, normal, 0.01f);
  results[0] = vec4(thin.reflection.attenuation.x, thin.transmission.attenuation.x,
    thin.reflection.inputDirection.z, thin.transmission.inputDirection.z);
  results[1] = vec4(thin.insideMedium, thin.penetrateSurface,
    thin.reflection.useAlternateDisocclusionThreshold, thin.transmission.useAlternateDisocclusionThreshold);

  // Disable the lobe chosen for lighting, then reject both lobes at the distance limit.
  const TestSample through = sampleGlass(glass, normal, 0.5f);
  results[2] = selectSurface(thin, true, true, true);
  results[3] = selectSurface(through, true, true, true);
  results[4] = selectSurface(thin, false, true, true);
  results[5] = selectSurface(through, true, false, true);
  results[6] = selectSurface(thin, true, true, false);

  // The random value lies between the reflection probabilities for the original and normalised view directions.
  glass.thicknessOrMeasurementDistance = 1.0f;
  const TestSample entry = sampleGlass(glass, vec3(0.6f, 0.0f, 0.6f), 0.046f);
  results[7] = vec4(entry.reflectionSelected, entry.pdf, entry.insideMedium, entry.penetrateSurface);
  results[8] = vec4(entry.transmission.inputDirection, entry.reflection.inputDirection.z);

  const TestSample tir = sampleGlass(glass, vec3(0.8f, 0.0f, 0.6f), 0.5f, true);
  results[9] = vec4(tir.reflection.attenuation.x, tir.transmission.performPSR, tir.insideMedium, tir.penetrateSurface);

  glass.flags = TRANSLUCENT_SURFACE_MATERIAL_FLAG_USE_DIFFUSE_LAYER;
  glass.diffuseColor = vec3(0.5f);
  glass.diffuseOpacity = 0.5f;
  const TestSample exiting = sampleGlass(glass, normal, 0.5f, true);
  results[10] = vec4(exiting.reflection.attenuation.x, exiting.transmission.attenuation.x,
    exiting.diffuseWeight.x, exiting.insideMedium);

  glass.thicknessOrMeasurementDistance = -1.0f;
  const TestSample layered = sampleGlass(glass, normal, 0.5f);
  results[11] = vec4(layered.reflection.attenuation.x, layered.transmission.attenuation.x,
    layered.diffuseWeight.x, layered.insideMedium);

  const TestSample invalid = sampleGlass(glass, vec3(0.0f), 0.5f);
  results[12] = vec4(
    invalid.reflection.performPSR, invalid.transmission.performPSR, invalid.diffuseWeight.x, invalid.pdf);

  cb.enableDLSSRR = true;
  glass.isAnimatedWater = true;
  const TestSample stable = sampleGlass(glass, normal, 0.5f);
  cb.invalidateHistoryForAnimatedWater = true;
  const TestSample animated = sampleGlass(glass, normal, 0.5f);
  results[13] = vec4(
    stable.reflection.useAlternateDisocclusionThreshold, stable.transmission.useAlternateDisocclusionThreshold,
    animated.reflection.useAlternateDisocclusionThreshold, animated.transmission.useAlternateDisocclusionThreshold);
}
