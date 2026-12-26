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

#include "rtx/pass/clouds/cloud_lighting.slangh"
#include "rtx/utility/debug_view_indices.h"

// The test ray samples only the base of the layer, so it needs no lighting textures.
#define cloudBeginRay(dirYUp, cloud, atmosphere) testRay(dirYUp)
#include "rtx/pass/clouds/cloud_march.slangh"
#undef cloudBeginRay

CloudRayContext testRay(vec3 direction)
{
  CloudRayContext ray = (CloudRayContext)0;
  ray.dirYUp = direction;
  return ray;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void testCloudMarch(uniform RWStructuredBuffer<uint> results)
{
  CloudArgs cloud = (CloudArgs)0;
  cloud.enabled = true;
  cloud.cameraPositionKm = vec3(30.0f, 1.0f, -40.0f);
  cloud.horizonBiasStartKm = 10.0f;
  cloud.horizonBiasEndKm = 15.0f;

  // The ray crosses both fade limits at exact distances from the camera.
  const vec2 origin = cloud.cameraPositionKm.xz;
  const vec2 stepKm = vec2(3.0f, 4.0f);
  const vec2 nearLimit = origin + 2.0f * stepKm;
  const vec2 middle = origin + 2.5f * stepKm;
  const vec2 farLimit = origin + 3.0f * stepKm;
  const vec2 outer = origin + 4.0f * stepKm;
  results[0] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.horizonBias = 1.0f;
  results[1] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.horizonBiasShiftKm = 3.5f;
  results[2] = cloudSpanFullyFaded(origin, nearLimit, cloud);
  results[3] = !cloudSpanFullyFaded(origin, middle, cloud);
  cloud.debugView = DEBUG_VIEW_CLOUD_SAMPLE_COUNT;
  results[4] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.debugView = DEBUG_VIEW_DISABLED;
  cloud.horizonBias = 0.99f;
  results[5] = !cloudSpanFullyFaded(origin, nearLimit, cloud);
  cloud.horizonBias = -1.0f;
  results[6] = cloudSpanFullyFaded(farLimit, outer, cloud);
  results[7] = !cloudSpanFullyFaded(middle, outer, cloud);
  cloud.horizonBias = -0.99f;
  results[8] = !cloudSpanFullyFaded(farLimit, outer, cloud);

  // A vertical ray reaches the cloud base after two kilometres.
  AtmosphereArgs atmosphere = (AtmosphereArgs)0;
  atmosphere.planetRadius = 100.0f;
  cloud.baseAltitudeKm = 3.0f;
  cloud.thicknessKm = 2.0f;
  cloud.maxMarchKm = 10.0f;
  const vec3 up = vec3(0.0f, 1.0f, 0.0f);
  results[9] = !cloudRayEntersLayer(up, 1.0f, cloud, atmosphere);
  results[10] = !cloudRayEntersLayer(up, 2.0f, cloud, atmosphere);
  results[11] = cloudRayEntersLayer(up, 3.0f, cloud, atmosphere);
  cloud.maxMarchKm = 1.0f;
  results[12] = !cloudRayEntersLayer(up, 3.0f, cloud, atmosphere);
  cloud.maxMarchKm = 10.0f;
  cloud.enabled = false;
  results[13] = !cloudRayEntersLayer(up, 3.0f, cloud, atmosphere);

  cloud.enabled = true;
  cloud.maxMarchKm = 300.0f;
  results[14] = !cloudRayEntersLayer(-up, 300.0f, cloud, atmosphere);
  cloud.cameraPositionKm.y = 4.0f;
  results[15] = !cloudRayEntersLayer(up, 0.0f, cloud, atmosphere);
  results[16] = cloudRayEntersLayer(-up, 0.5f, cloud, atmosphere);

  // A horizontal ray at radius 12 enters the layer at 5 km and exits just beyond the 10 km fade limit.
  // Zero jitter places its single sample exactly on the base at radius 13.
  atmosphere.planetRadius = 11.0f;
  cloud.cameraPositionKm.y = 1.0f;
  cloud.baseAltitudeKm = 2.0f;
  cloud.thicknessKm = 3.0f;
  cloud.horizonBias = 1.0f;
  const vec3 horizontal = vec3(1.0f, 0.0f, 0.0f);
  CloudMarchSettings settings = (CloudMarchSettings)0;
  settings.maxSamples = 1u;
  settings.stepKm = 10.0f;
  settings.minStepKm = 1.0f;
  settings.maxDistanceKm = 10.0f;
  results[17] = cloudRayEntersLayer(horizontal, settings.maxDistanceKm, cloud, atmosphere);
  results[18] = cloudMarch(horizontal, settings, 0.0f, cloud, atmosphere).sampleCount == 0.0f;
  cloud.debugView = DEBUG_VIEW_CLOUD_SAMPLE_COUNT;
  results[19] = cloudMarch(horizontal, settings, 0.0f, cloud, atmosphere).sampleCount == 1.0f;
  cloud.debugView = DEBUG_VIEW_DISABLED;
  settings.maxDistanceKm = 11.0f;
  results[20] = cloudMarch(horizontal, settings, 0.0f, cloud, atmosphere).sampleCount == 1.0f;
}
