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
#include "rtx/utility/shader_types.slangh"
#include "rtx/utility/brdf.slangh"
#include "rtx/concept/surface/surface.h"
#include "rtx/concept/surface_material/hair_card.slangh"

bool testFallback(uint flags, bool isViewModel, bool hasMap, float amount, float expected)
{
  float fallback;
  const bool sampleMap = hairCardUseStrandMap(flags, isViewModel, hasMap, amount, fallback);
  return !sampleMap && fallback == expected;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void testHairCard(uniform RWStructuredBuffer<uint> results)
{
  const vec3 normal = vec3(0, 1, 0);
  const vec4 base = quaternionCreateOrientation(materialTangentSpaceNormal, normal);
  SurfaceInteraction surface;
  surface.rawTangentScale = 1.0f;
  surface.rawTangent = vec3(1, 0, 0);
  surface.rawBitangent = vec3(0, 0, 0.5f);

  // A vertical double-angle sample describes a strand at 45 degrees in UV space.
  const uint16_t frame = hairCardFrame(surface, normal, vec2(0.5f, 1.0f), 1.0f);
  const vec3 strand = quaternionTransformVector(hairCardRotateFrame(base, frame), vec3(0, 1, 0));
  results[0] = abs(dot(strand, normalize(surface.rawTangent + surface.rawBitangent))) > 0.9999f &&
    abs(hairCardAnisotropy(frame) - 0.7f) < 1e-6f;

  const uint16_t faded = hairCardFrame(surface, normal, vec2(0.5f, 0.75f), 0.6f);
  results[1] = abs(hairCardAnisotropy(faded) - 0.3f) < 1e-6f &&
    !hairCardFrame(surface, normal, vec2(0.5f), 0.6f) &&
    !hairCardFrame(surface, normal, vec2(0.5f, 1.0f), 0.0f);

  // Neutral falls halfway between two UNORM8 values.
  results[7] = !hairCardFrame(surface, normal, vec2(127.0f / 255.0f), 0.7f) &&
    !hairCardFrame(surface, normal, vec2(128.0f / 255.0f), 0.7f);

  surface.rawTangent = normal;
  const uint16_t parallel = hairCardFrame(surface, normal, vec2(1.0f, 0.5f), 0.6f);
  surface.rawTangentScale = 0.0f;
  results[2] = !parallel && !hairCardFrame(surface, normal, vec2(0.5f, 1.0f), 0.6f) &&
    all(hairCardRotateFrame(base, parallel) == base);

  // Only bits 27 through 29 and the low byte belong to the hair frame.
  const uint kOtherFields = 0xc7ffff00u;
  bool hairValid = (OPAQUE_SURFACE_MATERIAL_INTERACTION_FLAG_MASK & OPAQUE_SURFACE_MATERIAL_INTERACTION_HAIR_MASK) == 0;
  for (uint i = 0x100u; i <= 0x7ffu; ++i)
  {
    const uint packed = hairCardPackAnisotropy(uint16_t(i), 0.0f);
    hairValid = hairValid && (packed & kOtherFields) == 0 && hairCardFrameFromGBuffer(packed | kOtherFields) == i;
  }
  results[3] = hairValid;

  bool opaqueValid = true;
  for (int i = -127; i <= 127; ++i)
  {
    const float amount = float(i) / 127.0f;
    const uint packed = hairCardPackAnisotropy(0, amount);
    opaqueValid = opaqueValid && packed == uint(i + 127) && !hairCardFrameFromGBuffer(packed | kOtherFields);
  }
  results[4] = opaqueValid;

  results[5] = hairCardBlendDecal(frame, 0.0f, 0.0f) == frame &&
    hairCardBlendDecal(frame, 0.32f, 0.5f) == faded;
  results[6] = !hairCardBlendDecal(0, 0.3f, 0.5f) && !hairCardBlendDecal(frame, -0.2f, 0.5f) &&
    !hairCardBlendDecal(frame, 0.0f, 0.5f) && !hairCardBlendDecal(frame, 0.3f, 1.0f);

  const uint kCard = OPAQUE_SURFACE_MATERIAL_FLAG_IS_HAIR_CARD;
  const uint kStrands = OPAQUE_SURFACE_MATERIAL_FLAG_USE_STRAND_TANGENTS;
  float fallback;
  results[8] = testFallback(0, false, true, 0.5f, 0.5f) && testFallback(0, false, true, -0.5f, -0.5f) &&
    hairCardUseStrandMap(kCard, false, true, 0.5f, fallback) &&
    hairCardUseStrandMap(kStrands, false, true, 0.5f, fallback) &&
    testFallback(kCard, false, true, 0.0f, 0.0f);
  results[9] = testFallback(kCard, false, false, 0.5f, 0.5f) && testFallback(kCard, true, true, 0.5f, 0.5f);
  results[10] = testFallback(kStrands, false, false, 0.5f, 0.0f) && testFallback(kStrands, true, true, 0.5f, 0.0f) &&
    testFallback(kCard | kStrands, false, false, 0.5f, 0.0f);
}
