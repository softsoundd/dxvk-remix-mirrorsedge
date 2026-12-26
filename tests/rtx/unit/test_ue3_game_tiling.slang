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
#define OPAQUE_MATERIAL_USE_POM 1

// Each invocation reads one extension packed by RtMaskLayerMaterial.
#define cb unusedConstants
#define surfaceMaterialExtensions unusedExtensions
#include "rtx/pass/common_bindings.slangh"
#undef surfaceMaterialExtensions
#undef cb

static RaytraceArgs cb;
static MemoryPolymorphicSurfaceMaterial surfaceMaterialExtensions[1];
#include "rtx/pass/gbuffer/gbuffer_binding_indices.h"
#include "rtx/pass/gbuffer/gbuffer_bindings.slangh"
#include "rtx/algorithm/geometry_resolver.slangh"

// The same replacement can be sampled through an sRGB view or decoded by the shader.
bool testMaskColor(bool quadratic)
{
  const vec3 base = vec3(0.25f, 0.75f, 0.5f);
  const vec3 full = vec3(0.8f, 0.3f, 0.55f);
  const vec3 middle = vec3(0.6f, 0.5f, 0.7f);
  const vec3 encoded = maskLayerBlendAlbedo(base, full, middle, quadratic, 0.25f);
  const vec3 linear = maskLayerBlendAlbedo(gammaToLinear(base), full, middle, quadratic, 0.25f, true);
  return all(abs(gammaToLinear(encoded) - linear) < 1e-5f);
}

bool testHeightRay(OpaqueSurfaceMaterialBakeSpace space, SurfaceInteraction surface, SurfaceInteraction bake)
{
  const bool switched = (space.textures & MASK_LAYER_MATERIAL_BAKE_HEIGHT) != 0;
  const SurfaceInteraction height =
    opaqueSurfaceMaterialBakeSpaceTextureInteraction(space, MASK_LAYER_MATERIAL_BAKE_HEIGHT, surface, bake);
  const vec3 view = normalize(vec3(1.0f, 2.0f, 3.0f));
  const PomViewRay ray = pomViewRayCreate(height, view, opaqueSurfaceMaterialHeightRepeats(space));
  // The repeated UVs stretch U by 10/4 relative to V. The independent mapping takes (u,v) to (4v,2u).
  const vec3 mapped = space.secondaryUv ? vec3(4.0f, 1.0f, 3.0f) : vec3(2.5f, 2.0f, 3.0f);
  const vec3 expected = switched ? normalize(mapped) : view;
  SurfaceInteraction degenerate;
  const PomViewRay fallback = pomViewRayCreate(degenerate, view, vec2(1.0f));
  return all(abs(ray.direction - expected) < 1e-5f) && abs(ray.heightRate - view.z) < 1e-5f &&
    fallback.heightRate == 0.0f && all(isfinite(fallback.direction)) &&
    all(pomMapOffset(surface, degenerate, vec2(1.0f)) == vec2(0.0f));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void testUe3GameTiling(
  uint3 id : SV_DispatchThreadID,
  uniform StructuredBuffer<MemoryPolymorphicSurfaceMaterial> layers,
  uniform RWStructuredBuffer<uint> results)
{
  surfaceMaterialExtensions[0] = layers[id.x];
  OpaqueSurfaceMaterial material = (OpaqueSurfaceMaterial)0;
  material.flags = OPAQUE_SURFACE_MATERIAL_FLAG_HAS_MASK_LAYER;
  const OpaqueSurfaceMaterialBakeSpace space = opaqueSurfaceMaterialBakeSpaceCreate(material);
  const uint maps[] = {
    MASK_LAYER_MATERIAL_BAKE_ALBEDO, MASK_LAYER_MATERIAL_BAKE_NORMAL, MASK_LAYER_MATERIAL_BAKE_HEIGHT,
    MASK_LAYER_MATERIAL_BAKE_ROUGHNESS, MASK_LAYER_MATERIAL_BAKE_METALLIC, MASK_LAYER_MATERIAL_BAKE_EMISSIVE
  };
  const bool secondary = id.x >= (1u << maps.getCount());

  SurfaceInteraction surface;
  surface.textureCoordinates = vec2(-0.125f, 0.75f);
  surface.textureGradientX = vec2(0.25f, -0.03125f);
  surface.textureGradientY = vec2(0.0625f, 0.125f);
  surface.geometryNormal = vec3(0.0f, 0.0f, 1.0f);
  surface.rawTangent = vec3(1.0f, 0.0f, 0.0f);
  surface.rawBitangent = vec3(0.0f, 1.0f, 0.0f);
  surface.rawTangentScale = 1.0f;
  Surface mesh = (Surface)0;
  mesh.textureTransform = mat4x2(vec4(0.0f, -1.0f, 0.0f, 0.5f), vec4(1.0f, 0.0f, 0.0f, -0.25f));
  const SurfaceInteraction missing = opaqueSurfaceMaterialBakeInteraction(space, mesh, surface);
  if (space.secondaryUv != secondary || (secondary && any(missing.textureCoordinates != surface.textureCoordinates)))
  {
    results[id.x] = ~0u;
    return;
  }
  surface.hasSecondaryTextureCoordinates = true;
  surface.secondaryTextureCoordinates = vec2(0.625f, -0.125f);
  surface.secondaryTextureGradientX = vec2(0.0625f, 0.125f);
  surface.secondaryTextureGradientY = vec2(-0.125f, 0.25f);
  surface.secondaryTextureDpDu = surface.rawTangent;
  surface.secondaryTextureDpDv = surface.rawBitangent;
  const SurfaceInteraction bake = opaqueSurfaceMaterialBakeInteraction(space, mesh, surface);
  if (!testMaskColor(false) || !testMaskColor(true) || !testHeightRay(space, surface, bake))
  {
    results[id.x] = ~0u;
    return;
  }

  // The material rotates a mirrored, anisotropic detail mapping through a quarter turn.
  if (secondary)
  {
    const vec2 offset = vec2(0.125f, 0.25f);
    const vec2 projected = pomMapOffset(surface, bake, offset);
    const vec3 base = vec3(0.25f, 0.5f, 1.0f);
    const vec3 detail = vec3(1.0f, 0.5f, 0.25f);
    if (any(bake.geometryTangent != surface.rawBitangent) || any(bake.geometryBitangent != surface.rawTangent) ||
        any(projected != vec2(1.0f, 0.25f)) || any(pomMapOffset(bake, surface, projected) != offset) ||
        any(opaqueSurfaceMaterialDetailColor(base, detail, true, false) != vec3(0.25f)) ||
        any(abs(opaqueSurfaceMaterialDetailColor(base, detail, false, true) - gammaToLinear(base) * detail) > 1e-5f) ||
        any(abs(opaqueSurfaceMaterialDetailColor(base, gammaToLinear(detail), false, false) - vec3(0.25f)) > 1e-5f))
    {
      results[id.x] = ~0u;
      return;
    }
  }

  uint tiled = 0u;
  const vec2 repeats = vec2(10.0f, 4.0f);
  const vec2 uv = secondary ? vec2(-0.5f, 1.25f) : surface.textureCoordinates * repeats;
  const vec2 gradientX = secondary ? vec2(0.5f, 0.125f) : surface.textureGradientX * repeats;
  const vec2 gradientY = secondary ? vec2(1.0f, -0.25f) : surface.textureGradientY * repeats;
  for (uint i = 0; i < maps.getCount(); ++i)
  {
    const SurfaceInteraction read = opaqueSurfaceMaterialBakeSpaceTextureInteraction(space, maps[i], surface, bake);
    const bool switched = all(read.textureCoordinates == uv);
    if (switched)
    {
      tiled |= 1u << i;
    }
    const vec2 heightRepeats = switched && !secondary ? repeats : vec2(1.0f);
    if ((!switched && any(read.textureCoordinates != surface.textureCoordinates)) ||
        any(read.textureGradientX != (switched ? gradientX : surface.textureGradientX)) ||
        any(read.textureGradientY != (switched ? gradientY : surface.textureGradientY)) ||
        (maps[i] == MASK_LAYER_MATERIAL_BAKE_HEIGHT && any(opaqueSurfaceMaterialHeightRepeats(space) != heightRepeats)))
    {
      results[id.x] = ~0u;
      return;
    }
  }
  results[id.x] = tiled;
}
