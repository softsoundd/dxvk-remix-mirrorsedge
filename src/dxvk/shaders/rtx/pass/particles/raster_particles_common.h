#pragma once

#include "rtx/pass/common_binding_indices.h"
#include "rtx/utility/shader_types.h"

#define LEGACY_SURFACE_FLAG_TEXTURE_FACTOR_BLEND (1u << 19)
#define LEGACY_SURFACE_FLAG_VERTEX_COLOR_BAKED_LIGHTING (1u << 20)

#define RASTER_HOST_PARTICLES_FLAG_ADDITIVE 0x10000u
#define RASTER_HOST_PARTICLES_FLAG_TEXTURE_LINEAR 0x20000u
#define RASTER_HOST_PARTICLES_FLAG_INVERT_ALPHA 0x40000u
#define RASTER_HOST_PARTICLES_FLAG_IGNORE_ALPHA 0x80000u
#define RASTER_HOST_PARTICLES_FLAG_CLIP_PLANE 0x100000u
#define RASTER_HOST_PARTICLES_FLAG_RENDER_RESOLUTION 0x200000u

struct RasterHostParticleVertex {
  vec4 position;
  vec2 texcoord;
  // The game packs vertex colors as 0xAARRGGBB.
  uint color;
  uint padding;
};

struct RasterHostParticleArgs {
  // xyz is the camera position. A nonzero w indicates valid froxel lighting.
  vec4 cameraPosition;
  // The output size occupies xy and the render size occupies zw.
  uvec4 resolution;
  vec2 jitter;
  // The fade spans this fraction of the depth of the surface behind the particle.
  float softness;
  uint padding;
};

struct RasterTaggedParticleDrawArgs {
  uint objectPickingValue;
  uint flags;
  float metallic;
  uint tFactor;
  vec4 clipPlane;
  // Legacy surface flags follow the packed color and alpha operations.
  uint textureOps;
  // The low byte holds AlphaTestType and the next byte holds the reference value.
  uint alphaTest;
  float fadeCoverage;
  float emissiveIntensity;
};

#define RASTER_TAGGED_PARTICLES_STRIP (1 << 0)
#define RASTER_TAGGED_PARTICLES_FAN (1 << 1)
#define RASTER_TAGGED_PARTICLES_INDEX16 (1 << 2)
#define RASTER_TAGGED_PARTICLES_INDEX32 (1 << 3)
#define RASTER_TAGGED_PARTICLES_COLOR (1 << 4)
#define RASTER_TAGGED_PARTICLES_HALF_TEXCOORD (1 << 5)

// The gather reads vertex offsets and strides in 32-bit words and the index offset in elements.
struct RasterTaggedParticleGatherArgs {
  vec4 objectToWorld[3];
  // The gather multiplies these rows by (u, v, 1, 1) to match the path tracer.
  vec4 textureTransform[2];
  uint positionOffset;
  uint positionStride;
  uint texcoordOffset;
  uint texcoordStride;
  uint colorOffset;
  uint colorStride;
  uint indexOffset;
  uint flags;
  uint cornerCount;
  uint vertexCount;
  uint padding0;
  uint padding1;
};

// Eight vertices align each storage buffer slice to 256 bytes.
#define RASTER_TAGGED_PARTICLES_VERTEX_ALIGNMENT 8

#define RASTER_PARTICLES_BINDING_COMPACTED_PIXEL_INDICES 41
#define RASTER_PARTICLES_BINDING_TILE_ACTIVE_COUNTS 42
#define RASTER_PARTICLES_BINDING_RADIANCE_Y 45
#define RASTER_PARTICLES_BINDING_RADIANCE_CO_CG 46
#define RASTER_PARTICLES_BINDING_LINEAR_VIEW_Z 47
#define RASTER_PARTICLES_BINDING_SHARED_FLAGS 48
#define RASTER_PARTICLES_BINDING_PSR_FIRST_HIT_DISTANCE 50
#define RASTER_PARTICLES_BINDING_HOST_ARGS 51
#define RASTER_PARTICLES_BINDING_HOST_VERTICES 52
#define RASTER_PARTICLES_BINDING_HOST_TEXTURE 55
#define RASTER_PARTICLES_BINDING_PRIMARY_SURFACE_FLAGS 56
#define RASTER_PARTICLES_BINDING_GATHER_POSITIONS 57
#define RASTER_PARTICLES_BINDING_GATHER_TEXCOORDS 58
#define RASTER_PARTICLES_BINDING_GATHER_COLORS 59
#define RASTER_PARTICLES_BINDING_GATHER_INDICES 60
#define RASTER_PARTICLES_BINDING_GATHER_OUTPUT 61

#if RASTER_PARTICLES_BINDING_COMPACTED_PIXEL_INDICES <= COMMON_MAX_BINDING
#error "Increase the base index of raster particle bindings to avoid overlap with common bindings!"
#endif
