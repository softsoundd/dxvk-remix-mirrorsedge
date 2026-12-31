// Gather the game's captured positions, texture coordinates and vertex colours into a triangle list.
// One thread transforms each triangle and rejects all three corners if any position is invalid.

#include "rtx/pass/particles/raster_particles_common.h"

layout(binding = RASTER_PARTICLES_BINDING_GATHER_POSITIONS)
StructuredBuffer<uint> Positions;

layout(binding = RASTER_PARTICLES_BINDING_GATHER_TEXCOORDS)
StructuredBuffer<uint> Texcoords;

layout(binding = RASTER_PARTICLES_BINDING_GATHER_COLORS)
StructuredBuffer<uint> Colors;

layout(binding = RASTER_PARTICLES_BINDING_GATHER_INDICES)
StructuredBuffer<uint> Indices;

layout(binding = RASTER_PARTICLES_BINDING_GATHER_OUTPUT)
RWStructuredBuffer<RasterHostParticleVertex> Corners;

layout(push_constant)
ConstantBuffer<RasterTaggedParticleGatherArgs> gather;

bool isFinite3(vec3 v)
{
  return !any(isnan(v)) && !any(isinf(v));
}

// Non-indexed draws use the vertex number directly.
uint loadIndex(uint place)
{
  if ((gather.flags & RASTER_TAGGED_PARTICLES_INDEX16) != 0)
  {
    const uint index = gather.indexOffset + place;
    return (Indices[index >> 1] >> ((index & 1) * 16)) & 0xffff;
  }
  if ((gather.flags & RASTER_TAGGED_PARTICLES_INDEX32) != 0)
  {
    return Indices[gather.indexOffset + place];
  }
  return place;
}

vec3 loadPosition(uint vertex)
{
  const uint offset = gather.positionOffset + vertex * gather.positionStride;
  const vec4 position = vec4(asfloat(Positions[offset]), asfloat(Positions[offset + 1]), asfloat(Positions[offset + 2]), 1.0f);
  return vec3(dot(gather.objectToWorld[0], position), dot(gather.objectToWorld[1], position), dot(gather.objectToWorld[2], position));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint triangle : SV_DispatchThreadID)
{
  const uint first = triangle * 3;
  if (first >= gather.cornerCount)
  {
    return;
  }

  uint3 places = uint3(first, first + 1, first + 2);
  if ((gather.flags & RASTER_TAGGED_PARTICLES_STRIP) != 0)
  {
    places = uint3(triangle, triangle + 1, triangle + 2);
  }
  else if ((gather.flags & RASTER_TAGGED_PARTICLES_FAN) != 0)
  {
    places = uint3(0, triangle + 1, triangle + 2);
  }

  const uint3 vertices = uint3(loadIndex(places.x), loadIndex(places.y), loadIndex(places.z));
  if (all(vertices < uint3(gather.vertexCount)))
  {
    const vec3 positions[3] = { loadPosition(vertices.x), loadPosition(vertices.y), loadPosition(vertices.z) };
    if (isFinite3(positions[0]) && isFinite3(positions[1]) && isFinite3(positions[2]))
    {
      [unroll]
      for (uint corner = 0; corner < 3; ++corner)
      {
        RasterHostParticleVertex result;
        result.padding = 0;
        const uint vertex = vertices[corner];
        const uint offset = gather.texcoordOffset + vertex * gather.texcoordStride;
        vec4 texcoord = vec4(0.0f, 0.0f, 1.0f, 1.0f);
        if ((gather.flags & RASTER_TAGGED_PARTICLES_HALF_TEXCOORD) != 0)
        {
          texcoord.xy = vec2(f16tof32(Texcoords[offset] & 0xffff), f16tof32(Texcoords[offset] >> 16));
        }
        else
        {
          texcoord.xy = vec2(asfloat(Texcoords[offset]), asfloat(Texcoords[offset + 1]));
        }
        const vec2 transformed = vec2(dot(gather.textureTransform[0], texcoord), dot(gather.textureTransform[1], texcoord));

        result.position = vec4(positions[corner], 0.0f);
        result.texcoord = any(isnan(transformed)) || any(isinf(transformed)) ? vec2(0.0f, 0.0f) : transformed;
        result.color = (gather.flags & RASTER_TAGGED_PARTICLES_COLOR) != 0
          ? Colors[gather.colorOffset + vertex * gather.colorStride]
          : 0xffffffffu;
        Corners[first + corner] = result;
      }
      return;
    }
  }

  // Empty triangles must overwrite all three corners when reusing a buffer.
  const RasterHostParticleVertex empty = {};
  Corners[first] = empty;
  Corners[first + 1] = empty;
  Corners[first + 2] = empty;
}
