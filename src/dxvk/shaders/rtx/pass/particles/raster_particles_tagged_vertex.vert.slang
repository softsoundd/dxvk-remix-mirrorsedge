#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/particles/raster_particles_draw.h"
#include "rtx/utility/packing.slangh"

layout(binding = RASTER_PARTICLES_BINDING_HOST_VERTICES)
StructuredBuffer<RasterHostParticleVertex> HostVertices;

[shader("vertex")]
RasterTaggedParticleVertexOutput main(uint vertexIndex : SV_VertexID)
{
  const RasterHostParticleVertex vertex = HostVertices[hostDraw.firstVertex + vertexIndex];
  const vec4 view = mul(cb.camera.worldToView, vec4(vertex.position.xyz, 1.0f));

  RasterTaggedParticleVertexOutput output;
  // Match the jittered G-buffer only when the upscaler will resolve this draw.
  output.position = (hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_RENDER_RESOLUTION) != 0
    ? mul(cb.camera.viewToProjectionJittered, view)
    : mul(cb.camera.viewToProjection, view);
  output.position.y = -output.position.y;
  output.color = unorm4x8ToFloat4x32(vertex.color).bgra;
  output.texcoord = vertex.texcoord;
  output.world = vertex.position.xyz;
  output.viewZ = view.z;
  return output;
}
