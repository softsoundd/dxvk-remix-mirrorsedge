#include "rtx/pass/particles/raster_particles_sample.slangh"

[shader("fragment")]
uint main(RasterTaggedParticleVertexOutput input) : SV_Target
{
  vec3 toParticle;
  float viewDistance;
  const vec4 albedo = sampleRasterParticle(input, toParticle, viewDistance);
  // Additive sprites can have fully opaque black borders that contribute no light.
  if ((hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_ADDITIVE) != 0 &&
      (hostDraw.emissiveIntensity <= 0.0f || all(albedo.rgb <= 0.0f)))
  {
    discard;
  }
  return hostDraw.objectPickingValue;
}
