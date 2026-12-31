// Game sprites and trails retain their captured vertex colours and material fades.
#include "rtx/pass/particles/raster_particles_sample.slangh"
#include "rtx/utility/noise.slangh"
#include "rtx/utility/brdf.slangh"
#include "rtx/utility/froxel.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/concept/camera/camera.slangh"

#define VOLUME_LIGHTING_NO_JITTER
#include "rtx/algorithm/volume_lighting.slangh"

layout(binding = RASTER_PARTICLES_BINDING_RADIANCE_Y)
Sampler3D<float4> FilteredAccumulatedRadianceY;

layout(binding = RASTER_PARTICLES_BINDING_RADIANCE_CO_CG)
Sampler3D<float2> FilteredAccumulatedRadianceCoCg;

[shader("fragment")]
float4 main(RasterTaggedParticleVertexOutput input) : SV_Target
{
  vec3 toParticle;
  float viewDistance;
  vec4 albedo = sampleRasterParticle(input, toParticle, viewDistance);
  const float alpha = albedo.a;
  const bool additive = (hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_ADDITIVE) != 0;
  if ((hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_TEXTURE_LINEAR) == 0)
  {
    albedo.rgb = gammaToLinear(albedo.rgb);
  }

  const vec3 viewDirection = toParticle / max(viewDistance, 1e-6f);
  vec3 light = vec3(hostDraw.emissiveIntensity);
  if (!additive && hostArgs.cameraPosition.w != 0.0f)
  {
    MinimalSurfaceInteraction hit;
    hit.position = input.world;
    light = evalVolumetricNEE(FilteredAccumulatedRadianceY, FilteredAccumulatedRadianceCoCg,
      cb.volumeArgs, hit, viewDirection, froxelVolumeMain);
    const float metallic = saturate(hostDraw.metallic * cb.opaqueMaterialArgs.metallicScale + cb.opaqueMaterialArgs.metallicBias);
    const vec3 base = saturate(albedo.rgb * cb.opaqueMaterialArgs.albedoScale + cb.opaqueMaterialArgs.albedoBias);
    albedo.rgb = albedoToAdjustedAlbedo(base, metallic, 1.0f);
  }
  const vec3 transmittance = calcVolumetricAttenuation(cb.volumeArgs, none, false, viewDistance,
    hostArgs.cameraPosition.xyz, viewDirection);
  const vec3 radiance = albedo.rgb * max(light, vec3(0.0f)) * transmittance;

  // WBOIT weights premultiplied lighting by opacity and compensates at resolve.
  // Match its single-layer brightness without changing coverage.
  const float gain = cb.wboitEnabled && !additive ? cb.wboitEnergyLossCompensation * alpha : 1.0f;
  return float4(radiance * (alpha * gain), additive ? 0.0f : alpha);
}
