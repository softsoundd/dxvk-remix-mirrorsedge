// Game sprites and trails retain their captured vertex colours and material fades.

#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/particles/raster_particles_draw.h"
#include "rtx/pass/particles/raster_particles_visibility.slangh"
#include "rtx/utility/common.slangh"
#include "rtx/utility/noise.slangh"
#include "rtx/utility/brdf.slangh"
#include "rtx/utility/froxel.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/concept/surface_material/opaque_surface_material_blending.slangh"

#define VOLUME_LIGHTING_NO_JITTER
#include "rtx/algorithm/volume_lighting.slangh"

layout(binding = RASTER_PARTICLES_BINDING_HOST_ARGS)
ConstantBuffer<RasterHostParticleArgs> hostArgs;

layout(binding = RASTER_PARTICLES_BINDING_HOST_TEXTURE)
Sampler2D<float4> HostTexture;

layout(binding = RASTER_PARTICLES_BINDING_RADIANCE_Y)
Sampler3D<float4> FilteredAccumulatedRadianceY;

layout(binding = RASTER_PARTICLES_BINDING_RADIANCE_CO_CG)
Sampler3D<float2> FilteredAccumulatedRadianceCoCg;

// Apply the same texture arguments and operations as opaqueSurfaceMaterialApplyTextureStageOps.
vec4 rasterParticleAlbedo(vec4 texel, vec4 vertex)
{
  const uint ops = hostDraw.textureOps;
  const vec4 factor = unorm4x8ToFloat4x32(hostDraw.tFactor).bgra;
  if ((ops & LEGACY_SURFACE_FLAG_VERTEX_COLOR_BAKED_LIGHTING) != 0)
  {
    vertex.rgb = max(vertex.rgb, vec3(1.0f / 255.0f));
    vertex.rgb /= max(vertex.r, max(vertex.g, vertex.b));
    vertex.rgb = mix(vec3(1.0f), vertex.rgb, float(cb.vertexColorStrength));
  }

  vec3 color1;
  vec3 color2;
  chooseTextureArgument(color1, ops & 3u, texel.rgb, vertex.rgb, factor.rgb, vec3(1.0f));
  chooseTextureArgument(color2, (ops >> 2) & 3u, texel.rgb, vertex.rgb, factor.rgb, vec3(1.0f));
  chooseTextureOperationColor(texel.rgb, uint8_t((ops >> 4) & 7u), color1, color2);
  if ((ops & LEGACY_SURFACE_FLAG_TEXTURE_FACTOR_BLEND) != 0)
  {
    texel.rgb *= factor.rgb;
  }

  float alpha1;
  float alpha2;
  chooseTextureArgument(alpha1, (ops >> 7) & 3u, texel.a, vertex.a, factor.a, texel.a);
  chooseTextureArgument(alpha2, (ops >> 9) & 3u, texel.a, vertex.a, factor.a, 1.0f);
  chooseTextureOperationAlpha(texel.a, uint8_t((ops >> 11) & 7u), alpha1, alpha2);
  return texel;
}

[shader("fragment")]
float4 main(RasterTaggedParticleVertexOutput input) : SV_Target
{
  vec4 albedo = rasterParticleAlbedo(HostTexture.Sample(input.texcoord), input.color);
  const float reference = float((hostDraw.alphaTest >> 8) & 0xffu) * (1.0f / 255.0f);
  if (!alphaTestPasses(hostDraw.alphaTest & 0xffu, albedo.a, reference) ||
      ((hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_CLIP_PLANE) != 0 && dot(hostDraw.clipPlane, vec4(input.world, 1.0f)) < 0.0f))
  {
    discard;
  }

  if ((hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_IGNORE_ALPHA) != 0)
  {
    albedo.a = 1.0f;
  }
  else if ((hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_INVERT_ALPHA) != 0)
  {
    albedo.a = 1.0f - albedo.a;
  }

  const bool additive = (hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_ADDITIVE) != 0;
  float alpha = saturate(albedo.a * hostDraw.fadeCoverage);
  if (alpha <= 0.0f || (cb.wboitEnabled && !additive && alpha <= cb.unorderedResolveSkipOpacityThreshold))
  {
    discard;
  }

  // A large sprite can be in front of a mirror even when all its corners are farther away.
  const vec3 toParticle = input.world - hostArgs.cameraPosition.xyz;
  const float viewDistance = length(toParticle);
  if ((hostDraw.flags & RASTER_HOST_PARTICLES_FLAG_RENDER_RESOLUTION) != 0)
  {
    // The sprite and the G-buffer share a jittered sample position.
    alpha *= rasterParticleTapVisibility(ivec2(input.position.xy), abs(input.viewZ), viewDistance, hostArgs.softness);
  }
  else
  {
    alpha *= rasterParticleSceneVisibility(input.position.xy, abs(input.viewZ), viewDistance, hostArgs.softness,
      hostArgs.resolution, hostArgs.jitter);
  }
  if (alpha <= 0.0f)
  {
    discard;
  }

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
