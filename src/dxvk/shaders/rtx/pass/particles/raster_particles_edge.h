#pragma once

#ifdef __cplusplus
#define RASTER_PARTICLES_INLINE inline
#else
#define RASTER_PARTICLES_INLINE
#endif

// The upscaler sharpens silhouettes relative to bilinear depth samples.
static const float kRasterParticleEdgeSharpness = 2.0f;

// Map an unjittered output sample to the jittered depth buffer. Render pixel centers lie at integers.
RASTER_PARTICLES_INLINE float rasterParticleRenderCoordinate(float outputCoordinate, float outputSize, float renderSize,
                                                             float jitter)
{
  return outputCoordinate * renderSize / outputSize - 0.5f + jitter;
}

// Narrow the visibility ramp around its midpoint to avoid a halo along upscaled edges.
// Equal taps preserve the soft fade inside a surface.
RASTER_PARTICLES_INLINE float rasterParticleSharpenEdge(float visible, float lowest, float highest)
{
  const float range = highest - lowest;
  if (!(range > 0.0f))
  {
    return visible;
  }
  float t = ((visible - lowest) / range - 0.5f) * kRasterParticleEdgeSharpness + 0.5f;
  t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
  return lowest + range * t;
}

// A tagged particle fades over a fraction of the distance to the surface behind it.
RASTER_PARTICLES_INLINE float rasterTaggedParticleVisibility(float surfaceDepth, float particleDepth, float softness)
{
  const float gap = surfaceDepth - particleDepth;
  if (!(gap > 0.0f))
  {
    return 0.0f;
  }
  const float range = surfaceDepth * softness;
  return gap < range ? gap / range : 1.0f;
}

#undef RASTER_PARTICLES_INLINE
