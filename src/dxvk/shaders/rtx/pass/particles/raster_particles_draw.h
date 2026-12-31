#pragma once

#include "rtx/pass/particles/raster_particles_common.h"

layout(push_constant)
ConstantBuffer<RasterTaggedParticleDrawArgs> hostDraw;

struct RasterTaggedParticleVertexOutput
{
  float4 position : SV_Position;
  float4 color : COLOR;
  float2 texcoord : TEXCOORD0;
  float3 world : TEXCOORD1;
  // Keep Z signed until after clipping and interpolation.
  float viewZ : TEXCOORD2;
};
