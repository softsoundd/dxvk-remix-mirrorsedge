/*
* Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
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

//!variant restir_pt_initial.comp
//!variant restir_pt_initial_wboit.comp
//!>       UNORDERED_RESOLVE_WBOIT
//!variant restir_pt_initial_raygen.rgen
//!>       RAY_PIPELINE
//!>       RT_TRACE_RAY
//!variant restir_pt_initial_raygen_ser.rgen
//!>       RAY_PIPELINE
//!>       RT_TRACE_RAY
//!>       RT_SHADER_EXECUTION_REORDERING
//!variant restir_pt_initial_miss.rmiss
//!>       RAY_PIPELINE
//!>       RESTIR_PT_MISS
//!variant restir_pt_initial_miss_wboit.rmiss
//!>       RAY_PIPELINE
//!>       RESTIR_PT_MISS
//!>       UNORDERED_RESOLVE_WBOIT
//!variant restir_pt_initial_hit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!variant restir_pt_initial_hit_wboit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       UNORDERED_RESOLVE_WBOIT

//!variant restir_pt_initial_hit_pom.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       OPAQUE_MATERIAL_USE_POM=1
//!variant restir_pt_initial_hit_pom_wboit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       OPAQUE_MATERIAL_USE_POM=1
//!>       UNORDERED_RESOLVE_WBOIT
//!variant restir_pt_initial_hit_standard_wboit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       UNORDERED_RESOLVE_WBOIT
//!>       SURFACE_MATERIAL_RESOLVE_TYPE_ACTIVE_MASK=SURFACE_MATERIAL_RESOLVE_TYPE_OPAQUE_TRANSLUCENT
//!>       INDIRECT_STANDARD_SURFACES

//!variant restir_pt_initial_hit_cached_wboit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       UNORDERED_RESOLVE_WBOIT
//!>       SURFACE_MATERIAL_RESOLVE_TYPE_ACTIVE_MASK=SURFACE_MATERIAL_RESOLVE_TYPE_OPAQUE_TRANSLUCENT
//!>       INDIRECT_STANDARD_SURFACES
//!>       RESTIR_PT_CACHED_INITIAL

//!variant restir_pt_reuse.comp
//!>       RESTIR_PT_REPLAY
//!variant restir_pt_reuse_wboit.comp
//!>       RESTIR_PT_REPLAY
//!>       UNORDERED_RESOLVE_WBOIT
//!variant restir_pt_reuse_raygen.rgen
//!>       RAY_PIPELINE
//!>       RT_TRACE_RAY
//!>       RESTIR_PT_REPLAY
//!variant restir_pt_reuse_raygen_ser.rgen
//!>       RAY_PIPELINE
//!>       RT_TRACE_RAY
//!>       RT_SHADER_EXECUTION_REORDERING
//!>       RESTIR_PT_REPLAY
//!variant restir_pt_reuse_miss.rmiss
//!>       RAY_PIPELINE
//!>       RESTIR_PT_MISS
//!>       RESTIR_PT_REPLAY
//!variant restir_pt_reuse_miss_wboit.rmiss
//!>       RAY_PIPELINE
//!>       RESTIR_PT_MISS
//!>       RESTIR_PT_REPLAY
//!>       UNORDERED_RESOLVE_WBOIT
//!variant restir_pt_reuse_hit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       RESTIR_PT_REPLAY
//!variant restir_pt_reuse_hit_wboit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       RESTIR_PT_REPLAY
//!>       UNORDERED_RESOLVE_WBOIT
//!variant restir_pt_reuse_hit_pom.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       RESTIR_PT_REPLAY
//!>       OPAQUE_MATERIAL_USE_POM=1
//!variant restir_pt_reuse_hit_pom_wboit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       RESTIR_PT_REPLAY
//!>       OPAQUE_MATERIAL_USE_POM=1
//!>       UNORDERED_RESOLVE_WBOIT
//!variant restir_pt_reuse_hit_standard_wboit.rchit
//!>       RAY_PIPELINE
//!>       RESTIR_PT_HIT
//!>       RESTIR_PT_REPLAY
//!>       UNORDERED_RESOLVE_WBOIT
//!>       SURFACE_MATERIAL_RESOLVE_TYPE_ACTIVE_MASK=SURFACE_MATERIAL_RESOLVE_TYPE_OPAQUE_TRANSLUCENT
//!>       INDIRECT_STANDARD_SURFACES

//!end-variants

#define INTEGRATE_INDIRECT
// Match the regular Trace Ray variants. Use the physical atmosphere on a
// miss and keep the displacement test for the outgoing primary ray. For
// secondary surfaces, the hit shader follows enableIndirectHit separately.
#ifndef RESTIR_PT_HIT
#define ATMOSPHERE_AVAILABLE
#endif
#if !defined(RESTIR_PT_MISS) && !defined(RESTIR_PT_HIT)
#define OPAQUE_MATERIAL_USE_POM 1
#endif
#define ENABLE_RESTIR_PT 1
#define NEE_CACHE_ENABLE 1
#define RAB_HAS_PREVIOUS_GBUFFER 1
#define RAB_HAS_RTXDI_RESERVOIRS 1
#define RESOLVE_OPACITY_LIGHTING_APPROXIMATION 1
#define RESOLVER_USE_VOLUMETRIC_ATTENUATION 1

#include "rtx/pass/common_binding_indices.h"
#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/integrate/integrate_indirect_bindings.slangh"
#include "rtx/algorithm/integrator_indirect.slangh"

#if defined(RESTIR_PT_MISS) || defined(RESTIR_PT_HIT)
// Trace Ray passes the same path state through material resolution as the
// inline query. Each vertex offers its light endpoints to the same reservoir.
#ifdef RESTIR_PT_MISS
[shader("miss")]
void main(inout PathState rayPayload : SV_RayPayload)
{
  RAY_HIT_INFO_CREATE_TRACE_RAY_MISS(rayHitInfo);
#else
[shader("closesthit")]
void main(inout PathState rayPayload : SV_RayPayload, in float2 barycentricCoordinates : SV_IntersectionAttributes)
{
  RAY_HIT_INFO_CREATE_TRACE_RAY_HIT(rayHitInfo);
#endif
  // TraceRay does not carry private variables across shader invocations.
  ptDissolveRng = createRNG(rayPayload.samplePixel, rayPayload.sampleFrame, 1033);
  IndirectPathTextures textures;
  textures.PrimaryWorldPositionWorldTriangleNormal = PrimaryWorldPositionWorldTriangleNormal;
  textures.IndirectRadianceHitDistance = IndirectRadianceHitDistance;
  integratePathVertex(textures, rayHitInfo, rayPayload);
}
#else
#include "rtx/algorithm/indirect_first_bounce.slangh"
#include "rtx/pass/restir_pt/bridge.slangh"

#ifdef RESTIR_PT_REPLAY
#include "rtx/pass/restir_pt/reuse.slangh"
#else
#include "rtx/pass/integrate/integrate_indirect.slangh"
#endif

#ifdef RT_TRACE_RAY
[shader("raygeneration")]
void main()
{
  const uint2 pixel = DispatchRaysIndex().xy;
#ifdef RESTIR_PT_REPLAY
  const uint2 local = pixel % RESTIR_PT_GROUP_SIZE;
  ptReuse(pixel, local.y * RESTIR_PT_GROUP_SIZE + local.x, pixel / RESTIR_PT_GROUP_SIZE);
#else
  integrate_indirect_pass(pixel);
#endif
}
#else
[shader("compute")]
[numthreads(RESTIR_PT_GROUP_SIZE, RESTIR_PT_GROUP_SIZE, 1)]
void main(uint2 pixel : SV_DispatchThreadID, uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
#ifdef RESTIR_PT_REPLAY
  ptReuse(pixel, lane, group.xy);
#else
  integrate_indirect_pass(pixel);
#endif
}
#endif
#endif
