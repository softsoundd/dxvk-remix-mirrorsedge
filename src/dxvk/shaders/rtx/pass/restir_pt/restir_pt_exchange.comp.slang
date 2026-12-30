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

#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/restir_pt/reservoir.slangh"

layout(push_constant)
ConstantBuffer<ReSTIRPTArgs> ptArgs;
layout(binding = RESTIR_PT_CURRENT)
StructuredBuffer<PackedPTReservoir> PTCurrent;
layout(binding = RESTIR_PT_HISTORY)
RWStructuredBuffer<PackedPTReservoir> PTHistory;

groupshared float ptPartnerMIS[kPTLaneCount];

[shader("compute")]
[numthreads(RESTIR_PT_GROUP_SIZE, RESTIR_PT_GROUP_SIZE, 1)]
void main(uint2 dispatchPixel : SV_DispatchThreadID, uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
  if (ptArgs.reuseFlags & RESTIR_PT_INTERLEAVE)
  {
    ptExpandSpatialTile(dispatchPixel, group.xy, ptArgs.reuseFlags >> RESTIR_PT_PHASE_SHIFT);
  }
  const bool inBounds = all(dispatchPixel < cb.camera.resolution);
  const uint2 pixel = ptTranslate(dispatchPixel, cb.camera.resolution, cb.frameIdx);
  const uint index = ptIndex(pixel);
  PTReservoir shifted = (PTReservoir)0;
  if (inBounds)
  {
    shifted = PTReservoir::unpack(PTHistory[index]);
  }
  // Only the owning lane reads or writes this record. Partners exchange
  // their balance weights via shared memory, including on partial tiles.
  const float donorMIS = inBounds ? asfloat(shifted.normal) : 1.0f;
  ptPartnerMIS[lane] = donorMIS;
  GroupMemoryBarrierWithGroupSync();
  if (inBounds)
  {
    const float centerMIS = ptPartnerMIS[ptPartner(lane, group.xy, cb.frameIdx)];
    const PTReservoir center = PTReservoir::unpack(PTCurrent[index]);
    PTHistory[index] = ptCombine(center, shifted, centerMIS, donorMIS, 1.0f,
      ptRandom(pixel, 129u), true).pack();
  }
}
