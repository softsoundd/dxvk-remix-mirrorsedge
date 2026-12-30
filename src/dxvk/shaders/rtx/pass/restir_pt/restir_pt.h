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
#pragma once

#include "rtx/utility/shader_types.h"
// Slang uses packing_helpers.h for the integrator's 16-bit packing functions.
#ifdef __cplusplus
#include "rtx/utility/cpu_gpu_compat.h"
#endif

#define RESTIR_PT_GROUP_SIZE 8
#define RESTIR_PT_RESOLVE_SIZE 16

// These slots extend the indirect integrator's bindings.
#define RESTIR_PT_CURRENT                   100
#define RESTIR_PT_HISTORY                   101
#define RESTIR_PT_DUPLICATION               102
#define RESTIR_PT_MOTION                    103
#define RESTIR_PT_SHADING_NORMAL            104
#define RESTIR_PT_ALBEDO                    105
#define RESTIR_PT_BASE_REFLECTIVITY         106
#define RESTIR_PT_ROUGHNESS                 107
#define RESTIR_PT_VIEW_DIRECTION            108
#define RESTIR_PT_POSITION_ERROR            109
#define RESTIR_PT_MATERIAL_DATA_0           110
#define RESTIR_PT_MATERIAL_DATA_1           111
#define RESTIR_PT_SUBSURFACE_PROFILE        112
#define RESTIR_PT_VIRTUAL_MOTION            113
#define RESTIR_PT_DISOCCLUSION_MASK         114

#define RESTIR_PT_SPATIAL_PASS              0x1u
#define RESTIR_PT_MARK_DISOCCLUSIONS        0x2u
#define RESTIR_PT_SEPARATE_LIGHTS           0x4u
#define RESTIR_PT_REFINE_DARK               0x8u
#define RESTIR_PT_INTERLEAVE                0x10u
#define RESTIR_PT_PHASE_SHIFT               5u

struct ReSTIRPTArgs {
  uint reuseFlags;
  uint historyLength;
  uint reduceDuplication;
  float rrDecorrelation;
  uint extraSamples;
  float fireflyThreshold;
};

// All offsets are in pixels. Neither page requires block padding.
struct PackedPTReservoir {
  uvec4 seedAndPath;
  vec4 reconnectPositionDensity;
  vec4 targetWeight;
  uvec4 guides;
};

#ifdef __cplusplus
static_assert(sizeof(ReSTIRPTArgs) == 24);
static_assert(sizeof(PackedPTReservoir) == 64);
#include "rtx/utility/cpu_gpu_compat_undef.h"
#endif
