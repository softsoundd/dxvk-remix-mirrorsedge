/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#pragma once

#include "rtx/utility/shader_types.h"

// Sets which way the roller waves of glass panels run (rtx.glassPanels.rollerWaveAxis).
enum class GlassPanelRollerWaveAxis : uint32_t {
  // The crests run horizontally, so the glass rises and falls along the pane's most vertical axis.
  Horizontal = 0,
  // The crests run vertically.
  Vertical = 1,
};

// Holds what the ray tracing shaders need to distort glass panels (rtx.glassPanelTextures). See glass_panel.slangh.
// Lengths are in world units and slopes in radians. The distortions are scaled by rtx.glassPanels.strength.
struct GlassPanelArgs {
  uint enable;
  // Is the perceptual roughness at and above which a material is not glass.
  float roughnessThreshold;
  // Is how far the middle of a pane bows in or out.
  float pillowDepth;
  // Is the share of the panes that bow outwards.
  float pillowOutwardFraction;

  // Is the steepest a pane leans in its frame.
  float paneTilt;
  float rollerWaveAmplitude;
  float rollerWaveLength;
  GlassPanelRollerWaveAxis rollerWaveAxis;

  // Is the steepest slope of the waviness.
  float waviness;
  float wavinessScale;
  // Scales the diffuse layer approximation that lights the interior behind a glass panel under its PSR reflection.
  float interiorBrightness;
  uint pad0;
};

#ifdef __cplusplus
// Packed into the ray tracing constant buffer (see raytrace_args.h), so it must stay aligned.
static_assert((sizeof(GlassPanelArgs) & 15) == 0);
#endif
