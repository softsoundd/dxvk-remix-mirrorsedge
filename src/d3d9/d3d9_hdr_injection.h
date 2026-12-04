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
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#pragma once

#include <cstddef>
#include <cstdint>

// The RenoDX Mirror's Edge shaders' shared.h declares the settings block and its register layout.
#include "shaders/renodx/games/mirrorsedge/shared.h"

// Builds the settings the Mirror's Edge replacement shaders read, kept free of runtime state so unit tests can check it.
// See documentation/Hdr.md, "Injected settings".
namespace dxvk::hdr {

  // The replacement shaders read float4 shader_injection[13] : register(c50).
  constexpr uint32_t kInjectionFirstRegister = 50;
  constexpr uint32_t kInjectionRegisterCount = 13;

  static_assert(sizeof(ShaderInjectData) == kInjectionRegisterCount * 4 * sizeof(float),
                "The replacement shaders read 13 float4 registers.");
  static_assert(offsetof(ShaderInjectData, render_to_texture) == (7 * 4 + 3) * sizeof(float),
                "The replacement shaders read render_to_texture from shader_injection[7][3].");

  // These are the values of render_to_texture, which the device sets per draw. A texture is one the game samples,
  // such as a scene capture, which the gamma correction replacement writes as the game's shader does.
  // In a float texture, it also extends the highlights, with the main view's exposure bound to kCaptureExposureSampler,
  // and can paint what it extends and what it keeps for diagnosis.
  constexpr float kRenderToBackBuffer = 0.0f;
  constexpr float kRenderToTexture = 1.0f;
  constexpr float kRenderToFloatTexture = 2.0f;
  constexpr float kRenderToFloatTexturePainted = 3.0f;

  // The tone mapper samples the main view's exposure from s3, and the gamma correction replacement from s15.
  constexpr uint32_t kToneMapExposureSampler = 3;
  constexpr uint32_t kCaptureExposureSampler = 15;
  // The gamma correction pass reads InverseGamma from c3, as shipped and in its replacement.
  constexpr uint32_t kGammaCorrectionInverseGammaRegister = 3;

  // Names the replacements the device treats specially.
  enum class ReplacementRole : uint8_t {
    Other,
    ToneMap,
    GammaCorrection,
  };

  // These repeat the values of the RenoDX renodx::draw and renodx::color::convert constants that the block uses.
  namespace renodx {
    constexpr float kGammaCorrectionNone = 0.0f;
    constexpr float kGammaCorrection22 = 1.0f;
    constexpr float kEncodingPq = 4.0f;
    constexpr float kEncodingScRgb = 5.0f;
    constexpr float kColorSpaceBt709 = 0.0f;
    constexpr float kColorSpaceBt2020 = 1.0f;
  }

  enum class MirrorsEdgeToneMapType : uint32_t {
    Sdr = 0,
    RenoDrt = 3,
  };

  // Lists the models the shaders choose between, numbered as the RTX options carry them.
  enum class MirrorsEdgeModel : int {
    Auto = 0,
    Vanilla = 1,
    FaithfulLuma = 2,
  };

  struct MirrorsEdgeInjectionInputs {
    // Set when the swap chain is HDR. Without it, the shaders reproduce the SDR picture.
    bool hdrOutput = false;
    bool pqEncoding = false;
    // Shows the SDR picture inside the HDR output, for comparison.
    bool sdrReference = false;
    bool faithfulLumaDetected = false;
    MirrorsEdgeModel look = MirrorsEdgeModel::FaithfulLuma;
    MirrorsEdgeModel exposure = MirrorsEdgeModel::FaithfulLuma;
    MirrorsEdgeModel bloom = MirrorsEdgeModel::FaithfulLuma;
    float peakNits = 1000.0f;
    float gameNits = 203.0f;
    float uiNits = 203.0f;
  };

  // Returns the settings of the faithful presentation. Only the calibration and the diagnostic overrides vary.
  // Every other value is fixed at the one that reproduces the shipped picture below display white.
  inline ShaderInjectData buildMirrorsEdgeInjection(const MirrorsEdgeInjectionInputs& in) {
    const bool hdr = in.hdrOutput && !in.sdrReference;

    ShaderInjectData data = { };

    // The SDR fallback leaves the game's encoding alone, so it matches an SDR launch.
    // HDR shows the picture as the PC SDR displays the game was made for showed it.
    data.gamma_correction = in.hdrOutput ? renodx::kGammaCorrection22 : renodx::kGammaCorrectionNone;
    data.swap_chain_encoding = in.pqEncoding ? renodx::kEncodingPq : renodx::kEncodingScRgb;
    data.swap_chain_encoding_color_space = in.pqEncoding ? renodx::kColorSpaceBt2020 : renodx::kColorSpaceBt709;

    // Fake wide colour gamut stays off. The other three are RenoDX's defaults, unused while it is off.
    data.fakewcgcorrect_gamma = 0.0f;
    data.fakewcgcorrect_chroma = 0.0f;
    data.fakewcgcorrect_luma = 0.8f;
    data.fakewcgcorrect_sat = 1.005f;

    // In SDR the UI and the scene share one white, which keeps the intermediate's scaling at 1.
    data.peak_white_nits = in.peakNits;
    data.diffuse_white_nits = in.gameNits;
    data.graphics_white_nits = in.hdrOutput ? in.uiNits : in.gameNits;
    // Only the HDR Luminance tone mapper reads it, so it keeps RenoDX's default.
    data.expected_white_nits = 4000.0f;

    data.tone_map_type = float(uint32_t(hdr ? MirrorsEdgeToneMapType::RenoDrt : MirrorsEdgeToneMapType::Sdr));

    // The SDR fallback follows the installed shaders, as an SDR launch does.
    data.tone_map_look = float(int(in.hdrOutput ? in.look : MirrorsEdgeModel::Auto));
    data.exposure_model = float(int(in.hdrOutput ? in.exposure : MirrorsEdgeModel::Auto));
    data.bloom_model = float(int(in.hdrOutput ? in.bloom : MirrorsEdgeModel::Auto));
    data.faithful_luma_detected = in.faithfulLumaDetected ? 1.0f : 0.0f;

    // The vanilla grade and curves at full strength, with no highlight saturation restore (1 is off).
    data.vcg_exposure = 1.0f;
    data.vcg_colornwc = 1.0f;
    data.vcg_other = 1.0f;
    data.vcg_lut = 1.0f;

    // The HDR Luminance tone mapper's grade and blowout, unused by RenoDRT. RenoDX's defaults.
    data.cg_middle = 1.0f;
    data.cg_contrast = 1.0f;
    data.cg_highlights = 1.0f;
    data.cg_shadows = 1.0f;
    data.pblow_chue = 0.76f;
    data.pblow_csat = 0.72f;
    data.pblow_start = 0.8f;
    data.pblow_max = 1.25f;
    data.pblow_satboost = 1.0f;
    data.pblow_guaranteed = 0.5f;

    // RenoDRT at its neutral grade, with the game's grading at full strength.
    data.tone_map_exposure = 1.0f;
    data.tone_map_highlights = 1.0f;
    data.tone_map_shadows = 1.0f;
    data.tone_map_contrast = 1.0f;
    data.tone_map_saturation = 1.0f;
    data.tone_map_highlight_saturation = 1.0f;
    data.tone_map_blowout = 0.0f;
    data.tone_map_flare = 0.0f;
    data.color_grade_strength = 1.0f;

    // The vanilla look reproduces the shipped per-channel clip's desaturation and hue shift in full.
    data.custom_saturation_clip = 1.0f;
    data.custom_hue_clip = 1.0f;
    // The Faithful Luma look keeps the hue the levels were graded through, as its shaders do.
    data.fl_authored_hue = 1.0f;

    // Effects at their shipped strength, without the HDR-only additions.
    data.c_bloom = 1.0f;
    // render_to_texture describes a draw, so the device sets it as it uploads the block.
    data.render_to_texture = kRenderToBackBuffer;
    data.c_speedlines = 1.0f;
    data.c_sky = 1.0f;
    data.c_worldflare = 1.0f;
    data.c_worldflare_addblur = 0.0f;
    data.c_sunglare = 1.0f;
    data.c_sunsize = 0.0f;
    data.c_sunlens = 1.0f;
    // Movie white was game white in the original.
    data.c_mov = in.gameNits;

    return data;
  }

}
