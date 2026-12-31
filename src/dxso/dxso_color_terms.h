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

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace dxvk {

  /**
   * \brief Colour-term analysis of a pixel shader
   *
   * Follows every tracked source (a sampler's samples, a constant register, a `def`
   * literal component) through the arithmetic to the colour output and records, per
   * additive term that reaches it, which classes of lighting factor the term was
   * multiplied by on the way. See documentation/UE3Compatibility.md, "UE3 lightmaps are
   * bypassed" / "Identity", for how the classification is used.
   */

  // Multiplicative factor classes a colour term can carry.
  enum DxsoColorTermFactor : uint8_t {
    DxsoColorTermFactor_Lightmap         = 1u << 0,
    DxsoColorTermFactor_Ambient          = 1u << 1,
    // multiplied by a vector read of a TEXCOORD interpolant that is neither a texture
    // coordinate nor normalised (vertex lightmap coefficients)
    DxsoColorTermFactor_Interpolant      = 1u << 2,
    // multiplied by a value derived from normalising such an interpolant (camera / sky vector)
    DxsoColorTermFactor_View             = 1u << 3,
    // multiplied by a view-derived vector's dot product with UE3's LightMapBasis literals:
    // the directional lightmap specular transfer coefficient
    DxsoColorTermFactor_SpecularTransfer = 1u << 4,
    // A simple lightmap and the optional sky term can share a shader with no ambient RGB.
    DxsoColorTermFactor_Sky              = 1u << 5,
  };

  // Bit `s` set: at least one term with factor signature `s` (a DxsoColorTermFactor mask)
  // reaches the colour output.
  using DxsoColorTermSet = uint64_t;
  constexpr uint32_t kDxsoColorTermSignatureCount = std::numeric_limits<DxsoColorTermSet>::digits;
  constexpr uint8_t kDxsoLightmapFactors = DxsoColorTermFactor_Lightmap | DxsoColorTermFactor_Interpolant;
  constexpr uint8_t kDxsoLightingFactors = kDxsoLightmapFactors | DxsoColorTermFactor_Ambient | DxsoColorTermFactor_Sky;

  // All signatures with at least one of the requested factors.
  constexpr DxsoColorTermSet dxsoColorTermsWithFactor(uint8_t factors) {
    DxsoColorTermSet mask = 0;
    for (uint32_t s = 0; s < kDxsoColorTermSignatureCount; s++) {
      if (s & factors) {
        mask |= DxsoColorTermSet{1} << s;
      }
    }
    return mask;
  }

  // Which outputs a source's value reaches at all, colour terms aside.
  enum DxsoColorTermReach : uint8_t {
    DxsoColorTermReach_Color      = 1u << 0,   // oC0.rgb
    DxsoColorTermReach_Opacity    = 1u << 1,   // oC0.a or texkill
    DxsoColorTermReach_Coordinate = 1u << 2,   // a texture coordinate
  };

  constexpr uint32_t kDxsoColorTermMaxSamplers  = 16;
  constexpr uint32_t kDxsoColorTermMaxConstRegs = 256;

  // The two shader analyses and the bake vertex shader share this numbering.
  // A ps_2_x t# register uses the upper half of the mask. A v# register uses the lower half.
  constexpr uint32_t getDxsoColorInputBit(uint32_t reg, bool textureRegister) {
    constexpr uint32_t kRegisterCount = 16;
    return reg < kRegisterCount ? 1u << (reg + (textureRegister ? kRegisterCount : 0u)) : 0u;
  }

  struct DxsoColorTermInputs {
    // samplers whose samples are a lightmap factor
    uint32_t                                 lightmapSamplerMask = 0;
    // AmbientColorAndSkyFactor packs the ambient colour in RGB and the sky weight in W.
    std::bitset<kDxsoColorTermMaxConstRegs>  ambientAndSkyFactorRegs;
    std::bitset<kDxsoColorTermMaxConstRegs>  skyColorRegs;
    // the sources whose colour terms and reach are reported
    uint32_t                                 trackedSamplerMask = 0;
    std::bitset<kDxsoColorTermMaxConstRegs>  trackedConstRegs;
    bool                                     trackLiterals = false;

    // Returns whether the lower-case CTAB name identifies a UE3 lighting constant.
    bool setUe3LightingConstant(std::string_view name, uint32_t first, uint32_t count);
  };

  struct DxsoColorTermLiteral {
    uint32_t         bits;   // float32 bit pattern of the literal component
    DxsoColorTermSet terms;
  };

  // What a sampler's texture coordinate went through on its way from the interpolant, per lane.
  enum DxsoCoordExpr : uint8_t {
    // any arithmetic at all (the coordinate is not a plain interpolant read)
    DxsoCoordExpr_Arith         = 1u << 0,
    // an additive term that is not itself coordinate data (add/sub/mad/dp2add against a
    // constant, literal or derived value)
    DxsoCoordExpr_Offset        = 1u << 1,
    // frc or sincos: a wrapping or periodic coordinate
    DxsoCoordExpr_Wrap          = 1u << 2,
    // an additive term that is neither a literal, a constant register nor an interpolant - a
    // sampled or otherwise derived value, which the UV resolver cannot express
    DxsoCoordExpr_UnknownOffset = 1u << 3,
  };

  struct DxsoColorTermResult {
    // False when the bytecode is not a ps_2_0+ pixel shader or could not be decoded.
    bool analyzed = false;
    // Only the RGB lanes of AmbientColorAndSkyFactor indicate an ambient diffuse path.
    bool hasAmbientTerm = false;
    bool hasLightmapTerm = false;
    std::array<DxsoColorTermSet, kDxsoColorTermMaxSamplers>  samplerTerms = {};
    std::array<DxsoColorTermSet, kDxsoColorTermMaxConstRegs> constTerms = {};
    std::array<uint8_t, kDxsoColorTermMaxSamplers>           samplerReach = {};
    std::array<uint8_t, kDxsoColorTermMaxConstRegs>          constReach = {};
    // Distinct literal component values read by the shader, in first-read order.
    std::vector<DxsoColorTermLiteral> literals;
    // Holds the interpolants read as a DxsoColorTermFactor_Interpolant (vertex lightmap) factor.
    // Bits 0..15 are v# registers and bits 16..31 are ps_2_x t# registers.
    uint32_t interpolantFactorInputs = 0;
    // Holds the v# lanes (bit 4 * register + lane) that reach oC0.rgb by arithmetic rather than
    // only as a texture coordinate. A normalised vector is not counted.
    uint64_t colorInterpolantLanes = 0;
    // Per sampler, tracked or not, over the coordinate lanes it reads across all its samples:
    // every non-literal constant register the coordinate is built from (transitively, through
    // temporaries, dot products, matrix rows and dependent reads), the DxsoCoordExpr bits, and
    // the sample count. Lane-precise, so math the compiler packed into the other lanes of the
    // coordinate's register is not attributed to it.
    std::array<std::bitset<kDxsoColorTermMaxConstRegs>, kDxsoColorTermMaxSamplers> samplerCoordConstRegs = {};
    std::array<uint8_t, kDxsoColorTermMaxSamplers>  samplerCoordExpr = {};
    std::array<uint16_t, kDxsoColorTermMaxSamplers> samplerSampleCount = {};

    // These hold, for each tracked sampler and constant register, the samplers whose coordinates it reaches.
    // A dependent read's result is a fresh value, so the sources of its coordinate do not steer what it steers.
    std::array<uint16_t, kDxsoColorTermMaxSamplers>  samplerCoordTargets = {};
    std::array<uint16_t, kDxsoColorTermMaxConstRegs> constCoordTargets = {};
  };

  DxsoColorTermResult analyzeDxsoColorTerms(
    const uint32_t*             tokens,
    size_t                      tokenCount,
    const DxsoColorTermInputs&  inputs);

  // Every term carries the specular transfer coefficient and a lightmap, lighting constant
  // or vertex lightmap: UE3's `LightMap * SpecularTransferCoefficients * SpecularColor`,
  // which only the directional-lightmap compile emits. A Fresnel-weighted diffuse blend is
  // view-dependent too but never passes through the basis transfer, and stays colour.
  bool isDxsoColorTermSetSpecularOnly(DxsoColorTermSet set);

  // The input contributes only to lighting that UE3 can compile out, leaving diffuse intact.
  bool isDxsoColorTermSetTransferOnly(DxsoColorTermSet set, const DxsoColorTermResult& shader);

  // Some term reaches the output without any lighting factor at all.
  bool dxsoColorTermSetHasUnlitTerm(DxsoColorTermSet set);

  enum class DxsoColorTermRole : uint8_t {
    // reaches no output at all as a value (normal maps consumed by the lighting transfer)
    Unused = 0,
    // reaches the colour output on a path every lightmap-policy compile has
    Color,
    // reaches only the opacity output (alpha, clip) - policy independent, but not colour
    Opacity,
    // reaches only a texture coordinate - a UV transform, policy independent
    Coordinate,
    // Reaches the colour output only through optional lighting math.
    LightingOnly,
  };

  // Colour terms decide Color versus LightingOnly. Without a policy-stable colour path the
  // opacity / coordinate reach names the role, so a lighting input that also drives a
  // coordinate classifies the same way in the compile that has no lighting path at all.
  DxsoColorTermRole classifyDxsoColorTermSource(DxsoColorTermSet set, uint8_t reach, const DxsoColorTermResult& shader);

}
