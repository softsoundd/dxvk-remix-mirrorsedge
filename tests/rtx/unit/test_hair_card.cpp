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
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>

#include "../../../src/dxvk/rtx_render/rtx_materials.h"

#include "../../../src/lssusd/usd_include_begin.h"
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/stage.h>
#include "../../../src/lssusd/usd_include_end.h"

extern "C" void testHairCard(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

namespace dxvk {
  Logger Logger::s_instance("test_hair_card.log");

  static bool testStrandMaterial() {
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto shader = stage->DefinePrim(pxr::SdfPath("/Shader"), pxr::TfToken("Shader"));
    auto read = [&]() {
      return OpaqueMaterialData::deserialize([](const pxr::UsdPrim&, const pxr::TfToken&) { return TextureRef {}; }, shader);
    };
    shader.CreateAttribute(pxr::TfToken("inputs:anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    auto plain = read();
    const auto amount = shader.CreateAttribute(pxr::TfToken("inputs:strand_anisotropy"), pxr::SdfValueTypeNames->Float);
    amount.Set(0.5f);
    const auto strands = read();
    if (plain.getStrandAnisotropy() != 0.f || strands.getStrandAnisotropy() != 0.5f ||
        strands.getAnisotropyConstant() != 0.25f || strands.getHash() == plain.getHash()) {
      std::cerr << "Strand strength must have its own material key and leave ordinary anisotropy unchanged.\n";
      return false;
    }

    amount.Set(0.f);
    auto disabled = read();
    plain.merge(strands);
    disabled.merge(strands);
    if (plain.getStrandAnisotropy() != 0.5f || disabled.getStrandAnisotropy() != 0.f) {
      std::cerr << "Only an unauthored strand strength should inherit the underlying value.\n";
      return false;
    }
    amount.Set(-1.f);
    const float minimum = read().getStrandAnisotropy();
    amount.Set(1.f);
    if (minimum != 0.f || read().getStrandAnisotropy() != 0.7f) {
      std::cerr << "Strand strength must stay within the representable range.\n";
      return false;
    }
    return true;
  }

  static bool testStrandPacking() {
    // Identical tangent bindings and strengths can describe ordinary or strand-oriented reflections.
    auto surface = [](bool isHairCard, bool useStrands) {
      constexpr uint32_t kNone = BINDING_INDEX_INVALID;
      return RtOpaqueSurfaceMaterial(
        kNone, kNone, 1, kNone, kNone, kNone, kNone,
        0.5f, 0.f, Vector4(1.f), 0.5f, 0.f, Vector3(0.f), false, false, false, false, 0.f,
        0, 0.f, 0.f, false, 1.f, 0.3f, 0.7f, SURFACE_INDEX_INVALID, false, isHairCard, SAMPLER_FEEDBACK_INVALID,
        kNone, false, SURFACE_INDEX_INVALID, SURFACE_INDEX_INVALID, false, kNone, useStrands);
    };
    for (bool card : { false, true }) {
      if (surface(card, true) == surface(card, false)) {
        std::cerr << "Strand and ordinary tangent frames share a surface cache key.\n";
        return false;
      }
      for (bool enabled : { false, true }) {
        std::array<uint16_t, kSurfaceMaterialGPUSize / sizeof(uint16_t)> data {};
        size_t offset = 0;
        surface(card, enabled).writeGPUData(reinterpret_cast<unsigned char*>(data.data()), offset);
        if (offset != kSurfaceMaterialGPUSize || glm::unpackHalf1x16(data[22]) != 0.5f || data[23] != 1 ||
            bool(data[0] & OPAQUE_SURFACE_MATERIAL_FLAG_USE_STRAND_TANGENTS) != enabled ||
            bool(data[0] & OPAQUE_SURFACE_MATERIAL_FLAG_IS_HAIR_CARD) != card) {
          std::cerr << "Strand tangents must be independent of the hair card category.\n";
          return false;
        }
      }
    }
    return true;
  }
}

int main() {
  if (!dxvk::testStrandMaterial() || !dxvk::testStrandPacking()) {
    return -1;
  }

  constexpr const char* kCases[] = {
    "Align local Y with the strand on stretched, mirrored UVs",
    "Reduce anisotropy when adjacent strands disagree",
    "Fall back to the ordinary frame for degenerate tangents",
    "Round-trip every hair angle and level without disturbing adjacent fields",
    "Preserve signed anisotropy for ordinary opaque materials",
    "Retain the strand angle under a partial decal",
    "Clear the hair frame when a decal covers the hair or cancels its anisotropy",
    "Keep neutral BC5 texels isotropic at full strand strength",
    "Read strand directions only on eligible world surfaces",
    "Keep ordinary anisotropy when a tagged card cannot read the map",
    "Keep explicit strands isotropic without a map or on a view model",
  };

  uint32_t results[std::size(kCases)] = {};
  struct {
    uint32_t startGroup[3];
    uint32_t endGroup[3];
  } dispatch = { { 0, 0, 0 }, { 1, 1, 1 } };
  struct {
    uint32_t* pData;
    size_t count;
  } params = { results, std::size(results) };
  testHairCard(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
