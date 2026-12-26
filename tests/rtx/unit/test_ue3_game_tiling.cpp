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
#include <cstdint>
#include <iostream>
#include <iterator>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../test_utils.h"
#include "../../../src/d3d9/d3d9_rtx_ue3.h"
#include "../../../src/dxvk/dxvk_context.h"
#include "../../../src/dxvk/rtx_render/rtx_materials.h"
#include "../../../src/dxvk/rtx_render/rtx_types.h"
#include "../../../src/dxvk/rtx_render/rtx_ue3_composite.h"

#include "../../../src/lssusd/usd_include_begin.h"
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/stage.h>
#include "../../../src/lssusd/usd_include_end.h"

extern "C" void testUe3GameTiling(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

namespace dxvk {
  Logger Logger::s_instance("test_ue3_game_tiling.log");

  static bool testSecondaryGeometry() {
    RasterGeometry geometry;
    geometry.hashes[HashComponents::Indices] = 1;
    geometry.hashes[HashComponents::VertexPosition] = 2;
    geometry.hashes[HashComponents::VertexTexcoord] = 3;
    geometry.hashes.precombine();
    const XXH64_hash_t asset = geometry.getHashForRule<rules::FullGeometryHash>();
    if (geometry.computeRenderGeometryHash() != asset) {
      return false;
    }

    // The first column of each vertex holds the second UV set as a packed half pair.
    uint32_t vertices[][2] = { { 0, 1 }, { 2, 3 }, { 4, 5 } };
    const HashQuery query { reinterpret_cast<uint8_t*>(vertices), sizeof(vertices), sizeof(vertices[0]), sizeof(uint32_t), nullptr };
    const std::vector<uint16_t> indices { 0, 2 };
    auto hash = [&]() {
      geometry.hashes.secondaryTexcoords = hashVertexRegionIndexed(query, indices);
      return geometry.computeRenderGeometryHash();
    };
    geometry.secondaryTexcoordSet = 0;
    const XXH64_hash_t first = hash();
    vertices[1][0]++;
    vertices[0][1]++;
    if (first == asset || hash() != first) {
      return false;
    }
    vertices[2][0]++;
    const XXH64_hash_t second = hash();
    geometry.secondaryTexcoordSet = 1;
    return first != second && hash() != second && geometry.getHashForRule<rules::FullGeometryHash>() == asset;
  }

  // Two draws share a pixel shader bake but use different vertex shader UV transforms.
  static bool testDrawUvs() {
    Ue3CompositeDomain domain;
    domain.mask.emplace();
    domain.mask->captureRepeat = Vector2i(4, 2);
    Ue3CompositeBakeRequest request;
    request.mask.emplace();
    request.mask->captureRepeat = domain.mask->captureRepeat;

    DrawCallState first;
    first.ue3CompositeSurfaceTransform = domain.surfaceTransform();
    domain.transform = Vector4(-2.0f, 4.0f, 0.25f, -0.5f);
    DrawCallState second;
    second.ue3CompositeSurfaceTransform = domain.surfaceTransform();
    request.applySurfaceUvs(first);
    request.applySurfaceUvs(second);

    const Vector2 uv(0.25f, 0.75f);
    return transformTexcoord(first.getTransformData().textureTransform, uv) == Vector2(0.0625f, 0.375f) &&
           transformTexcoord(second.getTransformData().textureTransform, uv) == Vector2(-0.0625f, 1.25f) &&
           second.getMaterialData().getUe3CompositeSurfaceRepeats() == domain.surfaceRepeats();
  }

  static bool testSecondaryUvs() {
    Ue3CompositeBakeRequest request;
    DrawCallState draw;
    draw.ue3CompositeSurfaceTransform = Vector4(-2.0f, 0.5f, 0.25f, 0.75f);
    draw.ue3CompositeSecondaryTexcoordSet = 0;
    draw.ue3CompositeSecondaryTransform = Vector4(2.0f, -4.0f, -0.25f, 1.25f);
    request.applySurfaceUvs(draw);
    if (draw.getMaterialData().ue3CompositeSecondaryUv) {
      return false;
    }

    // An active flow layer can occupy the stream with another set.
    draw.modifyGeometryData().secondaryTexcoordSet = 1;
    request.applySurfaceUvs(draw);
    if (draw.getMaterialData().ue3CompositeSecondaryUv) {
      return false;
    }

    // A replacement that skips the bake still needs the alternate mapping, including its own transform on top.
    draw.modifyGeometryData().secondaryTexcoordSet = 0;
    request.applySurfaceUvs(draw);
    const LegacyMaterialData& material = draw.getMaterialData();
    const Vector4& relative = material.ue3CompositeMaskTransform;
    const Vector2 uv(0.75f, 0.25f);
    const Matrix4 surface = composeTextureTransform(draw.getTransformData().textureTransform, Vector2(2.0f), Vector2(0.25f), 90.0f);
    const Vector2 adjusted(uv.x * relative.x + relative.z, uv.y * relative.y + relative.w);
    if (!material.ue3CompositeSecondaryUv || transformTexcoord(surface, adjusted) != Vector2(-0.25f, 2.75f)) {
      return false;
    }

    const XXH64_hash_t identity = material.computeIdentityHash();
    draw.ue3CompositeSecondaryTransform.z += 0.5f;
    request.applySurfaceUvs(draw);
    if (material.computeIdentityHash() == identity) {
      return false;
    }
    draw.ue3CompositeSurfaceTransform.x = 0.0f;
    request.applySurfaceUvs(draw);
    return !material.ue3CompositeSecondaryUv;
  }

  // Clearing the CS cache must not consume the signal the application thread uses to refresh the layer log.
  static bool testRebake() {
    Ue3CompositeBaker baker;
    baker.markFailed(1);
    const uint32_t generation = Ue3CompositeBaker::getClearGeneration();
    Ue3CompositeBaker::requestClear();
    baker.onFrameEnd(nullptr, 1);
    if (baker.hasFailed(1) || Ue3CompositeBaker::isSettled(1) || Ue3CompositeBaker::getClearGeneration() == generation) {
      return false;
    }
    baker.markSettled(1);
    baker.onFrameEnd(nullptr, 2);
    const bool settled = Ue3CompositeBaker::isSettled(1);
    baker.markUnsettled(1);
    return settled;
  }

  // A new layout retires the old bake but must not borrow its textures while waiting for a mip.
  static bool testBakeReuse() {
    Ue3CompositeBaker baker;
    Ue3CompositeBakeRequest request;
    request.lineage = 1;
    request.mask.emplace();
    request.mask->slot = 3;
    request.mask->captureRepeat = Vector2i(10, 4);
    auto store = [&](const XXH64_hash_t key, const uint32_t frame) {
      Ue3CompositeBaker::Entry entry;
      entry.lineage = request.lineage;
      entry.period = request.period;
      entry.bakedFrame = frame;
      entry.mask = request.mask;
      baker.store(key, std::move(entry));
    };

    store(1, 1);
    request.mask->captureRepeat = Vector2i(10, 2);
    if (baker.findLatest(request, 2) != nullptr) {
      return false;
    }
    store(2, 2);
    const auto* pFirst = baker.find(1, 3);
    const auto* pSecond = baker.find(2, 3);
    if (pFirst == nullptr || !pFirst->superseded || pSecond == nullptr || baker.findLatest(request, 3) != pSecond) {
      return false;
    }
    request.mask->slot = 4;
    if (baker.findLatest(request, 3) != nullptr) {
      return false;
    }
    request.mask->slot = 3;
    request.mask->transform.x = -1.0f;
    if (baker.findLatest(request, 3) != nullptr) {
      return false;
    }
    request.mask->transform.x = 1.0f;
    request.mask->secondaryUv = true;
    if (baker.findLatest(request, 3) != nullptr) {
      return false;
    }
    request.mask.reset();
    return baker.findLatest(request, 3) == nullptr;
  }
}

int main() {
  using namespace dxvk;

  if (!testSecondaryGeometry()) {
    std::cerr << "Secondary UVs must affect vertex reuse without changing the mesh hash.\n";
    return -1;
  }
  if (!testDrawUvs()) {
    std::cerr << "Draws sharing a composite bake must keep their own UV scale and offset.\n";
    return -1;
  }
  if (!testSecondaryUvs()) {
    std::cerr << "Secondary UVs must follow the mesh, per-draw mapping and material transform.\n";
    return -1;
  }
  if (!testRebake()) {
    std::cerr << "Re-bake All must refresh diagnostics and clear the bake cache exactly once.\n";
    return -1;
  }
  if (!testBakeReuse()) {
    std::cerr << "A streamed bake must only reuse an earlier bake with the same mask and repeats.\n";
    return -1;
  }

  // Two draws can use the same replacement and surface transform but span different numbers of bake repeats.
  LegacyMaterialData first;
  first.setHashOverride(0x1234);
  first.ue3CompositeMaskCaptureRepeat = Vector2i(10, 4);
  LegacyMaterialData second = first;
  second.ue3CompositeMaskCaptureRepeat = Vector2i(10, 2);
  if (first.computeUe3CompositeIdentity() == second.computeUe3CompositeIdentity() ||
      first.computeIdentityHash() == second.computeIdentityHash() || first.getHash() != second.getHash()) {
    std::cerr << "The surface cache and preserve path must distinguish repeats without changing the material anchor.\n";
    return -1;
  }

  // A tiled replacement albedo still blends towards the albedos of its own bake.
  second = first;
  first.ue3CompositeIdentity = 1;
  second.ue3CompositeIdentity = 2;
  if (first.computeUe3CompositeIdentity() == second.computeUe3CompositeIdentity()) {
    std::cerr << "Different masks at the same tiling must have distinct surface bindings.\n";
    return -1;
  }
  second.ue3CompositeMaskCaptureRepeat = Vector2i(10, 0);
  if (second.getUe3CompositeSurfaceRepeats() != Vector2(1.0f)) {
    std::cerr << "A mask that does not repeat on both axes must leave the surface on one bake repeat.\n";
    return -1;
  }

  // Exercise every combination from the USD opinions through the packed extension and the shader's UV selection.
  constexpr const char* kInputs[] = {
    "inputs:diffuse_texture_game_tiling", "inputs:normalmap_texture_game_tiling", "inputs:height_texture_game_tiling",
    "inputs:reflectionroughness_texture_game_tiling", "inputs:metallic_texture_game_tiling", "inputs:emissive_mask_texture_game_tiling"
  };
  constexpr uint32_t kSelections = 1u << std::size(kInputs);
  constexpr uint32_t kCases = 2 * kSelections;
  using Layer = std::array<unsigned char, kSurfaceMaterialGPUSize>;
  alignas(16) Layer layers[kCases] = {};
  const auto stage = pxr::UsdStage::CreateInMemory();
  const auto shader = stage->DefinePrim(pxr::SdfPath("/Shader"), pxr::TfToken("Shader"));
  auto load = [&]() {
    return OpaqueMaterialData::deserialize([](const pxr::UsdPrim&, const pxr::TfToken&) { return TextureRef {}; }, shader);
  };

  // Binding only needs the texture key. No uploaded mip or device is required.
  Rc<ManagedTexture> pPending = new ManagedTexture;
  pPending->m_uniqueKey = 1;
  const TextureRef pending(pPending);
  auto bindTextures = [&](OpaqueMaterialData& material) {
    material.getAlbedoOpacityTexture() = pending;
    material.getNormalTexture() = pending;
    material.getHeightTexture() = pending;
    material.getRoughnessTexture() = pending;
    material.getMetallicTexture() = pending;
    material.getEmissiveColorTexture() = pending;
  };
  auto defaults = load();
  bindTextures(defaults);
  if (first.computeUe3CompositeMapping(defaults, false).requestedTextures) {
    std::cerr << "Game Tiling must default to off.\n";
    return -1;
  }
  LegacyMaterialData detail;
  detail.ue3CompositeSecondaryUv = true;
  detail.ue3CompositeMaskedAlbedo = pending;
  detail.ue3CompositeMask = pending;
  std::unordered_set<XXH64_hash_t> materialHashes;
  for (uint32_t bits = 0; bits < kSelections; ++bits) {
    for (size_t i = 0; i < std::size(kInputs); ++i) {
      shader.CreateAttribute(pxr::TfToken(kInputs[i]), pxr::SdfValueTypeNames->Bool).Set((bits & (1u << i)) != 0);
    }
    MaterialData material(load());
    material.mergeLegacyMaterial(first);
    if (!materialHashes.insert(material.getHash()).second) {
      std::cerr << "A different switch selection shares the material hash of " << bits << ".\n";
      return -1;
    }
    auto& opaque = material.getOpaqueMaterialData();
    bindTextures(opaque);
    const auto repeated = first.computeUe3CompositeMapping(opaque, false);
    const RtMaskLayerMaterial layer(kSurfaceMaterialInvalidTextureIndex, kSurfaceMaterialInvalidTextureIndex,
                                    kSurfaceMaterialInvalidTextureIndex, Vector4(1.0f), 0, false,
                                    first.getUe3CompositeSurfaceRepeats(), repeated.bakeTextures, repeated.maskedTextures);
    if (bits && !layer.validate()) {
      std::cerr << "Tiling without a mask texture needs a valid extension for switches " << bits << ".\n";
      return -1;
    }
    size_t offset = 0;
    layer.writeGPUData(layers[bits].data(), offset);

    const Vector4 transform(2.0f, -4.0f, 0.25f, 0.5f);
    const auto independent = detail.computeUe3CompositeMapping(opaque, true);
    const RtMaskLayerMaterial secondary(1, kSurfaceMaterialInvalidTextureIndex, 2, transform, 0, true, Vector2(1.0f),
                                        independent.bakeTextures, independent.maskedTextures, independent.secondaryUv);
    const RtMaskLayerMaterial scalar(1, kSurfaceMaterialInvalidTextureIndex, 2, transform, 0, true, Vector2(1.0f),
                                     independent.bakeTextures, independent.maskedTextures);
    if (!secondary.validate() || secondary == scalar) {
      std::cerr << "The material cache must distinguish an RGB factor from a scalar mask.\n";
      return -1;
    }
    offset = 0;
    secondary.writeGPUData(layers[kSelections + bits].data(), offset);
  }

  uint32_t results[kCases] = {};
  struct {
    uint32_t startGroup[3];
    uint32_t endGroup[3];
  } dispatch = { { 0, 0, 0 }, { kCases, 1, 1 } };
  struct {
    const Layer* pLayers;
    size_t layerCount;
    uint32_t* pResults;
    size_t resultCount;
  } params = { layers, kCases, results, kCases };
  testUe3GameTiling(&dispatch, &params, nullptr);
  for (uint32_t i = 0; i < kCases; ++i) {
    if (results[i] != i % kSelections) {
      std::cerr << "Expected tiled maps " << i % kSelections << " for case " << i << ", got " << results[i] << ".\n";
      return -1;
    }
  }
  return 0;
}
