/*
* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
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

#include "rtx_materials.h"

#include <algorithm>

#include "rtx_options.h"
#include "../util/util_struct_hash.h"

namespace dxvk {

// The default legacy material is rebuilt after an option it reads changed.
// as() and the options' change callbacks both run on the CS thread.
static bool s_defaultLegacyOpaqueMaterialChanged = true;

void LegacyMaterialDefaults::onDefaultChanged(DxvkDevice*) {
  s_defaultLegacyOpaqueMaterialChanged = true;
}

XXH64_hash_t LegacyMaterialData::computeIdentityHash() const {
  // The preserve path must notice changes to the surface binding even when the replacement anchor stays the same.
  // D3DMATERIAL9 constants, color-source intermediates, texture slots and alphaTestEnabled are excluded.
  struct LegacyMaterialIdentityHashData {
    XXH64_hash_t colorTextureHash0;
    XXH64_hash_t colorTextureHash1;
    XXH64_hash_t colorTextureDescriptorHash0;
    XXH64_hash_t colorTextureDescriptorHash1;
    XXH64_hash_t highlightGlowTextureHash;
    XXH64_hash_t highlightGlowTextureDescriptorHash;
    XXH64_hash_t compositeIdentity;
    XXH64_hash_t flowLayerIdentity;
    XXH64_hash_t samplerHash0;
    XXH64_hash_t samplerHash1;
    uint32_t alphaTestCompareOp;
    uint32_t tFactor;
    uint32_t blendEnableBlending;
    uint32_t blendColorSrcFactor;
    uint32_t blendColorDstFactor;
    uint32_t blendColorBlendOp;
    uint32_t blendAlphaSrcFactor;
    uint32_t blendAlphaDstFactor;
    uint32_t blendAlphaBlendOp;
    uint32_t blendWriteMask;
    uint8_t alphaTestReferenceValue;
    uint8_t textureColorArg1Source;
    uint8_t textureColorArg2Source;
    uint8_t textureColorOperation;
    uint8_t textureAlphaArg1Source;
    uint8_t textureAlphaArg2Source;
    uint8_t textureAlphaOperation;
    uint8_t isTextureFactorBlend;
    uint8_t textureFactorFade;
    uint8_t isVertexColorBakedLighting;
    uint8_t highlightGlowTextureIsSrgb;
    uint8_t highlightGlowTextureChannel;
    uint8_t padding[4];
  };

  // Streaming-stable image hashes are equal across a texture's streamed mip variants, so the preserve
  // path needs the image's extent, mip count and format to notice the game binding another variant.
  // DxvkImage::getDescriptorHash is only populated for render targets.
  auto textureVariantHash = [](const TextureRef& tex) -> XXH64_hash_t {
    if (const DxvkImageView* view = tex.getImageView()) {
      const DxvkImageCreateInfo& info = view->image()->info();
      struct VariantKey {
        uint32_t width;
        uint32_t height;
        uint32_t depth;
        uint32_t mipLevels;
        uint32_t numLayers;
        int32_t format;
      };
      const VariantKey key = {
        info.extent.width,
        info.extent.height,
        info.extent.depth,
        info.mipLevels,
        info.numLayers,
        int32_t(info.format),
      };
      return XXH3_64bits(&key, sizeof(key));
    }
    return kEmptyHash;
  };

  LegacyMaterialIdentityHashData data{};
  data.colorTextureHash0 = colorTextures[0].getImageHash();
  data.colorTextureHash1 = colorTextures[1].getImageHash();
  data.colorTextureDescriptorHash0 = textureVariantHash(colorTextures[0]);
  data.colorTextureDescriptorHash1 = textureVariantHash(colorTextures[1]);
  data.highlightGlowTextureHash = ue3HighlightGlowTexture.getImageHash();
  data.highlightGlowTextureDescriptorHash = textureVariantHash(ue3HighlightGlowTexture);
  data.compositeIdentity = computeUe3CompositeIdentity();
  data.flowLayerIdentity = ue3FlowLayer.identity;
  data.samplerHash0 = samplers[0].ptr() != nullptr ? samplers[0]->info().calculateHash() : kEmptyHash;
  data.samplerHash1 = samplers[1].ptr() != nullptr ? samplers[1]->info().calculateHash() : kEmptyHash;
  data.alphaTestCompareOp = static_cast<uint32_t>(alphaTestCompareOp);
  data.tFactor = tFactor;
  data.blendEnableBlending = static_cast<uint32_t>(blendMode.enableBlending);
  data.blendColorSrcFactor = static_cast<uint32_t>(blendMode.colorSrcFactor);
  data.blendColorDstFactor = static_cast<uint32_t>(blendMode.colorDstFactor);
  data.blendColorBlendOp = static_cast<uint32_t>(blendMode.colorBlendOp);
  data.blendAlphaSrcFactor = static_cast<uint32_t>(blendMode.alphaSrcFactor);
  data.blendAlphaDstFactor = static_cast<uint32_t>(blendMode.alphaDstFactor);
  data.blendAlphaBlendOp = static_cast<uint32_t>(blendMode.alphaBlendOp);
  data.blendWriteMask = static_cast<uint32_t>(blendMode.writeMask);
  data.alphaTestReferenceValue = alphaTestReferenceValue;
  data.textureColorArg1Source = static_cast<uint8_t>(textureColorArg1Source);
  data.textureColorArg2Source = static_cast<uint8_t>(textureColorArg2Source);
  data.textureColorOperation = static_cast<uint8_t>(textureColorOperation);
  data.textureAlphaArg1Source = static_cast<uint8_t>(textureAlphaArg1Source);
  data.textureAlphaArg2Source = static_cast<uint8_t>(textureAlphaArg2Source);
  data.textureAlphaOperation = static_cast<uint8_t>(textureAlphaOperation);
  data.isTextureFactorBlend = isTextureFactorBlend ? 1u : 0u;
  data.textureFactorFade = static_cast<uint8_t>(textureFactorFade);
  data.isVertexColorBakedLighting = isVertexColorBakedLighting ? 1u : 0u;
  data.highlightGlowTextureIsSrgb = ue3HighlightGlowTextureIsSrgb ? 1u : 0u;
  data.highlightGlowTextureChannel = ue3HighlightGlowTextureChannel;

  return hashStructByMemory<LegacyMaterialIdentityHashData,
      &LegacyMaterialIdentityHashData::colorTextureHash0,
      &LegacyMaterialIdentityHashData::colorTextureHash1,
      &LegacyMaterialIdentityHashData::colorTextureDescriptorHash0,
      &LegacyMaterialIdentityHashData::colorTextureDescriptorHash1,
      &LegacyMaterialIdentityHashData::highlightGlowTextureHash,
      &LegacyMaterialIdentityHashData::highlightGlowTextureDescriptorHash,
      &LegacyMaterialIdentityHashData::compositeIdentity,
      &LegacyMaterialIdentityHashData::flowLayerIdentity,
      &LegacyMaterialIdentityHashData::samplerHash0,
      &LegacyMaterialIdentityHashData::samplerHash1,
      &LegacyMaterialIdentityHashData::alphaTestCompareOp,
      &LegacyMaterialIdentityHashData::tFactor,
      &LegacyMaterialIdentityHashData::blendEnableBlending,
      &LegacyMaterialIdentityHashData::blendColorSrcFactor,
      &LegacyMaterialIdentityHashData::blendColorDstFactor,
      &LegacyMaterialIdentityHashData::blendColorBlendOp,
      &LegacyMaterialIdentityHashData::blendAlphaSrcFactor,
      &LegacyMaterialIdentityHashData::blendAlphaDstFactor,
      &LegacyMaterialIdentityHashData::blendAlphaBlendOp,
      &LegacyMaterialIdentityHashData::blendWriteMask,
      &LegacyMaterialIdentityHashData::alphaTestReferenceValue,
      &LegacyMaterialIdentityHashData::textureColorArg1Source,
      &LegacyMaterialIdentityHashData::textureColorArg2Source,
      &LegacyMaterialIdentityHashData::textureColorOperation,
      &LegacyMaterialIdentityHashData::textureAlphaArg1Source,
      &LegacyMaterialIdentityHashData::textureAlphaArg2Source,
      &LegacyMaterialIdentityHashData::textureAlphaOperation,
      &LegacyMaterialIdentityHashData::isTextureFactorBlend,
      &LegacyMaterialIdentityHashData::textureFactorFade,
      &LegacyMaterialIdentityHashData::isVertexColorBakedLighting,
      &LegacyMaterialIdentityHashData::highlightGlowTextureIsSrgb,
      &LegacyMaterialIdentityHashData::highlightGlowTextureChannel,
      &LegacyMaterialIdentityHashData::padding>(data);
}

Ue3CompositeMapping LegacyMaterialData::computeUe3CompositeMapping(
    const OpaqueMaterialData& material, bool hasSecondaryTexcoords) const {
  Ue3CompositeMapping mapping;
  auto select = [&](uint32_t bit, bool enabled, const TextureRef& texture) {
    if (enabled && texture.isValid()) {
      mapping.requestedTextures |= bit;
    }
  };
  select(MASK_LAYER_MATERIAL_BAKE_ALBEDO, material.getAlbedoOpacityGameTiling(), material.getAlbedoOpacityTexture());
  select(MASK_LAYER_MATERIAL_BAKE_NORMAL, material.getNormalGameTiling(), material.getNormalTexture());
  select(MASK_LAYER_MATERIAL_BAKE_HEIGHT, material.getHeightGameTiling(), material.getHeightTexture());
  select(MASK_LAYER_MATERIAL_BAKE_ROUGHNESS, material.getRoughnessGameTiling(), material.getRoughnessTexture());
  select(MASK_LAYER_MATERIAL_BAKE_METALLIC, material.getMetallicGameTiling(), material.getMetallicTexture());
  select(MASK_LAYER_MATERIAL_BAKE_EMISSIVE, material.getEmissiveColorGameTiling(), material.getEmissiveColorTexture());

  if (!mapping.requestedTextures && !ue3CompositeMask.isValid()) {
    return mapping;
  }

  auto isBake = [](const TextureRef& texture, const TextureRef& bake) {
    return bake.isValid() && texture.isValid() && texture.getUniqueKey() == bake.getUniqueKey();
  };
  const bool emitsAlbedo = isBake(material.getEmissiveColorTexture(), ue3CompositeAlbedo);
  uint32_t inherited = 0;
  if (isBake(material.getAlbedoOpacityTexture(), ue3CompositeAlbedo)) {
    inherited |= MASK_LAYER_MATERIAL_BAKE_ALBEDO;
  }
  if (emitsAlbedo || isBake(material.getEmissiveColorTexture(), ue3CompositeEmissive)) {
    inherited |= MASK_LAYER_MATERIAL_BAKE_EMISSIVE;
  }

  // The switches apply to replacement textures, not the bakes inherited through empty slots.
  mapping.requestedTextures &= ~inherited;

  // A replacement mesh without the second set keeps the averaged bake.
  if (ue3CompositeSecondaryUv && !hasSecondaryTexcoords) {
    return mapping;
  }
  mapping.secondaryUv = ue3CompositeSecondaryUv;
  const uint32_t tiled = mapping.requestedTextures | inherited;
  if (ue3CompositeMaskedAlbedo.isValid() && ue3CompositeMask.isValid()) {
    mapping.maskedTextures = tiled & MASK_LAYER_MATERIAL_BAKE_ALBEDO;
    if (emitsAlbedo) {
      mapping.maskedTextures |= MASK_LAYER_MATERIAL_BAKE_EMISSIVE;
    }
  }

  // Baked textures repeat under a scalar mask but never move to the detail UVs.
  if (mapping.secondaryUv) {
    mapping.bakeTextures = mapping.requestedTextures;
  } else if (getUe3CompositeSurfaceRepeats() != Vector2(1.0f)) {
    mapping.bakeTextures = tiled;
  }
  return mapping;
}

bool getEnableDiffuseLayerOverrideHack() {
  return TranslucentMaterialOptions::enableDiffuseLayerOverride();
}

float getEmissiveIntensity() {
  return RtxOptions::emissiveIntensity();
}

float getDisplacementFactor() {
  return RtxOptions::Displacement::displacementFactor();
}

float getDisplacementInFactor() {
  return RtxOptions::Displacement::displacementFactor() * RtxOptions::Displacement::displacementInFactor();
}

float getDisplacementOutFactor() {
  return RtxOptions::Displacement::displacementFactor() * RtxOptions::Displacement::displacementOutFactor();
}

static void setLegacyMaterialDefaults(OpaqueMaterialData& opaqueMat) {
  opaqueMat.setAnisotropyConstant(LegacyMaterialDefaults::anisotropy());
  opaqueMat.setEmissiveIntensity(LegacyMaterialDefaults::emissiveIntensity());
  opaqueMat.setAlbedoConstant(LegacyMaterialDefaults::albedoConstant());
  opaqueMat.setOpacityConstant(LegacyMaterialDefaults::opacityConstant());
  opaqueMat.setRoughnessConstant(LegacyMaterialDefaults::roughnessConstant());
  opaqueMat.setMetallicConstant(LegacyMaterialDefaults::metallicConstant());
  opaqueMat.setEmissiveColorConstant(LegacyMaterialDefaults::emissiveColorConstant());
  opaqueMat.setEnableEmission(LegacyMaterialDefaults::enableEmissive());
  opaqueMat.setEnableThinFilm(LegacyMaterialDefaults::enableThinFilm());
  opaqueMat.setAlphaIsThinFilmThickness(LegacyMaterialDefaults::alphaIsThinFilmThickness());
  opaqueMat.setThinFilmThicknessConstant(LegacyMaterialDefaults::thinFilmThicknessConstant());
}

dxvk::OpaqueMaterialData LegacyMaterialData::createDefault() {
  OpaqueMaterialData opaqueMat;
  opaqueMat.batchSet(setLegacyMaterialDefaults);
  return opaqueMat;
}

template<> OpaqueMaterialData LegacyMaterialData::as() const {
  // Legacy materials have parameters that can directly carry over onto the opaque material.
  // createDefault() rehashes the material in each of its setters, so it runs only after one of its options changed
  static OpaqueMaterialData defaultLegacyOpaqueMaterial;
  if (s_defaultLegacyOpaqueMaterialChanged) {
    s_defaultLegacyOpaqueMaterialChanged = false;
    defaultLegacyOpaqueMaterial = createDefault();
  }
  // Copy off the defaults, and make dynamic adjustments for the remaining params from this legacy material
  OpaqueMaterialData opaqueMat(defaultLegacyOpaqueMaterial);
  opaqueMat.batchSet([this](OpaqueMaterialData& mat) {
    if (LegacyMaterialDefaults::useAlbedoTextureIfPresent()) {
      mat.setAlbedoOpacityTexture(ue3CompositeAlbedo.isValid() ? ue3CompositeAlbedo : getColorTexture());
    }
    // UE3 constant-color materials carry their color in UniformVector_* shader constants;
    // without this they render plain white. Opacity stays at the default - the vector's
    // w component rarely holds opacity.
    if (hasUe3ConstantAlbedo && !getColorTexture().isValid()) {
      const Vector3 clampedAlbedo(
        std::clamp(ue3ConstantAlbedo.x, 0.0f, 1.0f),
        std::clamp(ue3ConstantAlbedo.y, 0.0f, 1.0f),
        std::clamp(ue3ConstantAlbedo.z, 0.0f, 1.0f));
      mat.setAlbedoConstant(clampedAlbedo);
    }
    if (getColorTexture2().isValid()) {
      mat.setSecondaryTexture(getColorTexture2());
    }
    if (ue3CompositeEmissive.isValid()) {
      mat.setEmissiveColorTexture(ue3CompositeEmissive);
      mat.setEnableEmission(true);
      mat.setEmissiveIntensity(ue3CompositeEmissiveIntensity);
    } else if (ue3HighlightGlowTexture.isValid()) {
      mat.setEmissiveColorTexture(ue3HighlightGlowTexture);
    }
  });
  // Indicate that we have an exact sampler to use on this material, directly from game
  if (ue3CompositeSampler.ptr()) {
    opaqueMat.setSamplerOverride(ue3CompositeSampler);
  } else if (getSampler().ptr()) {
    opaqueMat.setSamplerOverride(getSampler());
  }
  // Ignore colormap alpha of legacy texture if tagged as 'ignoreAlphaOnTextures' 
  bool ignoreAlphaChannel = LegacyMaterialDefaults::ignoreAlphaChannel();
  if (!ignoreAlphaChannel) {
    ignoreAlphaChannel = lookupHash(RtxOptions::ignoreAlphaOnTextures(), getHash());
  }
  opaqueMat.setIgnoreAlphaChannel(ignoreAlphaChannel);
  return opaqueMat;
}

template<> TranslucentMaterialData LegacyMaterialData::as() const {
  TranslucentMaterialData transluscentMat;
  if (getSampler().ptr()) {
    transluscentMat.setSamplerOverride(getSampler());
  }
  return transluscentMat;
}

template<> RayPortalMaterialData LegacyMaterialData::as() const {
  RayPortalMaterialData portalMat;
  portalMat.getMaskTexture() = getColorTexture();
  portalMat.getMaskTexture2() = getColorTexture2();
  portalMat.setEnableEmission(true);
  portalMat.setEmissiveIntensity(1.f);
  portalMat.setSpriteSheetCols(1);
  portalMat.setSpriteSheetRows(1);
  if (getSampler().ptr()) {
    portalMat.setSamplerOverride(getSampler());
  }
  return portalMat;
}


} // namespace dxvk
