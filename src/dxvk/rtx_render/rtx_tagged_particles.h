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

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace dxvk {
  namespace tagged_particles {

    // A draw stays ray traced unless all eligibility checks return None.
    enum class Reason : uint8_t {
      None,
      NotSelected,
      Blend,
      EmissionOff,
      TextureStages,
      TextureCoordinates,
      Texture,
      EmissiveTexture,
      RenderTarget,
      Material,
      SecondaryUv,
      Skinned,
      Instanced,
      OtherCategory,
      PlayerModel,
      Sky,
      RayPortal,
      ParticleEmitter,
      LightSource,
      Geometry,
      Camera,
      Replaced,
      Limit,
      Count
    };

    // Each message completes the log entry "stays ray traced because ...".
    inline const char* reasonText(Reason reason) {
      switch (reason) {
      case Reason::NotSelected: return "it is not selected";
      case Reason::Blend: return "of its blend mode";
      case Reason::EmissionOff: return "it adds light and Emissive Blend Override is off";
      case Reason::TextureStages: return "it uses unsupported texture stage operations";
      case Reason::TextureCoordinates: return "it uses unsupported texture coordinates";
      case Reason::Texture: return "it has no plain 2D color texture";
      case Reason::EmissiveTexture: return "it has an emissive texture or glow";
      case Reason::Material: return "it uses an unsupported material effect";
      case Reason::SecondaryUv: return "it uses a second UV set in the vertex color slot";
      case Reason::RenderTarget: return "it draws to or reads a render target";
      case Reason::Skinned: return "it is skinned";
      case Reason::Instanced: return "it draws several instances at once";
      case Reason::OtherCategory: return "it also has an incompatible texture tag";
      case Reason::PlayerModel: return "it is part of the player model";
      case Reason::Sky: return "it is part of the sky";
      case Reason::RayPortal: return "it is a ray portal";
      case Reason::ParticleEmitter: return "it is a particle emitter";
      case Reason::LightSource: return "it has a light attached";
      case Reason::Geometry: return "of its vertex format or primitive type";
      case Reason::Camera: return "it uses a different camera or a view model";
      case Reason::Replaced: return "its mesh or resolved material requires scene processing";
      case Reason::Limit: return "too many particles were drawn this frame";
      default: return "of an unknown reason";
      }
    }

    // The standalone tests do not link Vulkan. The renderer checks these values against the API.
    constexpr uint32_t kBlendZero = 0;
    constexpr uint32_t kBlendOne = 1;
    constexpr uint32_t kBlendSrcAlpha = 6;
    constexpr uint32_t kBlendOneMinusSrcAlpha = 7;
    constexpr uint32_t kBlendOpAdd = 0;
    constexpr uint32_t kWriteRgb = 7;

    struct Blend {
      bool supported = false;
      bool additive = false;
      bool invertAlpha = false;
      bool ignoreAlpha = false;
    };

    // Match InstanceManager::calculateAlphaState for supported blends.
    // Disabling emissive translation turns alpha-weighted additive draws into ordinary alpha blends.
    inline Blend classifyBlend(bool enabled, uint32_t src, uint32_t dst, uint32_t op, uint32_t writeMask, bool emissiveTranslation) {
      Blend blend;
      if (!enabled || op != kBlendOpAdd || (writeMask & kWriteRgb) != kWriteRgb) {
        return blend;
      }
      if ((src == kBlendSrcAlpha && dst == kBlendOneMinusSrcAlpha) || (src == kBlendOneMinusSrcAlpha && dst == kBlendSrcAlpha)) {
        blend.supported = true;
        blend.invertAlpha = src == kBlendOneMinusSrcAlpha;
      } else if ((src == kBlendSrcAlpha || src == kBlendOneMinusSrcAlpha) && dst == kBlendOne) {
        blend.supported = true;
        blend.invertAlpha = src == kBlendOneMinusSrcAlpha;
        blend.additive = emissiveTranslation;
      } else if (src == kBlendOne && dst == kBlendOne && emissiveTranslation) {
        blend.supported = true;
        blend.additive = true;
        blend.ignoreAlpha = true;
      }
      return blend;
    }

    // The fixed-function stage uses D3D9 enum values.
    struct Stage {
      uint32_t colorOp = 1;
      uint32_t colorArg1 = 2;
      uint32_t colorArg2 = 1;
      uint32_t alphaOp = 1;
      uint32_t alphaArg1 = 2;
      uint32_t alphaArg2 = 1;
      uint32_t resultArg = 1;
      uint32_t texcoordIndex = 0;
      uint32_t transformFlags = 0;
    };

    constexpr uint32_t kOpDisable = 1;
    constexpr uint32_t kOpSelectArg1 = 2;
    constexpr uint32_t kOpSelectArg2 = 3;
    constexpr uint32_t kOpModulate = 4;
    constexpr uint32_t kOpAdd = 7;
    constexpr uint32_t kArgDiffuse = 0;
    constexpr uint32_t kArgCurrent = 1;
    constexpr uint32_t kArgTexture = 2;
    constexpr uint32_t kArgTFactor = 3;

    // The translated stage supports select, modulate and add without argument modifiers.
    inline bool operationReproducible(uint32_t op, uint32_t arg1, uint32_t arg2) {
      if (op < kOpSelectArg1 || op > kOpAdd) {
        return false;
      }
      return (op == kOpSelectArg2 || arg1 <= kArgTFactor) && (op == kOpSelectArg1 || arg2 <= kArgTFactor);
    }

    // A select operation on CURRENT preserves the previous stage's result.
    inline bool operationPassesOn(uint32_t op, uint32_t arg1, uint32_t arg2) {
      return (op == kOpSelectArg1 && arg1 == kArgCurrent) || (op == kOpSelectArg2 && arg2 == kArgCurrent);
    }

    // The material stores stage zero and at most one later multiplication by the texture factor.
    inline bool stagesReproducible(const Stage* stages, size_t count, bool textureFactorBlend) {
      if (count == 0 || !operationReproducible(stages[0].colorOp, stages[0].colorArg1, stages[0].colorArg2) ||
          !operationReproducible(stages[0].alphaOp, stages[0].alphaArg1, stages[0].alphaArg2) || stages[0].resultArg != kArgCurrent) {
        return false;
      }
      uint32_t factorStages = 0;
      for (size_t i = 1; i < count && stages[i].colorOp != kOpDisable; ++i) {
        const Stage& s = stages[i];
        const bool factor = s.colorOp == kOpModulate && ((s.colorArg1 == kArgCurrent && s.colorArg2 == kArgTFactor) ||
                                                         (s.colorArg1 == kArgTFactor && s.colorArg2 == kArgCurrent));
        factorStages += factor;
        if (s.resultArg != kArgCurrent || (!factor && !operationPassesOn(s.colorOp, s.colorArg1, s.colorArg2)) ||
            (s.alphaOp != kOpDisable && !operationPassesOn(s.alphaOp, s.alphaArg1, s.alphaArg2))) {
          return false;
        }
      }
      return factorStages == uint32_t(textureFactorBlend);
    }

    // The gather supports vertex UVs with at most a two-component transform.
    inline bool texcoordsReproducible(const Stage& stage) {
      return stage.texcoordIndex < 8 && stage.transformFlags <= 2;
    }

    constexpr uint32_t kFormatBgra8 = 44;
    constexpr uint32_t kFormatHalf2 = 83;
    constexpr uint32_t kFormatFloat2 = 103;
    constexpr uint32_t kFormatFloat3 = 106;
    constexpr uint32_t kFormatFloat4 = 109;
    constexpr uint32_t kTopologyList = 3;
    constexpr uint32_t kTopologyStrip = 4;
    constexpr uint32_t kTopologyFan = 5;

    // A zero format marks an absent attribute.
    struct Attribute {
      uint32_t format = 0;
      uint64_t offset = 0;
      uint32_t stride = 0;

      bool aligned() const { return offset % 4 == 0 && stride % 4 == 0; }
      bool fits(uint32_t count, uint32_t bytes, uint64_t length) const {
        return count && offset <= length && uint64_t(count - 1) * stride + bytes <= length - offset;
      }
    };

    inline bool geometryReadable(uint32_t topology, const Attribute& position, const Attribute& texcoord, const Attribute& color) {
      return (topology == kTopologyList || topology == kTopologyStrip || topology == kTopologyFan) &&
             (position.format == kFormatFloat3 || position.format == kFormatFloat4) && position.aligned() &&
             (texcoord.format == kFormatFloat2 || texcoord.format == kFormatFloat3 || texcoord.format == kFormatFloat4 ||
              texcoord.format == kFormatHalf2) && texcoord.aligned() &&
             (color.format == 0 || (color.format == kFormatBgra8 && color.aligned()));
    }

    // The gather reads pairs of 16-bit indices. The final word must fit in the backing buffer
    // even when the last index ends halfway through it.
    inline bool indexRangeReadable(uint32_t bytes, uint32_t stride, uint32_t count, uint64_t offset,
                                   uint64_t length, uint64_t available) {
      if ((bytes != 2 && bytes != 4) || stride != bytes || offset % bytes || !count) {
        return false;
      }
      const uint64_t readable = std::min(length, available & ~uint64_t(3));
      return offset <= readable && uint64_t(count) * bytes <= readable - offset;
    }

    inline uint32_t triangleCount(uint32_t topology, uint32_t count) {
      return topology == kTopologyList ? count / 3 : count >= 3 ? count - 2 : 0;
    }

    // D3D9 can reject incompatible draws before copying their vertex streams.
    struct Facts {
      Blend blend;
      bool particle = false;
      bool emissionOverride = true;
      bool plainTexture = true;
      bool materialEffect = false;
      bool secondaryUv = false;
      bool renderTarget = false;
      bool emissiveTexture = false;
      bool stagesReproducible = true;
      bool texcoordsReproducible = true;
      bool skinned = false;
      bool instanced = false;
      bool otherCategory = false;
      bool playerModel = false;
      bool sky = false;
      bool particleEmitter = false;
      bool geometryReadable = true;
    };

    inline Reason decide(const Facts& f) {
      if (!f.particle) {
        return Reason::NotSelected;
      }
      if (f.sky) {
        return Reason::Sky;
      }
      if (f.playerModel) {
        return Reason::PlayerModel;
      }
      if (f.particleEmitter) {
        return Reason::ParticleEmitter;
      }
      if (f.otherCategory) {
        return Reason::OtherCategory;
      }
      if (f.materialEffect) {
        return Reason::Material;
      }
      if (f.secondaryUv) {
        return Reason::SecondaryUv;
      }
      if (f.renderTarget) {
        return Reason::RenderTarget;
      }
      if (!f.plainTexture) {
        return Reason::Texture;
      }
      if (f.emissiveTexture) {
        return Reason::EmissiveTexture;
      }
      if (!f.blend.supported) {
        return Reason::Blend;
      }
      if (f.blend.additive && !f.emissionOverride) {
        return Reason::EmissionOff;
      }
      if (f.skinned) {
        return Reason::Skinned;
      }
      if (f.instanced) {
        return Reason::Instanced;
      }
      if (!f.stagesReproducible) {
        return Reason::TextureStages;
      }
      if (!f.texcoordsReproducible) {
        return Reason::TextureCoordinates;
      }
      if (!f.geometryReadable) {
        return Reason::Geometry;
      }
      return Reason::None;
    }

  }
}
