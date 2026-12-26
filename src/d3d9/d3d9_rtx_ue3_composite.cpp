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

// Decides on the application thread which draws render from a bake of their own pixel shader
// (rtx.ue3CompositeMaterialTextures), the repeat that bake covers, and the request the CS thread bakes from.
// See "Composite materials" in UE3Compatibility.md.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "d3d9_rtx.h"
#include "d3d9_rtx_ue3_helpers.h"
#include "d3d9_constant_set.h"
#include "d3d9_device.h"
#include "d3d9_sampler.h"
#include "d3d9_texture.h"
#include "d3d9_util.h"
#include "../dxso/dxso_color_terms.h"
#include "../dxso/dxso_ue3_composite.h"
#include "../dxso/dxso_util.h"
#include "../dxvk/dxvk_scoped_annotation.h"
#include "../dxvk/rtx_render/rtx_ue3_composite.h"
#include "../spirv/spirv_module.h"
#include "../util/util_string.h"

namespace dxvk {

  namespace {

    // A material drawn with more distinct values of its constants than this is taken to be animating one of them.
    constexpr uint32_t kUe3CompositeMaxConstantSetsPerMaterial = 8;

    // The request map is rebuilt on demand, so it is simply dropped when it grows past this.
    constexpr size_t kUe3CompositeMaxRequests = 4096;

    // Holds the corner ids (x | y << 1) of the bake's two quads.
    constexpr uint32_t kCornerIds[kUe3CompositeBakeVertexCount] = { 0, 1, 2, 2, 1, 3, 0, 2, 1, 2, 3, 1 };

    constexpr uint32_t packCornerIds() {
      uint32_t packed = 0;
      for (uint32_t i = 0; i < kUe3CompositeBakeVertexCount; i++) {
        packed |= kCornerIds[i] << (2 * i);
      }
      return packed;
    }

    // Selects what one lane of a bake interpolant carries.
    enum BakeLaneSource : uint8_t {
      BakeLane_Value = 0,
      // Carry the UV ramp over [0, period].
      BakeLane_RampU,
      BakeLane_RampV,
      // Carry a ramp so steep that a layer read through it samples its smallest mip, which is its average.
      BakeLane_AveragedU,
      BakeLane_AveragedV,
    };

    // Steepens the ramp past any texture's mip chain at any bake resolution.
    constexpr float kUe3CompositeAveragedRampScale = 65536.0f;

    // Describes one output of the bake's vertex shader, which is a constant with the bake's UV ramp in the lanes
    // the material layers read their coordinate from.
    struct BakeInterpolant {
      uint32_t slot = 0;
      Vector4 value = Vector4(0.0f, 0.0f, 0.0f, 0.0f);
      std::array<uint8_t, 4> lanes = { BakeLane_Value, BakeLane_Value, BakeLane_Value, BakeLane_Value };
    };
    static_assert(sizeof(BakeInterpolant) == 24, "BakeInterpolant is hashed by memory.");

    Rc<DxvkShader> buildBakeVertexShader(const std::vector<BakeInterpolant>& interpolants, const Vector2& period) {
      SpirvModule module(spvVersion(1, 3));
      module.setMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);
      module.enableCapability(spv::CapabilityShader);

      const uint32_t floatType = module.defFloatType(32);
      const uint32_t uintType = module.defIntType(32, 0);
      const uint32_t intType = module.defIntType(32, 1);
      const uint32_t vec4Type = module.defVectorType(floatType, 4);
      const uint32_t voidType = module.defVoidType();
      const uint32_t entryPointId = module.allocateId();
      std::vector<uint32_t> interfaces;

      const uint32_t vertexIndexPtr =
        module.newVar(module.defPointerType(intType, spv::StorageClassInput), spv::StorageClassInput);
      module.decorateBuiltIn(vertexIndexPtr, spv::BuiltInVertexIndex);
      module.setDebugName(vertexIndexPtr, "vertex_index");
      interfaces.push_back(vertexIndexPtr);

      const uint32_t positionPtr =
        module.newVar(module.defPointerType(vec4Type, spv::StorageClassOutput), spv::StorageClassOutput);
      module.decorateBuiltIn(positionPtr, spv::BuiltInPosition);
      module.setDebugName(positionPtr, "position");
      interfaces.push_back(positionPtr);

      DxvkInterfaceSlots interfaceSlots;
      std::vector<uint32_t> outputPtrs;
      for (const BakeInterpolant& interpolant : interpolants) {
        const uint32_t ptr = module.newVar(module.defPointerType(vec4Type, spv::StorageClassOutput), spv::StorageClassOutput);
        module.decorateLocation(ptr, interpolant.slot);
        module.setDebugName(ptr, str::format("out_", interpolant.slot).c_str());
        interfaces.push_back(ptr);
        outputPtrs.push_back(ptr);
        interfaceSlots.outputSlots |= 1u << interpolant.slot;
      }

      module.functionBegin(voidType, entryPointId, module.defFunctionType(voidType, 0, nullptr), spv::FunctionControlMaskNone);
      module.setDebugName(entryPointId, "main");
      module.opLabel(module.allocateId());

      // corner = (packed >> 2 * vertexIndex) & 3, x = corner & 1, y = corner >> 1
      const uint32_t vertexIndex = module.opBitcast(uintType, module.opLoad(intType, vertexIndexPtr));
      const uint32_t shift = module.opIMul(uintType, vertexIndex, module.constu32(2));
      const uint32_t corner = module.opBitwiseAnd(uintType,
        module.opShiftRightLogical(uintType, module.constu32(packCornerIds()), shift), module.constu32(3));
      const uint32_t cornerX = module.opConvertUtoF(floatType, module.opBitwiseAnd(uintType, corner, module.constu32(1)));
      const uint32_t cornerY = module.opConvertUtoF(floatType, module.opShiftRightLogical(uintType, corner, module.constu32(1)));

      // The bake's row 0 is v = 0, as UE3 and Remix both address textures.
      const std::array<uint32_t, 4> position = {
        module.opFSub(floatType, module.opFMul(floatType, cornerX, module.constf32(2.0f)), module.constf32(1.0f)),
        module.opFSub(floatType, module.opFMul(floatType, cornerY, module.constf32(2.0f)), module.constf32(1.0f)),
        module.constf32(0.0f),
        module.constf32(1.0f),
      };
      module.opStore(positionPtr, module.opCompositeConstruct(vec4Type, uint32_t(position.size()), position.data()));

      const uint32_t u = module.opFMul(floatType, cornerX, module.constf32(period.x));
      const uint32_t v = module.opFMul(floatType, cornerY, module.constf32(period.y));
      const uint32_t averagedU = module.opFMul(floatType, u, module.constf32(kUe3CompositeAveragedRampScale));
      const uint32_t averagedV = module.opFMul(floatType, v, module.constf32(kUe3CompositeAveragedRampScale));
      for (size_t i = 0; i < interpolants.size(); i++) {
        const BakeInterpolant& interpolant = interpolants[i];
        std::array<uint32_t, 4> lanes;
        for (uint32_t lane = 0; lane < 4; lane++) {
          switch (interpolant.lanes[lane]) {
          case BakeLane_RampU: lanes[lane] = u; break;
          case BakeLane_RampV: lanes[lane] = v; break;
          case BakeLane_AveragedU: lanes[lane] = averagedU; break;
          case BakeLane_AveragedV: lanes[lane] = averagedV; break;
          default: lanes[lane] = module.constf32(interpolant.value[lane]); break;
          }
        }
        module.opStore(outputPtrs[i], module.opCompositeConstruct(vec4Type, uint32_t(lanes.size()), lanes.data()));
      }

      module.opReturn();
      module.functionEnd();
      module.addEntryPoint(entryPointId, spv::ExecutionModelVertex, "main", uint32_t(interfaces.size()), interfaces.data());

      const DxvkShaderOptions shaderOptions = { };
      return new DxvkShader(VK_SHADER_STAGE_VERTEX_BIT, 0, nullptr, interfaceSlots, module.compile(),
                            shaderOptions, DxvkShaderConstData());
    }

    // Returns whether the bake knows how to stand in for the vertex factory's base pass interpolants.
    bool isUe3CompositeVertexFactory(const Ue3VertexFactoryType type) {
      switch (type) {
      case Ue3VertexFactoryType::Local:
      case Ue3VertexFactoryType::GPUSkin:
      case Ue3VertexFactoryType::GPUSkinMorph:
      case Ue3VertexFactoryType::Foliage:
      case Ue3VertexFactoryType::ParticleInstancedMesh:
        return true;
      default:
        return false;
      }
    }

    struct TilingText {
      float u;
      float v;
    };

    std::ostream& operator<<(std::ostream& stream, const TilingText& tiling) {
      stream << "x" << tiling.u;
      if (tiling.u != tiling.v) {
        stream << "," << tiling.v;
      }
      return stream;
    }

    // Formats the scales of a layer's reads, separated by slashes.
    struct TilingsText {
      const std::vector<Vector4>& tilings;
    };

    std::ostream& operator<<(std::ostream& stream, const TilingsText& text) {
      for (size_t i = 0; i < text.tilings.size(); i++) {
        stream << (i == 0 ? "" : "/") << TilingText { text.tilings[i].x, text.tilings[i].y };
      }
      return stream;
    }

    // Returns the coordinate origins of a sampler's reads: the one they share,
    // or each read's own where their tilings differ, as a waterfall's reads of its foam texture do.
    // Returns none when the reads are not all of one UV set's lanes.
    std::vector<const PsSamplerUvOrigin*> findLayerReads(const PsSamplerTexcoordEntry& entry, const uint32_t stage) {
      const PsSamplerUvOrigin& origin = entry.samplerUvOrigin[stage];
      if (!origin.originValid) {
        return {};
      }
      if (origin.sitesAgree) {
        return { &origin };
      }
      std::vector<const PsSamplerUvOrigin*> reads;
      for (const PsSampleSiteUv& site : entry.sampleSites) {
        if (site.sampler != stage) {
          continue;
        }
        if (!site.uv.originValid || site.uv.semanticIndex != origin.semanticIndex ||
            site.uv.compU != origin.compU || site.uv.compV != origin.compV) {
          return {};
        }
        reads.push_back(&site.uv);
      }
      return reads;
    }

    // A ps_2_x t# register's number is its TEXCOORD index.
    bool readsVertexLightmap(const uint32_t inputMask, const DxsoIsgnEntry& element) {
      uint32_t bits = getDxsoColorInputBit(element.regNumber, false);
      if (element.semantic.usage == DxsoUsage::Texcoord) {
        bits |= getDxsoColorInputBit(element.semantic.usageIndex, true);
      }
      return (inputMask & bits) != 0;
    }

    const char* describeBlendFactor(const DWORD factor) {
      switch (factor) {
      case D3DBLEND_ZERO: return "ZERO";
      case D3DBLEND_ONE: return "ONE";
      case D3DBLEND_SRCCOLOR: return "SRCCOLOR";
      case D3DBLEND_INVSRCCOLOR: return "INVSRCCOLOR";
      case D3DBLEND_SRCALPHA: return "SRCALPHA";
      case D3DBLEND_INVSRCALPHA: return "INVSRCALPHA";
      case D3DBLEND_DESTALPHA: return "DESTALPHA";
      case D3DBLEND_INVDESTALPHA: return "INVDESTALPHA";
      case D3DBLEND_DESTCOLOR: return "DESTCOLOR";
      case D3DBLEND_INVDESTCOLOR: return "INVDESTCOLOR";
      case D3DBLEND_SRCALPHASAT: return "SRCALPHASAT";
      case D3DBLEND_BOTHSRCALPHA: return "BOTHSRCALPHA";
      case D3DBLEND_BOTHINVSRCALPHA: return "BOTHINVSRCALPHA";
      case D3DBLEND_BLENDFACTOR: return "BLENDFACTOR";
      case D3DBLEND_INVBLENDFACTOR: return "INVBLENDFACTOR";
      default: return "?";
      }
    }

    bool blendFactorReadsAlpha(const DWORD factor) {
      switch (factor) {
      case D3DBLEND_SRCALPHA:
      case D3DBLEND_INVSRCALPHA:
      case D3DBLEND_DESTALPHA:
      case D3DBLEND_INVDESTALPHA:
      case D3DBLEND_SRCALPHASAT:
      case D3DBLEND_BOTHSRCALPHA:
      case D3DBLEND_BOTHINVSRCALPHA:
        return true;
      default:
        return false;
      }
    }

    // Returns Ue3CompositeDomain::multiplyScale for a draw's blend.
    float multiplyBlendScale(const DWORD blendOp, const DWORD srcBlend, const DWORD dstBlend) {
      if (blendOp != D3DBLENDOP_ADD) {
        return 0.0f;
      }
      if ((srcBlend == D3DBLEND_DESTCOLOR && dstBlend == D3DBLEND_ZERO) ||
          (srcBlend == D3DBLEND_ZERO && dstBlend == D3DBLEND_SRCCOLOR)) {
        return 1.0f;
      }
      return srcBlend == D3DBLEND_DESTCOLOR && dstBlend == D3DBLEND_SRCCOLOR ? 2.0f : 0.0f;
    }

    // Caps a live bake's sides at rtx.d3d9.ue3CompositeLiveBakeMaxResolution, since it re-renders every frame.
    void fitLiveBake(Ue3CompositeDomain& domain, const uint32_t maxResolution) {
      const uint32_t cap = std::max(maxResolution, kUe3CompositeMinResolution);
      domain.width = std::min(domain.width, cap);
      domain.height = std::min(domain.height, cap);
    }

    std::string formatBakeSize(const Ue3CompositeDomain& domain) {
      std::string size = str::format(domain.width, "x", domain.height);
      if (domain.width < domain.neededWidth || domain.height < domain.neededHeight) {
        size += str::format(" (capped from ", domain.neededWidth, "x", domain.neededHeight, ")");
      }
      return size;
    }

  }

  const DxsoUe3CompositeShaderInfo& D3D9Rtx::getOrAnalyzeUe3CompositeShader(const XXH64_hash_t psHash, const D3D9CommonShader* pixelShader) {
    auto it = m_ue3CompositeShaders.find(psHash);
    if (it == m_ue3CompositeShaders.end()) {
      it = m_ue3CompositeShaders.emplace(
        psHash, analyzeDxsoUe3CompositeShader(makeDxsoShaderView(pixelShader->GetBytecode(), pixelShader))).first;
    }
    return it->second;
  }

  const char* D3D9Rtx::solveUe3CompositeDomain(const Ue3TextureState& ue3, const DxsoUe3CompositeShaderInfo& info,
                                               const uint32_t texcoordIdx, Ue3CompositeMaterialState& state,
                                               const bool describe, Ue3CompositeDomain& domain, std::string& refusal) {
    auto refuse = [&](const char* reason, const auto&... details) -> const char* {
      if (describe) {
        if constexpr (sizeof...(details) == 0) {
          refusal = reason;
        } else {
          refusal = str::format(details...);
        }
      }
      return reason;
    };

    if (info.refusal != DxsoUe3CompositeRefusal::None) {
      const char* reason = describeDxsoUe3CompositeRefusal(info.refusal);
      return info.refusalDetail.empty() ? refuse(reason) : refuse(reason, reason, " (", info.refusalDetail, ")");
    }
    // Remix derives a blend by colour alone, such as a modulated or additive one, from the surface colour,
    // which the bake supplies. It renders the standard alpha blend by the albedo's alpha,
    // which the bake fills with the shader's. Remix renders no other blend by alpha the way the game does.
    const bool blended = d3d9State().renderStates[D3DRS_ALPHABLENDENABLE];
    const DWORD srcBlend = d3d9State().renderStates[D3DRS_SRCBLEND];
    const DWORD dstBlend = d3d9State().renderStates[D3DRS_DESTBLEND];
    const bool standardAlphaBlend = blended && d3d9State().renderStates[D3DRS_BLENDOP] == D3DBLENDOP_ADD &&
                                    srcBlend == D3DBLEND_SRCALPHA && dstBlend == D3DBLEND_INVSRCALPHA;
    if (blended && !standardAlphaBlend && (blendFactorReadsAlpha(srcBlend) || blendFactorReadsAlpha(dstBlend))) {
      return refuse("alpha blend", "the draw blends by alpha (", describeBlendFactor(srcBlend), ", ",
                    describeBlendFactor(dstBlend),
                    "), and the bake keeps the shader's alpha only for (SRCALPHA, INVSRCALPHA)");
    }
    domain.opacityAlpha = standardAlphaBlend;
    domain.multiplyScale = blended ? multiplyBlendScale(d3d9State().renderStates[D3DRS_BLENDOP], srcBlend, dstBlend) : 0.0f;

    // Decals are not among them: a decal category only changes how the surface layers over the one beneath.
    if (m_activeDrawCallState.testCategoryFlags(InstanceCategories::Sky, InstanceCategories::Particle, InstanceCategories::Beam,
                                                InstanceCategories::Terrain, InstanceCategories::WorldUI,
                                                InstanceCategories::WorldMatte, InstanceCategories::AnimatedWater)) {
      return refuse("the draw is tagged as sky, particle, beam, terrain, world UI or water");
    }
    if (!isUe3CompositeVertexFactory(ue3.vfType)) {
      return refuse("vertex factory", "the ", describeUe3VertexFactory(ue3.vfType),
                    " vertex factory's interpolants are not ones the bake stands in for");
    }
    if (m_uvResolutionMode == UvResolutionMode::LegacyTss) {
      return refuse("the surface's UV set is not proven from the shaders");
    }

    // Records each layer's bound texture and sampler state, which together decide whether a bake is current.
    struct TextureRecord {
      uint32_t stage;
      uint32_t width;
      uint32_t height;
      uint32_t mipLevels;
      XXH64_hash_t imageHash;
      XXH64_hash_t samplerHash;
      uint32_t srgb;
      uint32_t padding;
    };
    static_assert(sizeof(TextureRecord) == 40, "TextureRecord is hashed by memory.");
    std::vector<TextureRecord> textureRecords;

    const PsSamplerTexcoordEntry& entry = *ue3.inferredPsEntry;
    std::vector<Ue3CompositeTiling> layerTilings;
    std::vector<Vector2> colorScales;
    bool emissionLeftOut = false;
    std::string description;
    auto describeLayer = [&](const auto&... parts) {
      if (describe) {
        description += str::format(description.empty() ? "" : ", ", parts...);
      }
    };

    // The surface also needs the sign and offset that do not affect the repeat.
    struct MaskCandidate {
      Vector4 tiling;
      DxsoUe3CompositeMaskLayer layer;
      size_t index;
      size_t descriptionEnd;
    };
    std::vector<MaskCandidate> maskCandidates;

    auto wraps = [&](const uint32_t stage) {
      return d3d9State().samplerStates[stage][D3DSAMP_ADDRESSU] == D3DTADDRESS_WRAP &&
             d3d9State().samplerStates[stage][D3DSAMP_ADDRESSV] == D3DTADDRESS_WRAP;
    };
    auto sharesSurfaceLanes = [&](const PsSamplerUvOrigin& origin) {
      return origin.semanticIndex == texcoordIdx &&
             (origin.compU == m_texcoordCompU || origin.compU == m_texcoordCompV ||
              origin.compV == m_texcoordCompU || origin.compV == m_texcoordCompV);
    };
    auto resolveTiling = [&](const PsSamplerUvOrigin& read, Vector4& tiling) {
      return resolveUe3PsAffineTerm(read.affineU.scale, 1.0f, tiling.x) &&
             resolveUe3PsAffineTerm(read.affineV.scale, 1.0f, tiling.y) &&
             resolveUe3PsAffineTerm(read.affineU.offset, 0.0f, tiling.z) &&
             resolveUe3PsAffineTerm(read.affineV.offset, 0.0f, tiling.w);
    };

    // A secondary layer has no period in the surface's UVs. Trace the vertex input instead.
    // Only one such mapping can drive Game Tiling, even when several samplers use it.
    uint32_t secondarySet = UINT32_MAX;
    Vector4 secondaryTransform(0.0f);
    bool conflictingMappings = false;
    bool secondaryLighting = false;
    std::optional<uint8_t> detailStage;
    size_t detailDescriptionEnd = 0;
    auto resolveSecondary = [&](const PsSamplerUvOrigin& origin, const uint32_t stage) {
      if (blended || info.hasTexkill || !wraps(stage) || sharesSurfaceLanes(origin) ||
          !origin.sitesAgree || origin.invalidSiteCount || origin.preferredHighestFrequencySite ||
          origin.compU == origin.compV || origin.affineU.hasCross || origin.affineV.hasCross) {
        return false;
      }
      const auto* pTrace = traceUe3SecondaryUv(origin);
      Vector4 vertex;
      Vector4 pixel;
      if (pTrace == nullptr || !resolveUe3VertexUvTransform(*pTrace, vertex) || !resolveTiling(origin, pixel)) {
        return false;
      }
      const Vector4 transform(vertex.x * pixel.x, vertex.y * pixel.y,
                              vertex.z * pixel.x + pixel.z, vertex.w * pixel.y + pixel.w);
      if (!std::isfinite(transform.x) || !std::isfinite(transform.y) || !std::isfinite(transform.z) || !std::isfinite(transform.w) ||
          transform.x == 0.0f || transform.y == 0.0f) {
        return false;
      }
      if (secondarySet != UINT32_MAX && (secondarySet != pTrace->iaTexcoordIndex || secondaryTransform != transform)) {
        return false;
      }
      secondarySet = pTrace->iaTexcoordIndex;
      secondaryTransform = transform;
      return true;
    };

    for (const DxsoUe3CompositeLayer& layer : info.layers) {
      const uint32_t stage = layer.sampler;
      D3D9CommonTexture* texture =
        (stage < SamplerCount && d3d9State().textures[stage] != nullptr) ? GetCommonTexture(d3d9State().textures[stage]) : nullptr;
      if (texture == nullptr || texture->GetImage() == nullptr) {
        return refuse("unbound layer", "layer s", stage, " (", layer.name, ") has no texture bound");
      }
      const D3D9_COMMON_TEXTURE_DESC* desc = texture->Desc();

      TextureRecord record = {};
      record.stage = stage;
      record.width = desc->Width;
      record.height = desc->Height;
      record.mipLevels = desc->MipLevels;
      record.imageHash = texture->GetImage()->getHash();
      record.samplerHash = D3D9SamplerKeyHash {}(m_parent->CreateSamplerKey(stage));
      record.srgb = d3d9State().samplerStates[stage][D3DSAMP_SRGBTEXTURE] & 0x1u;
      textureRecords.push_back(record);

      const char* roles =
        layer.contributesColor()
          ? (layer.emissive && layer.diffuse ? "diffuse+emissive" : layer.emissive ? "emissive" : "diffuse")
          : layer.opacity ? "opacity" : "coordinate";

      if (layer.isCube) {
        // A cube map is looked up by a view or reflection vector, which is constant over the bake.
        if (entry.samplerUvOrigin[stage].originValid) {
          return refuse("cube layer coordinate", "cube layer s", stage, " (", layer.name, ") reads a texture coordinate");
        }
        describeLayer("s", stage, " ", layer.name, " cube ", roles, " (face-on)");
        continue;
      }

      const PsSamplerUvOrigin& origin = entry.samplerUvOrigin[stage];
      const std::vector<const PsSamplerUvOrigin*> reads = findLayerReads(entry, stage);
      const bool readsSurfaceUvSet =
        !reads.empty() && origin.semanticIndex == texcoordIdx &&
        origin.compU == m_texcoordCompU && origin.compV == m_texcoordCompV;
      const bool emits = layer.emissive && info.lighting != DxsoUe3CompositeLighting::Unlit;
      if (!readsSurfaceUvSet && !reads.empty() && !sharesSurfaceLanes(origin) &&
          (layer.contributesColor() || layer.steersOnlyCubes) && !layer.opacity) {
        // The fallback bake averages texture reads on other UVs. Its steep ramp cannot stand in for a
        // coordinate used directly in colour arithmetic. See "Independent UV sets" in UE3Compatibility.md.
        const uint8_t averagedLanes = uint8_t((1u << (origin.compU & 3u)) | (1u << (origin.compV & 3u)));
        if (origin.semanticIndex < info.colorTexcoordLanes.size() &&
            (info.colorTexcoordLanes[origin.semanticIndex] & averagedLanes)) {
          return refuse("averaged UV set in the colour", "the colour computes with TEXCOORD", uint32_t(origin.semanticIndex),
                        " itself as well as through layer s", stage, " (", layer.name,
                        "), and the bake can only average that UV set");
        }
        domain.averagedLanes.push_back({ origin.semanticIndex, origin.compU, origin.compV });
        domain.averagedSamplerMask |= 1u << stage;
        emissionLeftOut |= emits;
        const char* pTreatment = emits && !layer.diffuse
          ? "emission left out"
          : emits ? "averaged, emission left out" : "averaged";
        describeLayer("s", stage, " ", layer.name, " ", desc->Width, "x", desc->Height, " ", roles, " on another UV set (",
                      pTreatment, ")");

        // A second diffuse read can disagree with the factor's mapping even when it is not itself a factor.
        if (layer.diffuse) {
          if (!resolveSecondary(origin, stage)) {
            conflictingMappings = true;
          } else if (layer.diffuseFactor && getRemixSampleView(texture, false) != nullptr) {
            conflictingMappings |= detailStage.has_value();
            detailStage = layer.sampler;
            detailDescriptionEnd = description.size();
          }
        }
        continue;
      }
      if (!readsSurfaceUvSet && !origin.originValid && emits && !layer.diffuse && !layer.opacity) {
        // An emitting layer read from a coordinate the bake cannot place is the same in both passes, so it
        // cancels out of the albedo, and its emission is left out.
        emissionLeftOut = true;
        describeLayer("s", stage, " ", layer.name, " ", desc->Width, "x", desc->Height, " ", roles,
                      " without a provable UV origin (emission left out)");
        continue;
      }
      if (reads.empty()) {
        return refuse("layer UV origin", "layer s", stage, " (", layer.name,
                      ") has no provable UV origin on one UV set");
      }
      if (origin.semanticIndex != texcoordIdx || origin.compU != m_texcoordCompU || origin.compV != m_texcoordCompV) {
        return refuse("layer UV set", "layer s", stage, " (", layer.name, ") reads TEXCOORD", uint32_t(origin.semanticIndex),
                      " (", uint32_t(origin.compU), ",", uint32_t(origin.compV), ") but the surface reads TEXCOORD",
                      texcoordIdx, " (", uint32_t(m_texcoordCompU), ",", uint32_t(m_texcoordCompV), ")");
      }

      // Holds each read's scale and offset. The repeat covers every tiling a layer is read at,
      // as a waterfall reads its foam at four.
      std::vector<Vector4> tilings;
      for (const PsSamplerUvOrigin* read : reads) {
        if (!read->affineExact || read->affineU.hasCross || read->affineV.hasCross) {
          return refuse("layer tiling", "layer s", stage, " (", layer.name,
                        ") is not an exact axis-aligned tiling of the surface's UV set");
        }
        Vector4 tiling;
        if (!resolveTiling(*read, tiling)) {
          return refuse("layer tiling constants", "layer s", stage, " (", layer.name,
                        ")'s tiling does not resolve against the draw's constants");
        }
        tilings.push_back(tiling);
      }

      // The surface reads a lifted mask through a wrapping sampler, so only a mask the game wraps is lifted.
      // A blended draw keeps its masks in the bake, since its opacity follows the albedo and opacity
      // micromaps read only the baked one.
      const auto mask = std::find_if(info.maskLayers.begin(), info.maskLayers.end(),
                                     [&](const DxsoUe3CompositeMaskLayer& m) { return m.sampler == stage; });
      const bool canLift = mask != info.maskLayers.end() && wraps(stage) && !blended &&
                           tilings.size() == 1 && getRemixSampleView(texture, false) != nullptr;
      describeLayer("s", stage, " ", layer.name, " ", desc->Width, "x", desc->Height, " ", TilingsText { tilings }, " ", roles);
      if (canLift) {
        maskCandidates.push_back({ tilings.front(), *mask, layerTilings.size(), description.size() });
      }

      // A layer that steers another texture's lookup also contributes to the bake's resolution.
      for (const Vector4& tiling : tilings) {
        layerTilings.push_back({ tiling.x, tiling.y, canLift, desc->Width, desc->Height });
        if (layer.contributesColor()) {
          colorScales.push_back(Vector2(tiling.x, tiling.y));
        }
      }
    }

    // A lighting-only read can establish the second mapping without contributing to the bake's repeat.
    for (const DxsoUe3CompositeLightingLayer& layer : info.lightingLayers) {
      const uint32_t stage = layer.sampler;
      D3D9CommonTexture* texture = stage < SamplerCount && d3d9State().textures[stage] != nullptr
        ? GetCommonTexture(d3d9State().textures[stage])
        : nullptr;
      if (texture == nullptr) {
        continue;
      }
      const PsSamplerUvOrigin& origin = entry.samplerUvOrigin[stage];
      float scaleU = 1.0f;
      float scaleV = 1.0f;
      const bool tilesSurfaceUvSet =
        origin.originValid && origin.sitesAgree && origin.semanticIndex == texcoordIdx &&
        origin.compU == m_texcoordCompU && origin.compV == m_texcoordCompV &&
        origin.affineExact && !origin.affineU.hasCross && !origin.affineV.hasCross &&
        resolveUe3PsAffineTerm(origin.affineU.scale, 1.0f, scaleU) && resolveUe3PsAffineTerm(origin.affineV.scale, 1.0f, scaleV);
      if (!tilesSurfaceUvSet) {
        if (resolveSecondary(origin, stage)) {
          secondaryLighting = true;
          describeLayer("s", stage, " ", layer.name, " ", TilingText { secondaryTransform.x, secondaryTransform.y },
                        " lighting on IA TEXCOORD", secondarySet);
        } else {
          conflictingMappings |= origin.originValid && !sharesSurfaceLanes(origin);
          describeLayer("s", stage, " ", layer.name, " lighting (not a tiling of the surface's UV set)");
        }
        continue;
      }
      domain.lightingScales.push_back(Vector2(std::abs(scaleU), std::abs(scaleV)));
      describeLayer("s", stage, " ", layer.name, " ", texture->Desc()->Width, "x", texture->Desc()->Height, " ",
                    TilingText { scaleU, scaleV }, " lighting");
    }

    if (layerTilings.empty()) {
      return refuse("no layer reads the surface's UV set");
    }

    // Simple lightmap compiles can omit a normal map that another compile of the same material samples.
    std::vector<Vector2> lightingScales = state.lightingScales;
    for (const Vector2& scale : domain.lightingScales) {
      if (std::find(lightingScales.begin(), lightingScales.end(), scale) == lightingScales.end()) {
        lightingScales.push_back(scale);
      }
    }

    const uint32_t maxResolution = std::max(m_frameOptions.ue3CompositeMaxResolution, kUe3CompositeMinResolution);
    const Ue3CompositeRepeat repeat = solveUe3CompositeRepeat(layerTilings, lightingScales, maxResolution);
    if (repeat.u <= 0.0f || repeat.v <= 0.0f) {
      return refuse("no common repeat", "the layer tilings do not repeat together within ", kUe3CompositeMaxPeriodMultiple,
                    " repeats of the coarsest [", description, "]");
    }
    if (describe && repeat.lightingLeftOut) {
      description += ", lighting layers left out of the repeat";
    }

    if (repeat.mask) {
      const auto mask = std::find_if(maskCandidates.begin(), maskCandidates.end(),
                                     [&](const MaskCandidate& candidate) { return candidate.index == *repeat.mask; });
      assert(mask != maskCandidates.end());
      const float maskScaleU = mask->tiling.x * repeat.u;
      const float maskScaleV = mask->tiling.y * repeat.v;
      domain.mask = Ue3CompositeDomain::LiftedMask {
        mask->layer.sampler, mask->layer.channel, mask->layer.degree,
        Vector4(maskScaleU, maskScaleV, mask->tiling.z, mask->tiling.w),
        Vector2i(int(solveUe3CompositeMaskCaptureRepeat(maskScaleU)), int(solveUe3CompositeMaskCaptureRepeat(maskScaleV))) };
      if (describe) {
        description.insert(mask->descriptionEnd,
                           str::format(mask->layer.degree == 2 ? " (quadratic mask ." : " (mask .",
                                       "xyzw"[mask->layer.channel & 3u], ", blended at render time)"));
      }
    }

    domain.neededWidth = repeat.neededWidth;
    domain.neededHeight = repeat.neededHeight;
    domain.width = std::min(domain.neededWidth, maxResolution);
    domain.height = std::min(domain.neededHeight, maxResolution);
    domain.period = Vector2(repeat.u, repeat.v);

    // The bake spans one period of the interpolant. Apply the vertex shader's affine only for mesh UVs.
    Vector4 transform(1.0f, 1.0f, 0.0f, 0.0f);
    if (m_uvResolutionMode == UvResolutionMode::ProvenIa && m_ue3UvFacts.vsAffineFold) {
      transform = Vector4(m_ue3UvFacts.vsScaleU, m_ue3UvFacts.vsScaleV, m_ue3UvFacts.vsOffsetU, m_ue3UvFacts.vsOffsetV);
    }
    domain.transform = transform / Vector4(repeat.u, repeat.v, repeat.u, repeat.v);

    // A diffuse factor can establish the second mapping when the compile omits its lighting reads.
    const bool hasSecondary = !domain.mask && !conflictingMappings &&
      (secondaryLighting || (detailStage && lightingScales.empty()));

    // A panner must not allocate a new surface extension every frame. Its offsets do not enter the bake key.
    auto& mappings = state.secondaryMappings;
    if (hasSecondary && !describe && mappings.size() <= kUe3CompositeMaxConstantSetsPerMaterial) {
      const Vector4 transforms[] = { domain.transform, secondaryTransform };
      const XXH64_hash_t mapping = XXH3_64bits(transforms, sizeof(transforms));
      if (std::find(mappings.begin(), mappings.end(), mapping) == mappings.end()) {
        mappings.push_back(mapping);
        if (mappings.size() > kUe3CompositeMaxConstantSetsPerMaterial) {
          Logger::warn(str::format("[RTX-Compatibility][UE3-Composite] materialHash=0x", std::hex,
            m_activeDrawCallState.materialData.getHash(), std::dec, " has more than ", kUe3CompositeMaxConstantSetsPerMaterial,
            " secondary UV mappings. It keeps the averaged bake."));
        }
      }
    }

    // A lifted mask takes the material's one extra layer. Otherwise a separate RGB factor can use it.
    if (hasSecondary && mappings.size() <= kUe3CompositeMaxConstantSetsPerMaterial) {
      domain.secondaryTexcoordSet = secondarySet;
      domain.secondaryTransform = secondaryTransform;
      if (detailStage) {
        domain.mask.emplace();
        domain.mask->stage = *detailStage;
        if (describe) {
          description.insert(detailDescriptionEnd - 1, " in the fallback bake, RGB multiplied at render time");
        }
      }
      describeLayer("Game Tiling on IA TEXCOORD", secondarySet, " ", TilingText { secondaryTransform.x, secondaryTransform.y },
                    " offset=(", secondaryTransform.z, ",", secondaryTransform.w, ")");
    } else if (conflictingMappings && secondarySet != UINT32_MAX) {
      describeLayer("no unique secondary mapping");
    } else if (hasSecondary) {
      describeLayer("secondary mapping varies too often");
    } else if (!domain.mask && detailStage && !lightingScales.empty()) {
      describeLayer("lighting uses the primary UV set");
    }
    domain.layered = std::any_of(colorScales.begin(), colorScales.end(), [&](const Vector2& s) {
      return std::abs(s.x - colorScales.front().x) > 1e-4f || std::abs(s.y - colorScales.front().y) > 1e-4f;
    });
    domain.layered |= domain.secondaryTexcoordSet != UINT32_MAX && detailStage.has_value();
    domain.storeEmission = m_frameOptions.ue3CompositeEmission && info.hasEmissive &&
                           info.lighting != DxsoUe3CompositeLighting::Unlit && !emissionLeftOut && domain.multiplyScale == 0.0f;
    domain.texturesHash = textureRecords.empty()
      ? kEmptyHash
      : XXH3_64bits(textureRecords.data(), textureRecords.size() * sizeof(TextureRecord));
    domain.description = std::move(description);
    return nullptr;
  }

  Rc<DxvkShader> D3D9Rtx::getOrBuildUe3CompositeVertexShader(const D3D9CommonShader* pixelShader, const DxsoUe3CompositeShaderInfo& info,
                                                              const Ue3CompositeDomain& domain, const uint32_t texcoordIdx,
                                                              const float vertexLightmap) {
    // The bake's vertex shader writes every input the pixel shader declares, at the linker slot it reads it from.
    // UE3's base pass interpolants are stood in for as a surface seen face-on. TEXCOORD5 is PixelPosition,
    // TEXCOORD6 CameraVector_FogA and TEXCOORD7 SkyVector, all in tangent space (BasePassPixelShader.usf).
    // COLOR0/COLOR1 are the vertex colour or, under WORLD_COORDS, the [0,1]-encoded tangent basis.
    const DxsoIsgn& isgn = pixelShader->GetIsgn();
    std::vector<BakeInterpolant> interpolants;
    for (uint32_t i = 0; i < isgn.elemCount; i++) {
      const DxsoIsgnEntry& element = isgn.elems[i];
      BakeInterpolant interpolant;
      interpolant.slot = element.slot;
      if (element.semantic.usage == DxsoUsage::Texcoord) {
        if (element.semantic.usageIndex == 6) {
          interpolant.value = Vector4(0.0f, 0.0f, 1.0f, 1.0f);
        } else if (element.semantic.usageIndex == 7) {
          interpolant.value = Vector4(0.0f, 0.0f, 1.0f, 0.0f);
        }
        for (const Ue3CompositeDomain::AveragedLanes& averaged : domain.averagedLanes) {
          if (averaged.semanticIndex == element.semantic.usageIndex) {
            interpolant.lanes[averaged.compU & 3u] = BakeLane_AveragedU;
            interpolant.lanes[averaged.compV & 3u] = BakeLane_AveragedV;
          }
        }
        if (element.semantic.usageIndex == texcoordIdx) {
          interpolant.lanes[m_texcoordCompU & 3u] = BakeLane_RampU;
          interpolant.lanes[m_texcoordCompV & 3u] = BakeLane_RampV;
        }
      } else if (element.semantic.usage == DxsoUsage::Color) {
        interpolant.value = !info.worldCoords ? Vector4(1.0f, 1.0f, 1.0f, 1.0f)
                          : element.semantic.usageIndex == 0 ? Vector4(0.5f, 0.5f, 1.0f, 1.0f)
                          : Vector4(1.0f, 0.5f, 0.5f, 1.0f);
      }
      if (readsVertexLightmap(info.vertexLightmapInputMask, element)) {
        interpolant.value = Vector4(vertexLightmap, vertexLightmap, vertexLightmap, vertexLightmap);
      }
      // The alpha output reads this register's w, which is 1 wherever the shader did not clip.
      if (int32_t(element.regNumber) == info.alphaInputRegister) {
        interpolant.value.w = 1.0f;
      }
      // A translucent material bakes unfogged, as Color * 1 + 0.
      if (int32_t(element.regNumber) == info.fogInputRegister) {
        interpolant.value = Vector4(0.0f, 0.0f, 0.0f, 1.0f);
      }
      if (interpolant.slot < 32) {
        interpolants.push_back(interpolant);
      }
    }

    XXH64_hash_t key = XXH3_64bits(&domain.period, sizeof(domain.period));
    if (!interpolants.empty()) {
      key = XXH3_64bits_withSeed(interpolants.data(), interpolants.size() * sizeof(BakeInterpolant), key);
    }
    Rc<DxvkShader>& shader = m_ue3CompositeVertexShaders[key];
    if (shader == nullptr) {
      shader = buildBakeVertexShader(interpolants, domain.period);
    }
    return shader;
  }

  std::shared_ptr<const Ue3CompositeBakeRequest> D3D9Rtx::buildUe3CompositeRequest(const Ue3TextureState& ue3,
                                                                                   const DxsoUe3CompositeShaderInfo& info,
                                                                                   const Ue3CompositeDomain& domain,
                                                                                   const uint32_t texcoordIdx,
                                                                                   const XXH64_hash_t key,
                                                                                   const bool live) {
    const LegacyMaterialData& material = m_activeDrawCallState.materialData;
    auto request = std::make_shared<Ue3CompositeBakeRequest>();
    request->key = key;
    request->live = live;
    const uint64_t lineage[] = {
      material.getHash(), ue3.inferredPsHash, texcoordIdx, (uint64_t(m_texcoordCompU) << 8) | uint64_t(m_texcoordCompV),
    };
    request->lineage = XXH3_64bits(lineage, sizeof(lineage));
    request->materialHash = material.getHash();
    request->textureSetShaderHash = material.getTextureSetAndShaderHash();
    request->pickTextureHash = material.getColorTexture().getImageHash();
    request->width = domain.width;
    request->height = domain.height;
    request->period = domain.period;
    // A multiplying draw multiplies by its whole output, emission included.
    request->emissivePass = info.hasEmissive && info.lighting != DxsoUe3CompositeLighting::Unlit && domain.multiplyScale == 0.0f;
    request->storeEmission = domain.storeEmission;
    request->multiplyScale = domain.multiplyScale;
    request->opacityAlpha = domain.opacityAlpha;
    request->uniformEmission = request->emissivePass &&
      std::none_of(info.layers.begin(), info.layers.end(), [](const DxsoUe3CompositeLayer& layer) { return layer.emissive; });
    request->albedoIsEmission = info.lighting == DxsoUe3CompositeLighting::Unlit && domain.multiplyScale == 0.0f;
    request->coverageFromAlpha = info.hasTexkill;

    auto setRegisters = [&](const int32_t reg, const uint32_t count, const Vector4& diffusePass, const Vector4& emissivePass) {
      if (reg < 0) {
        return;
      }
      for (uint32_t r = uint32_t(reg); r < uint32_t(reg) + count && r < caps::MaxFloatConstantsPS; r++) {
        request->constants.push_back({ r, diffusePass, emissivePass });
      }
    };
    const Vector4 zero(0.0f, 0.0f, 0.0f, 0.0f);
    switch (info.lighting) {
    case DxsoUe3CompositeLighting::AmbientConstant:
      // With the sky light off and the lightmap scaled to nothing, this compile outputs Emissive + DiffuseColor * AmbientColor.
      setRegisters(info.ambientColorAndSkyFactorRegister, 1, Vector4(1.0f, 1.0f, 1.0f, 0.0f), zero);
      setRegisters(info.lightMapScaleRegister, info.lightMapScaleCount, zero, zero);
      break;
    case DxsoUe3CompositeLighting::SimpleLightmap:
      // This compile outputs Emissive + pow(1, DiffusePower) * DiffuseColorNormalized through a white lightmap.
      setRegisters(info.ambientColorAndSkyFactorRegister, 1, zero, zero);
      setRegisters(info.lightMapScaleRegister, info.lightMapScaleCount, Vector4(1.0f, 1.0f, 1.0f, 1.0f), zero);
      for (uint32_t s = 0; s < 32; s++) {
        if ((info.lightmapTextureSamplerMask >> s) & 1u) {
          const auto shaderSampler = RemapStateSamplerShader(s);
          request->whiteTextureSlots.push_back(
            computeResourceSlotId(shaderSampler.first, DxsoBindingType::Image, uint32_t(shaderSampler.second)));
        }
      }
      break;
    case DxsoUe3CompositeLighting::SimpleVertexLightmap:
      // This compile outputs Emissive + Diffuse through the lighting interpolant, which the bake's vertex shaders set.
      setRegisters(info.ambientColorAndSkyFactorRegister, 1, zero, zero);
      setRegisters(info.lightMapScaleRegister, info.lightMapScaleCount, zero, zero);
      break;
    case DxsoUe3CompositeLighting::Unlit:
      break;
    }
    setRegisters(info.upperSkyColorRegister, 1, zero, zero);
    setRegisters(info.lowerSkyColorRegister, 1, zero, zero);

    if (const DxsoUe3FlowShaderInfo* flow = getUe3FlowShaderForBake(ue3)) {
      for (uint32_t s = 0; s < caps::MaxTexturesPS; s++) {
        if ((flow->flowSamplerMask >> s) & 1u) {
          const auto shaderSampler = RemapStateSamplerShader(s);
          request->flatNormalTextureSlots.push_back(
            computeResourceSlotId(shaderSampler.first, DxsoBindingType::Image, uint32_t(shaderSampler.second)));
        }
      }
    }

    if (domain.mask.has_value()) {
      const uint32_t stage = domain.mask->stage;
      Ue3CompositeBakeRequest::Mask mask;
      const auto shaderSampler = RemapStateSamplerShader(stage);
      mask.slot = computeResourceSlotId(shaderSampler.first, DxsoBindingType::Image, uint32_t(shaderSampler.second));
      mask.texture = TextureRef(getRemixSampleView(GetCommonTexture(d3d9State().textures[stage]), false));
      mask.isSrgb = (d3d9State().samplerStates[stage][D3DSAMP_SRGBTEXTURE] & 0x1u) != 0;
      mask.channel = domain.mask->channel;
      mask.degree = domain.mask->degree;
      mask.secondaryUv = domain.secondaryTexcoordSet != UINT32_MAX;
      mask.transform = domain.mask->transform;
      mask.captureRepeat = domain.mask->captureRepeat;
      request->mask = std::move(mask);
    }

    request->psConstantBufferSlot =
      computeResourceSlotId(DxsoProgramType::PixelShader, DxsoBindingType::ConstantBuffer, DxsoConstantBuffers::PSConstantBuffer);
    request->psFloatConstantsOffset = uint32_t(offsetof(D3D9ShaderConstantsPS, fConsts));
    request->vertexShader = getOrBuildUe3CompositeVertexShader(ue3.inferredPs, info, domain, texcoordIdx, 1.0f);
    if (info.lighting == DxsoUe3CompositeLighting::SimpleVertexLightmap && request->emissivePass) {
      request->emissiveVertexShader = getOrBuildUe3CompositeVertexShader(ue3.inferredPs, info, domain, texcoordIdx, 0.0f);
    }
    request->description = domain.description;
    return request;
  }

  bool D3D9Rtx::isUe3CompositeTagged(const fast_unordered_set& tags, const Ue3TextureState& ue3) {
    const LegacyMaterialData& material = m_activeDrawCallState.materialData;
    const XXH64_hash_t textureSetShaderHash = material.getTextureSetAndShaderHash();
    const XXH64_hash_t pickHash = material.getColorTexture().getImageHash();
    if (lookupHash(tags, material.getHash()) ||
        (textureSetShaderHash != kEmptyHash && lookupHash(tags, textureSetShaderHash)) ||
        (pickHash != kEmptyHash && lookupHash(tags, pickHash))) {
      return true;
    }

    // Any of its layers counts too, because the bake renders all of them and a mask or emissive layer can
    // win the pick. The shader is only analysed once a tagged texture is bound, to tell whether it is a layer.
    auto isStageTagged = [&](const uint32_t stage) {
      D3D9CommonTexture* texture =
        d3d9State().textures[stage] != nullptr ? GetCommonTexture(d3d9State().textures[stage]) : nullptr;
      return texture != nullptr && texture->GetImage() != nullptr && lookupHash(tags, texture->GetImage()->getHash());
    };
    bool anyStageTagged = false;
    for (uint32_t stage = 0; stage < caps::MaxTexturesPS && !anyStageTagged; stage++) {
      anyStageTagged = isStageTagged(stage);
    }
    if (!anyStageTagged) {
      return false;
    }
    const DxsoUe3CompositeShaderInfo& info = getOrAnalyzeUe3CompositeShader(ue3.inferredPsHash, ue3.inferredPs);
    return std::any_of(info.layers.begin(), info.layers.end(), [&](const DxsoUe3CompositeLayer& layer) {
      return layer.sampler < caps::MaxTexturesPS && isStageTagged(layer.sampler);
    });
  }

  uint32_t D3D9Rtx::selectUe3CompositeUvStage(const Ue3TextureState& ue3, const uint32_t pickStage) {
    m_ue3CompositeTagged = false;
    const fast_unordered_set& tags = *m_frameOptions.ue3CompositeMaterialTextures;
    if (!m_frameOptions.ue3EngineMode || tags.empty() || ue3.inferredPs == nullptr || ue3.inferredPsEntry == nullptr ||
        m_activeDrawCallState.materialData.getHash() == kEmptyHash) {
      return pickStage;
    }
    m_ue3CompositeTagged = isUe3CompositeTagged(tags, ue3);
    if (!m_ue3CompositeTagged || pickStage >= caps::MaxTexturesPS) {
      return pickStage;
    }
    const DxsoUe3CompositeShaderInfo& info = getOrAnalyzeUe3CompositeShader(ue3.inferredPsHash, ue3.inferredPs);
    if (info.refusal != DxsoUe3CompositeRefusal::None) {
      return pickStage;
    }

    // The bake covers one repeat of the UV set its diffuse layers read (its colour layers', when none is
    // lit), so that is the set the surface has to read, whichever layer won the pick. A diffuse pick
    // keeps its own set. A separate detail layer never moves the bake to its UV set.
    const PsSamplerTexcoordEntry& entry = *ue3.inferredPsEntry;
    const PsSamplerUvOrigin& pickOrigin = entry.samplerUvOrigin[pickStage];
    const bool pickIsDiffuse = std::any_of(info.layers.begin(), info.layers.end(), [&](const DxsoUe3CompositeLayer& layer) {
      return layer.sampler == pickStage && layer.diffuse && !layer.isCube;
    });
    if (pickIsDiffuse && !findLayerReads(entry, pickStage).empty()) {
      return pickStage;
    }
    for (const bool diffuseOnly : { true, false }) {
      for (const DxsoUe3CompositeLayer& layer : info.layers) {
        if (layer.isCube || layer.sampler >= caps::MaxTexturesPS ||
            !(diffuseOnly ? layer.diffuse : layer.contributesColor())) {
          continue;
        }
        const PsSamplerUvOrigin& origin = entry.samplerUvOrigin[layer.sampler];
        if (findLayerReads(entry, layer.sampler).empty()) {
          continue;
        }
        const bool pickReadsSameSet = pickOrigin.originValid && pickOrigin.semanticIndex == origin.semanticIndex &&
                                      pickOrigin.compU == origin.compU && pickOrigin.compV == origin.compV;
        return pickReadsSameSet ? pickStage : uint32_t(layer.sampler);
      }
    }
    return pickStage;
  }

  bool D3D9Rtx::resolveUe3Composite(const Ue3TextureState& ue3, const uint32_t texcoordIdx) {
    const bool tagged = m_ue3CompositeTagged;
    const bool logging = m_frameOptions.ue3LogCompositeMaterials;
    if (!m_frameOptions.ue3EngineMode || (!tagged && !logging) ||
        ue3.inferredPs == nullptr || ue3.inferredPsEntry == nullptr) {
      return false;
    }

    const LegacyMaterialData& material = m_activeDrawCallState.materialData;
    const XXH64_hash_t materialHash = material.getHash();
    if (materialHash == kEmptyHash) {
      return false;
    }
    const XXH64_hash_t textureSetShaderHash = material.getTextureSetAndShaderHash();
    const XXH64_hash_t pickHash = material.getColorTexture().getImageHash();

    Ue3CompositeMaterialState& state = m_ue3CompositeMaterials[materialHash];
    if (!tagged) {
      if (state.candidateChecked) {
        return false;
      }
      state.candidateChecked = true;
    } else if (state.refused) {
      return false;
    }

    ScopedCpuProfileZoneN("UE3 composite material");
    const DxsoUe3CompositeShaderInfo& info = getOrAnalyzeUe3CompositeShader(ue3.inferredPsHash, ue3.inferredPs);
    Ue3CompositeDomain domain;
    std::string refusal;

    if (!tagged) {
      if (solveUe3CompositeDomain(ue3, info, texcoordIdx, state, true, domain, refusal) == nullptr && domain.layered) {
        Logger::info(str::format(
          "[RTX-Compatibility][UE3-Composite] Candidate materialHash=0x", std::hex, materialHash,
          " textureSetShader=0x", textureSetShaderHash, " pick=0x", pickHash, std::dec,
          " is built from layers at different tilings [", domain.description, "], repeating every (",
          domain.period.x, ",", domain.period.y, ") for a ", formatBakeSize(domain),
          " bake: list one of its hashes in rtx.ue3CompositeMaterialTextures to render the whole composite."));
      }
      return false;
    }

    // Only the log and a new request read the descriptions, so the draws of a known key solve without them.
    if (const char* reason = solveUe3CompositeDomain(ue3, info, texcoordIdx, state, false, domain, refusal)) {
      const XXH64_hash_t refusalKey = XXH3_64bits(reason, std::strlen(reason));
      if (state.loggedRefusal != refusalKey) {
        state.loggedRefusal = refusalKey;
        Ue3CompositeDomain described;
        solveUe3CompositeDomain(ue3, info, texcoordIdx, state, true, described, refusal);
        Logger::warn(str::format(
          "[RTX-Compatibility][UE3-Composite] materialHash=0x", std::hex, materialHash, " pick=0x", pickHash, std::dec,
          " is tagged in rtx.ue3CompositeMaterialTextures but cannot be baked: ", refusal,
          ". It renders its albedo pick."));
      }
      return false;
    }

    // A compile that samples a lighting layer the material has not drawn with before moves every compile's repeat,
    // which is not a conflict between two materials sharing one hash.
    bool newLightingScale = false;
    for (const Vector2& scale : domain.lightingScales) {
      if (std::find(state.lightingScales.begin(), state.lightingScales.end(), scale) == state.lightingScales.end()) {
        state.lightingScales.push_back(scale);
        newLightingScale = true;
      }
    }
    if (newLightingScale) {
      state.hasDomain = false;
    }

    // The bake key excludes panners that only move flat flow samples or averaged layers.
    // Live bakes read all material constants again every frame.
    const DxsoUe3FlowShaderInfo* const flow = getUe3FlowShaderForBake(ue3);
    auto isFlowOnlyRegister = [&](const uint32_t reg) {
      return flow != nullptr &&
             std::find(flow->exclusiveOffsetRegisters.begin(), flow->exclusiveOffsetRegisters.end(), reg) != flow->exclusiveOffsetRegisters.end();
    };
    auto movesOnlyAveragedLayers = [&](const uint32_t reg) {
      const auto constant = std::find_if(info.coordinateConstants.begin(), info.coordinateConstants.end(),
                                         [&](const DxsoUe3CompositeCoordinateConstant& c) { return c.reg == reg; });
      return constant != info.coordinateConstants.end() && constant->samplerMask != 0 &&
             (constant->samplerMask & ~domain.averagedSamplerMask) == 0;
    };
    XXH3_state_t* const hashState = getThreadLocalXxh3State();
    XXH64_hash_t constantsHash = kEmptyHash;
    if (hashState != nullptr && !info.materialConstantRegisters.empty()) {
      XXH3_64bits_reset(hashState);
      for (const uint32_t reg : info.materialConstantRegisters) {
        if (reg < caps::MaxFloatConstantsPS && !isFlowOnlyRegister(reg) && !movesOnlyAveragedLayers(reg)) {
          XXH3_64bits_update(hashState, &d3d9State().psConsts.fConsts[reg], sizeof(Vector4));
        }
      }
      constantsHash = XXH3_64bits_digest(hashState);
    }

    // A live bake shows one set of values each frame, so it cannot stand in for draws that differ in them.
    if (state.constantsFrame != m_ue3FrameCounter) {
      state.constantsFrame = m_ue3FrameCounter;
      state.frameShaderHash = ue3.inferredPsHash;
      state.frameConstantsHash = constantsHash;
    } else if (state.frameShaderHash == ue3.inferredPsHash && state.frameConstantsHash != constantsHash) {
      state.variesPerDraw = true;
    }
    const bool manyValues =
      state.live || (state.constantSets.insert(constantsHash).second &&
                     state.constantSets.size() > kUe3CompositeMaxConstantSetsPerMaterial);
    if (manyValues && state.variesPerDraw) {
      state.refused = true;
      Logger::warn(str::format(
        "[RTX-Compatibility][UE3-Composite] materialHash=0x", std::hex, materialHash, " pick=0x", pickHash, std::dec,
        " has been drawn with more than ", kUe3CompositeMaxConstantSetsPerMaterial,
        " different values of its material constants, two of them in one frame, as instances that differ are. "
        "Neither a bake for each value nor one live bake can show them, so it renders its albedo pick from now on."));
      return false;
    }
    if (manyValues && !state.live) {
      state.live = true;
      state.constantSets.clear();
      Logger::info(str::format(
        "[RTX-Compatibility][UE3-Composite] materialHash=0x", std::hex, materialHash, " pick=0x", pickHash, std::dec,
        " has been drawn with ", kUe3CompositeMaxConstantSetsPerMaterial + 1,
        " different values of its material constants, so one of them is animating (a panner or a time-driven tint). "
        "It bakes live from now on, re-rendering every frame within rtx.d3d9.ue3CompositeLiveBakeTexelsPerFrame."));
    }
    if (state.live) {
      fitLiveBake(domain, m_frameOptions.ue3CompositeLiveBakeMaxResolution);
    }

    struct KeyRecord {
      uint32_t lighting;
      uint32_t width;
      uint32_t height;
      float periodU;
      float periodV;
      uint32_t texcoordIdx;
      uint32_t texcoordComps;
      uint32_t storeEmission;
      float multiplyScale;
      uint32_t flatNormalSamplers;
      uint32_t opacityAlpha;
      uint32_t live;
      uint32_t liftedSamplerMask;
      uint16_t captureRepeatU;
      uint16_t captureRepeatV;
      XXH64_hash_t materialHash;
      XXH64_hash_t psHash;
      XXH64_hash_t texturesHash;
      XXH64_hash_t constantsHash;
    };
    static_assert(sizeof(KeyRecord) == 88, "KeyRecord is hashed by memory.");
    static_assert(kUe3CompositeMaxPeriodMultiple <= UINT16_MAX);
    KeyRecord record = {};
    record.lighting = uint32_t(info.lighting);
    record.width = domain.width;
    record.height = domain.height;
    record.periodU = domain.period.x;
    record.periodV = domain.period.y;
    record.texcoordIdx = texcoordIdx;
    record.texcoordComps = (uint32_t(m_texcoordCompU) << 8) | uint32_t(m_texcoordCompV);
    record.storeEmission = domain.storeEmission;
    record.multiplyScale = domain.multiplyScale;
    record.flatNormalSamplers = flow != nullptr ? flow->flowSamplerMask : 0u;
    record.opacityAlpha = domain.opacityAlpha;
    record.live = state.live;

    // A live bake's key omits the constants that select the lifted mask and its repeats.
    if (domain.mask) {
      // The low bits name scalar masks and the high bits name secondary RGB factors.
      static_assert(2 * caps::MaxTexturesPS <= 32);
      record.liftedSamplerMask = 1u << (domain.mask->stage + (domain.secondaryTexcoordSet != UINT32_MAX ? caps::MaxTexturesPS : 0u));
      record.captureRepeatU = uint16_t(domain.mask->captureRepeat.x);
      record.captureRepeatV = uint16_t(domain.mask->captureRepeat.y);
    }

    record.materialHash = materialHash;
    record.psHash = ue3.inferredPsHash;
    record.texturesHash = domain.texturesHash;
    record.constantsHash = state.live ? kEmptyHash : constantsHash;
    const XXH64_hash_t key = XXH3_64bits(&record, sizeof(record));

    const Vector2 surfacePeriod = domain.surfacePeriod();
    const Vector4 surfaceTransform = domain.surfaceTransform();
    if (state.hasDomain && !state.domainConflictWarned &&
        (state.surfacePeriod != surfacePeriod || state.surfaceTransform != surfaceTransform)) {
      state.domainConflictWarned = true;
      Logger::warn(str::format(
        "[RTX-Compatibility][UE3-Composite] materialHash=0x", std::hex, materialHash, std::dec,
        " is drawn with different UV mappings: period ", state.surfacePeriod, " with scale and offset ", state.surfaceTransform,
        " and period ", surfacePeriod, " with scale and offset ", surfaceTransform,
        ". A replacement authored over one mapping may not line up with the other."));
    }
    state.hasDomain = true;
    state.surfacePeriod = surfacePeriod;
    state.surfaceTransform = surfaceTransform;

    if (m_ue3CompositeRequests.size() > kUe3CompositeMaxRequests) {
      m_ue3CompositeRequests.clear();
    }
    std::shared_ptr<const Ue3CompositeBakeRequest>& request = m_ue3CompositeRequests[key];
    if (request == nullptr) {
      Ue3CompositeDomain described;
      solveUe3CompositeDomain(ue3, info, texcoordIdx, state, true, described, refusal);
      if (state.live) {
        fitLiveBake(described, m_frameOptions.ue3CompositeLiveBakeMaxResolution);
      }
      request = buildUe3CompositeRequest(ue3, info, described, texcoordIdx, key, state.live);
      if (logging) {
        const double textures = 1.0 + (request->mask.has_value() ? double(request->mask->degree) : 0.0) +
                                (request->storeEmission && !request->uniformEmission ? 1.0 : 0.0);
        const double megabytes = double(domain.width) * double(domain.height) * 4.0 * (4.0 / 3.0) * textures / (1024.0 * 1024.0);
        std::string constants;
        for (const uint32_t reg : info.materialConstantRegisters) {
          if (reg < caps::MaxFloatConstantsPS) {
            const Vector4& value = d3d9State().psConsts.fConsts[reg];
            constants += str::format(constants.empty() ? "" : " ", "c", reg, "=(", value.x, ",", value.y, ",", value.z, ",", value.w, ")");
          }
        }
        const char* blendNote = domain.multiplyScale > 0.0f
          ? " baked as an alpha blend"
          : domain.opacityAlpha ? " baked with its opacity" : "";
        std::string maskCapture;
        if (request->mask && request->mask->secondaryUv) {
          maskCapture = " captured with averaged detail";
        } else if (request->mask) {
          const Vector2i& captureRepeat = request->mask->captureRepeat;
          maskCapture = captureRepeat.x > 0 && captureRepeat.y > 0
            ? str::format(" captured with the mask over ", captureRepeat.x, "x", captureRepeat.y, " repeats")
            : std::string(" captured with the mask at 0");
        }
        const char* emission = "none";
        if (request->albedoIsEmission) {
          emission = "albedo";
        } else if (request->emissivePass) {
          emission = request->uniformEmission ? "uniform" : "textured";
        }
        Logger::info(str::format(
          "[RTX-Compatibility][UE3-Composite] materialHash=0x", std::hex, materialHash,
          " textureSetShader=0x", textureSetShaderHash, " pick=0x", pickHash, " key=0x", key, std::dec,
          " lighting=", describeDxsoUe3CompositeLighting(info.lighting),
          " emission=", emission,
          request->emissivePass && !request->storeEmission ? " (taken out of the albedo only)" : "",
          " coverage=", request->coverageFromAlpha ? 1 : 0,
          d3d9State().renderStates[D3DRS_ALPHABLENDENABLE]
            ? str::format(" blend=(", describeBlendFactor(d3d9State().renderStates[D3DRS_SRCBLEND]), ", ",
                          describeBlendFactor(d3d9State().renderStates[D3DRS_DESTBLEND]), ")", blendNote)
            : std::string(),
          info.viewDependent ? " view-dependent terms baked face-on" : "",
          state.live ? " re-baked every frame" : "",
          " layers=[", described.description, "] constants=[", constants, "] repeat=(", domain.period.x, ",", domain.period.y, ")",
          maskCapture, " bake=", formatBakeSize(domain), " (~", megabytes, " MB)",
          " uvTransform=(", surfaceTransform.x, ",", surfaceTransform.y, ",", surfaceTransform.z, ",", surfaceTransform.w, ")"));
      }
    }

    m_activeDrawCallState.ue3CompositeRequest = request;
    m_activeDrawCallState.ue3CompositeSurfaceTransform = surfaceTransform;
    m_activeDrawCallState.ue3CompositeSecondaryTexcoordSet = domain.secondaryTexcoordSet;
    m_activeDrawCallState.ue3CompositeSecondaryTransform = domain.secondaryTransform;
    m_ue3SecondaryTexcoordSet = domain.secondaryTexcoordSet;
    bool applyDrawState = !Ue3CompositeBaker::isSettled(key);
    if (state.live) {
      // An opacity micromap built from one frame of a live bake would not follow the next.
      m_activeDrawCallState.setCategory(InstanceCategories::IgnoreOpacityMicromap, true);
      // A live bake re-renders from the first draw of its key each frame, which needs that draw's state.
      if (state.liveDrawStateFrame != m_ue3FrameCounter || state.liveDrawStateKey != key) {
        state.liveDrawStateFrame = m_ue3FrameCounter;
        state.liveDrawStateKey = key;
        applyDrawState = true;
      }
    }
    m_activeDrawCallState.ue3CompositeDrawStateApplied = applyDrawState;
    return true;
  }

}
