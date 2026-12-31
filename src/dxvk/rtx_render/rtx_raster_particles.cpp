/*
* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx_raster_particles.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_set>

#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_context.h"
#include "rtx_global_volumetrics.h"
#include "rtx_options.h"
#include "rtx_shader_manager.h"
#include "rtx/pass/particles/raster_particles_common.h"

#include <rtx_shaders/raster_particles_tagged_gather.h>
#include <rtx_shaders/raster_particles_tagged_vertex.h>
#include <rtx_shaders/raster_particles_tagged_fragment.h>
#include <rtx_shaders/raster_particles_tagged_picking.h>

namespace dxvk {
  namespace {
    class RasterParticlesTaggedGatherShader : public ManagedShader {
      SHADER_SOURCE(RasterParticlesTaggedGatherShader, VK_SHADER_STAGE_COMPUTE_BIT, raster_particles_tagged_gather)

      PUSH_CONSTANTS(RasterTaggedParticleGatherArgs)

      BEGIN_PARAMETER()
        STRUCTURED_BUFFER(RASTER_PARTICLES_BINDING_GATHER_POSITIONS)
        STRUCTURED_BUFFER(RASTER_PARTICLES_BINDING_GATHER_TEXCOORDS)
        STRUCTURED_BUFFER(RASTER_PARTICLES_BINDING_GATHER_COLORS)
        STRUCTURED_BUFFER(RASTER_PARTICLES_BINDING_GATHER_INDICES)
        RW_STRUCTURED_BUFFER(RASTER_PARTICLES_BINDING_GATHER_OUTPUT)
      END_PARAMETER()
    };

    class RasterParticlesTaggedVertexShader : public ManagedShader {
      SHADER_SOURCE(RasterParticlesTaggedVertexShader, VK_SHADER_STAGE_VERTEX_BIT, raster_particles_tagged_vertex)
      PUSH_CONSTANTS(RasterTaggedParticleDrawArgs)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(BINDING_CONSTANTS)
        STRUCTURED_BUFFER(RASTER_PARTICLES_BINDING_HOST_VERTICES)
      END_PARAMETER()

      INTERFACE_OUTPUT_SLOTS(0xf);
    };

    class RasterParticlesTaggedFragmentShader : public ManagedShader {
      SHADER_SOURCE(RasterParticlesTaggedFragmentShader, VK_SHADER_STAGE_FRAGMENT_BIT, raster_particles_tagged_fragment)
      PUSH_CONSTANTS(RasterTaggedParticleDrawArgs)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(BINDING_CONSTANTS)
        CONSTANT_BUFFER(RASTER_PARTICLES_BINDING_HOST_ARGS)
        SAMPLER2D(RASTER_PARTICLES_BINDING_HOST_TEXTURE)
        TEXTURE2D(RASTER_PARTICLES_BINDING_LINEAR_VIEW_Z)
        TEXTURE2D(RASTER_PARTICLES_BINDING_SHARED_FLAGS)
        TEXTURE2D(RASTER_PARTICLES_BINDING_PRIMARY_SURFACE_FLAGS)
        TEXTURE2D(RASTER_PARTICLES_BINDING_PSR_FIRST_HIT_DISTANCE)
        TEXTURE2D(RASTER_PARTICLES_BINDING_COMPACTED_PIXEL_INDICES)
        TEXTURE2D(RASTER_PARTICLES_BINDING_TILE_ACTIVE_COUNTS)
        SAMPLER3D(RASTER_PARTICLES_BINDING_RADIANCE_Y)
        SAMPLER3D(RASTER_PARTICLES_BINDING_RADIANCE_CO_CG)
      END_PARAMETER()

      INTERFACE_INPUT_SLOTS(0xf);
      INTERFACE_OUTPUT_SLOTS(1);
    };

    constexpr uint32_t kMaxTaggedTriangles = 1u << 18;
    constexpr uint32_t kMaxTaggedDraws = 4096;

    static_assert(sizeof(RasterHostParticleVertex) == 32 && sizeof(RasterTaggedParticleGatherArgs) == 128 &&
                  sizeof(RasterHostParticleArgs) == 48 && sizeof(RasterTaggedParticleDrawArgs) == 48, "the shaders' layouts");
    static_assert(tagged_particles::kBlendZero == VK_BLEND_FACTOR_ZERO && tagged_particles::kBlendOne == VK_BLEND_FACTOR_ONE &&
                  tagged_particles::kBlendSrcAlpha == VK_BLEND_FACTOR_SRC_ALPHA &&
                  tagged_particles::kBlendOneMinusSrcAlpha == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA &&
                  tagged_particles::kBlendOpAdd == VK_BLEND_OP_ADD &&
                  tagged_particles::kWriteRgb == (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT));
    static_assert(tagged_particles::kFormatBgra8 == VK_FORMAT_B8G8R8A8_UNORM && tagged_particles::kFormatHalf2 == VK_FORMAT_R16G16_SFLOAT &&
                  tagged_particles::kFormatFloat2 == VK_FORMAT_R32G32_SFLOAT && tagged_particles::kFormatFloat3 == VK_FORMAT_R32G32B32_SFLOAT &&
                  tagged_particles::kFormatFloat4 == VK_FORMAT_R32G32B32A32_SFLOAT);
    static_assert(tagged_particles::kTopologyList == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST &&
                  tagged_particles::kTopologyStrip == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP &&
                  tagged_particles::kTopologyFan == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN);

    tagged_particles::Blend classifyBlend(const LegacyMaterialData& material) {
      const DxvkBlendMode& mode = material.blendMode;
      return tagged_particles::classifyBlend(mode.enableBlending, mode.colorSrcFactor, mode.colorDstFactor, mode.colorBlendOp,
                                             mode.writeMask, RtxOptions::enableEmissiveBlendModeTranslation());
    }

    // Match the argument fields read by rasterParticleAlbedo.
    uint32_t packTextureOps(const LegacyMaterialData& material) {
      return (uint32_t(material.textureColorArg1Source) & 0x3) | ((uint32_t(material.textureColorArg2Source) & 0x3) << 2) |
             ((uint32_t(material.textureColorOperation) & 0x7) << 4) | ((uint32_t(material.textureAlphaArg1Source) & 0x3) << 7) |
             ((uint32_t(material.textureAlphaArg2Source) & 0x3) << 9) | ((uint32_t(material.textureAlphaOperation) & 0x7) << 11) |
             (material.isTextureFactorBlend ? LEGACY_SURFACE_FLAG_TEXTURE_FACTOR_BLEND : 0u) |
             (material.isVertexColorBakedLighting ? LEGACY_SURFACE_FLAG_VERTEX_COLOR_BAKED_LIGHTING : 0u);
    }

    // Push constants store rows of the column-major game matrices.
    vec4 matrixRow(const Matrix4& m, uint32_t r) {
      return vec4(m[0][r], m[1][r], m[2][r], m[3][r]);
    }

    // Grow the reusable gather buffer in powers of two.
    Rc<DxvkBuffer> deviceBuffer(RtxContext& ctx, const Rc<DxvkBuffer>& current, VkDeviceSize size, const char* name) {
      if (current != nullptr && current->info().size >= size) {
        return current;
      }
      DxvkBufferCreateInfo info;
      info.size = 4096;
      while (info.size < size) {
        info.size *= 2;
      }
      info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
      info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      return ctx.getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, name);
    }

  }

  void RtxRasterParticles::reportPathTraced(uint64_t texture, tagged_particles::Reason reason) {
    static std::mutex mutex;
    static std::unordered_set<uint64_t> reported;
    std::lock_guard lock(mutex);
    if (reported.size() < 4096 && reported.insert(texture).second) {
      Logger::info(str::format("[RasterParticles] Texture 0x", std::hex, texture, std::dec,
                               " stays ray traced because ", tagged_particles::reasonText(reason), "."));
    }
  }

  tagged_particles::Reason RtxRasterParticles::queueTaggedDraw(frontend::RasterParticleDraw&& draw) {
    using tagged_particles::Reason;
    const RasterGeometry& geometry = *draw.geometry;
    const DxvkImageView* view = draw.material->getColorTexture().getImageView();
    if (view == nullptr || view->info().type != VK_IMAGE_VIEW_TYPE_2D) {
      return Reason::Texture;
    }
    const uint32_t triangles = tagged_particles::triangleCount(
      geometry.topology, geometry.usesIndices() ? geometry.indexCount : geometry.vertexCount);
    if (triangles == 0) {
      return Reason::None;
    }
    if (m_draws.size() >= kMaxTaggedDraws || triangles > (kMaxTaggedTriangles * 3 - m_vertexCount) / 3) {
      return Reason::Limit;
    }

    const uint32_t corners = triangles * 3;
    m_draws.push_back({ std::move(draw), m_vertexCount, corners });
    m_vertexCount += align(corners, uint32_t(RASTER_TAGGED_PARTICLES_VERTEX_ALIGNMENT));
    return Reason::None;
  }

  bool RtxRasterParticles::hasQueuedMaterial(uint64_t hash) const {
    return std::any_of(m_draws.begin(), m_draws.end(), [hash](const Draw& draw) {
      return draw.input.material->getHash() == hash;
    });
  }

  bool RtxRasterParticles::updateRenderingMode() {
    // Reset history on the first rasterized frame. Objects leaving the view keep the current mode.
    const bool active = !m_draws.empty() || (m_rasterActive && enabled());
    const bool beforeUpscaling = renderBeforeUpscaling();
    const bool changed = active != m_rasterActive || (active && m_beforeUpscaling != beforeUpscaling);
    m_beforeUpscaling = beforeUpscaling;
    m_rasterActive = active;
    return changed;
  }

  void RtxRasterParticles::onFrameEnd() {
    // Release the captured game buffers even when the frame skipped RTX injection.
    m_draws.clear();
    m_vertexCount = 0;
    m_verticesReady = false;
  }

  void RtxRasterParticles::onDestroy() {
    onFrameEnd();
    m_vertices = nullptr;
    m_args = nullptr;
  }

  void RtxRasterParticles::gatherVertices(RtxContext& ctx) {
    m_vertices = deviceBuffer(ctx, m_vertices, VkDeviceSize(m_vertexCount) * sizeof(RasterHostParticleVertex),
                              "Raster Particle Vertices");
    ctx.bindShader(VK_SHADER_STAGE_COMPUTE_BIT, RasterParticlesTaggedGatherShader::getShader());
    for (const Draw& range : m_draws) {
      const frontend::RasterParticleDraw& draw = range.input;
      const RasterGeometry& geometry = *draw.geometry;
      const bool hasColor = geometry.color0Buffer.defined();
      const bool hasIndices = geometry.usesIndices();
      const bool index16 = hasIndices && geometry.indexBuffer.indexType() == VK_INDEX_TYPE_UINT16;

      RasterTaggedParticleGatherArgs gather {};
      for (uint32_t row = 0; row < 3; ++row) {
        gather.objectToWorld[row] = matrixRow(draw.objectToWorld, row);
      }
      for (uint32_t row = 0; row < 2; ++row) {
        gather.textureTransform[row] = matrixRow(draw.textureTransform, row);
      }
      gather.positionOffset = uint32_t(geometry.positionBuffer.offsetFromSlice() / 4);
      gather.positionStride = geometry.positionBuffer.stride() / 4;
      gather.texcoordOffset = uint32_t(geometry.texcoordBuffer.offsetFromSlice() / 4);
      gather.texcoordStride = geometry.texcoordBuffer.stride() / 4;
      if (hasColor) {
        gather.colorOffset = uint32_t(geometry.color0Buffer.offsetFromSlice() / 4);
        gather.colorStride = geometry.color0Buffer.stride() / 4;
        gather.flags |= RASTER_TAGGED_PARTICLES_COLOR;
      }
      if (hasIndices) {
        gather.indexOffset = uint32_t(geometry.indexBuffer.offsetFromSlice() / (index16 ? 2 : 4));
        gather.flags |= index16 ? RASTER_TAGGED_PARTICLES_INDEX16 : RASTER_TAGGED_PARTICLES_INDEX32;
      }
      gather.flags |= geometry.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ? RASTER_TAGGED_PARTICLES_STRIP : 0u;
      gather.flags |= geometry.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ? RASTER_TAGGED_PARTICLES_FAN : 0u;
      gather.flags |= geometry.texcoordBuffer.vertexFormat() == VK_FORMAT_R16G16_SFLOAT ? RASTER_TAGGED_PARTICLES_HALF_TEXCOORD : 0u;
      gather.cornerCount = range.corners;
      gather.vertexCount = geometry.vertexCount;

      ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_GATHER_POSITIONS, geometry.positionBuffer);
      ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_GATHER_TEXCOORDS, geometry.texcoordBuffer);
      // Bind a valid placeholder for absent streams. The gather skips those reads.
      ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_GATHER_COLORS, hasColor ? geometry.color0Buffer : geometry.positionBuffer);
      // The gather reads the final pair of 16-bit indices as a single 32-bit word.
      const DxvkBufferSlice& indices = hasIndices ? static_cast<const DxvkBufferSlice&>(geometry.indexBuffer) : geometry.positionBuffer;
      ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_GATHER_INDICES,
                             DxvkBufferSlice(indices.buffer(), indices.offset(),
                                             std::min<VkDeviceSize>(align(indices.length(), VkDeviceSize(4)),
                                                                    indices.buffer()->info().size - indices.offset())));
      ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_GATHER_OUTPUT,
                             DxvkBufferSlice(m_vertices, VkDeviceSize(range.firstVertex) * sizeof(RasterHostParticleVertex),
                                             VkDeviceSize(range.corners) * sizeof(RasterHostParticleVertex)));
      ctx.pushConstants(0, sizeof(gather), &gather);
      ctx.dispatch((gather.cornerCount / 3 + 63) / 64, 1, 1);
    }
    ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_GATHER_OUTPUT, DxvkBufferSlice());
    m_verticesReady = true;
  }

  void RtxRasterParticles::dispatch(RtxContext& ctx, const Resources::RaytracingOutput& output, bool picking) {
    ScopedCpuProfileZone();
    ONCE(Logger::info(str::format("[RasterParticles] First rasterized frame with ", m_draws.size(), " draws.")));

    ctx.setPushConstantBank(DxvkPushConstantBank::RTX);

    // Picking can run before or after color. Both passes share the same vertices.
    if (!m_verticesReady) {
      gatherVertices(ctx);
    }

    const RtCamera& camera = ctx.getSceneManager().getCamera();
    const RtxGlobalVolumetrics& volumes = ctx.getCommonObjects()->metaGlobalVolumetrics();
    const auto& y = volumes.getCurrentVolumeAccumulatedRadianceY();
    const auto& coCg = volumes.getCurrentVolumeAccumulatedRadianceCoCg();
    const auto& render = output.m_downscaled;
    const auto& target = picking
      ? render.primaryObjectPicking
      : m_beforeUpscaling
        ? render.compositeOutput.resource(Resources::AccessType::ReadWrite)
        : output.m_finalOutput.resource(Resources::AccessType::ReadWrite);
    const auto& extent = target.image->info().extent;
    const auto& internal = render.primaryLinearViewZ.image->info().extent;
    const Vector3 position = camera.getPosition();
    float jitter[2] = {};
    camera.getJittering(jitter);
    RasterHostParticleArgs args {};
    const bool froxelLighting = volumes.isFroxelCacheActive() && y.view != nullptr && coCg.view != nullptr;
    args.cameraPosition = vec4(position.x, position.y, position.z, float(froxelLighting));
    args.resolution = uvec4 { extent.width, extent.height, internal.width, internal.height };
    args.jitter = vec2(jitter[0], jitter[1]);
    args.softness = std::max(RtxOptions::particleSoftnessFactor(), 0.0f);

    if (m_args == nullptr) {
      DxvkBufferCreateInfo info {};
      info.size = sizeof(args);
      info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
      info.stages = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
      info.access = VK_ACCESS_UNIFORM_READ_BIT;
      m_args = ctx.getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                             DxvkMemoryStats::Category::RTXBuffer, "Raster Particle Args");
    }
    const auto slice = m_args->allocSlice();
    std::memcpy(slice.mapPtr, &args, sizeof(args));
    ctx.invalidateBuffer(m_args, slice);

    // The last visible fragment replaces the picking ID. Color draws blend premultiplied radiance.
    setupParticleRasterState(&ctx, target, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_TRUE,
                             VK_BLEND_FACTOR_ONE, picking ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    ctx.bindShader(VK_SHADER_STAGE_VERTEX_BIT, RasterParticlesTaggedVertexShader::getShader());
    ctx.bindShader(VK_SHADER_STAGE_FRAGMENT_BIT, picking
      ? GET_SHADER_VARIANT(VK_SHADER_STAGE_FRAGMENT_BIT, RasterParticlesTaggedFragmentShader, raster_particles_tagged_picking)
      : RasterParticlesTaggedFragmentShader::getShader());
    ctx.bindResourceBuffer(BINDING_CONSTANTS, DxvkBufferSlice(ctx.getResourceManager().getConstantsBuffer()));
    ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_HOST_ARGS, DxvkBufferSlice(m_args));
    ctx.bindResourceBuffer(RASTER_PARTICLES_BINDING_HOST_VERTICES, DxvkBufferSlice(m_vertices));
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_LINEAR_VIEW_Z, render.primaryLinearViewZ.view, nullptr);
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_SHARED_FLAGS, render.sharedFlags.view, nullptr);
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_PRIMARY_SURFACE_FLAGS, render.primarySurfaceFlags.view, nullptr);
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_PSR_FIRST_HIT_DISTANCE, render.secondaryHitDistance.view, nullptr);
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_COMPACTED_PIXEL_INDICES, output.m_sparseRenderingCompactedPixelIndices.view, nullptr);
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_TILE_ACTIVE_COUNTS, output.m_sparseRenderingTileActiveCounts.view, nullptr);
    const auto linear = ctx.getResourceManager().getSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    ctx.bindResourceSampler(RASTER_PARTICLES_BINDING_RADIANCE_Y, linear);
    ctx.bindResourceSampler(RASTER_PARTICLES_BINDING_RADIANCE_CO_CG, linear);
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_RADIANCE_Y, y.view, nullptr);
    ctx.bindResourceView(RASTER_PARTICLES_BINDING_RADIANCE_CO_CG, coCg.view, nullptr);

    // Preserve the game's submission order for alpha blending.
    for (const Draw& range : m_draws) {
      const frontend::RasterParticleDraw& draw = range.input;
      const LegacyMaterialData& material = *draw.material;
      const tagged_particles::Blend blend = classifyBlend(material);
      DxvkImageView* view = material.getColorTexture().getImageView();
      ctx.bindResourceView(RASTER_PARTICLES_BINDING_HOST_TEXTURE, Rc<DxvkImageView>(view), nullptr);
      ctx.bindResourceSampler(RASTER_PARTICLES_BINDING_HOST_TEXTURE, material.getSampler() != nullptr
        ? material.getSampler()
        : ctx.getResourceManager().getSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT));

      RasterTaggedParticleDrawArgs drawArgs {};
      drawArgs.objectPickingValue = draw.objectPickingValue;
      drawArgs.flags = (blend.additive ? RASTER_HOST_PARTICLES_FLAG_ADDITIVE : 0u) |
                       (blend.invertAlpha ? RASTER_HOST_PARTICLES_FLAG_INVERT_ALPHA : 0u) |
                       (blend.ignoreAlpha ? RASTER_HOST_PARTICLES_FLAG_IGNORE_ALPHA : 0u) |
                       (draw.clipPlane.has_value() ? RASTER_HOST_PARTICLES_FLAG_CLIP_PLANE : 0u);
      if (material.colorTextureIsSrgb) {
        drawArgs.flags |= RASTER_HOST_PARTICLES_FLAG_TEXTURE_LINEAR;
      }
      if (picking || m_beforeUpscaling) {
        drawArgs.flags |= RASTER_HOST_PARTICLES_FLAG_RENDER_RESOLUTION;
      }
      drawArgs.tFactor = material.tFactor;
      if (draw.clipPlane.has_value()) {
        drawArgs.clipPlane = vec4(draw.clipPlane->x, draw.clipPlane->y, draw.clipPlane->z, draw.clipPlane->w);
      }
      drawArgs.fadeCoverage = material.ue3FadeCoverage;
      drawArgs.metallic = draw.metallic;
      drawArgs.emissiveIntensity = blend.additive
        ? RtxOptions::emissiveBlendOverrideEmissiveIntensity() * RtxOptions::emissiveIntensity()
        : 0.0f;
      drawArgs.textureOps = packTextureOps(material);
      drawArgs.alphaTest = uint32_t(material.alphaTestEnabled ? material.alphaTestCompareOp : VK_COMPARE_OP_ALWAYS) |
                           (uint32_t(material.alphaTestReferenceValue) << 8);
      ctx.pushConstants(0, sizeof(drawArgs), &drawArgs);
      ctx.draw(range.corners, 1, range.firstVertex, 0);
    }
  }
}
