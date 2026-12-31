/*
* Copyright (c) 2021-2026, NVIDIA CORPORATION. All rights reserved.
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

#include <fstream>
#include <string>

#include "dxvk_context.h"
#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_asset_data.h"
#include "rtx_hair_binding.h"
#include "rtx_hair_geometry.h"
#include "rtx_shader_manager.h"

#include <rtx_shaders/hair_geometry.h>

namespace dxvk {
  namespace {
    class HairGeometryShader : public ManagedShader {
      SHADER_SOURCE(HairGeometryShader, VK_SHADER_STAGE_COMPUTE_BIT, hair_geometry)
      PUSH_CONSTANTS(HairGeometryArgs)
      BEGIN_PARAMETER()
        STRUCTURED_BUFFER(HAIR_GEOMETRY_SOURCE)
        STRUCTURED_BUFFER(HAIR_GEOMETRY_BINDINGS)
        RW_STRUCTURED_BUFFER(HAIR_GEOMETRY_OUTPUT)
      END_PARAMETER()
    };

    constexpr uint32_t kStride = HAIR_GEOMETRY_VERTEX_FLOATS * sizeof(float);

    // The shader reads three floats from each vertex through a storage buffer.
    bool canReadPositions(const RasterBuffer& positions, uint32_t count, const VkPhysicalDeviceLimits& limits) {
      if (!positions.defined() || !count || !(positions.buffer()->info().usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
          positions.offset() % limits.minStorageBufferOffsetAlignment || positions.length() > limits.maxStorageBufferRange) {
        return false;
      }

      const auto format = positions.vertexFormat();
      const uint64_t end = positions.offsetFromSlice() + uint64_t(count - 1) * positions.stride() + 3 * sizeof(float);
      return (format == VK_FORMAT_R32G32B32A32_SFLOAT || format == VK_FORMAT_R32G32B32_SFLOAT) &&
             positions.stride() >= 3 * sizeof(float) && positions.stride() % sizeof(float) == 0 &&
             positions.offsetFromSlice() % sizeof(float) == 0 && end <= positions.length();
    }
  }

  void HairGeometry::load(const Rc<DxvkContext>& ctx, const RasterGeometry& source, const char* pFilename, Mesh& mesh) {
    const auto indexHash = source.hashes[HashComponents::Indices];
    const std::string path = std::string(pFilename) + "." + hashToString(indexHash) + ".hair";
    std::ifstream file(path, std::ios::binary);
    if (!file) {
      return;
    }

    const auto binding = readHairBinding(file, { indexHash, source.hashes[HashComponents::VertexTexcoord], source.vertexCount, source.indexCount });
    if (!binding) {
      Logger::warn(str::format("[HairGeometry] Invalid or incompatible binding: ", path));
      return;
    }

    auto createBuffer = [&](size_t bytes, const char* pName) {
      DxvkBufferCreateInfo info {};
      info.size = bytes;
      info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      return ctx->getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXReplacementGeometry, pName);
    };

    const size_t bindingBytes = binding->vertices.size() * sizeof(HairVertex);
    const size_t indexBytes = binding->indices.size() * sizeof(uint32_t);
    mesh.vertexCount = uint32_t(binding->vertices.size());
    mesh.indexCount = uint32_t(binding->indices.size());
    mesh.bindings = createBuffer(bindingBytes, "Hair bindings");
    mesh.indices = createBuffer(indexBytes, "Hair indices");
    mesh.vertices = createBuffer(mesh.vertexCount * kStride, "Posed hair");
    ctx->writeToBuffer(mesh.bindings, 0, bindingBytes, binding->vertices.data());
    ctx->writeToBuffer(mesh.indices, 0, indexBytes, binding->indices.data());
    mesh.hash = XXH64(binding->vertices.data(), bindingBytes, XXH64(binding->indices.data(), indexBytes, indexHash));
    Logger::info(str::format("[HairGeometry] Bound ", hashToString(indexHash), " to ", mesh.vertexCount, " vertices and ",
                             mesh.indexCount / 3, " triangles from ", path));
  }

  std::unique_ptr<DrawCallState> HairGeometry::deform(const Rc<DxvkContext>& ctx, const DrawCallState& draw, const TextureRef& albedo) {
    ScopedCpuProfileZone();
    const auto& texture = albedo.getManagedTexture();
    const auto& source = draw.getGeometryData();
    const auto& positions = source.positionBuffer;
    if (texture == nullptr || texture->m_assetData == nullptr || !texture->m_assetData->info().filename ||
        draw.isGeometryOverriden() || draw.getSkinningState().numBones ||
        draw.testCategoryFlags(InstanceCategories::Particle, InstanceCategories::Beam, InstanceCategories::ParticleEmitter)) {
      return nullptr;
    }

    // The posed mesh supplies positions, normals and one UV set. Other per-vertex
    // streams and per-particle IDs would still refer to the game's topology.
    if (source.numBonesPerVertex || source.particlePickingBuffer.defined() ||
        source.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST || !source.indexBuffer.defined() ||
        !source.indexCount || source.indexCount % 3 || !source.texcoordBuffer.defined() || source.hasSecondaryTexcoords() ||
        source.color0Buffer.defined() || source.texcoordBoundsBuffer.defined() ||
        source.hashes[HashComponents::Indices] == kEmptyHash || source.hashes[HashComponents::VertexTexcoord] == kEmptyHash ||
        !canReadPositions(positions, source.vertexCount, ctx->getDevice()->properties().core.properties.limits)) {
      return nullptr;
    }

    const uint64_t key[] = { texture->m_assetData->hash(), source.hashes[HashComponents::Indices],
                             source.hashes[HashComponents::VertexTexcoord], source.vertexCount, source.indexCount };
    auto [entry, inserted] = m_meshes.try_emplace(XXH64(key, sizeof(key), 0));
    Mesh& mesh = entry->second;
    if (inserted) {
      load(ctx, source, texture->m_assetData->info().filename, mesh);
    }
    if (mesh.vertices == nullptr) {
      return nullptr;
    }

    // The normal geometry cache copies the result into the BLAS history buffer
    // before another draw reuses this mesh's temporary vertex storage.
    ScopedGpuProfileZone(ctx, "Hair geometry");
    HairGeometryArgs args { positions.offsetFromSlice() / 4, positions.stride() / 4, mesh.vertexCount };
    ctx->bindResourceBuffer(HAIR_GEOMETRY_SOURCE, positions);
    ctx->bindResourceBuffer(HAIR_GEOMETRY_BINDINGS, DxvkBufferSlice(mesh.bindings));
    ctx->bindResourceBuffer(HAIR_GEOMETRY_OUTPUT, DxvkBufferSlice(mesh.vertices));
    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx->pushConstants(0, sizeof(args), &args);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, HairGeometryShader::getShader());
    ctx->dispatch((mesh.vertexCount + HAIR_GEOMETRY_GROUP_SIZE - 1) / HAIR_GEOMETRY_GROUP_SIZE, 1, 1);

    auto output = std::make_shared<RasterGeometry>(source);
    output->vertexCount = mesh.vertexCount;
    output->indexCount = mesh.indexCount;
    const DxvkBufferSlice vertices(mesh.vertices);
    output->positionBuffer = RasterBuffer(vertices, 0, kStride, VK_FORMAT_R32G32B32_SFLOAT);
    output->normalBuffer = RasterBuffer(vertices, 12, kStride, VK_FORMAT_R32G32B32_SFLOAT);
    output->texcoordBuffer = RasterBuffer(vertices, 24, kStride, VK_FORMAT_R32G32_SFLOAT);
    output->indexBuffer = RasterBuffer(DxvkBufferSlice(mesh.indices), 0, sizeof(uint32_t), VK_INDEX_TYPE_UINT32);
    output->hashes[HashComponents::Indices] = mesh.hash;
    output->hashes.precombine();

    auto result = std::make_unique<DrawCallState>(draw);
    result->bindHairGeometry(std::move(output));
    return result;
  }
}
