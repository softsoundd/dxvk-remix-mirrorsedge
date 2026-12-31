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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <istream>
#include <optional>
#include <vector>

#include "rtx/pass/hair_geometry.h"

namespace dxvk {
  struct HairBindingSource {
    uint64_t indexHash;
    uint64_t texcoordHash;
    uint32_t vertexCount;
    uint32_t indexCount;
  };

  struct HairBinding {
    std::vector<HairVertex> vertices;
    std::vector<uint32_t> indices;
  };

  inline bool validateHairVertex(const HairVertex& vertex, uint32_t sourceVertices) {
    // Repeated anchors cannot define the local frame used by the compute shader.
    if (vertex.a >= sourceVertices || vertex.b >= sourceVertices || vertex.c >= sourceVertices ||
        vertex.a == vertex.b || vertex.a == vertex.c || vertex.b == vertex.c) {
      return false;
    }

    // Check the exponent bits because fast math can remove floating-point NaN checks.
    for (float value : { vertex.u, vertex.v, vertex.lift, vertex.nx, vertex.ny, vertex.nz, vertex.s, vertex.t }) {
      uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      if ((bits & 0x7f800000u) == 0x7f800000u) {
        return false;
      }
    }

    const float normalLength2 = vertex.nx * vertex.nx + vertex.ny * vertex.ny + vertex.nz * vertex.nz;
    return std::abs(vertex.u) <= 4.f && std::abs(vertex.v) <= 4.f && std::abs(vertex.lift) <= 5.f &&
           normalLength2 > 0.99f && normalLength2 < 1.01f;
  }

  inline std::optional<HairBinding> readHairBinding(std::istream& file, const HairBindingSource& source) {
    struct Header {
      char magic[8];
      HairBindingSource source;
      uint32_t vertexCount;
      uint32_t indexCount;
    } header {};
    static_assert(sizeof(Header) == 40 && sizeof(HairVertex) == 44);

    // Bound both allocations and check the full file length before reading the payload.
    constexpr uint32_t kMaxVertices = 262144;
    constexpr uint32_t kMaxIndices = 6 * kMaxVertices;
    const auto size = file.seekg(0, std::ios::end).tellg();
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header)) || std::memcmp(header.magic, "RTXHAIR1", 8) ||
        !source.indexHash || !source.texcoordHash || !source.indexCount || source.indexCount % 3 ||
        header.source.indexHash != source.indexHash || header.source.texcoordHash != source.texcoordHash ||
        header.source.vertexCount != source.vertexCount || header.source.indexCount != source.indexCount ||
        header.vertexCount < 3 || header.vertexCount > kMaxVertices ||
        !header.indexCount || header.indexCount > kMaxIndices || header.indexCount % 3) {
      return std::nullopt;
    }

    const size_t vertexBytes = header.vertexCount * sizeof(HairVertex);
    const size_t indexBytes = header.indexCount * sizeof(uint32_t);
    if (size != std::streamoff(sizeof(header) + vertexBytes + indexBytes)) {
      return std::nullopt;
    }

    HairBinding binding;
    binding.vertices.resize(header.vertexCount);
    binding.indices.resize(header.indexCount);
    if (!file.read(reinterpret_cast<char*>(binding.vertices.data()), vertexBytes) ||
        !file.read(reinterpret_cast<char*>(binding.indices.data()), indexBytes) ||
        !std::all_of(binding.vertices.begin(), binding.vertices.end(), [&](const HairVertex& v) { return validateHairVertex(v, source.vertexCount); }) ||
        *std::max_element(binding.indices.begin(), binding.indices.end()) >= header.vertexCount) {
      return std::nullopt;
    }
    return binding;
  }
}
