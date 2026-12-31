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

#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "rtx_render/rtx_hair_binding.h"

namespace {
  constexpr dxvk::HairBindingSource kSource = { 0x100000001ull, 0x200000002ull, 4, 6 };

  struct BindingFile {
    char magic[8] = { 'R', 'T', 'X', 'H', 'A', 'I', 'R', '1' };
    dxvk::HairBindingSource source = kSource;
    uint32_t vertexCount = 3;
    uint32_t indexCount = 3;
    HairVertex vertices[3] = {
      { 0, 1, 3, 0, 0, -1, 0, 0, 1, 0, 0 },
      { 0, 1, 3, 1, 0,  0, 0, 0, 1, 1, 0 },
      { 0, 1, 3, 0, 1,  1, 0, 0, 1, 0, 1 },
    };
    uint32_t indices[3] = { 0, 1, 2 };
  };
  static_assert(sizeof(BindingFile) == 40 + 3 * 44 + 3 * 4);

  auto parse(const BindingFile& file, size_t length = sizeof(BindingFile)) {
    std::string data(reinterpret_cast<const char*>(&file), sizeof(file));
    data.resize(length);
    std::istringstream stream(data);
    return dxvk::readHairBinding(stream, kSource);
  }

  void require(bool condition, const char* pMessage) {
    if (!condition) {
      throw std::runtime_error(pMessage);
    }
  }

  void testBinding() {
    const BindingFile file {};
    const auto binding = parse(file);
    require(binding && binding->vertices.size() == 3 && binding->vertices[0].lift == -1.f &&
            binding->indices.size() == 3 && binding->indices[2] == 2, "The valid binding did not round-trip.");
    require(!parse(file, 39), "Accepted a truncated header.");
    require(!parse(file, sizeof(file) - 1), "Accepted a truncated payload.");
    require(!parse(file, sizeof(file) + 1), "Accepted trailing data.");
  }

  void testInvalidBinding() {
    auto reject = [](auto modify, const char* pMessage) {
      BindingFile file {};
      modify(file);
      require(!parse(file), pMessage);
    };

    reject([](auto& f) { f.magic[7] = '2'; }, "Accepted an unknown format version.");
    reject([](auto& f) { f.source.indexHash = 1; }, "Ignored a different index hash.");
    reject([](auto& f) { f.source.texcoordHash = 2; }, "Ignored a different UV hash.");
    reject([](auto& f) { f.source.vertexCount = 5; }, "Ignored a different source vertex count.");
    reject([](auto& f) { f.source.indexCount = 9; }, "Ignored a different source index count.");
    reject([](auto& f) { f.vertexCount = UINT32_MAX; }, "Accepted an oversized allocation.");
    reject([](auto& f) { f.indices[2] = 3; }, "Accepted an out-of-range replacement index.");
    reject([](auto& f) { f.vertices[2].c = 4; }, "Accepted an out-of-range anchor.");
    reject([](auto& f) { f.vertices[0].a = 1; }, "Accepted repeated anchors.");
    reject([](auto& f) { f.vertices[0].nz = 0.f; }, "Accepted a zero normal.");
    reject([](auto& f) { f.vertices[0].u = -5.f; }, "Accepted an excessive barycentric coefficient.");
    reject([](auto& f) { f.vertices[0].lift = 6.f; }, "Accepted excessive lift.");

    for (auto field : { &HairVertex::u, &HairVertex::v, &HairVertex::lift, &HairVertex::nx,
                        &HairVertex::ny, &HairVertex::nz, &HairVertex::s, &HairVertex::t }) {
      reject([field](auto& f) { f.vertices[1].*field = std::numeric_limits<float>::quiet_NaN(); }, "Accepted NaN.");
      reject([field](auto& f) { f.vertices[1].*field = std::numeric_limits<float>::infinity(); }, "Accepted infinity.");
    }
  }
}

int main() {
  try {
    testBinding();
    testInvalidBinding();
  } catch (const std::exception& error) {
    std::cerr << "TEST FAILED: " << error.what() << std::endl;
    return -1;
  }
  return 0;
}
