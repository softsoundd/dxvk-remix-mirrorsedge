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
#pragma once

#include <memory>
#include <unordered_map>

#include "rtx_types.h"

namespace dxvk {
  class DxvkContext;

  class HairGeometry {
  public:
    std::unique_ptr<DrawCallState> deform(const Rc<DxvkContext>& ctx, const DrawCallState& draw, const TextureRef& albedo);

  private:
    struct Mesh {
      Rc<DxvkBuffer> bindings;
      Rc<DxvkBuffer> indices;
      Rc<DxvkBuffer> vertices;
      uint32_t vertexCount = 0;
      uint32_t indexCount = 0;
      XXH64_hash_t hash = 0;
    };

    static void load(const Rc<DxvkContext>& ctx, const RasterGeometry& source, const char* pFilename, Mesh& mesh);
    // Cache misses to avoid probing the filesystem every frame for ordinary hair cards.
    std::unordered_map<XXH64_hash_t, Mesh> m_meshes;
  };
}
