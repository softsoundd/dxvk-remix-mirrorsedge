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

#ifdef __cplusplus
#include <cstdint>
#endif

#define HAIR_GEOMETRY_SOURCE 0
#define HAIR_GEOMETRY_BINDINGS 1
#define HAIR_GEOMETRY_OUTPUT 2
#define HAIR_GEOMETRY_GROUP_SIZE 128
#define HAIR_GEOMETRY_VERTEX_FLOATS 8

struct HairGeometryArgs {
  // Offset and stride in floats relative to the bound position buffer slice.
  uint32_t sourceOffset;
  uint32_t sourceStride;
  uint32_t vertexCount;
};

// Scalar members keep the serialized vertex layout identical in C++ and Slang.
struct HairVertex {
  uint32_t a;
  uint32_t b;
  uint32_t c;
  float u;
  float v;
  float lift;
  float nx;
  float ny;
  float nz;
  float s;
  float t;
};
