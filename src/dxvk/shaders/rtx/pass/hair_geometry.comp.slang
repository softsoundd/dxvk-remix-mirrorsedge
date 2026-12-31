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
#include "hair_geometry.h"

layout(binding = HAIR_GEOMETRY_SOURCE) StructuredBuffer<float> source;
layout(binding = HAIR_GEOMETRY_BINDINGS) StructuredBuffer<HairVertex> vertices;
layout(binding = HAIR_GEOMETRY_OUTPUT) RWStructuredBuffer<float> outputData;
layout(push_constant) ConstantBuffer<HairGeometryArgs> args;

float3 positionAt(uint index)
{
  uint base = args.sourceOffset + index * args.sourceStride;
  return float3(source[base], source[base + 1], source[base + 2]);
}

float3 unitOr(float3 vectorValue, float3 fallback)
{
  float len2 = dot(vectorValue, vectorValue);
  return len2 > 1.0e-16f ? vectorValue * rsqrt(len2) : fallback;
}

[shader("compute")]
[numthreads(HAIR_GEOMETRY_GROUP_SIZE, 1, 1)]
void main(uint id : SV_DispatchThreadID)
{
  if (id >= args.vertexCount)
  {
    return;
  }

  HairVertex vertex = vertices[id];
  float3 a = positionAt(vertex.a);
  float3 ab = positionAt(vertex.b) - a;
  float3 ac = positionAt(vertex.c) - a;
  float3 x = unitOr(ab, float3(1, 0, 0));
  // Animation can collapse a source triangle. Keep the fallback frame orthogonal to AB.
  float3 z = cross(ab, ac);
  if (dot(z, z) <= 1.0e-16f)
  {
    z = cross(x, abs(x.y) < 0.9f ? float3(0, 1, 0) : float3(0, 0, 1));
  }
  z = normalize(z);
  float3 y = cross(z, x);

  // Each detail follows a triangle after the game has animated its vertices.
  float3 p = a + vertex.u * ab + vertex.v * ac + vertex.lift * z;
  float3 n = unitOr(vertex.nx * x + vertex.ny * y + vertex.nz * z, z);
  uint base = id * HAIR_GEOMETRY_VERTEX_FLOATS;
  outputData[base] = p.x;
  outputData[base + 1] = p.y;
  outputData[base + 2] = p.z;
  outputData[base + 3] = n.x;
  outputData[base + 4] = n.y;
  outputData[base + 5] = n.z;
  outputData[base + 6] = vertex.s;
  outputData[base + 7] = vertex.t;
}
