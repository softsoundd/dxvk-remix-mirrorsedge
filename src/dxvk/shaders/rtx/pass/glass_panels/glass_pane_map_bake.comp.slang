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
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

// Bakes the pane map of a glass panel material's roughness texture, one workgroup per row or column.
// The speck passes first mark the small rough specks inside the glass as glass, using the pane map as scratch space.
// The pass over rows then writes each texel's run along U, and the pass over columns adds its run along V.
// See "Pane maps" in GlassPanels.md.

#include "rtx/pass/glass_panels/glass_pane_map.h"

layout(binding = GLASS_PANE_MAP_BAKE_ROUGHNESS_INPUT)
Texture2D<vec4> Roughness;

layout(binding = GLASS_PANE_MAP_BAKE_OUTPUT)
RWTexture2D<vec4> PaneMap;

layout(push_constant)
ConstantBuffer<GlassPaneMapBakeArgs> cb;

groupshared uint s_lineWords[GLASS_PANE_MAP_LINE_WORDS];

// Returns whether every roughness texel that a pane map texel covers is glass.
// A thin frame between two panes then still separates them in the pane map.
bool isRoughnessGlass(uvec2 texel)
{
  const uvec2 sourceStart = texel * cb.sourceFootprint;
  for (uint y = 0u; y < cb.sourceFootprint; ++y)
  {
    for (uint x = 0u; x < cb.sourceFootprint; ++x)
    {
      const uvec2 source = min(sourceStart + uvec2(x, y), cb.sourceResolution - 1u);
      if (!(Roughness.Load(ivec3(ivec2(source), int(cb.sourceMip))).r < cb.roughnessThreshold))
      {
        return false;
      }
    }
  }
  return true;
}

// Returns whether a pane map texel is glass, as the passes before this one found.
bool isGlass(uvec2 texel)
{
  if (cb.pass == GlassPaneMapBakePass::RowSpecks)
  {
    return isRoughnessGlass(texel);
  }
  if (cb.pass == GlassPaneMapBakePass::ColumnSpecks)
  {
    return PaneMap[texel].x > 0.0f;
  }
  if (cb.pass == GlassPaneMapBakePass::RowRuns)
  {
    return cb.speckSize > 0u ? PaneMap[texel].z > 0.0f : isRoughnessGlass(texel);
  }
  return PaneMap[texel].y > 0.0f;
}

uvec2 getTexel(uint lineIndex, uint index, bool rowPass)
{
  return rowPass ? uvec2(index, lineIndex) : uvec2(lineIndex, index);
}

[shader("compute")]
[numthreads(GLASS_PANE_MAP_BAKE_THREADS, 1, 1)]
void main(uint threadIndex : SV_GroupIndex, uvec3 groupId : SV_GroupID)
{
  const uint lineIndex = groupId.x;
  const bool rowPass = cb.pass == GlassPaneMapBakePass::RowSpecks || cb.pass == GlassPaneMapBakePass::RowRuns;
  const bool speckPass = cb.pass == GlassPaneMapBakePass::RowSpecks || cb.pass == GlassPaneMapBakePass::ColumnSpecks;
  const uint lineCount = rowPass ? cb.resolution.x : cb.resolution.y;

  for (uint word = threadIndex; word < GLASS_PANE_MAP_LINE_WORDS; word += GLASS_PANE_MAP_BAKE_THREADS)
  {
    s_lineWords[word] = 0u;
  }
  GroupMemoryBarrierWithGroupSync();

  // The speck passes measure the rough areas of the line, and the run passes its glass.
  for (uint index = threadIndex; index < lineCount; index += GLASS_PANE_MAP_BAKE_THREADS)
  {
    if (isGlass(getTexel(lineIndex, index, rowPass)) != speckPass)
    {
      InterlockedOr(s_lineWords[index >> 5u], 1u << (index & 31u));
    }
  }
  GroupMemoryBarrierWithGroupSync();

  GlassPaneLine line;
  for (uint word = 0u; word < GLASS_PANE_MAP_LINE_WORDS; ++word)
  {
    line.words[word] = s_lineWords[word];
  }
  line.count = lineCount;

  for (uint index = threadIndex; index < lineCount; index += GLASS_PANE_MAP_BAKE_THREADS)
  {
    const uvec2 texel = getTexel(lineIndex, index, rowPass);

    if (cb.pass == GlassPaneMapBakePass::RowSpecks)
    {
      // Marks glass in x, and holds the length along U of a rough texel's area in y.
      const uint roughLength = glassPaneFindRunLength(line, index, cb.speckSize + 1u);
      PaneMap[texel] = vec4(roughLength == 0u ? 1.0f : 0.0f, float(roughLength) / GLASS_PANE_MAP_UNORM_SCALE, 0.0f, 0.0f);
    }
    else if (cb.pass == GlassPaneMapBakePass::ColumnSpecks)
    {
      // Marks glass and specks in z, for the pass over rows to find runs in.
      const uint roughLengthU = uint(round(PaneMap[texel].y * GLASS_PANE_MAP_UNORM_SCALE));
      const uint roughLengthV = glassPaneFindRunLength(line, index, cb.speckSize + 1u);
      const bool paneTexel = roughLengthV == 0u || (roughLengthU <= cb.speckSize && roughLengthV <= cb.speckSize);
      PaneMap[texel] = vec4(0.0f, 0.0f, paneTexel ? 1.0f : 0.0f, 0.0f);
    }
    else
    {
      const GlassPaneRun run = glassPaneFindRun(line, index);
      const vec2 encodedRun = vec2(float(run.start), float(run.length)) / GLASS_PANE_MAP_UNORM_SCALE;
      if (rowPass)
      {
        PaneMap[texel] = vec4(encodedRun, 0.0f, 0.0f);
      }
      else
      {
        PaneMap[texel] = vec4(PaneMap[texel].xy, encodedRun);
      }
    }
  }
}
