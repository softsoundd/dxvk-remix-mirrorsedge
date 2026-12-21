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
#pragma once

// Declares the pane map of a glass panel material and the rule its bake finds panes by. See "Pane maps" in GlassPanels.md.

#include "rtx/utility/shader_types.h"

#ifdef __cplusplus
#include "rtx/utility/cpu_gpu_compat.h"
namespace dxvk {
#endif

// Inputs

#define GLASS_PANE_MAP_BAKE_ROUGHNESS_INPUT 0

// Outputs

#define GLASS_PANE_MAP_BAKE_OUTPUT 10

// Is the longest side a pane map can have, in texels.
#define GLASS_PANE_MAP_MAX_SIZE 1024
// Is the largest rough speck, in pane map texels, that a bake can count as glass.
#define GLASS_PANE_MAP_MAX_SPECK_SIZE 32
// A bake workgroup holds one row or column of the pane map, one bit per texel.
#define GLASS_PANE_MAP_LINE_WORDS (GLASS_PANE_MAP_MAX_SIZE / 32)
#define GLASS_PANE_MAP_BAKE_THREADS 256

// A pane map texel holds whole texel counts in each 16 bit unorm channel, so its value times this is the count.
#define GLASS_PANE_MAP_UNORM_SCALE 65535.0f

// Names the bake's dispatches, in the order they run. Each runs one workgroup per row or column of the pane map.
// The speck passes run only when the speck size is above 0.
enum class GlassPaneMapBakePass : uint32_t {
  // Measures the length along U of each rough area.
  RowSpecks = 0,
  // Measures the length along V of each rough area, and marks those short along both axes as glass.
  ColumnSpecks = 1,
  // Writes each glass texel's run along U.
  RowRuns = 2,
  // Adds each glass texel's run along V.
  ColumnRuns = 3,
};

struct GlassPaneMapBakeArgs
{
  uvec2 resolution;
  // Is the size of the roughness texture's mip level the bake reads.
  uvec2 sourceResolution;
  // Is that mip level, counted from the roughness view's first level.
  uint sourceMip;
  // Is how many texels of that mip level a pane map texel covers along each axis.
  uint sourceFootprint;
  GlassPaneMapBakePass pass;
  // A texel is glass when every roughness texel it covers is below this perceptual roughness.
  float roughnessThreshold;
  // A rough area at most this many pane map texels long along both axes is a speck, which counts as glass.
  uint speckSize;
};

// Holds a row or column of a pane map, with a bit set for each texel that is glass.
struct GlassPaneLine
{
  uint words[GLASS_PANE_MAP_LINE_WORDS];
  uint count;
};

// Is a run of glass texels along a row or column. The line wraps around, as a repeating texture does,
// so a run can continue from the line's last texel to its first.
struct GlassPaneRun
{
  uint start;
  // Is 0 for a texel that is not glass.
  uint length;
};

inline bool glassPaneLineIsGlass(GlassPaneLine line, uint index)
{
  return (line.words[index >> 5u] & (1u << (index & 31u))) != 0u;
}

// Returns the run of glass through a texel of the line.
// Returns a run of length 0 when the texel is not glass.
// A line that is glass throughout is a single run that starts at the line's first texel.
inline GlassPaneRun glassPaneFindRun(GlassPaneLine line, uint index)
{
  GlassPaneRun run;
  run.start = 0u;
  run.length = 0u;
  if (!glassPaneLineIsGlass(line, index))
  {
    return run;
  }

  uint after = 0u;
  while (after + 1u < line.count && glassPaneLineIsGlass(line, (index + after + 1u) % line.count))
  {
    ++after;
  }
  if (after + 1u == line.count)
  {
    run.length = line.count;
    return run;
  }

  // The scan after the texel ended at a texel that is not glass, so this scan ends too.
  uint before = 0u;
  while (glassPaneLineIsGlass(line, (index + line.count - before - 1u) % line.count))
  {
    ++before;
  }
  run.start = (index + line.count - before) % line.count;
  run.length = before + 1u + after;
  return run;
}

// Returns the length of the run through a texel of the line.
// Returns limit when the run is longer than limit.
// Returns 0 when the texel is not in a run.
// The scans stop at the limit, so that a long run costs no more than a short one.
inline uint glassPaneFindRunLength(GlassPaneLine line, uint index, uint limit)
{
  if (!glassPaneLineIsGlass(line, index))
  {
    return 0u;
  }

  // The line wraps around, so the scan before the texel stops once the run covers the whole line.
  uint length = 1u;
  for (uint step = 1u; step < line.count && length < limit && glassPaneLineIsGlass(line, (index + step) % line.count); ++step)
  {
    ++length;
  }
  for (uint step = 1u; length < line.count && length < limit && glassPaneLineIsGlass(line, (index + line.count - step) % line.count); ++step)
  {
    ++length;
  }
  return min(length, limit);
}

// Returns how far along its run a point of the line lies, from 0 at the run's start to 1 at its end.
// The point is in texels from the line's start, and lies in a texel of the run.
inline float glassPaneRunCoordinate(GlassPaneRun run, uint lineCount, float point)
{
  float offset = point - float(run.start);
  if (offset < 0.0f)
  {
    offset += float(lineCount);
  }
  return min(max(offset / float(max(run.length, 1u)), 0.0f), 1.0f);
}

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include "rtx/utility/cpu_gpu_compat_undef.h"
#endif
