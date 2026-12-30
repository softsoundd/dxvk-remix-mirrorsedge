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
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>

extern "C" void testRestirPT(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

int main() {
  constexpr const char* kCases[] = {
    "Keep zero-weight candidates out of the reservoir",
    "Normalize lighting endpoints without adding the whole path again",
    "Round-trip path depth, replay seed, and guides",
    "Keep the first eligible edge",
    "Reject a narrow forward footprint",
    "Reject a narrow inverse footprint",
    "Keep confidence when a shift fails",
    "Preserve constant radiance through temporal and spatial reuse",
    "Keep the receiver guides when the donor wins",
    "Use the area Jacobian exactly once",
    "Pair every lane with a distinct reciprocal partner",
    "Bound history using duplicate seeds",
    "Balance reciprocal MIS across unequal densities",
    "Reject non-finite and asymmetric Jacobians",
    "Never revive unsupported surfaces",
    "Use independent dimensions for selection and RR",
    "Reject a delta edge",
    "Keep the chosen endpoint independent of later edges",
    "Include compatible zero-light samples in the estimate",
    "Retain confidence in a fully dark neighborhood",
    "Reject a back-facing outgoing ray",
    "Keep a light endpoint's footprint local to that candidate",
    "Count only segment endpoints in transparent path replay",
    "Reject a non-finite reverse density",
    "Replay the selected segment at the correct bounce",
    "Reject a different reconnection lobe",
    "Reject a blocked reconnection",
    "Check world-space position and orientation within ray error",
    "Average spatial chroma independently of which sample wins",
    "Preserve the scalar sampling target when averaging color",
    "Keep temporal winner chroma for spatial replay",
    "Separate diffuse and specular spatial shading",
    "Handle both extremes of RR fresh shading",
    "Use confidence MIS on a stable temporal shift",
    "Translate an unaligned frame without holes or aliasing",
    "Round-trip a maximum-depth path with a transparent endpoint",
    "Do not corrupt a good reservoir with a non-finite estimate",
    "Retire old paths without overflowing packed age",
    "Preserve a rare light over a capped temporal sequence",
    "Keep full reflection distance beyond the denoiser range",
    "Distinguish a reflection miss from a hit at zero",
    "Preserve spatial MIS, area change and guides across the trace pass",
    "Retain the other lane's full contribution for a rejected shift",
    "Store survival in the weight, outside the lighting target",
    "Keep the survival at the selected endpoint when tracing later bounces",
    "Preserve radiance when replaying a path that survived roulette",
    "Bound a temporal increase including the Jacobian",
    "Count an eligible dark history sample",
    "Follow the motion of the previous foreground",
    "Reject a foreground lookup behind the left edge",
    "Reject distant and out-of-bounds fallback pixels",
    "Require a whole footprint of nearer geometry before invalidating RR history",
    "Combine fresh paths while retaining the selected stream and primary guides",
    "Average all fresh paths including two zero draws",
    "Separate the sampling streams from live temporal paths",
    "Detect reveals no wider than the history footprint",
    "Require a reliable one-stop albedo drop across a wide reveal",
    "Preserve history across a brighter reveal or albedo quantization noise",
    "Ignore roughness and compare albedo without 8-bit wraparound",
    "Preserve luminance when choosing between bright and dark lobes",
    "Preserve expected RGB in each denoiser lobe",
    "Handle zero-energy lobes without division by zero",
    "Reject a bright history outlier in both directions of the pair",
    "Allow all compatible pairs when the contrast limit is disabled",
    "Keep spatial exchange between two fresh paths",
    "Compare weighted radiance instead of raw path weights",
    "Do not copy an isolated history path into a zero-light pixel",
    "Keep compatible zero-light pairs without dividing by zero",
    "Average two complete fresh draws in the same lobe",
    "Preserve energy while choosing the other fresh lobe",
    "Count dark fresh draws even when their lobe differs",
    "Average a third path after a change of denoiser lobe",
    "Keep the local fresh lobe when an imported path wins",
    "Ignore the donor fresh lobe when the receiver has not changed",
    "Keep the base fresh mix away from outliers",
    "Back off the motion boost on a bright fresh outlier",
    "Ease toward fresh for a bright reused path",
    "Do not amplify bright fresh light at rest",
    "Keep a dark pair stable",
    "Keep the base contribution when only the fresh estimate carries light",
    "Reject an isolated bright reused path when fresh is black",
    "Preserve the motion mix on agreeing estimates",
    "Keep the base fresh mix for subpixel motion",
    "Reduce the resampled share during fast camera motion",
    "Handle both motion directions symmetrically",
    "Use a smooth transition at moderate motion",
    "Preserve the two diagnostic endpoints",
    "Ignore invalid motion vectors during decorrelation",
    "Use opposite lobe and azimuth halves for the first two draws",
    "Visit each quarter exactly once with four fresh draws",
    "Recover the first-bounce seed after frame index wraparound",
    "Keep the draw index across endpoint selection and packing",
    "Use the donor path's draw index for replay after reuse",
    "Take the segment from a lit draw after three black draws of the same lobe",
    "Keep a lit segment when a subsequent draw contributes nothing",
    "Use the brighter fresh segment when it supplies most of the reflection",
    "Use the brighter reused segment even when its blend weight is small",
    "Keep a black sample stable when both segments are unlit",
    "Preserve the second lighting endpoint with its depth and path index",
    "Distinguish the two visibility tests at the same vertex during replay",
    "Count each light estimate exactly once in the fresh reservoir",
    "Preserve the unfiltered target for replay",
    "Apply the global firefly limit to each local path",
    "Keep the reservoir mass invariant under draw reordering",
    "Filter fresh lighting before computing the average",
    "Preserve the single-ray light proposal",
    "Replay the first separate shadow pair after an initial sample count change",
    "Keep separate shadow rays distinct when matching endpoints",
    "Balance the four cosine-squared draws at the midpoint of the blue noise grid",
    "Vary first-bounce roulette across the four strata",
    "Cover every quarter in both direction dimensions",
    "Visit all quadrants for any pair of primary random dimensions",
    "Bypass compression when the neighbourhood limit is disabled",
    "Preserve black and ordinary light",
    "Bound a bright path shared by both estimates",
    "Preserve RGB ratios on a bright coloured path",
    "Compress a twofold excursion smoothly",
    "Scale the limit with neighbourhood exposure",
    "Draw the cache CDF and emitter coordinates in the half-open unit interval",
    "Replay emitter dimensions from the packed seed and frame",
    "Separate emitter samples across draws",
    "Separate emitter samples across bounces",
    "Recognize the same path after its flags and hit distance change",
    "Keep independent initial draws distinct",
    "Skip sparsity adaptation with too few eligible neighbours",
    "Distinguish sparse lighting from dense lighting",
    "Interpolate between sparse and dense support",
    "Retain the configured stationary weight in a well-lit patch",
    "Reduce repeated history on sparse surfaces",
    "Avoid double counting motion and sparsity",
    "Prefer fresh light when reuse exceeds the RMS limit",
    "Keep the base mix when fresh light exceeds the peak limit",
    "Retain the peak with dense lighting",
    "Bound the influence of a lone bright neighbour",
    "Use the geometric mean of the two strongest observations",
    "Apply the sparse limit to a pair of hot samples",
    "Ease the supported peak as lighting density changes",
    "Preserve a fully black neighbourhood",
    "Refine low diffuse reflectance at the quantized boundary",
    "Keep four paths on brighter materials",
    "Disable the extra quartet explicitly",
    "Skip reflection refinement before the fourth pass",
    "Replay each quartet layer and primary stratum across frame wrap",
    "Give all eight draws equal mass and one frame of confidence",
    "Cap the history donor before adding the current frame",
    "Keep the confidence difference between duplicated and independent history",
    "Sum accepted spatial confidence before any feedback cap",
    "Limit an alternate reprojection to a single donor frame",
    "Include every cutout segment in the distance to a light",
    "Preserve the first-bounce guide on later bounces",
    "Discard the partial reflection distance when the ray misses",
    "Replay through a portal or camera without connecting across spaces",
    "Resume connection tests after a redirected edge",
    "Preserve an earlier connection when a later ray changes space",
    "Count a matching blocked light as a zero contribution",
    "Reject invalid endpoints even when their contribution is zero",
    "Use ordinary motion to translate physical hit positions",
    "Reject moving reflections whose motion is in the virtual view",
    "Use screen motion for a stationary object in a remote camera",
    "Reject invalid remote camera history",
    "Leave a single path unchanged when dark refinement is enabled",
    "Limit two-path sampling to one extra draw",
    "Keep the same path and guides when accumulating extra draws locally",
    "Visit each receiver once per four temporal passes across frame wrap",
    "Keep interleaved launches inside their own block at odd image sizes",
    "Keep the selected path weight and confidence when averaging spatial color",
    "Cover all four disocclusion receivers on each interleaved frame",
    "Expand compact spatial groups without changing their lane indices",
    "Read the correct shading page after translation on partial tiles",
    "Replay through the prefix and stop at the sampled depth",
    "Reject a missed, early, blocked or wrong-lobe replay connection",
    "Keep the local reservoir when normalizing the winning path would overflow",
    "Keep large finite weights on a valid low-density winner",
    "Use a new unordered sample offset when a transparent segment continues the bounce",
    "Keep the unordered sample offset when offering an emissive endpoint",
  };

  uint32_t results[std::size(kCases)] = {};
  struct {
    uint32_t startGroup[3];
    uint32_t endGroup[3];
  } dispatch = { { 0, 0, 0 }, { 1, 1, 1 } };
  struct {
    uint32_t* pData;
    size_t count;
  } params = { results, std::size(results) };
  testRestirPT(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
