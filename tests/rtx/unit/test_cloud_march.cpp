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

extern "C" void testCloudMarch(void* pVaryingInput, void* pEntryPointParams, void* pGlobalParams);

int main() {
  constexpr const char* kCases[] = {
    "Keep the span with horizon bias off",
    "Keep the span when the horizon shift is zero",
    "Skip a span ending at the near fade limit",
    "Keep a span crossing the near fade limit",
    "Count samples even in a fully faded span",
    "Keep nearby clouds at partial positive bias",
    "Skip a span starting at the far fade limit",
    "Keep a span crossing the far fade limit",
    "Keep distant clouds at partial negative bias",
    "Stop before the cloud base",
    "Stop exactly at the cloud base",
    "Enter the cloud layer",
    "Respect the maximum march distance",
    "Skip a disabled layer",
    "Clip the far side of the layer against the planet",
    "Stop at the eye inside the layer",
    "Start inside the layer looking down",
    "Allow history when the entire crossing fades out",
    "Skip the march when the scene clips the crossing at the fade limit",
    "Count the clipped sample in the debug view",
    "March when the scene leaves part of the crossing visible",
    "Tile the cloud placement across both axes at fractional spacing",
    "Repeat the same weather seed",
    "Change cloud placement with the seed",
    "Keep placement continuous across integer cell counts",
    "Carry local weather with the wind",
    "Disable local weather variation at zero spread",
    "Keep stratiform tops below the inversion",
    "Keep a saturated core when coverage is smaller than the feather",
    "Prevent cloud at zero coverage even on a saturated column",
    "Group tall narrow towers into broader updrafts",
    "Respect authored spacing for a shallow bank",
    "Keep placement contrast between integer tile frequencies",
    "Clip the sun path at the top of a shallow layer",
    "Clip a descending sun path at the base",
    "Keep the near shell crossing accurate at planet scale",
    "Keep full cores at maximum erosion",
    "Keep erosion continuous near the soft limit",
    "Preserve ordinary erosion",
    "Respect the sample budget in short crossings",
    "Resolve the occupied portion of a thin deck",
    "Vary the growth of mature and young cores below the same inversion",
    "Keep the condensation level independent of maturity",
    "Allow a common cloud top when variation is disabled",
    "Keep the shoulders below the crown with narrow feathering",
    "Keep the waterline intact with narrow feathering",
    "Match the offline placement sample to one RGBA8 texel",
    "Align clouds with the atmosphere at Y-up scene scale 0.5",
    "Align clouds with the atmosphere at Y-up scene scale 1",
    "Align clouds with the atmosphere at Y-up scene scale 2",
    "Align clouds with the atmosphere at Z-up scene scale 0.5",
    "Align clouds with the atmosphere at Z-up scene scale 1",
    "Align clouds with the atmosphere at Z-up scene scale 2",
    "Resolve altitude along a 124 km horizontal ray",
    "Resolve the curvature of a short tangent near the ground",
    "Resolve a 75 cm descent from one metre above sea level",
    "Enter a thin deck from one metre below",
    "Enter a thin deck from one metre above",
    "Clip the second crossing of a thin deck behind the planet",
    "Keep a tangent crossing of a low deck at sea level",
    "Block a descending ray starting exactly at sea level",
    "Block a descending ray starting half a metre above sea level",
    "Project a three-degree sun onto the spherical cloud base",
    "Hide the disc below the march opacity threshold",
    "Keep an unobstructed solar disc at full visibility",
    "Match the partial disc visibility remap to the march",
    "Keep sky aerial perspective outside the fog handoff",
    "Keep the diffusion of a continuous deck",
    "Retain transmission through thin backlit clouds",
    "Keep the illuminated face of an isolated cloud",
    "Resolve a side-lit cloud at half phase",
    "Suppress the slab floor for a thick isolated silhouette",
    "Vary both type and coverage with the weather seed",
    "Vary the hex tile pattern with the weather seed",
    "Repeat local weather and hex tiling at the highest preset seed",
    "Bound the horizontal coverage gradient used for empty space skipping",
    "Carry seeded controls and the hex field together in the wind",
    "Normalize hex weights and measure the nearest triangle edge",
    "Keep all three patch widths between the nominal width and sqrt(2) times that width",
    "Keep the rotated field continuous across both tile axes",
    "Keep the blended field continuous across horizontal and slanted triangle edges",
    "Keep existing transforms with variation disabled",
    "Rotate continuously from zero variation",
    "Keep clear air free of diffuse sunlight",
    "Vary patch width between neighbours",
    "Preserve distance with coverage variation disabled",
    "Round the updraft peak without lowering its centre",
    "Join the dome smoothly to the linear flank and stop at one cell",
    "Match a rounded updraft to the offline RGBA8 placement sample",
    "Round the shoulder while retaining full presence at the core",
    "Keep the growth slope continuous as presence saturates",
    "Keep the waterline fixed under shoulder smoothing",
    "Reach full height with a narrow or absent smoothing interval",
    "Preserve ambient light under uniform and open neighbouring columns",
    "Keep the ambient path clear at zero extinction",
    "Occlude either hemisphere independently without blocking the whole sky",
    "Exclude ambient neighbours across both grid seams",
    "Fade ambient visibility continuously across the grid margin",
    "Repeat mixed updrafts at the same seed and recover the original tile at zero development",
    "Tile mixed updrafts across both axes at fractional spacing",
    "Develop both shallower and taller cores without moving their condensation level",
    "Disable the upper crossing and its shadows at zero coverage",
    "Cross the upper layer from below both decks",
    "Allow history between layers only when the scene leaves an upper crossing",
    "Start at the eye inside the upper layer",
    "Cross the upper deck before the lower one looking down from above",
    "Clip the far upper crossing against the planet",
    "Turn and accelerate the upper wind",
    "Carry the upper pattern with its own wind and vary it with the seed",
    "Match vertical disc attenuation to the upper optical depth",
    "Keep forward-scattered light in the upper beam illuminating lower clouds",
    "Leave an upward beam clear above the upper layer",
    "Keep a distant upper layer outside the shadow range",
    "Traverse only half a column from the middle of the upper layer",
    "Fade the upper optical depth smoothly at the march limit",
    "Keep upper density bounded and confined to the local vertical profile",
    "Retain crown relief at saturated upper coverage",
    "Vary the upper crown more than its base",
    "Traverse the primary layer before the upper layer from below",
    "Reach only the facing layer on vertical rays between decks",
    "Preserve the far upper crossing when descending from its exact base",
    "Traverse the occupied upper layer first in both directions",
    "Reach both decks only when looking down from above",
    "Surround both primary crossings with upper crossings along the limb",
    "Visit only the primary crossings with upper coverage disabled",
    "Traverse the occupied primary layer first in both directions",
    "Match the saturated upper column to the integral of its neutral vertical profile",
    "Increase upper column depth monotonically from clear air to saturation",
    "Keep diffuse transmission at unity in air and halve it at transport depth 4/3",
    "Decrease diffuse transmission continuously toward zero in thick cloud",
    "Receive no reflected light without a lower cloud",
    "Return only the first reflection without an upper cloud",
    "Match layered sunlight and skylight to an explicit series of reflections",
    "Keep reflected light linear to first order in a thin lower cloud",
    "Keep the return finite when both decks are perfectly reflecting and transmit no light",
    "Keep the reflection map anchored on both sides of zero",
    "Move the reflection map by whole texels when the camera crosses a boundary",
    "Keep the return filter and projected sunlight inside the far grid",
    "Resolve vertical and horizontal chords through a shallow grid cell",
    "Choose the first face reached along an oblique ray through a non-cubic cell",
    "Conserve the attenuated beam across three layers of different density",
    "Limit the incident beam to unity at an exposed cell",
    "Deposit no beam energy at zero density or zero extinction",
    "Favour sky light when looking up and ground light when looking down in thin cloud",
    "Keep hemisphere weights bounded for highly forward scattering",
    "Prefer the nearer illuminated boundary in thick cloud",
    "Preserve uniform ambient radiance through an uneven column in either direction",
    "Keep only the incident light directional in a reflecting column",
    "Merge the extra solar tap continuously in thin and resolved cells",
    "Hide a pinned primary at zero coverage under an active upper deck",
    "Retain the primary when coverage can vary above zero",
    "Remove zero-extinction cells before computing their mean free path",
    "Reject upper cloud history behind a surface above an empty primary layer",
    "Skip the empty primary layer on the way to the upper deck",
    "Keep both upper crossings on a grazing ray when the primary is empty",
    "Exclude the gap and upper deck from the primary grid altitude range",
    "Keep the optical depth of a sunlit column when the sun is high",
    "Match integrated upper cloud shadows across the solar disc at three degrees",
    "Avoid sharp shadow bands across ten metres of cloud height",
    "Resolve the finite solar disc in grazing shadows",
    "Avoid filtering the solar disc twice in the visibility probe",
    "Average the light through clear and opaque halves of the disc",
    "Keep direct and diffuse ground lighting on the same solar path",
    "Keep shadows on tall clouds as the sun crosses the horizontal",
    "Fade each half of the disc at its own distance to the deck",
    "Exclude upper clouds beyond the planet's limb",
    "Keep the same foreground air as distant cloud coverage changes",
    "Subtract blocked sunlight without darkening light beyond the air column",
    "Keep an empty or unshadowed sky unchanged",
    "Retain diffuse light when the sky and air marches differ",
    "Map the apparent horizon into the cloud shadow grid",
    "Clamp sky shadow samples at both poles",
    "Require both air shadows and sky aerial perspective to darken the sky",
    "Skip a sun path across the fully faded disc even in the sample count view",
    "Keep a sun path that enters or leaves the fully faded disc",
    "Keep a sun path crossing visible cloud between two faded endpoints",
    "Keep the sun path at partial horizon bias",
    "Keep the sun path with the horizon shift disabled",
    "Allow seeded type variation with uniform coverage",
    "Use the general shader for any coverage variation",
    "Use the general shader for any upper layer coverage",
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
  testCloudMarch(&dispatch, &params, nullptr);

  for (size_t i = 0; i < std::size(kCases); ++i) {
    if (!results[i]) {
      std::cerr << "FAILED: " << kCases[i] << '\n';
      return -1;
    }
  }
  return 0;
}
