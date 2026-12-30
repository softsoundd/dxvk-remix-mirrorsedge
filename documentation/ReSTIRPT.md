# ReSTIR PT Enhanced

This experimental indirect lighting mode traces fresh paths, then tries paths from the previous frame and a nearby pixel. It can replay glossy bounces before connecting to a shared surface. SHaRC remains the default. Keep RTXDI enabled for the usual direct lighting path.

## Try it

In the RTX Remix Developer Menu, open **Rendering → Lighting → Indirect Illumination**. Choose **ReSTIR PT Enhanced (Experimental)** under **Integrate Indirect Illumination Mode**. The **ReSTIR PT Enhanced** section below the selector contains the tuning controls. For a persistent selection, set the following option in [`user.conf`](RemixConfig.md) while the game is closed.

```ini
rtx.integrateIndirectMode = 4
```

For a single launch, set `RTX_INTEGRATE_INDIRECT_MODE=4` in the game's environment. A value in `user.conf` takes precedence. Look for `[RTX] Integrate Indirect Mode: ReSTIR PT Enhanced - activated` in the Remix log. Choose mode `3` to return to SHaRC. For an importance-sampled reference, select mode `0` after applying the graphics preset and allow the renderer to accumulate. Check the active mode in the log because applying a preset can select a radiance cache. Sparse rendering is suspended while PT is selected. The renderer retains the sparse setting for compatible modes.

### Controls

The mode selector is a user setting. By default the developer menu saves the tuning controls below to the Remix configuration layer (`rtx.conf`). An active layer override can redirect those edits. In a configuration file, include the category, for example `rtx.restirPT.initialSamples = 1`.

| Option under `rtx.restirPT` | Default | Effect |
| --- | --- | --- |
| `initialSamples` | 1 | Trace 1–4 fresh paths at eligible primary surfaces when reuse is active. With Ray Reconstruction and the default reuse settings, one path enables [interleaved reuse](#interleaved-reuse). |
| `refineDarkSurfaces` | True | At four initial paths, add four more on eligible surfaces with diffuse albedo luminance at or below 32/255 after quantization. This costs additional tracing. |
| `reorderInitialPaths` | False | Enable shader execution reordering for fresh paths when the indirect Trace Ray pass supports it and has it enabled. This does not affect replay. |
| `temporalReuse` | True | Reproject a previous path using the primary motion vectors. Turning it off discards history. |
| `signalDisocclusions` | True | Signal depth-confirmed reveals to Ray Reconstruction along thin edges and where the revealed surface has much lower diffuse reflectance. Applies during temporal reuse. |
| `spatialReuse` | True | Exchange paths with one nearby pixel on each scheduled spatial update. |
| `spatialFeedback` | False | Save spatial winners for reuse in future frames. The default keeps temporal paths in history so a bright path cannot spread to more neighbours every frame. |
| `maxHistoryLength` | 2 | Cap incoming history at 1–64 samples before adding the current frame. Lower values respond faster. A path can survive four times the limit, up to 255 frames, so rare bright samples can fade before expiration. |
| `reduceDuplication` | True | Lower the confidence cap when the same source path spreads to many nearby pixels. |
| `fireflyThreshold` | 2.5 | Limit the brightness ratio for pairs containing history. Under Ray Reconstruction, adjust the fresh weight for motion and sparsely lit surfaces and limit bright outliers relative to nearby samples. Applies with both reuse passes enabled. Lower values reduce the contrast needed to trigger the checks. Set to 0 to disable these checks. |
| `rrDecorrelation` | 0.85 | Base fresh lighting weight under Ray Reconstruction. At 0 only the resampled path shades eligible hits. At 1 only the fresh estimate is displayed. |

Disable both reuse passes to inspect one fresh path. The initial count, dark-surface refinement and RR fresh weight are inactive in that configuration. PT respects the configured bounce limit. If roulette is enabled, it starts after the first two bounces or the configured minimum, whichever is later. This reduces the chance of very large weights on dark materials. Direct lighting and the NEE cache remain separate options.

On the first switch to PT the renderer may pause while the new pipelines become available. If one 64-byte-per-pixel reservoir exceeds the device’s storage buffer range, Remix logs a warning and switches to ReSTIR GI. Lower the internal render resolution and reselect PT to try again.

## Implementation

The [PT pass](../src/dxvk/rtx_render/rtx_restir_pt.cpp) and [its shaders](../src/dxvk/shaders/rtx/pass/restir_pt) use Remix’s Slang implementations for material and BSDF evaluation, visibility tests and light sampling. Direct lighting and indirect reuse stay separate, as in [NVIDIA’s ReSTIR PT guide](https://github.com/NVIDIA-RTX/RTXDI/blob/v3.2.0/Doc/RestirPT.md). The footprint, reciprocal pairing, history reduction and roulette techniques follow [Lin, Kettunen and Wyman](https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/). See also [Falcor 9.0](https://github.com/NVIDIAGameWorks/Falcor/releases/tag/9.0).

On the default NVIDIA path, initial and replay rays use Trace Ray. Replay follows `rtx.enableShaderExecutionReorderingInPathtracerIntegrateIndirect` when supported. To reorder fresh paths as well, turn on **Reorder Initial Paths**. Reordering can help group sparse replay work but add overhead to dense initial tracing. Compare the initial pass time on the target GPU when tuning this setting.

Secondary hits follow `rtx.displacement.enableIndirectHit`. Both ray-query settings use inline queries in compute for PT. As in the existing indirect compute path, these queries include displacement support in the same shader as the outgoing primary ray. PT misses sample the physical atmosphere and cloud dome when enabled. The existing compute-only importance sampler uses the skybox instead, so use Trace Ray when comparing physical sky lighting.

### Relationship to ReSTIR PT Enhanced

This is an experimental adaptation of the [Enhanced paper](https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/lin2026restirptenhanced.pdf) to Remix. The following choices matter when comparing results or extending the pass.

| Technique | Remix behavior |
| --- | --- |
| Initial and temporal confidence (§2.2) | A frame contributes one unit regardless of the number of initial paths. Only the incoming history is capped. An accepted temporal pair therefore has confidence `1 + min(previous, cap)`. Spatial reuse sums both accepted confidences. |
| Reciprocal selection (§3) | One reciprocal pair per scheduled pixel in a translated 8 × 8 tile. The paper also evaluates wider neighborhoods and multiple pairings. A rejected pair keeps its local sample. |
| Footprints and duplication (§§4–5) | The two area-density tests use the primary footprint with `c = 0.02`. Duplicate path origins lower the next temporal cap over a 17 × 17 neighborhood. |
| Lighting and reconnection (§6) | RTXDI direct lighting stays separate. A connection anchors one world-space vertex. Replay regenerates the suffix and light draws from the source random stream. The sampled emitter can change. Forced reconnection to a stored light and unified direct and indirect reservoirs are omitted. |
| Color and disocclusion (§§6.3–6.4) | Spatial shading averages compatible contributions in the same denoiser lobe. At a reveal, a second history lookup estimates the motion of the occluder from camera motion. It assumes the occluder is static. |
| Remix sampling and reconstruction | The default keeps temporal reservoirs for history. Interleaved reuse, extra draws on dark materials, the RR blend and outlier limits are local choices. The blend and limits can change mean brightness. |

### Initial sampling

Initial sampling uses at most two full-screen dispatches. The first consumes the ray from direct integration and records whether each pixel can reuse paths. If more paths are requested, the second dispatch accumulates them in order and stores the final reservoir once. The first dispatch stores the fresh estimate in RGBA16F. The second preserves that precision between the first four draws by rounding the intermediate results to FP16. The fourth draw and any dark-surface refinement share a full-precision accumulator until the final store.

The direct pass samples the first indirect ray once. It forwards the first-bounce light PDF and roulette survival probability in the existing NEE task image. Extra paths and replay use the same [first-bounce sampler](../src/dxvk/shaders/rtx/algorithm/indirect_first_bounce.slangh). The first-bounce draws within each quartet use 8-bit digital shifts of one blue-noise layer. Two draws sample opposite halves for lobe selection and azimuth. Four cover the four quarters of the lobe, azimuth, elevation and optional roulette draws. For every pair of the first three dimensions they cover each quadrant once. The draw index travels with the replay seed. With first-bounce lobe dithering enabled the shader uses independent layers for the Bayer sequence. Later bounces and light choices use separate random streams for each path. For a ray that continues through a cutout, both tracing backends use the segment index to select the offset for unordered samples.

Only the original draw writes the per-pixel NEE training task and secondary-ray interaction counters. Within a lobe, a luminance-weighted choice of path keeps one real reflection segment for fog. When fresh and reused estimates agree on the lobe, resolve keeps the distance from the larger weighted contribution.

**Refine Dark Surfaces** uses material reflectance to determine the extra path count before any draw contributes. Dark diffuse materials and metals with a weak diffuse component can have very sparse illumination. These pixels take a second quartet with a separate blue-noise layer. The stored frame identifies the quartet and two bits identify the draw within it. Each draw counts equally toward the average, including draws that find no light. The four primary NEE samples and the history confidence stay unchanged. Turn this setting off to compare the original four paths.

The [indirect integrator](../src/dxvk/shaders/rtx/algorithm/integrator_indirect.slangh) offers sky, transparent-segment, emissive and next-event contributions to a reservoir. Selection probability is proportional to luminance. The initial pass averages the estimated luminance of the draws, including zeros. Each estimate is the selected target luminance times its reservoir weight. The winning draw supplies the random stream for replay. A frame contributes one unit of temporal confidence regardless of how many initial paths were traced.

The fresh estimate averages RGB directly within a lobe. Across diffuse and specular lobes it preserves the average luminance and samples a representative colour, lobe and distance together. Bit 14 of the packed path records a change relative to the original first ray. That bit stays with the receiving pixel even when another path wins, so the resolve pass can update the geometry flags after all replay reads finish.

Roulette controls how often fresh paths reach an endpoint. For reuse, the target excludes the reciprocal survival factor. The initial reservoir weight is the sum of fresh contribution luminances divided by the selected target luminance. This accounts for survival once. A shift replays the path up to the selected endpoint without another roulette test. Roulette stops the continuation and preserves any contributions already collected. A draw that collects no light still counts toward the average.

With multiple fresh paths or interleaved reuse, each path can trace separate shadow rays for the analytic light and a triangle sampled from the NEE cache at a secondary surface. A bright light behind a blocker can otherwise displace a visible emitter before the shader tests visibility. Each contribution keeps its own sampling density and endpoint tag, so replay checks the chosen light once. The first path in each set of four uses the cell’s precomputed sample table. Only the original path submits cache feedback. When candidates are available, the other three paths in each set sample the same candidate distribution and generate independent points on the emitters. They use the cache update’s texture footprint and convert the area density to solid angle at the hit. The pixel seed, frame and bounce determine those random draws during replay. If a reshuffled cell retains samples without candidates, all paths use its table. The packed path saves the light sampling method so that changing the number of initial paths does not change the proposal during replay.

When the NEE cache provides emissive triangles at a primary hit, its separate integration pass stratifies the candidate distribution using the configured initial path count. Interleaved reuse keeps four draws for this light even though it traces one indirect path. It takes one draw when both reuse passes are off or the material is ineligible. Dark-surface refinement only adds indirect paths. Misses and occluded samples remain in the denominator. Only the first draw updates the cache. A retained sample without a current candidate list is evaluated once.

When the NEE cache supplies analytical lights and RTXDI sample stealing is inactive, the first Trace Ray dispatch can use a specialized hit shader for standard opaque and translucent surfaces with WBOIT. This draw always uses the cached emitter sample table. Extra draws and replay retain the other sampling methods. At primary hits, a draw with zero diffuse and specular contribution can skip its visibility ray while still counting toward the average. Debug views keep the visibility test.

### Interleaved reuse

With Ray Reconstruction active, the PT defaults enable interleaved reuse. **Initial Paths** is **1**, temporal and paired spatial reuse are enabled, and **Include Spatial Samples in History** is off. Changing any of these conditions returns the enabled reuse passes to full rate. The paper measures full-rate reuse.

Every eligible pixel traces one fresh path. A rotating phase schedules temporal replay at one pixel per 2 × 2 block. The other pixels retain their fresh reservoirs. With disocclusion signaling enabled, they still test for revealed surfaces. Replay error, reprojection and temporal radiance debug views run temporal replay at full rate for inspection.

The spatial pass selects one translated 8 × 8 tile in each block of four tiles. Both members of a pair participate together. The replay and exchange passes dispatch only the selected tiles. Resolve inverts the grid translation to read the temporal estimate for each remaining pixel, including neighbours used for firefly suppression. The phase advances with the renderer frame even when random seeds are frozen. Interleaving gives a stationary pixel fewer opportunities to build up temporal confidence and can increase low-frequency lighting fluctuations.

### Replay termination

Once a bounce has resolved all of its ray segments, the first eligible connection cannot change. Replay stops if that connection differs from the stored one or if the stored connection was missed. At a light endpoint, replay checks the connection footprint before tracing visibility. A blocked light with a matching connection still contributes a zero-radiance draw. Separate light proposals only need BSDF evaluation for the selected endpoint. Joint proposals still evaluate both lights to reproduce their selection probability.

### Temporal reuse

For ordinary surfaces the renderer projects the traced hit, including surface motion, into the previous jittered camera. The history lookup then falls on the previous frame’s sample grid. Ray Reconstruction keeps the unjittered motion guide. Position, normal, roughness, albedo and replacement flags gate reuse.

Reflection replacements, stationary objects seen through remote cameras and the forced static motion override use the screen motion vector. The first two keep their physical positions for validation. Reflected objects with nonzero virtual motion skip temporal reuse because that motion is expressed in the reflected view. A negative fourth motion component invalidates the correspondence.

If nearer geometry covered an ordinary hit, the previous occluder’s camera motion supplies a second lookup. This assumes a static occluder. The alternate must match the revealed surface, contributes at most one frame of confidence and requires a fresh path evaluation at the receiver. The optional reconstruction hint requires a full 2 × 2 footprint of nearer geometry. It covers thin reveals where the two motions differ by at most two input pixels. It also covers wider transitions when the foreground has more than twice the diffuse reflectance of the newly visible surface, accounting for guide quantization.

The shader replays the source pixel and frame’s random draws at the receiving surface. The first eligible edge uses a dual footprint test with the paper’s factor of 0.02. Delta and narrow glossy components use random replay. A temporal contribution cannot grow past its previous estimate through a large target or Jacobian change. This bound limits fireflies but can delay a genuine lighting increase.

For a connection, the shader aims at the stored world position and checks the hit position and normal. It multiplies the sample weight by the new area density divided by the original one. Ratios outside [1/16, 16] reject the shift. The shader replays the suffix in the current scene and re-evaluates visibility. A blocked light sample at a matching endpoint contributes zero and retains its confidence. A failed connection or invalid Jacobian contributes no confidence.

Cutouts can split one bounce into several ray segments. Their sum determines the emitter density for multiple importance sampling (MIS) and the first-bounce hit distance. A final sky miss replaces the partial distance with the negative fog sentinel and zero denoiser distance. Portal and camera redirects invalidate the pending straight connection and the previous vertex’s light proposal. Earlier connections survive, and a later bounce can start a new edge.

The area-density ratio applies only to the redirected edge. The suffix reuses random draws, so its outgoing direction is free to change. Adding a density ratio for a fixed outgoing direction would require a different shift mapping. Confidence weighting in time avoids a previous-frame acceleration structure but can bias the result when visibility or the set of replayable paths changes.

### Paired spatial reuse

A randomly translated 8 × 8 grid and a shared nonzero XOR mask give each lane a distinct partner that maps back to it. This differs from the paper’s precomputed permutations. Each scheduled receiver attempts at most one shift. A compatible zero-light draw contributes confidence without tracing a ray. The partner supplies its reciprocal multiple importance sampling weight. All lanes participate in synchronization on partial tiles.

If either path came from a previous frame, the pair checks its two weighted luminances before shifting. Both lanes reject a large ratio and retain their own full estimates. Two fresh samples bypass the luminance test. Their surfaces and shifts must still be compatible. This heuristic can change the mean because it depends on the sampled contributions.

Inline queries exchange the weights in group memory. Trace Ray writes the shifted sample and balance weight into the old history page, then a short compute pass exchanges the weights. When the two contributions use the same denoiser lobe, spatial shading uses the weighted RGB sum. The winner keeps its seed, scalar importance and sampling weight. Replaying a winner recomputes the entire target.

With Ray Reconstruction, resolve blends the fresh and resampled estimates whenever they share a denoiser channel. When the first-bounce lobes differ, a separate random draw chooses one estimate and its guides in proportion to its weighted luminance. Both choices yield the same combined luminance. This choice preserves the expected RGB of each lobe before the outlier limit and downstream filtering. Both members of a spatial pair still participate in the reciprocal exchange. The fresh mix only affects display shading.

### Firefly suppression

The global `rtx.fireflyFilteringLuminanceThreshold` limits each fresh path before the shader averages it with the others. The initial reservoir applies the same limit to the sum of endpoint luminances before dividing by the selected target luminance. The target stays intact for replay. A limit of zero disables the global cap. This is separate from the PT controls for resampling and reconstruction.

Motion at the input resolution increases the fresh fraction under Ray Reconstruction. Between one and four pixels per frame it gradually lowers the reused fraction from `1 − b` to `(1 − b)²`, where `b` is the base fresh weight. This helps reduce moving speckles and can also shift brightness as a pan starts. Setting `rtx.restirPT.fireflyThreshold` to zero disables this adjustment.

With both reuse passes enabled and a fresh weight between zero and one, resolve estimates a local brightness limit. It uses two measures of nearby resampled luminance. A bright reused path is compared with the root mean square. A bright fresh path is compared with the brightest qualifying neighbour, so that a few legitimate bright paths can still light a dark surface. Each measure is multiplied by the firefly threshold. The 11 × 11 window excludes the centre and other copies of the same replay seed and frame. It needs at least 12 positive samples on similar normals, roughness, albedo and reflection replacement flags. Near-mirror surfaces skip this check.

On surfaces where few paths find light, reusing a rare bright path can produce visible boiling. With at least 24 eligible neighbours, [resolve](../src/dxvk/shaders/rtx/pass/restir_pt/reconstruction.slangh) counts the fraction with positive lighting, including valid black draws in the denominator. The response is strongest at 35% or less and fades smoothly to zero at 70%. At full strength the stationary fresh fraction reaches the same value as at four pixels per frame. The fresh limit uses the geometric mean of the two brightest observations, bounded between 40% and 80% of the peak and floored at the root mean square. This keeps an isolated spike from setting the limit for all of its neighbours. Motion and sparsity use the stronger adjustment once. Both leave the configured base and the stored reservoir unchanged.

When the brighter estimate lies between one and two times this limit, the shader adjusts its blend gradually. A bright reused path shifts the blend towards fresh lighting. A bright fresh path moves the blend back towards the stationary weight, including its sparse-light adjustment. The adjustment fades when both estimates agree.

The same bright path can appear in both estimates. For blended luminance `Y` above the higher limit `L`, the output luminance is `L × (2 − L / Y)`. It joins the unmodified signal smoothly at `L` and approaches `2L` for an extreme spike. This scales all three colour channels together and leaves the selected segment, lobe and history unchanged. It does not distribute lighting to other pixels. The check runs before the separate first-bounce NEE pass. It can dim rare highlights, so check brightness against an accumulated reference before lowering the threshold.

### Resolve and lifetime

Resolve counts repeated path origins over a 17 × 17 neighbourhood of the history page. With `D` equal to the number of copies divided by 288, the next temporal cap is `lerp(maxHistoryLength, 1, D^0.1)`. The count follows the page retained for history, which can differ from the page used for shading. As described in §5, reducing confidence based on the sampled path can introduce bias where many copies occur.

Resolve writes radiance, first-bounce distance and the diffuse or specular classification before the existing cloud, indirect NEE and denoising passes. It preserves the full reflection segment for volumetric fog and clamps only the denoiser distance.

The two dense 64-byte path buffers and a 16-bit duplication image cost 130 bytes per render pixel, about 257.1 MiB at 1920 by 1080 and 1028.3 MiB at native 3840 by 2160 before alignment. These resources are allocated only while PT is active. Net device memory also depends on the resources released by the previous mode. Mode switches, camera cuts, history resets, resolution changes, skipped frames and bounce-limit changes invalidate temporal reuse.

## Verification

The GPU pass timer reports **ReSTIR PT Initial**, **ReSTIR PT Temporal**, **ReSTIR PT Paired Spatial** and **ReSTIR PT Resolve** inside **Integrate Indirect Raytracing**. Avoid adding nested times to the parent. For ReSTIR GI the separate **ReSTIR GI** pass also contributes to indirect lighting cost.

| Debug view | Meaning |
| --- | --- |
| 630 · Sample Source | Red indicates a previous frame, green a new neighbour and blue a new local sample. This shows the winner before RR substitution. |
| 631 · Reconnection | Green indicates a first-hit connection, orange a later connection and blue full random replay. |
| 632 · History | Red indicates age, green confidence and blue the local fraction of duplicate paths. |
| 633 · Replay Error | The temporal pass shifts a local sample to itself. Green means less than 1% relative error, red shows larger differences, and blue indicates a failed shift. Enable temporal reuse and allow history to initialize. |
| 634 · Reprojection | Before shifting, green marks receiver motion, blue marks an alternate lookup using the occluder and red marks a rejected candidate. Black marks unsupported pixels. |
| 635 · Radiance Comparison | Before first-bounce NEE, red shows fresh luminance, green the estimate from reuse and blue the resolved output. Neutral areas indicate agreement. Pixels without a reusable sample display their fresh value in all channels. |
| 636 · Initial Endpoint | The selected initial path marks an emitter in red, a light sample in green, a separate cached triangle in yellow and a sky or segment contribution in blue. Intensity shows the initial reservoir estimate. |
| 637 · Initial Path | Red shows the initial estimate. Green repeats that value for a specular first bounce and blue repeats it for a path longer than one bounce. |
| 638 · Temporal Radiance | Red shows reprojected light from the previous frame, green shows light after replay and blue shows the accepted amount. Red and green use the same confidence weight. |
| 639 · Emissive Hits | Sum of luminances from fresh paths hitting emitters. Green marks hits represented in the NEE cell. Red marks missing proposals at the first hit and blue marks missing proposals at later hits. Divide by the number of draws to compare different sample counts. |

Black in the source, history and reconnection views means there is no reusable path. Secondary integration surfaces, view models, participating media, portal views, transmission replacements, thin-film coatings, thin opaque subsurface materials, partially opaque primary materials and near-mirror cloud replacement paths keep their fresh integration. Primary reflection replacement can reuse eligible opaque hits and retains the existing NEE cache path.

### Visual checks

Keep direct lighting, bounce limits and render resolution consistent across modes. Capture images separately from timing runs. Use matched camera poses and fixed exposure to check brightness. Repeat with normal exposure to check stability during play. A tone-mapped comparison alone cannot establish equal scene radiance.

- Hold the camera still on a dark, indirectly lit surface. Check for fluctuations in brightness after the lighting settles.
- Pan past a foreground edge. Check newly visible surfaces for traces of the foreground in the first few frames.
- Move toward and away from a surface, then repeat with lateral motion. Look for isolated bright pixels and check that fine normal-map detail and glossy reflections remain visible.

For an accumulated reference on an NVIDIA GPU, use Trace Ray with importance sampling at native resolution. Disable Ray Reconstruction, enable `rtx.useDenoiserReferenceMode` and set `rtx.accumulation.numberOfFramesToAccumulate`. The `rtx.debugView.accumulation` options only affect debug output. Check a second reference with a higher frame limit before treating small differences as recovered detail.

### Unit tests

Run `meson compile -C _CompUnitTest_x64 test_restir_pt` and `meson test -C _CompUnitTest_x64 test_restir_pt` in a configured unit-test build. The [Slang tests](../tests/rtx/unit/test_restir_pt.slang) exercise packing, candidate selection, weight overflow, segment sampling, footprint tests, history caps, reciprocal pairing, emitter replay, cutout distances, redirected paths, motion validation, interleaved coverage and the response to sparse lighting through the CPU test target `test_restir_pt`.
