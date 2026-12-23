# Glass Panels

Real building glass is never perfectly flat. Each pane of an insulated unit bows in or out a few millimeters, sits at a slightly different angle in its frame, and carries the parallel ripples that tempering rolls into it. Reflections in a glass facade therefore warp and break up from pane to pane. The Glass Panels texture category reproduces this on the mirror-like parts of opaque materials.

## Using Glass Panels

### What to tag

Glass Panels works on opaque Remix materials whose glass is near-zero roughness in the roughness texture, with rougher frames or mullions between the panes. Trim sheets work well: only the glass areas are distorted, and each area between two frames becomes its own pane. A material with a constant roughness and no roughness texture treats each repeat of its texture as one pane.

Mirror reflections (PSR) need a perceptual roughness of about 0.03 or less, so the effect is strongest there. Translucent materials are not affected.

With parallax occlusion mapping (POM) active, displaced glass also needs `rtx.displacement.enablePSR` for mirror reflections. POM moves the material samples, but the reflected ray starts on the mesh. Raised trim in the same height map cannot block it.

Tag a material in the developer menu's texture list with the **Glass Panels** category, which writes its hash to `rtx.glassPanelTextures`. Replacement meshes can also carry `remix_category:glass_panels`, and the Remix API has `REMIXAPI_INSTANCE_CATEGORY_BIT_GLASS_PANELS`.

### Reflection strength and interior

Other materials lose their mirror reflections (PSR) as soon as their glass has any diffuse color, which is why mirror-like glass is often authored fully metallic. Glass panels keep them. The diffuse color that metallic below 1 leaves on the glass stands for the interior seen through it. That interior is lit from the volumetric lighting, so it stays free of noise, and `rtx.glassPanels.interiorBrightness` scales it.

In the glass areas, with albedo in linear terms:

- the head-on reflectance is `0.04 * (1 - metallic) + albedo * metallic`,
- the interior is `albedo * (1 - metallic)`.

Real glass reflects about 8% head-on as a single pane, 12–15% as clear double glazing and 20–40% as mirrored office glass. Every kind rises towards 100% at grazing angles, which the renderer does on its own. For example, metallic 0.79 (201 in the texture) with an albedo of 0.14 (sRGB 105) reflects 12% over an interior of 0.03. Fully metallic glass reflects its albedo at every angle, which looks like a mirror rather than glass. The glass still needs a perceptual roughness below about 0.03 for mirror reflections.

### Tuning

**Rendering > Glass Panels** in the developer menu holds the settings. Lengths are at real-world scale (`rtx.sceneScale` converts them).

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.glassPanels.enable` | True | Enables pane distortion and mirror reflections over a diffuse interior. |
| `rtx.glassPanels.strength` | 1 | Scales every distortion at once. Set it to 0 to check flat reflections without losing the interior. |
| `rtx.glassPanels.roughnessThreshold` | 0.05 | The roughness below which the material counts as glass. The distortion fades in below it, and fully applies below half of it. |
| `rtx.glassPanels.pillowDepthMillimeters` | 2 | How far the middle of each pane bows. |
| `rtx.glassPanels.pillowOutwardFraction` | 0.5 | The share of panes that bow outwards. |
| `rtx.glassPanels.paneTiltMilliradians` | 1 | The largest random tilt of each pane. |
| `rtx.glassPanels.rollerWaveAmplitudeMillimeters` | 0.05 | The height of the roller waves. |
| `rtx.glassPanels.rollerWaveLengthMeters` | 0.3 | The distance between roller wave crests. |
| `rtx.glassPanels.rollerWaveAxis` | Horizontal | Which way the crests run. |
| `rtx.glassPanels.wavinessMilliradians` | 0.5 | Scales the slope of the broad, irregular ripples on each pane. |
| `rtx.glassPanels.wavinessScaleMeters` | 1.5 | The size of those ripples. |
| `rtx.glassPanels.interiorBrightness` | 1 | Scales the brightness of the interior seen through the glass. |
| `rtx.glassPanels.paneMapResolution` | 512 | The resolution panes are found at. Raise it when thin frames do not separate panes. |
| `rtx.glassPanels.speckSize` | 16 | The size, in pane map texels, up to which rough specks and scratches inside the glass count as glass instead of splitting their pane. |

Small values go a long way, because a reflection turns by twice the angle the glass does. With Mirror's Edge per-map settings, any of these can differ per map in `rtx-remix/maps/<map>.conf`.

### Checking the panes

The **Glass Panels: Pane IDs** debug view shows a random color for each pane, scaled by how strongly it is distorted. Each pane between two frames should be a single color. **Glass Panels: Pane Coordinates** shows the hit's place in its pane as red and green, and the distortion's strength as blue. Both views show the surfaces the camera sees directly, not glass seen in reflections.

Each bake logs a line starting with `[RTX-GlassPanels] Baked`, with the pane map's size and the roughness texture's hash. The developer menu section counts the pane maps, their memory and the bakes still waiting.

For displaced glass, check the same head-on view before and after moving close to the pane. The closer view can load a finer height mip, so the trace can end at a different quadtree level when you back away. To isolate the height trace, compare **Quadtree POM** with **Raymarched POM** while leaving PSR and Glass Panels on.

Common problems:

- A bright seam across a frame can appear when POM moves a texture sample past the edge of a trim sheet. If the material tiles horizontally but not vertically, set **Wrap Mode V** to **Clamp** and leave **Wrap Mode U** on **Repeat**. Check other uses of the material before changing its wrap mode.
- A pane that shows several colors, often as thin lines through a black dot, is split by rough specks or scratches in the roughness texture, which then count as frames. Raise `rtx.glassPanels.speckSize` above the specks' size, raise the roughness threshold above their roughness, or clean the roughness texture. The dots themselves stay black, because the glass is rough there.
- Two panes that share a color are separated by a frame thinner than one pane map texel. Raise `rtx.glassPanels.paneMapResolution`.
- A mirror reflection that turns smudged where the glass has a diffuse color belongs to a material that is not tagged, or `rtx.glassPanels.enable` is off. Emissive glass also loses its mirror reflections.
- Black areas in the pane debug views have no distortion. Check the roughness threshold, the distortion strength and whether the pane map has finished baking.

## How it works

### Overview

1. `rtx.glassPanelTextures` sets `InstanceCategories::GlassPanels` on a draw, like every texture category.
2. `SceneManager::createSurfaceMaterial` gives a tagged opaque material `OPAQUE_SURFACE_MATERIAL_FLAG_IS_GLASS_PANEL`. It asks `GlassPanels::getPaneMap` (`rtx_glass_panels.h`) for the pane map of the material's roughness texture, and stores its bindless index in `OpaqueSurfaceMaterial::glassPaneMapTextureIndex`.
3. `GlassPanels::onFrameEnd` bakes the requested pane maps once their roughness textures have streamed in.
4. `opaqueSurfaceMaterialInteractionCreate` calls `glassPanelDistortNormal` (`glass_panel.slangh`) right before `getBentNormal`.

The opaque shading normal is built only there. The PSR reflection direction, the G-buffer normal that denoisers and later passes read, and hits on glass seen in other reflections all use the distorted normal. A normal map cannot carry this distortion as well: its 8-bit precision shows as steps at these small angles, and every repeat of a tiling texture would distort the same way.

The distortion is static and fixed to the surface, so DLSS and the denoisers treat it like detail from a normal map. `normalDetail` is left unchanged, so the PSR disocclusion thresholds are unaffected. The primary shading normal is stored as signed octahedral 16-bit components, which resolves about 0.1 milliradians, well below the default slopes.

### Pane maps

A pane map is an `R16G16B16A16_UNORM` image at up to `rtx.glassPanels.paneMapResolution` texels along its longest side. Its texels lie over the roughness texture's texels at the matching mip level. Each texel holds four whole texel counts, as unorm values times 65535:

- the first texel and the length of the run of glass through it along U,
- the first texel and the length of the run of glass through it along V.

A length of 0 marks a texel that is not glass. For a rectangular pane, every texel in it holds the pane's rectangle.

A pane map texel is glass when every roughness texel it covers is below the threshold. Where the roughness view has a finer level, the bake reads 2x2 texels of it per pane map texel, so a frame thinner than a pane map texel still separates its panes. Runs wrap around the line's ends, as a repeating texture does, so a pane can cross the texture's edge.

`glass_pane_map_bake.comp.slang` bakes a map in up to four dispatches, each with one workgroup per row or per column (`GlassPaneMapBakePass`). A workgroup gathers its line's bits in shared memory, and each thread then works on its own texels. The pane map holds what each pass leaves for the next.

1. The speck passes run when `rtx.glassPanels.speckSize` is above 0. The pass over rows measures the length along U of each rough area, and the pass over columns its length along V, with `glassPaneFindRunLength`. A rough area no longer than the speck size along both axes counts as glass. A frame joins other frames or the wall around the glass, so its rough area runs on along at least one axis, and it still separates its panes. Each measurement stops one texel past the speck size, so these passes cost little.
2. The pass over rows writes each glass texel's run along U with `glassPaneFindRun`, and the pass over columns adds its run along V.

A speck that counted as a frame would split the runs through it along both axes, which shows as lines of another pane through it. The speck's own texels still keep their roughness, so the distortion leaves them out.

`glassPaneFindRun`, `glassPaneFindRunLength` and `glassPaneRunCoordinate` live in the dual-compile header `glass_pane_map.h`, which `test_glass_pane_map` covers.

`GlassPanels` keys pane maps on the roughness texture's image hash:

- `getPaneMap` returns an empty map and queues a bake for a texture without one. It returns a texture's existing map even when that map is outdated.
- A map bakes again when its texture has streamed in finer mips than it was baked from, or when the threshold, resolution or speck size changed. `onFrameEnd` checks every map against its texture each frame, because static draws on the preserve path do not call `getPaneMap`. The material keeps the old map meanwhile.
- A bake waits up to 120 frames for its texture to stream in the mip level that a fully streamed texture would be baked from (`hasBakeMips`). A level's first frames then do not bake from coarse mips and bake again moments later.
- `onFrameEnd` bakes at most 4 maps a frame, skips textures that have not loaded yet, and drops requests nobody asked for in 600 frames.
- A scene clear, such as a level load or a camera cut, keeps the pane maps for the next scene, whose materials ask for them again. `onFrameEnd` releases the maps that no material has asked for by 600 frames after the clear. The clear also empties the texture cache, so nothing else holds those maps.
- A map that a newer bake replaced stays in the texture cache until the next scene clear, because a material may still hold its index.
- Each bake gives its image a new hash, so the material cached on the old map's hash is not reused.

Static draws on the preserve path keep their material without calling `createSurfaceMaterial`. `GlassPanels::getGeneration()` changes with every bake, and `DrawCallTracker::computeIdentityHash` hashes it for draws tagged as glass panels, so those draws translate again and pick up their pane maps. `enable` is read during translation, so toggling it translates every draw again. A changed threshold, resolution or speck size bakes the pane maps again instead, which translates only the tagged draws again. The visibility-only material path (`opaqueSurfaceMaterialCreate` with `visibilityCheckOnly`) clears the flag.

### Distortion

`glassPanelDistortNormal` works in the roughness texture's coordinates, which are the surface's times the UE3 bake space repeats when the roughness texture is in the bake space.

- **Glass weight.** `1 - smoothstep(threshold / 2, threshold, perceptualRoughness)`, using the roughness after `rtx.opaqueMaterial` scale and bias.
- **Pane.** The pane map texel at the hit gives the pane's rectangle and the hit's coordinates `(s, t)` in it, from 0 to 1. The raw tangent frame (`rawTangent * rawTangentScale`) gives the pane's size in world units.
- **Per-pane random values.** These hash the cell holding the pane's centre. The centre is found from the hit's position and its texture coordinates before parallax occlusion mapping moves them, so every pixel of a pane finds the same centre. The cell is in world space for a static surface and in object space for a moving one. Cells are half as wide as the pane's shorter side, so no two panes share one. A fixed offset keeps the centres of regular layouts away from cell borders.
- **Slopes.** Each component adds a slope along U and V:
  - Bow: `depth * 16s²(1-s)² * 16t²(1-t)²`, the deflection of a plate clamped at its edges. It is level at the frame and at the middle, and steepest about a fifth of the way in. Depth varies from half to full per pane, and its sign is random by `pillowOutwardFraction`.
  - Tilt: a constant random slope per pane, up to `paneTilt` along each axis.
  - Roller waves: `amplitude * sin(2πx / wavelength + phase)` along the pane axis nearest vertical for horizontal crests (`cb.isZUp` picks the up axis), with a random phase per pane.
  - Waviness: `simplexNoise3D` computes the gradient from the four vertices of the noise cell. Each pane samples a different slice of the field. Half the X and Y derivatives times `waviness` give the slopes along U and V.
- **Fades.** A border fade spans about two pane map texels inside each frame, which hides where the pane map and the full-resolution roughness disagree. Each component also fades out between 4 and 2 pixel footprints (`2 * coneRadius`) across, so it does not shimmer at a distance. A component that has faded out, or whose option is 0, is skipped, which spares distant hits and secondary bounces most of the cost.
- **Result.** The normal tilts by the summed slopes along the surface's U and V directions, made orthogonal to the normal, times the glass weight and border fade.

### Reflections over an interior

Opaque reflection PSR normally requires that the material has no diffuse lobe, so that the path does not have to split (`opaqueSurfaceMaterialInteractionCalcPSRReflectionSample`). Glass panels lift that requirement:

- `opaqueSurfaceMaterialInteractionCreate` sets `OPAQUE_SURFACE_MATERIAL_INTERACTION_FLAG_IS_GLASS_PANEL` for a glass panel material. The G-buffer keeps it among the flag bits of the opaque material data, so the PSR prepare pass sees it as well as the inline path.
- A glass panel takes reflection PSR despite a diffuse lobe. `opaqueSurfaceMaterialInteractionCalcPSRSample` then returns its diffuse albedo times `interiorBrightness` as the diffuse layer weight, as a translucent material returns its diffuse layer.
- `approximateDiffuseLayerRadiance` lights that weight from the volumetric radiance cache. Both paths add the result to the surface's radiance before the reflection's attenuation, so it is noise free and needs no extra rays.
- Emissive glass panels still skip PSR, like other emissive opaque surfaces.

### Extending it

- A distortion that should move must also update the motion and history inputs. As it stands, a static distortion needs no motion vectors of its own.
- New per-material inputs belong in the opaque material, whose 64 bytes are full after `glassPaneMapTextureIndex`, or in a surface material extension like the mask and flow layers.
- Translucent glass would need its own flag (`TRANSLUCENT_SURFACE_MATERIAL_FLAG_*` has free bits) and a pane source, since translucent materials have no roughness texture. Thin-walled transmission keeps its direction, so only its reflections would warp.
