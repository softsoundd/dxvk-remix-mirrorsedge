# UE3 compatibility notes

See the [README](../README.md) for Mirror's Edge setup. This guide covers the developer menu, how the runtime handles UE3 draws and how to diagnose rendering issues.

## Developer menu

The Mirror's Edge profile enables `rtx.d3d9.ue3EngineMode` by default. In other UE3 games, set it to `True` in `rtx.conf` to show the shared controls.

- In **Game Setup > Step 1: Categorize Textures**, use **UE3 Composite Material** to [bake layered materials](#composite-materials) and **Exclude UE3 Flow Layer** to [disable moving normal detail](#flow-layers) on selected materials.
- In **Game Setup > Step 2: Parameter Tuning**, open **Shader Support (Experimental)** for [position capture](#exact-vertex-position-capture) and [geometry hash checks](#verifying-the-geometry-hash-memo). **View Model** includes [Foreground Range](#depth-priority-and-contact-shadows).
- In **Rendering**, **Geometry** can [automatically cull shadow backfaces](#direct-sun-through-wrapping-mesh-windows) and **Player Model** includes [Auto-Detect Mesh Sections](#first-person-and-the-player-model). **UE3 Composite Materials** and **UE3 Flow Layers** list the affected materials and their settings.

In `MirrorsEdge.exe` with UE3 mode enabled, **Rendering** also includes [Mirror's Edge Game Patches](#game-executable-patches), [Mirror's Edge Map Settings](#per-map-settings) and the [Mirror's Edge tonemapper](#mirrors-edge-tonemapper-and-colour-curves).

### Checking game detection

Remix compares the game executable name with `MirrorsEdge.exe`, ignoring case. Under the bridge, `env::getExeName()` identifies the parent game process. Renaming the executable or loading the profile in a different game leaves the game-specific controls hidden.

- In another UE3 game, enable UE3 mode. Check that the shared controls appear, both Mirror's Edge panels stay hidden and **Tonemapping Mode** offers only **Global** and **Local**.
- With UE3 mode off, check that the UE3 categories disappear from both the texture picker and the split category list. Albedo tags and general player model controls should remain available.

## Skipped passes

UE3 renders the world several times a frame, and only the base pass carries the geometry and materials worth tracing. The other passes are recognised and kept out of the ray-traced scene:

- **Depth prepass**: draws with a position-only vertex declaration. The base pass draws the same geometry with its material.
- **Shadow depth**: draws into a square render target at most 2048 texels wide and narrower than half the backbuffer, with depth writes on.
- **Depth-test-disabled translucency**: alpha-blended draws with depth test and depth write both off (`NeedsDepthTestDisabled` materials such as fullscreen overlays and fog volume composites), unless a bound texture is tagged as UI or deferred UI.
- **SceneCapture probes** (`SceneCapture2D`, reflect and portal actors: security monitors, mirrors, scripted window reflections) re-render the world from their own camera before the main view, with genuine `ViewProjectionMatrix`/`CameraPosition` constants. Their world geometry is dropped when the viewport is smaller than half the backbuffer in both dimensions, when a smaller-than-full viewport's aspect ratio differs from the backbuffer's and it spans neither backbuffer dimension (a viewport spanning one is a [letterboxed main view](#letterboxed-views-and-resolution-changes) or a split-screen half), when the view-projection is mirrored, or when the camera cannot be decomposed (reflect and portal probes clip their near plane obliquely). Probe target textures keep their last resolved content, as with `show scenecapture` toggled off.

Only draws whose vertex shader CTAB names both `ViewProjectionMatrix` and `CameraPosition`, on a viewport the size of the main view, may update the Main camera. Engine utility shaders (shadow depth, filters) declare neither, and whatever sits in the fallback camera registers `c0..c4` - a light-space matrix during light environment updates, for example - would otherwise be taken for a one-frame camera. Their geometry still renders.

## Letterboxed views and resolution changes

The main view does not always fill a backbuffer-sized render target:

- **Constrained aspect ratio.** A player camera with `bConstrainAspectRatio` set keeps the view at its `ConstrainedAspectRatio`. Stock UE3 takes both from a `CameraActor` view target, such as a cinematic camera, and a game can set them for every view. At an aspect ratio more than 0.01 away from that, `FViewport::CalculateViewExtents` shrinks the view to the largest rect of that aspect ratio and centres it in the backbuffer. The view still renders from the scene buffer's origin. Only the final composite places it in the centre, and `UGameViewportClient::Draw` tiles black bars over the rest.
- **Scene buffer larger than the backbuffer.** `FSceneRenderTargets::Allocate` only ever grows the scene buffer, so after a change to a smaller resolution the scene target stays at the largest size used in the session. A game can also allocate it at a fixed aspect ratio, whatever the backbuffer's height, and do so again after a device reset, such as a switch between fullscreen and windowed. Mirror's Edge allocates it `width * 0.5625` high.
- **Backbuffer larger than the presented image.** `FD3D9DynamicRHI::UpdateD3DDeviceFromViewports` only recreates a windowed device when the window grows, so its backbuffer also stays at the largest size used, and `FD3D9Viewport` presents just its top-left viewport-sized region through `Present`'s source rect.

Taking the backbuffer for the main view fails in each case. The constrained view's world geometry looks like a SceneCapture probe, draws into an oversized scene target look non-primary, and an image filling a backbuffer larger than the presented region shows cropped to its top-left. As the game's own scene composite is skipped, a frame with nothing ray traced would keep the backbuffer's last image, with the UI drawn over it every frame. The runtime takes the main view from the game instead:

- The main view is measured against the region the last `Present` showed, which is its source rect or the whole backbuffer. The ray traced image is rendered at that region's size and placed in it.
- A viewport that spans one dimension of that region and fits in the other counts as main-view sized, as an aspect-matched one does, for the SceneCapture rule, the Main camera and the foreground DPG clear. Only the size is compared, as the view renders from the scene buffer's origin.
- A world draw with a main-view-sized viewport counts as drawing to the primary render target even when its scene target is not backbuffer-sized.
- The first draw allowed to update the Main camera is the frame's main view. When it is letterboxed, the ray traced image is rendered at its size and placed in its centred rect of the presented region, offset by `appRound(0.5f * (size - viewSize))` (`cvtss2si` rounds a half to even). The rest of the backbuffer is cleared to black. A non-world draw over the whole presented region of such a frame, which is how `FCanvas` draws the bars and the HUD, rasterizes and triggers injection.
- [Deferred overlays](#deferred-overlays) follow the main view. The scene colour refresh copies the ray traced image into the main view's rect of any target sized like the scene buffer, and an overlay captured with the main view's viewport replays onto the ray traced image's rect.

A view smaller than the presented region in both dimensions (screen percentage below 100%) is still ray traced at the presented region's size. The presented region comes from the previous frame's `Present`, so the first frame after a windowed resolution change can still be placed by the old one. The `[RTX-Compatibility][UE3] Main view` log line reports the main view's viewport, scene target, backbuffer and presented region whenever they change.

## Exact vertex position capture

Remix injects code at the end of every compiled vertex shader that writes each vertex's position into a capture buffer. That position is either the untransformed value the shader computed before the clip-space multiply, or an unproject of clip-space `oPos` through `inverse(projection)`, `inverse(view)` and `inverse(world)`.

Unprojecting is what distorts distant meshes. UE3 uses an infinite far plane (`clip.z = viewDepth - near`, `clip.w = viewDepth`), so the inverse projection's w row evaluates `(clip.w - clip.z) / near`: two numbers the size of view depth, subtracted to produce `near`. The reconstructed position is divided by that, and the error grows roughly as `viewDepth² · 2⁻²⁴ / near`. It is negligible up close, around 2 units at 20k depth and 15 at 50k with UE3's 10-unit near plane. The error is per-vertex rounding, not a constant offset, so it appears as shear that swims as the camera moves. No matrix precision can remove it, because the cancellation is already present in the `oPos` the game itself computed.

Reading the register back has no such term. Every UE3 vertex factory (`Local`, `GpuSkin` after skinning, `ParticleSprite`, `Foliage`, `Terrain`, `LocalDecal`, `SpeedTree`) goes through `BasePassVertexShader.usf`:

```hlsl
float4 WorldPosition = VertexFactoryGetWorldPosition(Input);
Position = MulMatrix(ViewProjectionMatrix, WorldPosition);
```

`WorldPosition` stays live because fog, `CameraVector` and `PixelPosition` also use it. The DXSO analyzer recovers it from the dataflow of `oPos` rather than a fixed instruction pattern, which `fxc` does not emit stably, then snapshots that register and takes it to object space through one well-conditioned affine inverse. Error stays around 0.002 units at any distance.

A draw uses this path (`rtx.d3d9.ue3ExactVertexCapture`) only when the transform is recognised and the CTAB names the matrix `ViewProjectionMatrix`. The analyzer proves the register is multiplied by a matrix to make `oPos`; the CTAB name is what proves it is a *world* position, not factory-local space. Shaders that adjust position after the transform are rejected.

If the transform is not recognised, conservative static `LocalVertexFactory` meshes use their input-assembler object-space positions (`rtx.d3d9.ue3NativeLocalMeshVertexCapture`), which is equally exact. Anything else unprojects.

Hardware-instanced draws are the one case that never captures at all, whether or not the transform is recognised, because the capture buffer is indexed per vertex and cannot separate instances - see [Hardware-instanced mesh particles and foliage](#hardware-instanced-mesh-particles-and-foliage).

Diagnostics:

- `rtx.d3d9.ue3LogCapturePrecision` logs the resolved source per unique (vertex shader, vertex factory). On fallback it also dumps the instructions that produced each `oPos` component.
- `rtx.d3d9.ue3RequireExactVertexCapture` drops draws that would unproject, so distance-dependent distortion cannot occur, at the cost of losing whatever the exact paths miss.
- `rtx.d3d9.ue3VertexCaptureSourceOverride` forces one source for every draw. Toggling `0` (Auto) and `3` (Clip Reconstruction) on a long outdoor view is the A/B for the distortion.

The static vertex-capture cache (`rtx.d3d9.ue3StaticLocalMeshVertexCaptureCache`) reuses captured data across draws and frames for stationary local meshes, decals and foliage. Changing `rtx.useVertexCapturedTexcoords` selects a separate cache entry.

Exact-source captures do not depend on the camera, so they stay valid across frames. It refuses reconstruction-sourced captures (those depend on where the camera was), camera-facing factories (sprites, billboards, leaf cards), morphing terrain, terrain in general (a hit would suppress the draw the terrain baker needs), and skinned draws.

The key includes the object transform and the shader constants other than camera registers, so only a draw that repeats both can hit. Skinned meshes put bone matrices in that hash and would mint a new key every frame, which is why they are refused; a moving prop does the same through its transform. A capture gets a device-local buffer only after its key has been seen on `rtx.d3d9.ue3StaticLocalMeshVertexCaptureCacheWarmupFrames` distinct frames. Until then it is a few bytes of CPU bookkeeping. `rtx.d3d9.ue3StaticLocalMeshVertexCaptureCacheBudgetMiB` caps retained bytes and evicts LRU first. `...RetentionFrames` is a staleness bound and `...MaxEntries` a backstop for many tiny captures. Expired entries are recaptured when the mesh returns to view, so a short window at a high frame rate will expire them during ordinary camera movement.

Some titles recompute a draw's transform every frame even for still geometry, so keys never repeat. Below `rtx.d3d9.ue3StaticLocalMeshVertexCaptureCacheMinReusePercent` the cache releases its buffers and key records, then re-tests every `...ReuseProbeFrames` frames. Set the threshold to `0` to disable the guard.

`rtx.d3d9.ue3LogStaticVertexCaptureCacheStats` reports entries, bytes, keys awaiting admission and reuse rate about once a second, including dormancy. Buffers appear under `RTXVertexCapture` in the memory profiler and HUD. If reuse is near zero, the keys are churning; raising the budget will not help.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3ExactVertexCapture` | True | Read the pre-projection position register where the transform is recognised |
| `rtx.d3d9.ue3NativeLocalMeshVertexCapture` | True | Otherwise use input-assembler positions for conservative static `Local` meshes |
| `rtx.d3d9.ue3RequireExactVertexCapture` | False | Drop draws that would unproject |
| `rtx.d3d9.ue3VertexCaptureSourceOverride` | Auto (0) | Select the position source for vertex capture. 0: Auto, 1: Pre-Projection Register, 2: Input Assembler, 3: Clip Reconstruction |
| `rtx.d3d9.ue3LogCapturePrecision` | False | Log the resolved source per vertex shader and factory |
| `rtx.d3d9.ue3StaticLocalMeshVertexCaptureCache` | False (True in the Mirror's Edge profile) | Reuse static meshes' captures on later frames |
| `...WarmupFrames` / `...BudgetMiB` / `...MaxEntries` / `...RetentionFrames` | 2 / 256 / 16384 / 600 | The cache's admission, memory and staleness bounds |
| `...MinReusePercent` / `...ReuseProbeFrames` | 10 / 1800 | Stand the cache down below this reuse rate, and re-test after this many frames |
| `rtx.d3d9.ue3LogStaticVertexCaptureCacheStats` | False | Report the cache's entries, bytes and reuse about once a second |

## Hardware-instanced mesh particles and foliage

Vertex capture cannot describe a hardware-instanced draw. The injected code writes each member at `data[gl_VertexIndex - baseVertex]`, and D3D9 instancing replays the same vertex indices once per instance, so every instance writes the same slots with no ordering between them. The surviving positions are an arbitrary mix of placements: individual triangles end up with corners from different instances, which reads on screen as an exploded cluster of stretched geometry that lands somewhere different every time it is captured.

UE3 reaches this in two places, both of which put the placement in a vertex stream rather than a shader constant:

- Foliage (`FFoliageVertexFactory`, `FoliageComponent` / `UnTerrainFoliage`).
- Mesh particles (`FParticleInstancedMeshVertexFactory`), including the PhysX/NxFluid debris emitters (`ParticleModuleTypeDataMeshNxFluid`) that games use for simulated trash, paper and rubble. `FDynamicMeshEmitterData::RenderNxFluidInstanced` issues one `DrawMesh` for the whole cluster with `LocalToWorld = FMatrix::Identity`, and `FD3D9DynamicRHI::SetStreamSource` turns that into `SetStreamSourceFreq(0, D3DSTREAMSOURCE_INDEXEDDATA | N)` on the mesh streams plus `D3DSTREAMSOURCE_INSTANCEDATA | 1` on the instance stream.

Both compile `FoliageVertexFactory.usf`, whose world position is

```hlsl
float4x4 GetInstanceToWorld(FVertexFactoryInput Input) { /* InstanceXAxis/YAxis/ZAxis + InstanceOffset */ }
float4 CalcWorldPosition(FVertexFactoryInput Input) { return mul(GetInstanceToWorld(Input), Input.Position); }
```

so the mesh streams still hold one plain object-space copy of the mesh, and `InstanceOffset` plus the three basis axes arrive as `TEXCOORD1..4` (`FLOAT3`) on the instance-data stream.

`rtx.d3d9.ue3DecomposeInstancedDraws` (on by default) uses exactly that. Positions come from the input assembler rather than from capture, and one ray-traced instance is submitted per hardware instance with `objectToWorld = LocalToWorld * FMatrix(XAxis, YAxis, ZAxis, Location)`, byte for byte the transform the engine's own non-instanced fallback (`RenderNxFluidNonInstanced`) would have handed to `FMeshElement::LocalToWorld`. Nothing from the instance stream reaches the geometry, so a mesh's asset hash is the base mesh's and stays stable as particles move, spawn and die.

Because each instance becomes a real `RtInstance`, replacements, categories, anti-culling and motion vectors all work per particle. Instances whose basis is degenerate are dropped, since PhysX only writes the live prefix of an emitter's instance buffer and leaves the rest holding whatever was there before. This is also why decomposition submits a real draw call state per instance rather than filling `DrawCallTransforms::instancesToObject`: the GPU point-instancer path shares one `prevObjectToWorld` across a batch, which would give moving debris wrong motion vectors.

Because an instanced factory's world position is the instance transform times `Input.Position`, the declaration's `POSITION` is object space by construction. No shader constant is involved and there is nothing to prove about the transform. Decomposed draws therefore skip the conservatism `rtx.d3d9.ue3NativeLocalMeshVertexCapture` applies to `Local` draws, where reading the input assembler is a guess about what the shader does. What they need is a complete `TEXCOORD1..4` `FLOAT3` basis on an instance-data stream, a bound position buffer, and no skinning. A draw whose placements cannot be recovered is dropped with the reason logged, rather than rendered at the world origin. With no `LocalToWorld` constant in the shader, object-space positions without their placements would land nowhere useful.

These are also the only UE3 draws that skip vertex capture entirely, which makes them the first to reach the geometry interleaver's CPU path (taken below 1024 vertices when every input buffer is host-visible; a capture buffer is device-local, so a capturing draw always interleaves on the GPU). That path reads through `GeometryBufferData`, which reports a texcoord buffer as absent unless it is float32 because packed half floats cannot be read as `float2`, and UE3 packs its UVs as `FLOAT16_2`. `RtxGeometryUtils::interleaveGeometry` forces the GPU path for any texcoord format the CPU path cannot read, via `GeometryBufferData::isCpuReadableTexcoordFormat`. Without that, it hands the interleaver a null pointer.

### Dense clusters and instance identity

A dense cluster of *moving* instances is expensive, and not because of submission cost. `rtx.d3d9.ue3LogInstancedDrawStats` reports that separately and it is a small fraction of the total.

`DrawCallTracker::computeIdentityHash` includes the object transform. That is ideal for the static geometry which dominates a scene: a still object hits the exact-identity lookup every frame, but anything moving misses it and falls through to a spatial nearest-neighbour search. That search scans an eight-cell neighbourhood sized from `rtx.uniqueObjectDistance` (cells are twice it, so 600 units by default), so a pile a few metres across sits inside a single cell and every instance in it scans the whole pile. The cost is quadratic in the batch's size, which is why it appears abruptly as a batch grows rather than scaling with it.

`rtx.d3d9.ue3StableDecomposedInstanceIdentity` (on by default) removes that. Decomposed instances arrive in a stable order in the game's instance stream, so instance N of a batch can be named directly: `DrawCallState::decomposedInstanceId` (batch identity plus index) stands in for the transform in the identity hash, the exact-identity lookup hits every frame, and the spatial search never runs. Pairing is then exact rather than a proximity guess, which also makes the instances' motion vectors correct. `rtx.d3d9.ue3LogInstancedDrawStats` reports the order stability this rests on, and `rtx.logInstanceIdentityStats` reports the hit rate and the number of spatial candidates examined.

One invariant has to be restored by hand. An exact-identity hit normally proves the transform did not change, and `SceneManager`'s preserve path relies on that: it reuses surface state, transform included, whenever the dirty flags come back clear. For these keys `ReplacementInstance::LookupKey::identityExcludesTransform` is set, and the lookup then runs the dirty-flag comparison and moves the instance's spatial entry itself. This is inert for every other caller, whose transform genuinely is unchanged on such a hit. If it were ever broken the symptom would be unmistakable: instances frozen in place while everything else moves.

Naming the batch is the subtle half, and the instance buffer cannot do it: `RenderNxFluidInstanced` calls `RHICreateVertexBuffer` for a fresh one every frame unless its two-entry pool happens to hand one back, so its handle is not an identity. Batches are matched to the previous frame's by continuity of their own centroid, which holds because a batch as a whole barely moves even while its instances do. Records are claimed once per frame so two piles of the same mesh cannot collide, and retire after 120 unseen frames so a level change cannot leave one for a new batch to latch onto.

Lowering `rtx.uniqueObjectDistance` is not a substitute. It does shrink the scan, but it is global: dropping it far enough to subdivide a pile also stops camera-attached geometry (the view model, a force-shown player model) matching during fast turns, which then loses its temporal history every frame and forces fresh BLAS and instance work.

### Bounding a scatter that is simply too large

Cost is linear in instances once the above is in place, so the instance count is the remaining lever.

- `rtx.d3d9.ue3MaxDecomposedInstances` is a hard ceiling and the bound that behaves for a dense cluster. It keeps a fixed subset: the instances the game lists first, which is spawn order, so a batch thins out roughly evenly rather than losing one side of itself.
- `rtx.d3d9.ue3DecomposedInstanceCullDistance` (0, disabled) drops instances beyond the chosen distance from the camera. Remix skips the batch if every instance is outside the limit. Use the instance ceiling for dense clusters close to the camera.

Both must keep the *same* set frame to frame, which is why the ceiling is not "the instances nearest the camera" even though that sounds kinder. A view-dependent subset changes as you move, so instances appear and disappear. Worse, since each is named by its position in the game's buffer, a selection that also reorders the survivors renames every one and costs it its history. `Ue3DecomposedInstance::sourceIndex` carries the buffer position through culling for exactly that reason.

### The two factories are not reliably distinguishable

"Foliage" in UE3 is not plants. `UFoliageComponent` is an instanced-static-mesh scattering system: one `InstanceStaticMesh` and `Material` plus an array of per-instance `Location`/`XAxis`/`YAxis`/`ZAxis`. Level artists use it for any small repeated prop. Its declaration is very close to the mesh particle one, including the `COLOR` element aliased onto `TEXCOORD0` that foliage emits when a mesh has no shadow-map coordinate.

The reference UE3 source does distinguish them by one element: `FFoliageVertexFactory::InitRHI` walks `{VEU_Tangent, VEU_Normal}`, so it emits `NORMAL`, while `FParticleInstancedMeshVertexFactory::InitRHI` walks `{VEU_Tangent, VEU_Binormal, VEU_Normal}` and `InitInstancedResources` fills only components 0 and 1. On that source the mesh particle declaration carries `TANGENT` + `BINORMAL` and no `NORMAL`, with the mesh's `TangentZ` arriving under `BINORMAL`. `ParticleInstancedMesh` matches that layout and reads the surface normal from `BINORMAL`; the stock game cannot, because its shader still declares `TangentZ : NORMAL`, so UE3 would render such particles with no normal at all.

A shipped build can differ from the reference source here. One that emits a real `NORMAL` (`s1:NORMAL0 UBYTE4 @4`) for its instanced mesh particles makes them declaration-identical to foliage, and they classify as `Foliage`. Both types take identical position and placement paths, so the type only decides which element supplies the normal.

Do not use the classified factory type to tell foliage from particles; use the material. An instanced batch can be dynamic PhysX debris whose placements change every frame, such as paper scraps that fall into place on level load, or pebble scatters that can be pushed around.

### Diagnostics

- `rtx.d3d9.ue3LogInstancedDraws`: one line per instanced draw identity: instance count, per-stream frequency and dynamic usage, the declaration, the classified factory and pass, the resolved capture source, and whether a per-instance transform was recovered. For a decomposed draw the source reads `InputAssembler` and `instanceTransform` names the stream and byte offsets.
- `rtx.d3d9.ue3LogInstancedDrawStats`: per-frame instance counts, what each bound dropped, the wall time spent expanding them, and the instance-order stability `ue3StableDecomposedInstanceIdentity` rests on. A mean index-paired displacement on the scale of a batch's own extent would mean the game reorders its buffer, making that option unsound.
- `rtx.logInstanceIdentityStats`: where instance lookups land and how many spatial candidates they examine. This is what shows the quadratic scan appearing or disappearing.
- `rtx.d3d9.ue3TraceDrawTextureHashes`: a full `[UE3-DrawTrace]` dossier for draws binding a listed texture, including the object-to-world transform, the first few recovered instance transforms, and the asset and full geometry hashes. The asset hash is what replacements anchor on, so this is also how to confirm a mesh's hash is identical across two sessions.

### Options

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3DecomposeInstancedDraws` | True | Submit one ray-traced instance per hardware instance, placed from the instance stream |
| `rtx.d3d9.ue3StableDecomposedInstanceIdentity` | True | Name decomposed instances by batch and index rather than by transform |
| `rtx.d3d9.ue3MaxDecomposedInstances` | 4096 | Most instances kept per batch, in the game's order |
| `rtx.d3d9.ue3DecomposedInstanceCullDistance` | 0 | Drop instances beyond this distance from the camera; 0 disables |

## Diagnosing a cache that never hits

`rtx.d3d9.ue3LogVertexConstantChurn` samples up to `rtx.d3d9.ue3VertexConstantChurnMaxTrackedDraws` meshes by input-assembler identity and reports what changed when a draw that should be static returns: whether the IA identity came back at all (buffer handles, draw range, or content-generation counters), whether the multiset of instance transforms matched between completed frames (same count but different placements means they moved; a count change is culling), and whether any other vertex constant moved, named by CTAB symbol. Camera and transform registers are skipped in that last check. Raw `LocalToWorld` is compared with the extracted matrices so an extraction bug is visible separately from the game. The tracker keys per mesh, not per placement, so ordinary instanced translations are not reported as churn. Changes only while the view moves point at a camera-derived constant; changes with the view still point at animation or time. `ue3ExcludePlacementFromVertexShaderHash` can address placement churn only.

## Verifying the geometry hash memo

`rtx.d3d9.ue3StaticGeometryHashMemoization` serves geometry hashes and bounding boxes from a memo keyed on the input-assembler identity, so a buffer write that reached the geometry without refreshing that identity would serve a stale hash silently. Two things guard against it:

- Each buffer's content generation (`D3D9CommonBuffer::remixContentGeneration`, part of the memo key and of the static vertex-capture cache key) comes from one process-wide counter, at creation and on every non-readonly lock, so a buffer created at a freed buffer's address with the same slice length - routine under level streaming - never repeats a key an older entry still holds.
- `rtx.d3d9.ue3GeometryMemoSelfCheckFrames = N` (default 0) hashes every memo-eligible draw in full every N frames instead of serving it; the geometry worker compares each hash component (the per-draw `VertexShader` slot excepted) and the bounding box against the memoized entry and logs `[GeometryHashMemoCheck]` with the differing component names, first 20 mismatches. The fresh result replaces the entry. Any such line names a write path that bypasses `LockBuffer`.

## Placement constants and the geometry hash

Stock UE3 excludes `ViewProjectionMatrix` (`c0`) and `CameraPosition` (`c4`) from the stable VS hash. Other stock camera-derived vertex constants belong to factories the cache already refuses.

Other UE3 titles may upload a different `LocalToWorld` every frame for every draw when the view moves. Those registers sit in `HashComponents::VertexShader` and `rules::FullGeometryHash`, so `DrawCallCache::exactMatch` never matches across frames and a new `BlasEntry` is allocated per draw per frame. Asset and replacement hashes are unaffected (`rtx.geometryAssetHashRuleString` excludes `vertexshader` by default).

`rtx.d3d9.ue3ExcludePlacementFromVertexShaderHash` leaves the transform out of that hash. Bone registers stay in. It is off by default - enable it only when the churn log shows raw `LocalToWorld` registers differing on nearly every comparison. The shading-only constants (`LightMapScale`, lightmap/shadow coordinate scale-bias) are excluded by `rtx.d3d9.ue3EngineMode` regardless: they never reach a vertex position, and `LightMapScale` holds a different element count per lightmap policy, which would otherwise move the geometry hash with the `DirectionalLightmaps` setting.

## Mirror's Edge tonemapper and colour curves

The Mirror's Edge profile selects **Mirror's Edge (UE3)** (`rtx.tonemappingMode = 2`) by default under **Rendering > Post-Processing > Tonemapping**. In other games or with UE3 mode off, Remix treats mode 2 as **Local** and leaves the configuration unchanged.

This mode applies [Remix Auto Exposure](#exposure) to the path-traced HDR image. It then applies the game's per-channel `SceneHighLights` / `SceneShadows` / `SceneMidTones` grade, desaturation, overlay, display gamma and per-map colour curves. The final sRGB pass skips its own conversion because the output is already display-encoded. Dithering still applies.

### Live capture

With `TdTonemapping` on, the engine blends and uploads the game's curves and grade constants every frame. The fork skips that fullscreen pass and forwards the captured data to the tonemapper, preserving per-map curves, volume blends and SKU adjustments.

With `TdTonemapping` off, the tonemapper holds the last capture if `rtx.tonemap.ue3.holdStaleCapture` is enabled. Otherwise it uses the manual grade constants and identity curves.

### Exposure

Mirror's Edge uses **Remix Auto Exposure**. The game profile selects **Trimmed Mean** in the **Auto Exposure** panel. The display transform applies the exposure, then the captured grade, gamma and colour curves.

Use **Exposure Bias (EV)** in the Tonemapping panel to adjust overall brightness. Each additional stop doubles the exposure. To restore the calibrated settings, remove any `rtx.autoExposure.*` and `rtx.tonemap.ue3.exposureBias` overrides from your configuration.

#### Trimmed Mean

The shared Auto Exposure pass measures linear BT.709 luminance before tonemapping. Trimmed Mean builds a histogram over the HDR range and averages log luminance between two percentiles. It ignores black and invalid samples. Centre weighting reduces a peripheral sample's vote while preserving its measured luminance. Each percentile can split a bin, so a flat wall still gives a valid reading.

The target multiplier is `targetLuminance / geometricMean` for the selected band. If that would expose the geometric mean of the whole frame below `minAverageLuminance`, the meter raises the multiplier to reach that minimum. Both readings come from the same histogram. The optional skylight limit then takes precedence over the histogram target. The final range is `[2^minExposureStops, 2^maxExposureStops]`.

Trimmed Mean adapts in stops. At the default speed of 5, the remaining difference halves every 0.2 seconds. An empty histogram holds the previous exposure. After a camera cut or a change of averaging mode, the first valid reading sets exposure immediately, even at zero adaptation speed. User brightness and `rtx.tonemap.ue3.exposureBias` apply after metering.

| Setting | Remix default | Mirror's Edge profile |
| --- | --- | --- |
| `rtx.autoExposure.exposureAverageMode` | Median (1) | TrimmedMean (2) |
| `rtx.autoExposure.lowPercentile` / `highPercentile` | 10 / 90 | 85 / 97 |
| `rtx.autoExposure.targetLuminance` | 0.18 | 1 |
| `rtx.autoExposure.minAverageLuminance` | 0 (off) | 0.3 |
| `rtx.autoExposure.skyMeteringKey` | 0 (off) | 0.25 |
| `rtx.autoExposure.minExposureStops` / `maxExposureStops` | -2 / 3 | -1.5 / 3 |

The profile places the brighter surfaces near diffuse white. This keeps a white hallway bright while giving sunlit rooftops less gain. The brightest 3% of the metered samples fall outside the selected band. A large window can still influence the reading. Raise **Min Average Luminance** to protect the rest of the room, or lower **High Percentile** to exclude more highlights. The meter keeps the percentiles at least one percentage point apart. The luminance targets use relative scene units.

Explicit configuration overrides the profile. The `rtx.autoExposure.*` settings also feed the Global and Local tonemappers and upscalers that use Remix exposure. **Mean** (0) and **Median** (1) use `evMinValue` and `evMaxValue` as histogram bounds. Those two options have no effect on Trimmed Mean. Disable **Eye Adaptation** to use a fixed multiplier of one before the bias and user brightness.

#### Skylight metering

A shaded city and a white room can have the same average image luminance. With **Physical Atmosphere** and **Trimmed Mean**, a positive **Sky Metering Key** also measures the skylight reaching the camera. This limits how far the meter can brighten a blue sky, shaded surfaces or a dark reflection. Set the key to zero to skip the probe and use the histogram alone.

The probe traces 256 fixed, cosine-weighted directions over the upper hemisphere in world space. It estimates the diffuse sky luminance `S` a horizontal white surface would reflect at the camera. It samples the atmosphere's sky lookup table, leaving the solar disc and the visible cloud layer to the image histogram. Looking around at a fixed position keeps the directions unchanged. The measurement depends on the geometry available to ray tracing, including off-screen occluders.

The same histogram supplies a reflected-light reading `R`. The meter clips each bin's luminance to 1, averages the square roots and squares the result. This reduces the influence of small highlights. For a positive key `K` up to 1, the reflected-light exposure is `K / R`. The probe bounds this limit to `[K * 0.18 / S, 0.18 / S]` and takes the lower of the limit and the histogram target. The upper end keeps dark reflections from lifting the reference surface above middle grey. The lower end relaxes the limit as skylight fades. With no visible sky the histogram target is unchanged.

`auto_exposure_sky.comp.slang` writes the sky reading to bin zero. The image histogram uses bins 1 to 255. The reduction clears those bins and the sky reading every frame. A separate texel holds a pending reset across empty frames. `test_auto_exposure` covers percentile cuts, the order of the exposure limits and adaptation in stops.

#### Interiors that still read dark

If bright windows dominate the frame, check the percentile range and **Min Average Luminance** first. If the whole room stays dark, check the lighting before raising the exposure ceiling.

- A one-sided shell can block sunlight through windows. See [Direct sun through wrapping-mesh windows](#direct-sun-through-wrapping-mesh-windows).
- Alpha-blended glass transmits a fraction of the incoming light. Temporarily disable `rtx.enableDirectAlphaBlendShadows` and `rtx.enableIndirectAlphaBlendShadows` to check how much light the windows block.
- The game's light fixtures need emissive replacement materials or lights placed by the mod. See [Emission from the bake](#emission-from-the-bake).

If only pale walls look too dim, reduce **Highlight Recovery** under Faithful Luma. This brightens the walls at the cost of some texture detail in bright whites.

### Shipped behaviour

With `rtx.tonemap.ue3.faithfulLuma = False`, the display transform follows `TdToneMappingPixelShader.usf` with exposure supplied by Remix.

- `saturate(Color * Exposure)` clips each channel at exposed 1.0 before the grade, so anything brighter is flat white and clipped colours shift hue (warm light toward yellow, blue sky toward cyan).
- `Common.usf` redefines `pow()` as `ClampedPow`, `pow(max(abs(x), 1e-4), y)`. The `abs` folds a base that `SceneShadows` pushed negative back to positive (the shipped shader does not NaN there), and the `1e-4` guard is the entire source of the shipped black floor: the midtone `pow` floors linear at `1e-4` and the gamma `pow` encodes it to `0.01`, i.e. `#020202`.
- Mirror's Edge maps its brightness slider midpoint to display gamma 2.0 (`SetGamma` is `GammaValue * 1.5 + 1.25`), not stock UE3's 2.2. The captured `GammaColorScaleAndInverse.w` is `1 / DisplayGamma` and is applied as is.
- The curve lookup's `15/16` is LUT addressing for the 16-texel point-sampled curve textures (segment = `floor(15x)`, texel 15 only at `x = 1`), not an output domain; nothing is divided back out after the lookup. The sampler filter the game bound (point in Mirror's Edge) is matched.
- Desaturation uses the game's `SceneScaledLuminanceWeights` verbatim; the manual constants path uses the shipped `0.3 / 0.59 / 0.11` weights.

### Faithful Luma

**Faithful Luma** is on by default. It compresses bright path-traced colours into the display range while keeping the game's grade, gamma and colour curves. Turn it off to restore the shipped `TdToneMapping` shader.

- **Range compression.** Faithful Luma maps each graded channel with `f(x) = c * x / sqrt(x^2 * (c^2 - 1) + c^2)`, where `c` is the white clip. The curve has unit slope at black, stays close to the input at mid grey and reaches display white at `c`. The default white clip of 100 approximates `x / sqrt(x^2 + 1)`. Lower values bring bright light sources to white sooner.
- **Contrast.** `faithfulLumaContrast` raises luminance to a power around mid grey (0.18) before compression, keeping chromaticity fixed. The white clip uses the same power so the same scene value still reaches display white.
- **[Highlight recovery](#highlight-recovery).** Faithful Luma reserves more contrast for bright surfaces and fades recovery with distance.
- **Hue.** A per-channel curve compresses the peak channel most and shifts hue the way the clip did, only less. The curve's value (peak channel) and saturation (floor over peak) are kept and its HSV hue is solved so the result's OKLab hue matches a target. Within one sextant this is the reference shaders' middle-channel solve; solving the HSV hue keeps it continuous where two channels cross, where a middle-channel solve clamps at the floor and jumps (banding on saturated colours). The target is the scene's hue turned by the Bezold-Brucke shift a dimmer rendering needs (`bezoldBruckePerStop`, degrees per stop the curve darkened the colour, toward yellow or blue by hue region) and, with `hueReference = ApprovedLook` (default), part of the way toward the hue the shipped clip gave the colour, weighted by the share of its luminance above display white that the clip could not show, discounted by the chroma the clip kept. `huePreservation` blends from the curve's own result (0) to the target (1). Neutrals are unchanged, and light sources still blow out to white as their floor channel climbs the curve.
- **Highlight desaturation** (`highlightDesaturation`, default 0). Over-range colours are desaturated toward their peak channel until their saturation is no higher than `min(graded, 1)` would have had, i.e. the chroma the shipped clip left them. At 1, a sunlit white with every channel over 1.0 is white as shipped rather than the colour of the light; saturated colours and anything at or below 1.0 are unaffected.
- **Black.** The shipped `1e-4` guard is dropped from the midtone and gamma `pow`, so black reaches code 0. Only encoded values below `0.01` change.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.tonemap.ue3.faithfulLuma` | True | Use Faithful Luma with hue correction. Disable for the shipped shader. |
| `rtx.tonemap.ue3.faithfulLumaWhiteClip` | 100 | Graded value that reaches display white. Set to 1 for a hard clip. |
| `rtx.tonemap.ue3.faithfulLumaContrast` | 1.0 | Power applied to luminance around mid grey before compression |
| `rtx.tonemap.ue3.faithfulLumaHighlightRecovery` | 0.8 | Recovery budget in stops for bright surfaces, from 0 (off) to 1 |
| `rtx.tonemap.ue3.faithfulLumaDetailSizeCm` | 10 | Feature width in centimetres for the distance fade. Set to 0 for uniform recovery. |
| `rtx.tonemap.ue3.huePreservation` | 1.0 | At 0, skip hue correction and keep the curve's per-channel result. At 1, use the target hue. Highlight desaturation applies independently. |
| `rtx.tonemap.ue3.bezoldBruckePerStop` | 1.5 | Degrees of OKLab hue per stop of curve darkening; 0 disables |
| `rtx.tonemap.ue3.hueReference` | Approved Look (1) | Scene (0) keeps the scene's hue. Approved Look (1) shifts it towards the clipped hue as more luminance exceeds display white. |
| `rtx.tonemap.ue3.highlightDesaturation` | 0.0 | Desaturate over-range colours to the chroma the shipped clip left them |

#### Highlight recovery

**Highlight Recovery** gives bright surfaces more texture contrast without changing the exposure meter or the game's colour curves. The default of 0.8 stops makes pale highlights slightly darker. Reduce it if lit walls look too dim. Set it to 0 to use the base curve alone. A White Clip of 1 also disables recovery.

**Recovery Detail Size** sets the width of a feature the camera should still be able to resolve. At the default of 10 cm, recovery applies fully out to about 86 m of view depth and fades out by 344 m. Larger values extend both distances. The sky and first-person models keep the original curve. Set the size to 0 to use a different, uniform curve everywhere, including the sky and hands.

These neutral examples use full coverage, an identity grade, gamma 2.0 and a Faithful Luma white clip of 100. The values are 8-bit codes before the per-map colour curves.

| Exposed | Shipped clip | Faithful Luma, recovery off | Faithful Luma, 0.8 stops |
| ---: | ---: | ---: | ---: |
| 0.18 | 108 | 107 | 107 |
| 0.50 | 180 | 171 | 169 |
| 1.00 | 255 | 214 | 201 |
| 1.40 | 255 | 230 | 214 |
| 1.60 | 255 | 235 | 219 |
| 2.00 | 255 | 241 | 227 |
| 4.00 | 255 | 251 | 245 |
| 8.00 | 255 | 254 | 252 |

**Streaming and mesh LODs.** Recovery uses the resolved colour. Textured and constant surfaces get the same response at the same colour and coverage. There is no separate albedo lookup or sharpening step. Changes to the rendered colour, lighting or silhouette can still be visible when a texture streams in or the mesh changes.

**Coverage history.** The shader estimates angular width from the reference width and absolute view depth. Coverage falls smoothly from one at four arcminutes to zero at one arcminute. The shader reconstructs coverage from a jitter-corrected 2×2 footprint. If all four samples are zero or all four are one, it writes that value without reading motion or history.

For other footprints, the shader uses motion vectors to reproject the previous frame's coverage. It clamps history to the footprint's range and one standard deviation around the mean, then blends in one eighth of the current sample. Inside the fade, a tolerance of up to five R8 steps absorbs small changes in mesh depth even when all four samples have the same partial coverage.

Two R8 history textures cost about 16 MiB at 3840 × 2160. A camera cut, resize, frame gap or change in reference width resets history. Uniform recovery and disabled recovery skip the full-size textures.

**Highlight response.** The shader starts with the linear Rec. 709 luminance `Y` and peak channel `P` of the Faithful Luma result. The recovery budget `s` is limited to the smaller of `log2(White Clip)` before and after contrast. For each value `x` in `Y` and `P`, the shader subtracts one of the following amounts.

- With a positive reference width, `coverage * (1 - 2^(-2s)) * 0.21 * x^8 / (x^8 + 0.04) * (1 - x^14)`
- With a reference width of zero, `(1 - 2^(-2s)) * x^4 * (1 - x^8)`

Let `Yr` and `Pr` be the recovered luminance and peak. To keep the transition from saturated colours to white smooth, `calcUe3HighlightGain` averages `clamp(Pr - a * (1 - Y), Yr, Y)` over `a` from 1/8 to 3/8. Two quadratic corrections evaluate the average without extra samples. Neutrals get `Yr`. Vivid colours retain their brightness where the recovered peak allows it. The shader applies a single gain after hue correction and highlight desaturation, preserving RGB ratios before the game's overlay, gamma and colour curves.

## Deferred overlays

UE3 draws its `MaterialEffect` overlays (damage and health effects, a weapon scope, slow-motion effects) mid-frame, before the frame's 3D rendering has finished, so they must not trigger RTX injection. Tag the scene colour render target they sample in `rtx.deferredUiTextures`, or their pixel shaders in `rtx.d3d9.deferredUiPixelShaders`; the draws are then captured and replayed once injection fires.

A render target tag is a resolution-agnostic hash, which still includes the target's aspect ratio. Stock Mirror's Edge allocates its scene buffer at 16:9 whatever the backbuffer's aspect, so when the scene buffer has another aspect, a target in proportion to it also matches its 16:9 hash. Tag scene targets at a 16:9 resolution, as a tag taken at another aspect ratio matches only at that aspect ratio.

With `rtx.d3d9.deferredUiHdrReplay` enabled, Remix uses the same replay rules for texture and pixel shader tags.

- **Scene-linear overlays** replay before tone mapping, on the HDR image in the game's scene units. This includes overlays drawn into floating-point targets before UE3 tone maps the main view, such as Reaction Time in Mirror's Edge.
- **Display overlays** replay on the tone-mapped image. This includes overlays drawn into 8-bit targets and any overlay drawn after UE3 tone maps the main view. In Mirror's Edge, `TdMotionBlur` can keep the fade, health effect or sniper scope in an FP16 buffer that already holds display colours.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.deferredUiReplay` | True | Replays tagged overlays. Turning this off hides them while ray tracing. |
| `rtx.d3d9.deferredUiHdrReplay` | True | Replays scene-linear overlays before tone mapping. Turning this off replays all overlays on the tone-mapped image. |
| `rtx.d3d9.deferredUiRefreshSceneColor` | True | Copies the current image into the scene colour textures each overlay samples, so it sees the results of earlier overlays. |

### Checking the replay order

Remix recognises the grade and gamma constants shared by `TdToneMapping` and `UberPostProcessBlend` in a fullscreen pass at least as large as the frame's main view. This works independently of the selected Remix tonemapper. Without a recorded main view or a recognised tone-mapping pass, the target format determines the replay stage. With `TdTonemapping=False` in Mirror's Edge, floating-point overlays precede the game's final gamma correction and replay in scene-linear colour.

Load `Edge_p?LoadCheckpoint=After_Intro` with `TdTonemapping=True` and compare the one-shot `[RTX-DeferredUI] Deferring overlay draw` lines from separate runs with `TdMotionBlur` on and off. At native resolution, the fade's `target` can switch between `A16B16G16R16F` and `A8R8G8B8`. Check the `domain` for each pixel shader that appears.

| Mirror's Edge effect | Pixel shader (`ps`) | Expected `domain` with blur on or off |
| --- | --- | --- |
| Reaction Time | `0x8f3def68761a0d4d` | `sceneLinear` |
| Sniper scope | `0x95fb947383f3b4a9` | `display` |
| Fade in | `0x1e91d9fe0ffeecad` | `display` |

Replay order affects the strength of a tint. At display gamma 2.0, a colour gain `k` applied in linear light shows as about `sqrt(k)` on screen. Applied directly to display colours it shows as `k` and can clip highlights that tone mapping has already compressed.

### How the replay is staged

When scene-linear overlays are pending, the injection runs in two stages with the replay between them:

1. `RtxContext::injectRTX` is given an HDR canvas: an `A16B16G16R16F` D3D9 render target the size of the ray traced image, which is the injection target's size unless the main view [covers only part of it](#letterboxed-views-and-resolution-changes). It renders the frame through motion blur, scales `m_finalOutput` into scene units (`exp2(rtx.tonemap.ue3.exposureBias)`, Mirror's Edge tonemapping mode only), copies it into the canvas, and stops before tone mapping.
2. The D3D9 layer replays the scene-linear overlays onto the canvas. The scene colour refresh copies the canvas into the textures they sample, as UE3's resolve would.
3. `RtxContext::finishInjectRTX` copies the canvas back, undoes the scale, and runs tone mapping through the blit to the target.
4. Display overlays replay on the tone-mapped target, and the game's UI draws follow.

Frames without scene-linear overlays inject in a single stage. A frame that ray traces nothing (invalid camera, shaders still compiling) passes the target through the canvas unchanged, so its overlays land where they would without staging.

Remix normally meters the scene with the scene-linear overlays applied. With DLSS Neural Rendering enabled, Remix meters before the overlays and reuses that reading for tonemapping.

## UE3 lightmaps are bypassed

Remix does the lighting, so a raytraced surface has no use for UE3's baked lightmaps. Under `rtx.d3d9.ue3EngineMode` the coefficient textures are stripped from the draw before anything reads it, and material identity is independent of the lightmap policy the engine compiled: completely for the textures, and for all but a minority of materials' identities.

### Textures

A lightmap is recognised from the pixel shader's own CTAB sampler names (`LightMapTextures`, and Mirror's Edge's `BSplineTexture` bicubic weights LUT), so per-level hashes never have to be tagged by hand. Those sampler stages are subtracted from the draw's texture set up front, which keeps them out of albedo scoring, both `colorTextures` slots, the diffuse-selection cache key and its area sum, and the per-texture material spread. A score penalty would not have been enough: `DirectionalLightmaps=True` binds three coefficient samplers where `False` binds one, so leaving them in changes the candidate pool and can flip the albedo pick between the two settings. Discovered hashes also join a session-local set that the generic `rtx.lightmapTextures` call sites consult (hash preservation on CPU writes, the terrain baker's stage filter, the texture picker), so those paths behave as if you had tagged them. `rtx.d3d9.ue3AutoDetectLightmapTextures` turns the detection off; nothing is ever written to a config.

Vertex lightmaps have no samplers at all. They arrive as an extra vertex stream of packed coefficients declared as `TEXCOORD5` (simple) or `TEXCOORD5/6/7` (directional), typed `D3DCOLOR` rather than a float pair. A `D3DCOLOR`-typed `TEXCOORD` is never a UV set in UE3, so those elements can never be chosen as the surface's texcoord buffer.

Subtracting the whole sampler set leaves some draws with no albedo at all: a surface lit by nothing but a lightmap has no material texture to fall back on. Those render at `rtx.legacyMaterial.albedoConstant`, which is the intended result since Remix relights them, but they have no colour of their own for the Toolkit to show. `[RTX-Compatibility][UE3-NoAlbedo]` reports the sampler picture that explains why, and the capture exports the material carrying that same constant rather than skipping it - a skipped material leaves the mesh bound to a prim the stage never declares, which the Toolkit can neither select nor author.

Where such a material does carry a colour it is in a `UniformVector_*` register, and the value is a tint UE3 multiplied against the lightmap for brightness rather than a finished albedo. Used raw once the lightmap is gone it reads as near-black, and since a register at or below `0.01` is rejected so a later one can supply the real colour, the bottom of a ramping tint falls back to the legacy constant and the surface would step straight from there to a dark tint. `rtx.d3d9.ue3ConstantAlbedoTintGain` closes both gaps: the register's brightest channel times the gain, clamped to 1, is the weight blending the legacy constant towards the register's fully saturated hue, so a ramp fades continuously.

Textured materials are not tinted this way, because the albedo texture replaces the constant rather than modulating it. A tint a game fades on textured surfaces, such as Mirror's Edge's Runner Vision highlight, is reproduced separately and per surface; see [Runner Vision](#runner-vision).

### Identity

UE3 compiles one base-pass pixel shader per lightmap policy from the same generated material HLSL. `DirectionalLightmaps=False` sets `SIMPLE_LIGHTING`, which deletes the whole `LightMapBasis` transfer block from `BasePassPixelShader.usf`; fxc then dead-strips every material symbol that only fed it: the normal map, the specular colour and the specular power. `FNoLightMapPolicy` (movable geometry, translucency, and dynamic meshes under `viewmode unlit`) folds the lightmap to zero and loses the same block. An identity built from "whatever the CTAB declares" therefore moves with a system setting.

The rule is to exclude, in *both* compiles, any material input the base pass only consumes as a lighting input. Where the directional compile declares such an input it is recognised and dropped; where fxc already stripped it there is nothing to drop, so the two sets agree without the runtime having to know which compile it is looking at. The test has to be a property of the input's own use, not of a symbol that exists in one compile only, and that is what keeps it symmetric.

The classification is a colour-term analysis of the pixel shader (`src/dxso/dxso_color_terms.cpp`). It follows every material sampler, every `UniformVector_*` register and every `def` literal component through the arithmetic to `oC0`, per register lane (fxc packs unrelated scalars into the spare lanes of live registers), and records for each additive term that reaches the colour output which classes of factor it was multiplied by on the way: a lightmap sample, a lighting constant (`AmbientColorAndSkyFactor`, the sky colours), a vector read of a `TEXCOORD` interpolant that is neither a texture coordinate nor normalised (a vertex lightmap coefficient), a value derived from normalising such an interpolant (the camera or sky vector), and the specular transfer coefficient - a view-derived vector dotted with UE3's `LightMapBasis` literals. Dot products with anything but plain literal weights, normalisation and matrix transforms end a colour term (the value has become direction or coefficient data); dot products with plain literal weights are UE3's `Desaturation` and keep it. Separately from the terms, the analysis records whether a source reaches the opacity output (`oC0.a`, `texkill`) or a texture coordinate at all.

Those terms decide the role of each input, and the rules are what make the two compiles agree:

- **Colour**: some term reaches `oC0.rgb` on a path both compiles have - unlit (emissive), or lit without passing through the specular transfer. Kept.
- **Specular**: every colour term carries the specular transfer coefficient and a lightmap, lighting constant or vertex lightmap factor. That is `LightMap * SpecularTransferCoefficients * SpecularColor`, which `SIMPLE_LIGHTING` deletes. Dropped, whether the input is a specular texture or a `UniformVector_*`. A Fresnel-weighted diffuse blend or reflection is view-dependent too but never passes through the basis transfer, and stays colour; the transfer, not view-dependence, is the discriminator.
- **Transfer-only**: every colour term is a lightmap or vertex-lightmap product and none reaches the output through a lighting constant or unlit. In the directional compile every diffuse input also carries `DiffuseColor * AmbientColor`, so an input that never does is a transfer-coefficient parameter - `TwoSidedLightingMask`. Dropped, but only in a shader that has a lighting-constant term at all: the simple compile has none, and never declares the mask either.
- **Opacity**: no colour term, but the value reaches the opacity output (`oC0.a`, `texkill`). Exists in every permutation, and is often all that separates a material from another sharing its colour inputs: a masked plastic sheet and a bare glass pane that both colour themselves from one reflection cube map hash alike without the mask, and an override authored on one lands on the other. Kept.
- **Coordinate**: no colour term, but the value reaches a texture coordinate - a bump-offset map, or a normal map perturbing a cube lookup. Policy independent as well, but nearly every reflective material has one, so keeping them would re-mint most identities to separate very few; a sampler in this role is kept only when it is all the material has. A `UniformVector_*` in this role is a texture transform and dropped like a volatile register, which also retires the rotator matrices the volatile scan could not see and whose animation made those families unanchorable.
- **Unused**: reaches no output at all as a value - a normal map consumed by the lighting transfer. Dropped.

The canonical signature is used for *every* UE3 material rather than only lightmap-bearing ones, so a material drawn on static geometry and on a movable prop shares one anchor. Samplers dropped as specular or unused also leave the albedo candidate pool, so the directional compile cannot pick a normal or specular map the simple compile never declared. Where the bytecode cannot be analysed (ps_1_x), the earlier heuristics apply: a proven normal unpack, a name that marks a non-diffuse input, or a sampled value that never reaches `oC0` as colour.

A shader left with no identity-bearing sampler - constant-colour and lightmap-only materials, and materials whose only textures are lighting inputs - is signed from what else survives every permutation: its kept `UniformVector_*` names and the `def` literal components that reach the colour output unlit. The lightmap epsilon, the basis vectors, the normal unpack constants and the specular exponent never do; an emissive constant always does. `rtx.d3d9.ue3LogMaterialInstanceHash` marks these seeds `(canonical textureless, lightmap-permutation invariant)`. Only a shader with neither keeps its bytecode hash as the seed, and with it the policy dependence. Structurally identical textureless materials share one `textureSet+shader` family tier under this seed; their constants still separate the final hashes.

The `LightMapBasis` literals are used for exactly one thing: qualifying a view-derived vector's dot product as the specular transfer. They exist in one compile only, so a rule seeded on them must only ever exclude what `SIMPLE_LIGHTING` deletes. A broader one - pruning everything derived from the literals, say - fires on the lightmapped shaders under `DirectionalLightmaps=True` and on nothing under `False`, removes samplers the other compile keeps, and manufactures the divergence it is meant to remove.

### Constants tier

Only `UniformVector_*` parameters contribute (`rtx.d3d9.ue3MicConstantIdentity`, on by default), minus those the colour-term analysis classifies as specular, transfer-only, coordinate or unused, and minus the volatile registers. The `UniformScalar_*` class is excluded wholesale rather than analysed: `DiffusePower` exponents the lightmap under `SIMPLE_LIGHTING` and a basis-derived transfer coefficient otherwise, while `SpecularPower` is structurally identical yet present in only one compile. The vectors carry the tint UE3's colour variants are told apart by - a prop texture and its blue, orange and yellow variants can be one texture set differing only in that parameter, and anything that drops it merges them.

### Coverage

Every material keeps one identity across `DirectionalLightmaps=True` and `False`, and in Mirror's Edge across all four combinations with `TdBicubicFiltering` on and off, which `rtx.d3d9.ue3LogMaterialInstanceHash` shows when materials are matched between runs on their bound images. The `[RTX-Ue3Identity]` summary lists each shader's kept and excluded inputs.

Identity is one half of it; the *albedo pick* has to agree too, since the Remix UI, the texture-tier tags and the displayed colour all follow the texture the runtime chooses (see [Albedo selection](#albedo-selection-and-the-texture-spread-cache)). `ue3LogAlbedoSelection` is what to compare for that.

What remains outside the analysis, in decreasing order of likelihood: a `TwoSidedLightingMask` parameter on a material whose diffuse is folded to zero (no ambient term to gate the transfer-only rule); a `MATERIAL_LIGHTINGMODEL_CUSTOM` material whose custom lighting dots its inputs with the basis; a `DiffusePower` texture.

If you change any of this, measure it the same way: match materials between runs on their **bound images**, allowing one side to be a subset of the other, and count the materials that differ. Every identity-derived field (the texture set, the canonical seed, the material's primary texture) moves when the sampler set moves, so joining on any of them drops exactly the materials being counted and can under-report the divergence by an order of magnitude. The unit test `tests/rtx/unit/test_dxso_color_terms.cpp` covers the instruction shapes fxc emits for each policy, and invoked with a `.dxso` file from `DXVK_SHADER_DUMP_PATH` it prints that shader's classification, which is how a new divergence is diagnosed without a second game run.

Turning `rtx.d3d9.ue3MicConstantIdentity` off makes identity shader + texture set alone, at the cost of merging every instance that shares a texture set onto one anchor. In a game that tints many of its variants from one set, this collapses a substantial fraction of them.

Any change to what feeds identity re-mints the affected material hashes, and `mat_<hash>` prims authored against the old ones stop matching. See [Re-anchoring after an identity change](#re-anchoring-after-an-identity-change).

### Options

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3AutoDetectLightmapTextures` | True | Recognise lightmaps from their CTAB sampler names and strip them from the draw |
| `rtx.d3d9.ue3ConstantAlbedoTintGain` | 8 | Gain on a lightmap-era tint register before it blends the legacy albedo constant toward its hue |
| `rtx.d3d9.ue3MicConstantIdentity` | True | Include the kept `UniformVector_*` constants in material identity |

## Runner Vision

Mirror's Edge highlights the geometry the player can use - Runner Vision, `LOI` in the game's own code - by fading a material parameter. When a highlight activates, `TdLOIAddOnObject` gives each element of the mesh a fresh `MaterialInstanceConstant` parented to the material it had, and fades its `LOI_Strength` scalar up to 1 and back down to 0. Enemy weapons about to strike use the same parameter. Nothing else about the draw changes: same shader, same textures, same vectors.

Every master material that supports it compiles the same network. The diffuse is `lerp(X, X * V, S)`, with `S` the strength and `V` a `UniformVector_*` colour, and most of them add an unlit `0.1 * S * lerp(...)` glow on top of the lit surface. UE3's material translator folds arithmetic on uniform inputs into one CPU-evaluated register, but never a `Lerp`, so the strength always reaches the shader as a raw `UniformScalar_*`. Remix samples the albedo texture itself and never evaluates that arithmetic, so without help the highlight does not exist for it; `rtx.d3d9.ue3HighlightTints` re-derives it.

### Proving the tint

`src/dxso/dxso_highlight_tints.cpp` evaluates the pixel shader symbolically, lane by lane, on the evaluator in `src/dxso/dxso_symbolic_eval.cpp` that the [fade analysis](#opacity-driven-fades) shares. Every register component holds a polynomial over the shader's inputs, with texture samples and the `UniformScalar_*` and `UniformVector_*` components as symbols. A value that involves no material parameter (lightmap filtering, normal and reflection math) is folded into a single opaque symbol, as is the result of anything non-polynomial, which keeps the expressions small. For each material scalar `S` and each output channel, the colour output splits into the part without `S`, `P0`, and the part linear in it, `Q`. `S` tints the channel towards a vector component `v` when every colour-bearing term `m` of `P0` that `S` fades out (`Q` holds `-m`) also appears in `Q` as `+m * v`, and every such term agrees on `v`. A term that fades towards nothing makes the channel a blend or a fade instead - a layer blend under UE3's `(1 - Emissive)` diffuse factor would otherwise pass as a tint towards the emissive colour - and a pair is only reported when all three channels are tinted.

Because the proof is algebraic it holds however fxc scheduled the lerp: `mad` pairs with the operands either way round, `lrp`, the colour multiplied in before or after, a brightness scalar ahead of the lerp, and a lerp whose register has unrelated math packed into its spare lane. That last case is common - fxc routinely writes a sky-vector dot product into `.w` of the register holding the tinted colour - and a register-granular proof loses the lerp there.

A strength that also scales an unlit copy of the tinted terms is the Runner Vision network by construction, and the coefficient of that copy is the glow. Where several lighting paths carry the tinted colour at different literal weights (the directional lightmap's transfer coefficients), the least attenuated one sets the colour's scale.

Enemy weapons are highlighted differently. Their materials (`M_Glock18`, `M_MP5K`, `M_Taser`) have `LOI_Strength` as their only parameter, and it never reaches the diffuse: the shader adds a multiple of `S` (2 to 10, by weapon) times one channel of a texture, a mask, to `oC0.r`, unlit, so the weapon flashes red before a strike. A strength that only adds an unlit `k * S * T` to one channel, with `T` a channel of a material texture, is proven as a glow-only pair: no tint, that channel's glow coefficient, and the texture and channel it reads. A strength that scales a texture into several channels is the material's own emission animating instead, which Remix leaves to the material.

The analysis runs once per shader, during the identity parse. Shaders that outgrow its expression budget are rim and fresnel networks with many scalar-weighted sums, never the Runner Vision lerp.

### Which tints count as a highlight

The proof identifies a tint, not what it is for. An authored "tint amount" parameter compiles to the same lerp, and a material instance can hold the strength of a Runner Vision master material at a fixed value, painting an object in the highlight colour whether Runner Vision is on or not. What sets the highlight apart is that it moves: `TdLOIAddOnObject` fades `LOI_Strength` on the material instances it creates, from 0 to 1 and back, while an authored strength stays wherever the artist left it. A tint and its glow therefore apply only once the strength has been seen moving (`rtx.d3d9.ue3HighlightTintRequireMotion`); one that holds still is the object's own colour, which Remix leaves to its material. Motion is tracked per object - material instance and placement - so an object painted in the highlight colour stays untinted when an identical one is highlighted; the material hash leaves `UniformScalar_*` constants out, so it names the instance whatever its strength. An object at a placement not seen before, as a moving one is every frame, follows its material instance instead, which is how a highlighted enemy weapon glows. A highlight first seen already at full strength tints once it starts to fade. `rtx.d3d9.ue3HighlightTintExcludedMaterials` names anything that still gets through.

### Rendering it

Per channel the tint is `lerp(1, V, S)` from the live registers, multiplied over every applying pair. The glow is its coefficient, per channel, times the strength times `rtx.d3d9.ue3HighlightGlowIntensity` (and `rtx.emissiveIntensity`), emitted as that fraction of the tinted surface colour, so it is textured like the surface. A glow-only pair instead glows the channel of its own texture that the shader reads; the draw binds that texture as the material's emissive texture, with emission left off. It is bound whatever the strength, so the material stays the same through a highlight, and a replacement material takes it when it authors no emission or emissive texture, so a replaced weapon glows like the original. The shader decodes it as the game samples it, sRGB or linear. The tint and glow travel on the draw's `RtSurface` rather than its material. A value that changes every frame of a fade would otherwise mint a new surface material per frame, and folding it into the material hash would move every replacement anchor on the surface for as long as the highlight lasts. The shader applies the tint right after the fixed-function stage ops and before linearisation, which is where the game's own lerp operates, and adds the glow to the emission; both happen in the full and the particle resolve.

Keeping it out of the material has one consequence that needs handling. The preserve path reuses a static instance's surface and material whenever its draw looks unchanged, and a highlight fading on a static mesh changes nothing it compares, so it would freeze the tint at whatever value it had at the last incidental dynamic update. That reads as a highlight that half-fades or never appears. The instance manager therefore also refreshes the tint from the draw on the preserve path; surfaces are uploaded every frame, so that is all it takes. The glow texture does change the material, so it is part of what the preserve path compares.

Living on the surface, the tint also applies over replacement materials and mesh replacements, which carry the draw's legacy state, so a replaced ledge still turns red. A capture exports the material untinted. On a textureless material the tint colour register is never taken as the surface's constant colour: it holds its value whether the highlight is on or not, and a material whose own colour is dark would otherwise render permanently red.

Not covered: translucent materials, since the tint is applied to opaque ones, and the inverted `lerp(X * V, X, S)` and replacing `lerp(X, V, S)` forms, which the shader cache shows no Runner Vision material using.

### Diagnostics

`rtx.d3d9.ue3LogHighlightTints` logs `[RTX-Compatibility][UE3-Highlight]` lines. Per pixel shader, it gives the proven pairs with their CTAB names and glow coefficients, the material scalars that reach the colour output without proving a tint, and the reason a shader could not be analysed. Per material, it reports the first time a tint applies, with the live strength, colour, tint and glow, the texture a glow-only pair glows and the hashes the exclusion list takes, and when a tint is held back because its strength has not moved. `rtx.d3d9.ue3HighlightDebugForceTint` forces a tint onto every UE3 surface, which checks the rendering half independently of detection. The unit test `tests/rtx/unit/test_dxso_highlight_tints.cpp` covers the instruction shapes above; invoked with `.dxso` files, or a directory of them, from `DXVK_SHADER_DUMP_PATH`, it prints each shader's pairs, and with `--summary` only the totals.

## Opacity-driven fades

Two kinds of fade never reach the path tracer on their own.

- **Particle colour.** A sprite emitter's colour modules (`ParticleModuleColorOverLife` and its alpha curve, `ParticleModuleColor`, ...) write each particle's colour into its vertices, and `ParticleSpriteVertexFactory.usf` hands it to the pixel shader as a `float4` interpolant: `TEXCOORD3` on SubUV sprites, whose `TEXCOORD1` and `TEXCOORD2` carry the second sub-image and the blend between them, and `TEXCOORD1` on plain sprites and beams/trails. It is not a `COLOR` element, so Remix's vertex colour stays white, and smoke the game fades in and out pops in at full strength and vanishes when it dies.
- **Material parameters.** A decal or translucent material can fade by a scalar parameter Kismet animates, such as soot that spreads over a wall during a scripted sequence: a `BLEND_Modulate` decal lerping between white and the soot. UE3 never folds a `Lerp`, so the parameter reaches the shader as a raw `UniformScalar_*`, and Remix, which samples the texture itself, shows the decal at full strength throughout.

### Finding the fades

`src/dxso/dxso_material_fades.cpp` runs the lane-by-lane symbolic evaluation of the [highlight proof](#proving-the-tint), with the alpha lane tracked too and the particle colour's input register kept as its own symbol. A `max` or `min` against a literal bound outside [0, 1] is taken as the identity, as `_sat` already is: UE3 clamps every translucent opacity to [0, 15] that way, and folding the clamp would hide what it clamps.

The bytecode alone rarely settles whether a fade holds. UE3 folds constant expressions into `UniformVector_*` registers, so the soot decal's shader computes `1 - Soot + V0 + S * Soot * V1`, which fades out with `S` only while `V1` is white and `V0` black. The analysis therefore hands candidates to the draw. A **fade candidate** is a `UniformScalar_*`, or one component of a `UniformVector_*` (a fade can arrive as `(1, 1, 1, S)`), that the `oC0` lanes it reaches are affine in: each lane is `offset + M * slope`, with the other constant registers left live. A power of `M` above 1, or `M` inside a value the evaluation does not expand (`pow`, `rcp`, a clamp to a bound inside [0, 1], ...), rules it out. The colour lanes form one candidate, in which a lane `M` does not reach has to be a literal, so a per-channel tint never passes as a fade; the alpha lane forms another.

Each draw evaluates a candidate's polynomials with its constants. The candidate fades the draw when every lane deviates from the blend's rest value `K` by the same multiple of its slope, `(ratio + M) * slope`, and the lanes without a slope already sit at `K`. The draw is at rest at `M = -ratio`; a candidate at rest strictly inside (0, 1) would pass through the framebuffer's own colour and out the other side, and is no fade. Coverage is `(ratio + M) / (ratio + M_full)`, clamped, with `M_full` the end of [0, 1] furthest from rest: `M` for a fade from rest at 0, `1 - M` from rest at 1 (the soot), and 0 when every lane already sits at `K`.

The **particle colour** counts only in the shapes Remix's texture stage operations reproduce. It tints when each coloured term of a colour lane that carries the colour carries that lane's channel, once, and no other (fog terms never reach Remix's albedo and are ignored); its alpha scales the opacity when every term of `oC0.a` that carries it carries it once, whatever the other channels do; and it scales the colour, as UE3's additive blend mode folds the opacity into the colour, when every coloured term of `oC0.rgb` that carries it carries it once. The coloured terms that carry none of it are the use's residual, and the use holds for a draw only when its residual vanishes for the draw's constants; a vent smoke's tint, for instance, holds only while its emissive `UniformVector_0` is black. An erosion threshold (`saturate((Tex.a - (1 - Color.a)) * k)`), an alpha passed through `pow`, or one channel reused for all three lanes is left alone.

### Rendering them

The particle colour is captured from the vertex shader output carrying that `TEXCOORD` (`D3D9RtxVertexCaptureData::colorOutputRegister`), exactly the interpolant the pixel shader reads, and becomes the draw's vertex colour. The stage operations become `Modulate(Texture, VertexColor0)` for the colour and the alpha as the draw's uses hold, and the baked-lighting normalisation of vertex colours is off, since the colour is a tint. A colour scaled by its own alpha is premultiplied in the capture, and one whose tint does not hold is captured white. A colour brighter than 1, common in fire and spark curves, is scaled down by its brightest channel to keep its hue in 8 bits. None of this needs the textures tagged in `rtx.particleTextures`, and none of it enters the material or geometry hashes.

A fade candidate is evaluated against the `K` that leaves the framebuffer unchanged under the draw's colour blend:

| Blend | Lane | Rests at |
| --- | --- | --- |
| `SrcAlpha / InvSrcAlpha` (UE3 Translucent) | `oC0.a` | 0 (1 for `InvSrcAlpha / SrcAlpha`) |
| `One / One` (UE3 Additive) | `oC0.rgb` | 0 |
| `SrcAlpha / One` | either | 0 |
| `DestColor / Zero` (UE3 Modulate) | `oC0.rgb` | 1 (0.5 for `DestColor / SrcColor`) |

The coverage of each candidate that fades the draw, counted once per modulator, multiplies into one factor that scales the surface's opacity and emission after its blend mode has derived them, in `opaqueSurfaceMaterialApplyTextureStageOps`, which the full interaction, the particle resolve and decals all go through. For Modulate this is the game's opacity exactly, `1 - lum(lerp(1, T, c)) = c * (1 - lum(T))` at coverage `c`, while the albedo keeps the decal's own colour rather than lightening towards white.

Like the highlight tint, the factor rides on the `RtSurface` rather than the material, so no hash moves and no anchor needs re-authoring; the preserve path refreshes it, since a fading static decal changes nothing else it compares; and it applies over replacement materials too, unless a replacement's own alpha state or a cutout category renders the surface opaque or cut out. For the same reason a replacement particle texture should keep the alpha of the texture it replaces: the particle alpha multiplies it, as it does in the game. Every fade applies whatever its parameter's value, so a material with a constant opacity parameter renders with it, as the game does; `rtx.d3d9.ue3MaterialFadeExcludedMaterials` opts a material out.

Opacity micromaps bake through `calcOpaqueSurfaceMaterialOpacity` directly, before the factor, so a decal baked while faded out cannot stay hidden once it fades in. Particles with animated vertex alpha bake from the texture alone: their capture buffers are device-local, so they never become CPU-built billboards, whose micromap key carries a vertex-opacity hash, and the instance-level key has none. Baking without it only ever over-estimates their opacity, and `OpacityMicromapHashSourceData::ignoresVertexOpacity` keeps those micromaps apart from ones baked with vertex opacity.

Not reproduced: colour-only lerps on Translucent draws, which change colour rather than coverage; fades by `1 - Color.a`, which no stage operation expresses; and modulators the shader also uses non-linearly, which are reported as unproven.

### Diagnostics

`rtx.d3d9.ue3LogMaterialFades` logs `[RTX-Compatibility][UE3-Fade]` lines. Per pixel shader: its candidates, its particle colour uses (`(conditional)` where a use has a residual), the material scalars the output is not affine in, and why a shader could not be analysed. A `Draw:` line once per colour texture, shader and outcome, so a fade's start, middle and end each show: the blend, the uses applied, each candidate's live value and coverage (`not at rest` where it does not fade the draw), and the hashes the exclusion list takes. A `Capture:` line names the vertex shader output a particle colour is captured from. `rtx.d3d9.ue3MaterialFadeDebugForceCoverage` forces a coverage onto every blended UE3 surface, which checks the rendering half independently of detection. The unit test `tests/rtx/unit/test_dxso_material_fades.cpp` covers the shapes above; invoked with `.dxso` files, or a directory of them, from `DXVK_SHADER_DUMP_PATH`, it prints each shader's candidates, with `--particle-color N` analysing `TEXCOORDN` as the particle colour (3 for SubUV sprites, 1 otherwise), and with `--summary` only the totals.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3ParticleVertexColor` | True | Reproduce the particle colour and alpha |
| `rtx.d3d9.ue3MaterialFades` | True | Fade draws by the material parameters they fade with |
| `rtx.d3d9.ue3MaterialFadeExcludedMaterials` | | Material, textureSet+shader or colour texture hashes never faded |
| `rtx.d3d9.ue3LogMaterialFades` | False | Log the candidates per shader and the outcome per texture |
| `rtx.d3d9.ue3MaterialFadeDebugForceCoverage` | -1 | Force this coverage onto every blended UE3 surface; negative disables |

## Albedo selection and the texture spread cache

A UE3 pixel shader binds several textures and nothing in the bytecode declares which one is the surface colour, so the runtime scores every sampler and picks a winner. One of the scoring signals is *material spread*: how many distinct pixel shaders have been seen sampling that texture. A texture used by one or two materials is that material's own albedo; a texture used by a dozen unrelated ones is a shared detail, grunge or tint sheet, and is penalised heavily so it cannot out-rank the real base map. The penalty stays just below the reward for a texture the lighting multiplies (`ANCHOR`, below), so a shared lit texture still out-ranks an otherwise comparable unlit layer such as an emission mask. That matters because spread counts pixel shaders, and every lightmap-policy compile of a material counts: building facades can reach the threshold through their variants and compiles, beside window masks the lighting never touches.

Spread is learned by watching draws, so it is the only scoring input that is not a pure function of the draw in front of it. It is persisted to `rtx-remix/ue3TextureSpread.cache` and **only the persisted value is scored against** - textures discovered during the current session raise the count on disk for next time but do not change any decision now. Two runs on the same cache file therefore reach the same pick for every material.

Every other scoring signal is a property of the draw itself. Size counts in mip steps rather than texel count, since the bound dimensions only say how far a texture has streamed in, and one doubling is worth less than any single structural signal. Where a sampler's UV origin is proven from bytecode, reading the primary `.xy` pair is preferred over the packed `.zw` pair, because on a static mesh set 1 is the secondary channel and the base map reads set 0. A sampler whose origin cannot be proven at all is penalised heavily, since the surface's texture transform comes from the winning stage alone. `rtx.d3d9.ue3LogAlbedoSelection` prints the per-sampler breakdown, marking these `UV0XY` and `NOUVORIGIN` alongside the `spread=` term.

The score also rewards a sampler whose coordinate is a material expression - a transform, an offset, an animated or wrapping coordinate (`UVXFORM`, `UVOFS`, `UVANIM`, `BLEND`). Those flags come from the UV inference, which tracks expressions per register, and UE3 packs the material UV and the lightmap UV into one interpolator (`TEXCOORD0.xy` and `.zw`), so whatever the shader does to the lightmap coordinate in the other lanes of a shared register was attributed to the material sampler too. That is harmless while the lightmap coordinate is read as-is; a bicubic lightmap filter, such as Mirror's Edge's `TdBicubicFiltering`, puts it through an offset and a `frc`, and in that compile alone the material samplers gained `UVOFS|UVANIM` and a different texture could win. The flags are therefore checked against the colour-term analysis, which follows only the lanes the sampler reads: a flag the lanes cannot carry is cleared, never added, and `ue3LogAlbedoSelection` marks each removal `LANECLEARED:`.

The same check covers the two strongest signals, `REACHESOC0` (the sampled value reaches the output colour) and `ANCHOR` (it is multiplied by a lightmap or a lighting constant on the way). The inference also reads operand slots an instruction leaves unused, which can carry one value's role or lightmap provenance into unrelated math, so that a texture wins the albedo in one lightmap-policy compile alone. On building materials it sees a clip mask sampled into `r0` reach the output through the bicubic lightmap filter that follows, and a lit-window texture, added after the lighting, lit through its mask. A sampler whose value reaches no colour lane loses `REACHESOC0`, and one without a colour term lit by a lightmap or lighting constant loses `ANCHOR`.

The cache file is therefore part of the material's appearance, in the same way `rtx.conf` is. Ship it with a mod, and delete it only if you intend to relearn from scratch. To regenerate one: delete the file, play through a representative spread of levels, and exit the game normally (it is flushed on shutdown as well as periodically). Repeat until a pass adds no new entries - a texture's spread only counts shaders that have actually been drawn, so a single pass through one chapter will undercount anything reused later in the game. `rtx.preferredAlbedoTextures` and `rtx.neverAlbedoTextures` remain the per-texture override for anything the scoring still gets wrong.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.preferredAlbedoTextures` | | Textures strongly preferred for the albedo slot |
| `rtx.neverAlbedoTextures` | | Textures never chosen as albedo |
| `rtx.d3d9.ue3LogAlbedoSelection` | False | Log the per-sampler score breakdown once per pinned material |

## Persisted albedo picks

The winning sampler is pinned per material and persisted to `rtx-remix/ue3DiffuseSelection.cache`, so every session starts from the same pick. In memory the pin survives a level reload but not a relaunch, and a decision first made while a material's textures were still streamed down can differ from the settled one. A pin is still superseded once a larger set of mips arrives, so on a cold cache a surface can briefly show a different layer while a level pages in. Its texture coordinates follow the layer's UV set, so a layer on another UV set, such as a mask spanning the whole mesh, briefly stretches across it.

The file records the scoring version and a digest of each texture-tag set it was written under, and is discarded when either changes - a different build's scoring, or an edited `preferredAlbedoTextures`/`neverAlbedoTextures`/`lightmapTextures`, re-derives rather than serving picks it would no longer make. If you change the albedo score, bump `kUe3DiffuseSelectionScoringVersion`: a bounded sample of loaded picks is re-scored each session and any disagreement is reported, so forgetting is noisy rather than silent.

The pin key is per pixel shader, so each lightmap-policy compile of a material pins its own pick. The compiles agree because their scoring inputs agree, not because the pin is shared. A permutation-invariant key (the material's canonical seed and name-keyed texture set, with the pick stored by sampler name rather than stage) would make the first decision authoritative for every compile, but it would spread a wrong first decision too. A compile that disagrees is fixed in its scoring inputs instead, as with the clip mask and lit windows above.

## Samplers whose UV origin cannot be proven

Not every sampler's coordinate can be traced back to an interpolant - screen-space, reflection-driven and some untraceable chains resolve as `originValid=0`. Upstream falls back to the fixed-function `D3DTSS_TEXCOORDINDEX` for those, which UE3 never sets meaningfully: it is leftover device state whose D3D9 default is "stage N reads texcoord N", restored on any device reset. A material whose albedo sits on sampler 2 would start reading IA texcoord set 2 after a reset or level reload having read set 0 before, which presents as the texture spontaneously rescaling.

So under UE3 the interpolant is borrowed from the shader's other material samplers when they unanimously name one - they shade the same surface, and their agreement is proven from bytecode rather than read from device state. Lightmap and engine samplers do not vote, since they legitimately read their own set. Only the origin is borrowed; the affine chain stays unresolved, because a sibling texture's tiling is not this one's. `rtx.d3d9.ue3LogUvResolution` marks these `[origin borrowed from sibling material samplers]`, and where the siblings disagree or none resolve, the legacy path still applies.

## Primary and secondary UV sets

A Remix surface normally gets its UV set from the winning albedo sampler. UE3 materials can read a base map and a decal, blend or overlay from different mesh UV sets. Scaling the base UVs cannot reproduce a different unwrap.

With `rtx.d3d9.ue3LogUvResolution` on, compare `iaSet=` and `stage=` for the same pixel shader. `rtx.preferredAlbedoTextures` can change which set wins. [Composite detail](#independent-uv-sets) and [flow layers](#flow-layers) can also use a second set in the vertex colour slot.

When Remix can trace the vertex shader transform back to mesh UVs, it applies the transform once to those UVs. For a texture that still uses the wrong coordinates, add its hash to `rtx.d3d9.vsTexcoordCaptureOutlierTextures` to keep valid mesh UVs even with `rtx.useVertexCapturedTexcoords` enabled.

The runtime reads aligned half pairs directly and packs float or unaligned pairs into a staging buffer. A genuine vertex colour takes priority. `RasterGeometry::computeRenderGeometryHash` includes the index and contents of the second set so two draws with identical primary UVs cannot reuse different detail coordinates. The asset hash and captured mesh ID exclude this stream.

## Composite materials

A Remix surface renders one colour texture, and [albedo selection](#albedo-selection-and-the-texture-spread-cache) picks it from the material's samplers. A material built from several layers at different tilings has no texture that stands for it. An office ceiling material, for example, samples six textures from `TEXCOORD0` at 1, 4 and 32 repeats per UV: the 1x layer masks the panels and vents, and three of the layers carry the lights. Whichever one is picked, the surface renders that layer alone, at its own tiling. A single texture the shader tints with its material constants loses the tint the same way: a lobby floor that multiplies a light carpet texture by a dark `UniformVector` renders light, as its pick is the carpet texture alone.

`rtx.ue3CompositeMaterialTextures` ("UE3 Composite Material" in the texture list) has such a material render a bake of its own pixel shader instead. Like the other categories it matches the material hash, the textureSet+shader hash or the albedo pick's texture hash, and unlike them also any of the material's layer textures. Tagging a texture therefore opts in every material it is a layer of, including those where another layer won the pick. Only what the surface renders changes: the pick is still picked, and is still the texture every tag, category and replacement tier keys on. A decal category on the same draw keeps the bake, and only changes how the surface layers over the one beneath.

### What the bake renders

Under `viewmode unlit`, UE3 draws every opaque surface with no lightmap and `AmbientColorAndSkyFactor = (1,1,1,0)`, so its base pass outputs the material's `Emissive + Diffuse`: the whole expression network, masks and tilings included. The bake re-runs the game's own pixel shader, with the draw's own textures, samplers and constants, into an offscreen target covering one repeat of every layer. A vertex shader generated for the pixel shader's input signature stands in for the mesh. It writes a UV ramp over the repeat into the lanes the layers read, the camera and sky vectors face-on (`(0,0,1)` in tangent space), a white vertex colour (the tangent basis under `WORLD_COORDS`), 1 into the `PixelPosition.w` the alpha output copies, and no fog into the interpolant UE3's translucent base pass fogs the colour by (`Color * Fog.a + Fog.rgb`, or `Color * Fog.a` for an additive blend).

The lighting the shader was compiled against is overridden, with the sky colours zeroed throughout. Its constants are found by name in the constant table, and the vertex lightmap's interpolant is the one `TEXCOORD` the colour-term analysis finds multiplying the diffuse as a vector:

| Compile | First pass: `Emissive + Diffuse` | Second pass: `Emissive` |
| --- | --- | --- |
| Ambient (the unlit view, movable meshes, directional lightmaps) | `AmbientColorAndSkyFactor = (1,1,1,0)`, `LightMapScale = 0` | `AmbientColorAndSkyFactor = 0` |
| Simple lightmap | a white lightmap at `LightMapScale = 1` | `LightMapScale = 0` |
| Simple vertex lightmap (vertex-lit static meshes) | the lighting interpolant white | the lighting interpolant black |
| Unlit material | the output as it is, as albedo | none |

UE3 keeps these compiles under `viewmode unlit`: a static mesh is drawn with the lightmap policy it was lit with, so one material can draw through several of them in a level, and each bakes separately.

When the shader has an emissive term, the albedo is the difference of the two passes, clamped to [0, 1]. The second pass only becomes the surface's emissive texture with `rtx.d3d9.ue3CompositeEmission` on, at `rtx.d3d9.ue3CompositeEmissiveIntensity`. UE3 materials emit for lights, but also for lifts that fake the bounce light the game cannot compute, such as a slight glow on billboard materials. A path tracer adds its own bounce light on top of such a lift, and the bake cannot tell a lift from a light, so emission is off by default and is best authored per material in the Toolkit. Albedo is stored as RGBA8 and emission as B10G11R11 float, since it can exceed 1. Both are gamma encoded, fully mipped and sampled linearly with wrap.

A material that `clip()`s keeps its coverage in the albedo's alpha, since a clipped texel keeps the target's cleared alpha of 0. UE3 clips in the shader with D3D9's alpha test off, so Remix renders such a surface opaque, composite or not. The coverage is for captures, where a tool that cuts alpha cards into opaque geometry can trace the game's own clip. Tracing the pick's alpha instead often goes wrong. Some masks are a separate texture or another channel: one material clips by the red channel of a mask texture that its diffuse tiles four times over. Many others clip at 1/3 rather than a tracing tool's usual 1/2. A material can also be drawn through compiles that clip and compiles that do not, which bake apart and can colour differently: one potted plant's material renders its atlas green through one compile, and clips white leaves out of it through another. A capture takes the material from a draw whose bake keeps the coverage.

A draw that blends by colour alone, as a modulated overlay or an additive glow does, bakes too. The passes render the shader's output unblended, and Remix derives such a blend from the surface colour, so the surface blends the bake's colour where the game blended the shader's. Like any overlay, such a draw also needs a decal category to layer onto the surface beneath it.

A draw that multiplies the surface beneath, by `(DESTCOLOR, ZERO)`, `(ZERO, SRCCOLOR)` or the doubling `(DESTCOLOR, SRCCOLOR)`, bakes as an alpha blend instead. Remix takes a multiply's opacity from the luminance of its colour, which renders a saturated tint pale, such as a (2, 0.2, 0) that painted facade numbers multiply their wall by. The bake's opacity is instead the multiply's largest change to any channel, and its colour is what the multiply gives over a surface of linear albedo 1/2. That is exact wherever the multiply is grey and darkens, as stripes darkening a reception wall do, and keeps a tint saturated elsewhere. Its mips weight colour by opacity, so the blend holds at a distance. The material's log line marks such a draw `baked as an alpha blend`.

A draw that blends by `(SRCALPHA, INVSRCALPHA)`, as translucent decals do, bakes the shader's alpha as the albedo's opacity, which Remix blends by. A grime decal can take its opacity from one channel of a texture and its colour from another texture or a constant, so the pick alone renders the channels as colours and its own alpha as the opacity. Such a material bakes even when no texture reaches its colour, and its mips weight colour by opacity. The material's log line marks it `baked with its opacity`. Any other blend by alpha needs the shader's alpha in a form Remix does not render, and is refused.

### The repeat

The bake covers the UV set the material's diffuse layers read, and the surface reads that set too, even where the pick reads another, such as an emissive layer on the mesh's other UV channel. Where diffuse layers read several UV sets and the pick is one of them, the pick's set is the one baked. Every layer in the repeat needs an exact axis-aligned tiling of that set: a scale and offset, no rotation. It is resolved per draw with the same live-constant folding that resolves the surface's texture transform.

A colour layer on another UV set has no fixed place in the repeat. The bake samples its smallest mip through a steep UV ramp (`averaged`). The runtime can restore [independent detail](#independent-uv-sets) at the hit. An emitting layer on another channel is left out of the emission rather than glowing evenly. It is the same in both passes, so it cancels out of the albedo (`emission left out`).

A layer that masks the output or moves another layer's coordinate cannot be averaged. A layer that moves only a cube map's lookup is an exception, since the bake looks the cube map up face-on. A material is also refused when its colour computes with the other channel's coordinate itself. For example, a floor tinted yellow or blue according to which half of its third UV channel a point is on renders its tile untinted.

The repeat P along each axis is the smallest multiple k = 1..32 of the coarsest layer's period over which every layer repeats a whole number of times, to within a thousandth of a repeat where the bake wraps. The ceiling's 1, 4 and 32 repeat every 1 UV. Layers at 1 and 1.5 repeat every 2. A texture the shader reads at several tilings counts each of them: a waterfall reads its foam at 0.5, 1 and 1.8 repeats and its noise at 1.7 and 4, so it repeats every 10 UV across. A long repeat costs detail rather than memory, since it is baked at the capped resolution: a material with layers at 0.025, 1 and 4.2 repeats every 40 UV, 102 texels per UV at 4096. A mask whose tiling would lengthen the repeat is left out of it instead (see [Masks](#masks)). The surface's texture transform becomes `scale(1/P)`, after the vertex shader's own UV affine where the surface reads its IA set through one, so the bake tiles over the surface exactly as its layers did.

The bake's resolution along each axis is the most texels any layer spans over one repeat, rounded up to a power of two and capped by `rtx.d3d9.ue3CompositeMaxResolution`. That includes layers that only steer another layer's coordinate, whose detail shows through what they steer. A tiled wall whose tiles exist only in a normal map that bends a cube map reflection bakes its 1 UV repeat at the normal map's 1024. The ceiling's 32x layers are 128 texels wide, so it needs 4096. A lower cap keeps the bake smaller at the cost of the finest layer's detail.

A normal map that only feeds the lighting is not baked. Remix does not light a surface with the game's normal maps, so they are left to be authored in the Toolkit, and their detail does not count towards the resolution. The repeat covers their tiling all the same, so that a normal map authored over the capture lines up with the game's. It does so only where they share a repeat with the baked layers and the bake still fits under the cap, so covering them never costs the baked layers detail. The simple lightmap compiles strip the normal map that the directional ones sample, so a material remembers the tilings any of its compiles has drawn with, and every compile covers them. A white paint material that tiles its paint twice per UV and its normal map once bakes 1 UV at 2048 in both of its compiles, rather than 0.5 UV at 1024. The material's log line lists such a layer as `lighting`, and notes when the repeat leaves it out.

### Masks

A layer that only blends the colour, such as a tint or stripe mask, can set the repeat for everything else. A deck whose stripes tile at 0.85 beside layers at 1 and 6 repeats as a whole only every 20 UV, which at 4096 leaves 205 texels per UV where the 6x layer wants 1536. The tiled wall's 0.25x blue mask makes its repeat 4 UV.

The bake can leave one such layer out when all of these hold:
- The colour output is provably a polynomial of degree 1 or 2 in one channel `m` of the layer's only read: `oC0.rgb = P + m * S` or `P + m * S + m² * Q`. A clamp such as `saturate(6 * m)` breaks that property, so the mask stays in the bake.
- `m` reaches neither the alpha, a texture coordinate nor, in a lit compile, the emission. The game wraps the layer on both axes.
- Leaving the layer out shortens the baked layers' repeat or lets them repeat together at all.
- The draw does not blend. A blend's opacity follows the albedo, and opacity micromaps read only the baked one.

For example, a 1x pattern with a 1x tint mask and a 0.1x border mask repeats every 10 UV. Only lifting the border shortens the repeat to 1 UV, whichever sampler comes first. The tint stays in the bake.

`solveUe3CompositeRepeat` tries lifting each eligible mask in turn. For each choice it covers the lighting-only layers if the bake still fits under the resolution cap. It chooses the smallest final area in UV space, preferring the shorter U period on a tie. If the lighting layers make two repeats identical, the same comparison on the baked layers alone breaks the tie.

The main pass binds the lifted mask black. An extra pass binds it white to produce a second albedo. The surface renders `lerp(albedo, albedo at 1, m)` using the game's mask texture at its own tiling. `maskLayerBlendAlbedo` blends in linear space. The baked endpoints need a gamma decode, but a replacement read through an sRGB view is already linear. The log marks a lifted mask `mask .x, blended at render time`.

A quadratic mask (`quadratic mask .x` in the log) has a fourth pass with it bound to exactly 1/2. The surface interpolates through the three albedos: `f(m) = f(0)·(1 - m)(1 - 2m) + f(1/2)·4m(1 - m) + f(1)·m(2m - 1)`, which is exact for a colour quadratic in `m`. A corridor carpet that lerps between two tints of its 1x pattern by a 0.1x border mask, which also scales the second tint, has `m` arrive squared. Left in, the mask would set a 10 UV repeat, capped at 4096 with 410 texels per UV where the pattern has 512. Lifted, the carpet bakes three 512 albedos over 1 UV.

The extra textures reach the surface material through an extension record, and apply only while the surface renders the bake's own albedo, or an albedo a replacement reads at the [game's tiling](#game-tiling). A captured material has one albedo and no mask, so a capture blends the mask into the albedo the same way, over as many of the bake's repeats as the mask takes to repeat a whole number of times. The surface's texture coordinates span those repeats in game too, and the surface reads the bake, and the bake's own emission, at that multiple of them. A capture's UVs, and anything authored over them, therefore line up with the surface with no texture transform of their own. The albedo keeps the bake's density up to `rtx.d3d9.ue3CompositeMaxResolution`: the wall is captured over 4 by 4 repeats at 4096, with all 1024 texels per UV, and the carpet over 10 by 10 at 4096, with 410 texels per UV where its bake has 512. Kept emission is repeated over the same repeats. A mask that does not repeat a whole number of times within 32 of the bake's repeats leaves the surface's texture coordinates on the bake's own repeat and is exported at 0, and the capture's log says which of the two each material got.

### Independent UV sets

Some materials multiply a tinted base on one UV set by a detail texture on another. For example, the base might read `TEXCOORD1.wz` while both the detail and the normal map read `TEXCOORD1.xy * 2`. The bake still covers one repeat of the base. The runtime reads the detail at the hit using the second mesh UV set and its own gradients. [Game Tiling](#game-tiling) can use that mapping even when the base repeats only once.

The vertex shader must pass the second set through directly or with an exact scale and offset. Diffuse and lighting reads on that set must agree on one axis-aligned mapping and wrap on both axes. A lighting-only read can supply the mapping without adding a colour layer. If the material's lighting reads use only the primary set, an unrelated colour layer does not move the normal map.

A lifted scalar mask takes priority. Blended or clipped draws, conflicting mappings and meshes without the stream keep the single-UV path. A material that uses more than eight distinct pairs of transforms also falls back, so a panner cannot create a new surface material every frame.

`findDiffuseFactors` identifies diffuse terms by the lighting input that varies between the bake passes: the ambient constant, texture lightmap or vertex lightmap. Separate emission does not affect the test. Each diffuse term must contain exactly one factor of the matching colour channel of the detail read. The read must not control opacity, emission or another lookup.

The extra pass binds that texture white to get the base colour. The surface multiplies the base by the detail RGB in linear space and keeps the base opacity. Captures and fallback meshes use the ordinary bake with averaged detail. The log marks the separate read `RGB multiplied at render time`.

### What cannot be baked

A tagged material that cannot be baked renders its albedo pick, as an untagged one does, and logs why once as an `[RTX-Compatibility][UE3-Composite]` warning:

- The draw blends by alpha other than `(SRCALPHA, INVSRCALPHA)`, is tagged sky, particle, beam, terrain, world UI or water, or uses a vertex factory other than local, skinned, foliage or instanced mesh.
- A layer that masks the output or moves the coordinate of a layer other than a cube map reads another UV set, a colour layer reads other lanes of the baked set, more than one UV set or a coordinate that cannot be proven, the colour computes with the coordinate of a UV set it averages, a layer is rotated, or the layers share no repeat within 32 of the coarsest one's.
- The colour reads a vertex colour, an engine texture (scene colour or depth, light attenuation, ...) or a volume texture.
- The shader is the directional vertex lightmap compile, whose diffuse arrives through several lighting interpolants weighted by the normal.
- The shader `clip()`s, but its alpha output is not an interpolant the bake can mark coverage with.
- Its constants take more than 8 values, two of them in one frame through one shader, which neither a bake for each value nor one [live bake](#live-bakes) can show.

View-dependent terms (Fresnel, reflection vectors, cube maps) are baked as seen face-on, which the material's log line notes. A term the view weights but no lighting reaches, such as a reflection behind a Fresnel term, is emission like any other unlit term.

### Live bakes

The live constants that reach an output are part of a bake's key. A [flow layer](#flow-layers)'s panners are left out of it, since the bake binds its samples flat, and so are constants that only move layers the bake averages, such as the panner of the tarps' wrinkles. Layer textures and their mips are part of the key too, but a streamed-in mip only re-bakes the material.

A material drawn with more than 8 different values of its constants is taken to be animating, as one with a panner or a time-driven tint is, and bakes live from then on. A live bake shows one set of values each frame, so a material also drawn with two of them in one frame through one shader renders its pick instead. Instances that differ only in a parameter material identity leaves out, such as a texture offset, are drawn that way. A live bake's key leaves the constants out, and the first of its draws each frame re-renders it in place from the game's current constants, so a waterfall that scrolls its foam keeps running. Its textures and their hashes stay the same, so its surface keeps the materials bound to them. A texture authored over a capture holds one frame of it, so a replacement's emission follows it only when the replacement [emits the bake](#emission-from-the-bake). A live bake also keeps its float pass target, at 8 bytes per texel, rather than allocating one every frame. An opacity micromap built from one frame would not follow the next, so a live bake's surface builds none.

`rtx.d3d9.ue3CompositeLiveBakeMaxResolution` caps a live bake's sides, at 2048 by default, so the waterfall's foam bakes 2048x2048 where its repeat of 10 by 4 UV would want 16384x2048. `rtx.d3d9.ue3CompositeLiveBakeTexelsPerFrame` bounds the texels a frame's live bakes re-render, by default those of four 2048x2048 bakes. Each frame plans its re-renders before the first of them, from the live bakes drawn the frame before, and admits the ones re-rendered longest ago first. When the live bakes on screen need more than the budget, they all slow evenly. Which of them waits never depends on the order the game draws them in, which for translucent surfaces changes as the camera turns. The longest-waiting bake re-renders even past the budget, so none stands still. At 0, a live bake keeps its first render. The material's log line marks a live bake `re-baked every frame`, and the dev menu's list marks it `live`.

### Hashes and replacements

For a tagged material, these are unchanged:
- `mat_*`, the textureSet+shader hash and the pick's texture hash, so every tag, category and texture-tier anchor still matches.
- Both `.cache` files.
- The geometry and mesh replacement hashes.
- Capture prim names.

These change:
- The rendered albedo, and the emission with `rtx.d3d9.ue3CompositeEmission` on.
- The surface's texture transform, which becomes the repeat rather than the pick's own tiling, or the repeats a lifted mask is captured over.
- The blend of a draw that multiplies the surface beneath, which becomes an alpha blend by the bake's opacity, in captures too.
- A capture's albedo DDS, which is the bake with any lifted mask blended in over the repeats it needs, and with a clipped material's coverage or an alpha-blended material's opacity in its alpha. Where the material's draws render different bakes, the capture takes one that keeps a clip's coverage.
- A capture's UVs, which follow the surface's transform and so cover the bake's repeat, or a lifted mask's repeats.
- With `rtx.d3d9.ue3CompositeEmission` on, a capture also exports the emission as a `_emissive` DDS over the same repeats as the albedo, with emission enabled. Turning it on for one capture gives a material's lights as a starting point for authoring them.

Author replacements over a capture with the composite tagged. If an earlier capture used the pick's tiling or a different mask repeat, take a new capture and align the replacement to its UVs.

A replacement with its own albedo keeps the mapping but normally skips the bake. An albedo at the [game's tiling](#game-tiling) keeps the bake for a lifted mask or separate detail layer. A replacement that [emits the bake](#emission-from-the-bake) also keeps it. Leaving the albedo empty uses the game's colour, including the mask or detail.

Material identity leaves tiling parameters out, so materials that differ only in tiling share one `mat_*` and one replacement. The runtime warns once if a material uses different UV mappings. Each draw keeps its own scale and offset even when it shares a bake.

### Game tiling

Leave Game Tiling off for a map painted over the capture. Turn it on for a map authored for one repeat of the game's material or for its independently mapped detail. For example, a carpet capture can span 10 by 10 repeats of a fabric pattern. A normal map for one repeat would stretch across the whole carpet with Game Tiling off.

`AperturePBR_Opacity`'s "Game Tiling" group switches each replacement map independently: `diffuse_texture_game_tiling`, `normalmap_texture_game_tiling`, `height_texture_game_tiling`, `reflectionroughness_texture_game_tiling`, `metallic_texture_game_tiling` and `emissive_mask_texture_game_tiling`. Other maps, including subsurface maps, keep spanning the captured UVs.

- Under a [lifted mask](#masks), a switched map reads once per bake repeat. A switched albedo keeps the game's mask. For the carpet, enable Game Tiling only on the fabric normal map to leave a painted border in the replacement albedo untouched.
- With [independent UV sets](#independent-uv-sets), a switched map follows the game's detail UVs. If the game multiplies a separate detail texture into the base, a switched albedo replaces that detail. An unswitched replacement albedo replaces the whole colour. Leaving the albedo texture empty keeps the game's base and detail regardless of the albedo switch.
- A switched normal map uses its own tangent frame. A switched height map measures `displace_in` and `displace_out` in widths of its own repeat.

If a switch makes no visible difference, check that the map has a replacement texture and the material is tagged. Search `remix-dxvk.log` for `Game Tiling`. With `rtx.d3d9.ue3LogCompositeMaterials` enabled, `Game Tiling on IA TEXCOORD` identifies the second mesh UV set, scale and offset. `repeat=(1,1)` describes the base and does not rule out a separate detail mapping.

Without a usable second set or lifted mask the captured UVs already span one bake repeat. A mask that fits in one repeat also leaves the scale unchanged. If it cannot complete a whole number of repeats within 32 bake repeats on either axis, both axes stay at 1x. A lifted mask still blends into a switched albedo at 1x.

The switches are marked `anno::unused()`. Only the runtime applies them. The Toolkit viewport shows the captured UVs, and the captured albedo keeps the average of any independent detail.

`LegacyMaterialData::computeUe3CompositeMapping` resolves the switches after merging the replacement with the bake. Empty slots request no change. Inherited albedo and emission follow the bake. When the albedo reads different UVs, the runtime tests opacity at the hit instead of using an opacity micromap built over the captured UVs.

The selected reads reach `RtMaskLayerMaterial` as `MASK_LAYER_MATERIAL_BAKE_*` bits. `MASK_LAYER_MATERIAL_FLAG_SECONDARY_UV` selects the second set instead of multiplying the captured coordinates by a repeat count. The second mapping cancels the primary scale and offset before the [material transform](TextureTransforms.md), so both sets inherit the transform once. Texture reads and resolution checkers use the same UVs and gradients. The parallax march and its debug views use the same height-map basis. The march projects its displacement between UV sets through the triangle's world-space derivatives.

The replacement's hash covers the switches. `LegacyMaterialData::computeUe3CompositeIdentity` distinguishes the draw's bake, repeats and secondary mapping in the surface material cache and on the preserve path. Two draws can use the same replacement and surface transform but need different repeats, even when the replacement skips the bake. Conversely, a vertex shader can place the same bake differently on two meshes. `DrawCallState` carries both mappings separately from the shared request.

### Emission from the bake

An unlit UE3 material outputs only emission, which the bake renders as the surface's albedo. Screens and signs are often unlit, and one that pans a layer, such as text that scrolls under a still frame, [bakes live](#live-bakes). An emissive mask authored over a capture holds one frame of the bake, so it stays still while the bake moves. A mask that scrolled could not follow the layer either, since one frame shows only the part of the layer in view.

`AperturePBR_Opacity`'s `emissive_from_composite_bake` ("Emission from Composite Bake", in the Emission group) takes the surface's emission from its bake in place of `emissive_color_constant` and `emissive_mask_texture`, frame by frame for a live bake:

- An unlit material's bake is all emission, which its log line marks `emission=albedo`. The surface emits it with any lifted mask blended in, as its albedo has it.
- A lit material's bake holds its emissive term apart from its albedo only with `rtx.d3d9.ue3CompositeEmission` on.
- `enable_emission` still turns the emission on, and `emissive_intensity` scales it. At 1 the surface emits the bake's colour. An unlit bake is the albedo, so it holds a colour above 1 as 1.
- Where the bake holds no emission, or the material does not bake, the surface emits `emissive_color_constant` or `emissive_mask_texture` as it would without the switch. The switch is marked `anno::unused()`, so the Toolkit's viewport shows those either way.

A replacement that emits the bake keeps it even when it authors its own albedo, such as a dark screen under the emission.

`MaterialData::mergeLegacyMaterial` puts `LegacyMaterialData::getUe3CompositeEmission()` in the replacement's emissive texture. That is the albedo where the albedo is the material's emission (`Ue3CompositeBakeRequest::albedoIsEmission`, set for an unlit compile that does not multiply), and otherwise the emission the bake keeps. A live bake re-renders into the same textures, so the surface's material stays the same while its emission moves. The scene manager reads either bake texture at the bake's repeats (`MASK_LAYER_MATERIAL_BAKE_EMISSIVE`), and sets the emissive bit of `MaskLayerMaterial::maskedTextures` when the emissive texture is the albedo. `opaqueSurfaceMaterialApplyMaskLayer` then blends a lifted mask into the emission as it does into the albedo, in the full interaction and the particle path alike. `replacementLeavesBakeUnused` keeps the bake for a replacement that emits it. The unit test `tests/rtx/unit/test_ue3_composite_emission.cpp` covers the switch, the merge and the mask layer's bits.

### Performance

A bake is one to four full-target passes of the game's pixel shader, an encode pass per albedo and mips, and runs once per key, or every frame for a [live bake](#live-bakes). It is timed as `UE3 Composite Bake` in `rtx.gpuPassTimings`. The passes share one float target, plus a second for emission that varies over the bake, so a bake briefly needs 8 or 16 bytes per texel on top of its textures. A material bakes in the frame it is first drawn, so its surface does not show its pick first, unless that frame's bakes already hold 256 MB of these targets, as a level's first frames can. The rest bake in the frames that follow. Re-bakes, during which a surface keeps rendering its earlier bake, run at most `rtx.d3d9.ue3CompositeMaxBakesPerFrame` per frame. Once baked, a surface costs what it did before: one albedo fetch, plus emission where it keeps some, plus the mask and one or two more albedos where a mask is lifted. A surface that emits an unlit bake under a lifted mask reads those again for its emission.

Memory is 4 bytes per texel per texture, plus mips: about 21 MB at 2048 and 85 MB at 4096. Each extra albedo of a lifted mask or an independent detail layer costs as much again. Independent detail adds a read of the white pass and, unless replaced, the game's detail texture. Kept texture emission needs another texture. Emission that comes from the material's constants alone is rendered and stored as a single texel.

UE3 streams a material's layers in a mip at a time while a level loads. Each step gives the bake a new key. `Ue3CompositeBaker::findLatest` can show an earlier bake of the same material, shader and UV set for about a second while the mips settle. The repeat and lifted layer must match, including its sampler, UV mode, mask transform, colour space and capture repeats. A new bake supersedes older ones of that material, shader and UV set even when their mask layouts differ. Superseded bakes are released after 120 unused frames. Above `rtx.d3d9.ue3CompositeVramBudgetMB`, other bakes idle that long are released too, oldest first, and bake again when next drawn.

### Diagnostics

Even with composite logging off, the runtime warns when [Game Tiling](#game-tiling) cannot change a replacement map's UVs. It reports each combination of material, selected maps and reason once.

`rtx.d3d9.ue3LogCompositeMaterials` logs `[RTX-Compatibility][UE3-Composite]` lines:
- For each tagged material and bake key: its lighting compile, its emission (`none`, `uniform`, `textured`, or `albedo` where the whole bake of an unlit material is emission) and whether the bake keeps it, its layers with sizes, tilings and roles (and any mask left out of the repeat), the repeat, the number of repeats a capture blends a lifted mask in over, the bake's size and memory, and the UV transform.
- One line for each bake that lands, and one for each bake released, with the reason.
- For untagged materials: a `Candidate` line for each eligible material whose colour layers tile differently, naming the hashes to tag. A bake capped below the resolution its finest layer needs says so.

The dev menu's "UE3 Composite Materials" section lists the current bakes, their memory and which are live. Turning on "Log Composite Materials" prints the layer breakdown on the next draw, including for cached bakes. "Re-bake All" releases the bakes and refreshes those diagnostics when logging is on.

`test_dxso_ue3_composite` covers shader analysis, mask selection and the bake and capture repeats. Run it with `.dxso` files from `DXVK_SHADER_DUMP_PATH` to see the lighting compile, layers, UV origins, RGB factors and masks. For tilings known from the shader alone it shows which mask could shorten the repeat. The draw's sampler and blend states, texture sizes and resolution cap still affect the runtime's choice. `test_ue3_game_tiling` checks bake reuse, per-draw UVs and all 64 switch combinations on both repeated and independent mappings.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.ue3CompositeMaterialTextures` | | Materials (material, textureSet+shader, albedo pick or layer texture hash) rendered from a bake of their own pixel shader |
| `rtx.d3d9.ue3CompositeMaxResolution` | 4096 | Largest side of a bake, in texels |
| `rtx.d3d9.ue3CompositeVramBudgetMB` | 1024 | Memory above which idle bakes are released |
| `rtx.d3d9.ue3CompositeMaxBakesPerFrame` | 2 | Re-bakes run per frame, such as those of streamed-in mips. A material's first bake is not limited by it |
| `rtx.d3d9.ue3CompositeLiveBakeMaxResolution` | 2048 | Largest side of a live bake, in texels |
| `rtx.d3d9.ue3CompositeLiveBakeTexelsPerFrame` | 16777216 | Texels of live bakes re-rendered per frame, those re-rendered longest ago first. 0 keeps each live bake as it first rendered |
| `rtx.d3d9.ue3CompositeEmission` | False | Keep the emission a bake separates as the surface's emissive texture, and export it in captures |
| `rtx.d3d9.ue3CompositeEmissiveIntensity` | 1 | Scale on the kept emission |
| `rtx.d3d9.ue3LogCompositeMaterials` | False | Log each material's decision, its bakes and the candidates |

## Flow layers

Some UE3 materials move their normal detail over the surface. A canal can pan a pair of normal maps across its concrete, which bend a cube map reflection in a strip down the middle. A construction tarp can blend its normal map towards a wrinkled one by a panned texture, so wrinkles drift across it. Remix does not shade with the game's normal maps, so such surfaces render still.

`rtx.d3d9.ue3FlowLayers` (on by default) finds that motion in the pixel shader and renders it as a flow layer, at the speed the game moves it. Panned normal maps scroll over the surface, blended into its shading normal under the material's own mask. A panned blend moves the surface's normal towards the second normal map wherever its weight is high. Where the mask is 1, a surface with panned normal maps and no Toolkit material also takes `rtx.d3d9.ue3FlowLayerRoughness` (0.15). The game often shows panned normal maps through a reflection, which the default roughness of a legacy material would blur away.

To remove the game's flow layer from a surface, tag its albedo texture as **Exclude UE3 Flow Layer**. This affects every material that uses that texture as its albedo. To narrow the match, use the material hash or textureSet+shader hash in `rtx.d3d9.ue3FlowLayerExcludedTextures` in place of the texture hash.

### Finding the layer

A pixel shader's flow layer is decided from its bytecode once. A candidate is a read of a material 2D texture (`Texture2D_*`) that reaches the colour neither as a colour nor as an opacity, through a coordinate that is an exact affine of an interpolant offset by a constant register. Each read is a sample of its own, with its own coordinate, since a material can pan one normal map several ways: a spillway material reads its ripple map at (1, 2) and (1.15, 1) repeats per UV, panned by c8 and c9. Symbolic evaluation then finds the last normalisation that the candidates reach only linearly. That is usually `CalcMaterialParameters` normalising the material normal, though a material can normalise its own expression first. There each candidate has to arrive as a vector times a weight, with its channels in any order: a two-channel map read as `.wy`, with z rebuilt or constant, qualifies. A squared sample, or one that passes through a normalisation of its own, does not.

The samples' weights must be multiples of one weight, which has to be `constant + linear * m` in one channel `m` of one other material texture: the mask. The mask's value is `saturate(bias + scale * m)`, normalised so that it is 1 where the weight peaks. A sample's weight is then its share of the material normal there, in units of a normal decoded as `2t - 1`. Any other texture in the weight, such as a debris layer that lerps the concrete back over the water, is left out and noted in the log. A layer keeps its two heaviest samples.

One canal material compiles `normalize(lerp(N_concrete, lerp(decode(A), B, 0.5), mask))`. Ripple A tiles (-5, 5) times per UV and ripple B 4 times, panned by c8 and c9, and the strip mask is `Texture2D_4.x` at 1x. Its layer weighs A 0.5 and B 0.25, with the mask as it is. A variant of it adds the ripples instead, at weights 1 and 0.5. The material adds B undecoded, which only adds a constant tilt to the sum. The layer leaves that tilt out and decodes every sample.

When no normalisation takes the panned reads as weighted vectors, the analysis looks for a blend: a normalisation whose lanes are `a * X + b + w * c * (Y - X)` for two other reads X and Y, decoded alike, with the panned read's channel in `w`. Every lane must share one `c`: a constant, or that times one channel of one other material texture, which becomes the mask. The blend's weight is then `c / a` times the panned channel, times the mask, as the game weighs it. A construction tarp material compiles `normalize(lerp(decode(N0), decode(N1), 0.8 * Texture2D_3.y * Texture2D_2.y))`. `N0` is the tarp's own normal map on its UVs, `N1` the wrinkles at four times the scale on the mesh's other UV set, rotated a quarter turn. That set is the tarp's lightmap unwrap, which the vertex shader also scales into the lightmap coordinate. The weight `Texture2D_3.y` pans by c8 at twice the scale on that set, and the static factor `Texture2D_2.y` is the diffuse's green.

A shader without a flow layer logs one of these:

| Refusal | Meaning |
| --- | --- |
| `NoPannedSampler` | No read of a material texture outside the colour has a coordinate offset by a constant |
| `NotNormalized` | No panned texture reaches a normalised vector |
| `NotLinear` | A panned texture reaches the normal squared, through a normalisation of its own, or with its channels mixed across lanes |
| `NotProportional` | The panned textures are weighted by different masks |
| `MaskNotSingleChannel` | The weight reads more than one texture channel |
| `NoWeight` | The panned textures carry no positive weight where their mask peaks |
| `MaskUnresolved` | The mask's coordinate cannot be resolved |
| `FoldedBlend` | The shader is too complex to evaluate with every texture kept, and the blend may be in what the evaluation folded |
| `EvaluationFailed` | Flow control, relative addressing or the term budget stopped the evaluation |

### Speed

UE3 uploads a panner as `frac(GameTime * Speed)`, so its register jumps back by 1 as it wraps. Each sample's offset is read from its registers once per frame, each step unwrapped into [-0.5, 0.5] and scaled by the term's factor. A blend's weight is tracked as a sample is, and a read whose offset reads no register, as a blend's normal map, is static from the start. A speed settles over 32 frames in which the read moved, once the window's two halves agree to within 5%, and is rounded to 1/8192 UV per second. Frame steps outside 1-250 ms, as hitches and loads make, are skipped. A window that disagrees, as the game's slow motion or a pause partway through makes one, waits for the next. A read that has not moved for 3 seconds is static, and a layer whose reads are all static is not rendered.

Speeds are measured per material and pixel shader, since materials that compile to one shader can pan at different speeds. Settled speeds are kept in `rtx-remix/ue3FlowLayers.cache`, keyed by material, pixel shader and read, so later sessions and captures have them from the first frame. Deleting the file has them measured again. A layer renders once each of its reads has settled, about half a second after its first draw in a level's first session.

The layer moves by Remix's animation clock, the one sprite sheets use, rather than by the game's. It keeps its speed through Runner Vision's slow motion, and keeps moving while the game is paused.

### Rendering

A surface material's flow layer is an extension record of up to two samples, each with its texture, its affine of the surface's texture coordinates, its velocity and its weight, plus the mask, a strength and a roughness. For a sample read at `M * uv + offset`:

```text
sampleUv  = M * uv + offset + frac(velocity * t)
n_i       = decode(texel_i), its xy turned onto the surface's axes by M^T / sqrt(|det M|)
F         = sum_i weight_i * n_i, with F.xy scaled by the strength
flow      = normalize(lerp((0, 0, 1), F, mask))
normal    = RNM(surface normal, flow)
roughness = lerp(roughness, layer roughness, mask), unless the layer's roughness is negative
```

A surface without a normal map of its own is flat, so its normal is exactly the game's `normalize(lerp(N, F, mask))` with `N` flat. Over a normal map that a replacement authors, reoriented normal mapping lays the layer onto it rather than replacing it. Texture gradients follow `M`, so the samples mip as the game's do, and they are read only where the mask is above 0. The game's normal maps decode as `2t - 1`, as UE3 unpacks them. The layer's samples always repeat, whatever the game's addressing. The mask reads through the surface's own sampler.

A blend layer's two samples are the normal map it blends towards and the weight:

```text
weight    = saturate(scale * channel(weight texel)) * mask
toward    = decode(texel_0), with its xy scaled by the strength
normal    = normalize(lerp(surface normal, normalize(toward), weight))
```

The game blends from its first normal map, which never moves. In Remix the surface's own normal stands in for it. That is flat on a legacy material, which then shows only the second normal map where the weight is high, and is the authored normal map under a replacement. A blend leaves the roughness alone.

Each sample's coordinate, and the mask's, has to be an affine of the interpolant the surface's texture coordinates come from, or of another IA texcoord set that the vertex shader passes through unchanged or through an affine of its constants. The mask has to be axis-aligned to its set. A sample whose tiling changes from draw to draw stops the layer for the session. A surface rendering a [composite bake](#composite-materials) reads the interpolant over the bake's repeat, and its layer is built relative to that.

A flow layer can use [one extra UV set](#primary-and-secondary-uv-sets) in the vertex colour slot. The surface then reads white for vertex colour, and opacity micromaps and mesh particle spawning ignore the slot. The extra set has its own gradients over the same pixel footprint. Unlike a switched replacement normal map, a flow sample on this set is not turned by `M`. UE3 applies its slopes in the primary tangent frame even when the second unwrap has a different orientation. A replacement mesh without the extra set skips the layer.

### Composite materials and flow layers

Composite detail works with flow layers turned off. A flow layer can share the composite's second set or reserve a free slot while measuring its speed. Only an active flow layer that needs a different set takes the slot from a composite. The composite then uses its averaged bake.

A composite bake binds a flow layer's samples to the flat normal (1/2, 1/2, 1, 1/2), and the registers that only offset them leave the bake's key. A tagged canal therefore bakes once rather than [baking live](#live-bakes) after 8 sets of constants, and the layer scrolls over the bake, lit by Remix rather than by the bake's face-on reflection. A panner that another sampler's coordinate also reads stays in the key. Samples that turn out never to move are baked as the game draws them, after one more bake.

### Hashes and cost

Material identity is unchanged. The layer stays out of `mat_*` and the textureSet+shader hash, and identity already leaves the panners' registers out. The layer changes only the surface material, which is cached on the layer's contents, so a layer that appears once its speeds settle creates one new surface material.

A surface with a flow layer reads its mask per shaded hit, and up to two normal maps where the mask is above 0. A blend reads its weight wherever the mask is above 0, and its normal map wherever the weight is. A surface that carries a second UV set reads it per hit, with a second gradient computation. On the CPU, each draw of a material with a layer resolves its samples' affines and reads their registers, and each pixel shader is analysed once.

### Toolkit materials

The game's layer renders over a Toolkit material too. `AperturePBR_Opacity`'s "Flow Layer" group controls it:

- `enable_flow_layer` false renders no layer, neither the game's nor an authored one.
- `flow_normalmap_texture` authors a layer of its own, which replaces the game's. It is one normal map placed by `flow_texture_scale`, `flow_texture_offset` and `flow_texture_rotation` relative to the material's texture coordinates after its own texture transform, and scrolled by `flow_texture_scroll_rate` and `flow_texture_scroll_angle` in its own UVs. These follow the conventions of the [texture transform](TextureTransforms.md) parameters. `flow_normalmap_encoding` says how it decodes: `octahedral` for a normal map the Toolkit ingested, and `tangent_space_dx` for a raw 3-channel one such as a capture exports.
- `flow_mask_texture` confines either layer, read from `flow_mask_channel` through `flow_mask_scale` and `flow_mask_offset`. Without one, the game's layer keeps the game's mask, and an authored layer covers the whole surface.
- `flow_normal_strength` scales the tilt, multiplying `rtx.d3d9.ue3FlowLayerStrength` over the game's layer.
- `flow_roughness`, when 0 or more, is the roughness under the mask. Otherwise a Toolkit material keeps its own roughness, since `rtx.d3d9.ue3FlowLayerRoughness` stands in for the game material's specular.

The game's layer stays aligned under a replacement that scales, offsets or rotates its textures. A mask cannot follow a rotation, so a replacement that rotates its textures over a masked game layer renders no layer unless it authors `flow_mask_texture`, and says so once in the log. The parameters are marked `anno::unused()`, like the texture transform's, so only this runtime renders them, and the Toolkit's viewport shows the layer only when it runs this fork's runtime. Captured materials embed the fork's MDL from `src/mdl/Base`, and the Toolkit needs the same `AperturePBR_Opacity.mdl` for materials it creates itself.

### Captures

A capture exports a material's game layer as `flow_*` parameters, as a starting point for authoring. They describe one normal map, so the layer's heaviest sample is exported as `<material>_flow.dds` as the game's shader samples it, with `flow_normalmap_encoding` set to `tangent_space_dx`. Its affine becomes a scale, rotation and offset relative to the captured UVs, and its settled velocity a scroll rate and angle. The mask is exported as `<material>_flowmask.dds` with its channel, scale and offset, unless the game rescales or gamma decodes it, which the parameters cannot describe. Strength and roughness are exported as the runtime renders them. A sample that keeps x and y in other channels than red and green, or one sheared against the surface, is not exported, and the log says why.

A blend layer, or one that reads another UV set, is not exported, since the parameters describe neither, and the log says so. A mesh whose vertex colour slot carries a layer's UV set is captured without vertex colours.

The runtime does not load a capture, so exporting the layer changes nothing in game. A mod material that copies `flow_normalmap_texture` from a capture replaces the game's samples with that one, so leave it out to keep the game's layer.

### Diagnostics

`rtx.d3d9.ue3LogFlowLayers` logs `[RTX-Compatibility][UE3-Flow]` lines:
- For each pixel shader that pans a texture: its samples, weights, blend, offset registers and mask, or why it has no layer.
- Each speed as it settles.
- Each material's layer once it renders, with its samples' affines and velocities.
- Why a material's layer is not rendered.

The dev menu's "UE3 Flow Layers" section holds the options and lists the materials with layers, with their speeds or what they wait for, marking blends and layers on a second UV set. The unit test `tests/rtx/unit/test_dxso_ue3_flow_layers.cpp` covers the analysis. Invoked with `.dxso` files from `DXVK_SHADER_DUMP_PATH`, it prints each shader's samples with their UV origins, its blend and mask, and its offset registers, marking those another sampler shares.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3FlowLayers` | True | Render the normal detail a material moves, as panned normal maps or a panned blend between two, as a flow layer |
| `rtx.d3d9.ue3FlowLayerStrength` | 1 | Scale on how far a flow layer tilts the normal. 1 tilts it as far as the game's normal maps do |
| `rtx.d3d9.ue3FlowLayerRoughness` | 0.15 | Roughness under the mask of a surface without a Toolkit material. Negative keeps the surface's own, as a blend always does |
| `rtx.d3d9.ue3FlowLayerExcludedTextures` | | Materials (material, textureSet+shader or albedo pick hash) whose flow layer is not rendered |
| `rtx.d3d9.ue3LogFlowLayers` | False | Log each shader's layer or refusal, settled speeds and each material's layer |

## Rotators and UV matrices

UE3's `MaterialExpressionRotator` never appears by that name at D3D9. `CenterX` / `CenterY` / `Speed` and the optional `Time` pin are evaluated on the CPU each draw (default `Time` is `GameTime`; `Speed` is radians per second, with no 2π scale) and uploaded as a 2x2 matrix in a `UniformVector_*` register pair, recognisable in the logged values as `(cos,-sin)` and `(sin,cos)`. `Center` arrives as a compile-time origin, either `def` immediates around the rotation or a translation uniform `Origin - R·Origin`. `Coordinate` is whatever UV feeds the expression - `TexCoord0` by default, or a panner or tiled chain.

The pixel shader consumes that as a `dp2add` of the UV pair against each matrix row, or as the expanded `mul`/`mad`/`add` form `fxc` sometimes emits. Either way the UV tracer folds it into the same term model tiling and panners use, adding a `cross` coefficient for the sibling interpolant component, and resolves the live constants per draw into the surface's `textureTransform`. What stays unresolved is any row the model cannot express: a product of two draw-time constants (a Panner feeding a Rotator), a nested rotator, or a `Time` pin that varies per pixel and so compiles to `sincos` in the shader. Those keep a proven UV origin but apply no transform.

`rtx.d3d9.ue3LogUvAffineDetail` reports a resolved rotator with `exact=1 psResolved=1 applied=1`, its `ps=` and `final=` values as `(a,b,c,d,tx,ty)`, and the matrix registers named in the `ctab:` list.

## Bump offset and the camera vector

UE3's `MaterialExpressionBumpOffset` shifts its `Coordinate` input by `CameraVector.xy * (HeightRatio * Height - ReferencePlane * HeightRatio)`. The camera vector is the base pass's tangent-space `CameraVector_FogA` interpolant (`TEXCOORD6`), normalised in `CalcMaterialParameters`, and the height is usually a texture read, so the shift varies per pixel and with the view. A texture transform cannot hold the shift, but the coordinate under it still needs its own. Banner flags that sample their ad through a bump offset of `(u, 1 - v)`, for example, render it upside down through the raw `(u, v)`.

The UV tracer reads the camera vector as seen face-on, as the [composite bake](#what-the-bake-renders) renders a surface. Face-on it is `(0, 0, |v|)`, so the shift is exactly 0 whatever the height, and the sampler resolves to its `Coordinate` input's transform. For the flags, `rtx.d3d9.ue3LogUvAffineDetail` reports `V:[uv*-1+1]` and `final=(1,0,0,-1,0,1)`. The camera vector's length and the fog in its w lane are not known face-on, so a shift along its z keeps the coordinate's origin but applies no transform. The camera vector is a direction rather than a texture coordinate, so a lookup by it, as a cube map reflection is, resolves as `originValid=0`.

## Streaming-stable texture hashes

UE3's texture streamer creates a new D3D9 texture object whenever a texture's resident mip count changes. A hash of the top mip therefore differs for every streamed variant of one texture, and everything keyed on texture hashes - replacements, categories, tags and material identity - stops matching while a lower-mip variant is bound.

`rtx.d3d9.ue3StreamingStableTextureHashing` hashes the mip tail instead: the mips at or below 64 texels on their longer side. Every variant holds the tail, because `GMinTextureResidentMipCount` keeps the last seven mips resident. The top tail mip is the same in every variant, but the mips below it need not be. A reduced variant of a texture with 8-bit channels carries mips the game derives from its top tail mip with a 2x2 box filter that rounds down, while the resident texture carries its cooked mips, which can be filtered differently. A window's `L8` texture differs that way, so hashing its tail as it is would give the window's material one identity while the texture streams in and another once it is resident. The tail of a texture with 8-bit channels is therefore hashed as its top tail mip and the mips the game's filter derives from it, in the layout of its mip buffers, and every variant hashes alike. Other formats' tails are hashed as they are. The format and the reduced aspect ratio are folded in to keep unrelated textures with equal tails apart. Unmipped textures, render targets and textures whose tail buffers are missing keep the top-mip hash.

`rtx.d3d9.ue3LogTextureHashProvenance` logs each texture's descriptor, image and mip 0 hashes and which path produced the image hash, `derivedTail` for a texture with 8-bit channels. Textures at or below the tail size, and cube maps, have pitfalls of their own, covered under [Material identity and replacement anchor stability](#material-identity-and-replacement-anchor-stability). The unit test `tests/rtx/unit/test_ue3_texture_tail.cpp` covers the game's filter and the derived tail's hash, including that a cooked tail the filter reproduces hashes as its mip buffers do.

## Material identity and replacement anchor stability

With `rtx.d3d9.ue3EngineMode`, a material's identity hash (the `mat_*` anchor that captures, texture tags, and asset replacements key off) is a chain: pixel shader identity → material texture set (image hash of every CTAB `Texture2D_*`/`TextureCube_*` sampler) → material constants (`UniformVector_*`). Every tier is a pure function of the draw *and of the shader*, decided before the first draw is hashed and never revised, so a material's hash is reproducible from the first frame of any session with no learned state behind it.

Getting there means each of the inputs UE3 offers that is not itself reproducible has to be recognised and left out:

- **Frame-varying constants** (panners, rotators, flipbook/sub-UV frames, time-driven fades, distance blends). UE3 re-evaluates every material uniform expression on the CPU per draw and writes the result into the same registers that carry authored `VectorParameterValues`, so at the D3D9 level an animation and a tint are the same kind of value. What separates them is where the value *goes*: a texture transform reaches a sampler's coordinate, a tint reaches the output colour. `rtx.d3d9.ue3MicVolatileConstantDetection` (on by default) takes the transitive set of constant registers a sampler's coordinate depends on and drops those from the constants tier, keeping everything else. `rtx.d3d9.ue3LogMaterialInstanceHash` reports the split per shader as `volatileRegs=[...]` and `uniforms kept=[...] excludedAsVolatile=[...]`.

  It has to be the dependency set rather than only the registers the affine resolver names, which are just the ones a *resolved* transform reads. A coordinate driven through math the resolver cannot express - a Rotator row that is a product of two draw-time constants, a matrix multiply, any chain through temporaries - would otherwise keep its registers in the identity and animate it. See [Rotators and UV matrices](#rotators-and-uv-matrices) for what the resolver does express. The colour-term analysis behind [Identity](#identity) closes what that scan still misses: a vector whose value only ever reaches a texture coordinate, or no output at all, is dropped whatever shape the math takes.

  The dependency set is tracked per register *lane*, by the same colour-term analysis, and it has to be: fxc packs unrelated scalars into the spare lanes of live registers, so a register-granular set counts a material tint that happens to share a register with coordinate math as driving that coordinate, and how much coordinate math there is to share with differs per compile (the bicubic lightmap filter is dozens of instructions of it). Dependent reads count (a value fetched through a coordinate moves with whatever moved the coordinate), as do the implicit rows of a matrix instruction; `def` literals do not, being part of the bytecode.

  The tracking follows only the operands an opcode actually reads, and reports none where the layout is not certain, so it errs towards leaving a register in identity. That direction matters: an identity that still churns says so through `[RTX-MicChurn]`, whereas one built from a stale operand would merge two anchors silently.

  Nothing about the material's appearance changes: the UV path reads those same registers live and still resolves the transform per draw. Only the identity declines to include them.

  The cost is that two materials separated *only* by such a register share one anchor. Neither had a reproducible identity to anchor beforehand, so little is lost, but note that a static UV tiling parameter is not a discriminator: a material whose only distinguishing feature is its tiling shares its sibling's `mat_<hash>`.

- **Render targets bound as material samplers** (scene captures, reflection buffers). An RT's image hash embeds a creation counter and changes every respawn, checkpoint, or level load. RTs are excluded from identity by default (`rtx.d3d9.ue3MicExcludeRenderTargetsFromIdentity`).

- **Session-composited textures** (engine-generated textures reuploaded with different contents every session). Their content hash is session-unique, so any identity containing them cannot be anchored from a capture. Tag the texture's descriptor hash (stable across recreations; shown as `desc:0x...` in the `rtx.d3d9.ue3LogMaterialInstanceHash` breakdown and `[RTX-MicDrift]` sampler diffs) in `rtx.d3d9.ue3MicIdentityExcludedTextureDescHashes`, then re-anchor the material once. The sampler is then identified by that descriptor hash rather than dropped from the texture set: a texture whose contents are not reproducible still has a reproducible shape, and dropping it would be self-defeating on a material whose only sampler it is, since an empty texture set falls back to the primary colour texture's image hash - the value being excluded. Note that identically shaped textures share a descriptor, so the exclusion covers all of them and materials distinguished only by which of those they bind will merge.

  Alternatively, anchor the override at the raw texture hash (`mat_<textureHash>`): replacement lookup runs tiers material → textureSet+shader → texture, so a texture-tier anchor catches every material variant that selects that image as its albedo, while more specific anchors still win where present.

- **Mipped textures at or below the streaming-stable tail size**, where the whole chain is the tail. Identity is latched while mip 0 is being flushed, so a smaller mip the game has not written yet is an allocated buffer holding recycled memory, and that becomes permanent identity - visible as an image hash that changes on every level load while the descriptor hash stays put. A texture with 8-bit channels is immune, its smaller mips being derived from mip 0 for the hash. Use `rtx.d3d9.ue3MicIdentityExcludedTextureDescHashes` on the affected descriptor; `rtx.d3d9.ue3LogTextureHashProvenance` reports the mip 0 hash separately from the full-chain one, which is what distinguishes this from a texture whose contents genuinely differ. The exclusion covers that descriptor alone. A texture that streams in past the tail size has another descriptor once it is larger, so its material takes one identity while the texture is small and another after it streams in.

  Identifying such a texture by its top mip alone looks like the obvious fix and is not one. That size is also the state every larger texture passes through while streaming in, because UE3's minimum resident mip count lands there, and the whole point of the tail scheme is that the reduced variant hashes equal to the fully resident one. Break that equality and a replacement cannot bind until streaming finishes, which presents as an asset appearing unenhanced for a moment on every level load.

- **Cube maps assembled face by face.** A cube map's hash is latched the first time it is set up for RTX and never recomputed, so hashing whichever faces happened to have CPU data at that moment makes the value depend on upload order - identifying a material one session and nothing the next. All six faces must be present before an identity is latched; waiting costs at most a rebind, since a face without data cannot be sampled yet. For a fully resident cube map the value is unchanged, so nothing anchored on one needs re-anchoring.

  The streaming-stable mip tail deliberately does not extend to cube maps. UE3's texture streamer iterates `UTexture2D` only and a cube map's faces skip `UpdateResource`, so a cube map never appears as a series of mip-count variants the way a 2D texture does - the tail would buy no stability while re-minting the identity of every material binding one.

### What the runtime cannot recognise, and how it tells you

A frame-varying expression that reaches the *output colour* rather than a coordinate - a time-driven fade or a pulsing tint - is genuinely indistinguishable from an authored `VectorParameterValue` in the bytecode, and no rule over dataflow separates them. Such a family still mints more than one identity.

`rtx.d3d9.ue3ReportMicIdentityChurn` (on by default, and free until a family actually churns) warns once per family, naming the registers whose values moved and printing the config line that pins it:

```
[RTX-MicChurn] Material family textureSetShader=0x... (ps=0x... seed=0x... tex=0x...) has minted 16 identities from its constants tier, so a register is very likely animating:
    c12 (UniformVector_3): (1,1,1,1) -> (1,1,1,0.42)
  Every material hash it mints is unanchorable. Pin it with:
    rtx.d3d9.ue3MicConstantIdentityExcludedMaterials = 0x...
```

It reports on a count rather than on the first disagreement, because a *second* identity on one texture set is also what a colour variant looks like the first time its sibling is drawn. Colour variant sets are small, while an animating register passes any bound within a second, so a threshold well clear of a variant set's size keeps the report to the families that actually cannot be anchored.

Identity is never altered as a consequence of the report. An exclusion that takes effect part-way through a session is the exact failure this design exists to remove - it splits the material's anchors either side of an unpredictable moment - so the fix belongs in a config the next session starts from. `rtx.d3d9.ue3MicConstantIdentityExcludedMaterials` is keyed on `textureSetShaderHash`, which is both the second replacement lookup tier and one material family, so the same value that pins the exclusion can anchor the override. Reach for `rtx.d3d9.ue3MicConstantIdentityExcludedShaders` only when every material on a shader is frame-varying: it is keyed on the shader, and one UE3 base-pass shader commonly serves dozens of families, so excluding it strips the constants tier from all of them and merges anchors that differ only by tint.

### Re-anchoring after an identity change

Any change to what feeds identity re-mints the affected material hashes, and `mat_<hash>` prims authored against the old ones stop matching. There is nothing to alias them to: for a material that was animating there were many old hashes, one per frame, which is why its anchor was unreliable to begin with, and where the change is to the texture set the old value was a function of data that is no longer reproduced at all.

So re-anchoring reads the new value rather than mapping the old one. `rtx.d3d9.ue3LogMaterialInstanceHash` prints one breakdown per material, and its `textures=[...]` field identifies which material is which by the images its samplers bind - match on the albedo texture and take the `materialHash`. A fresh capture works too, and is the better option when many materials moved at once. Two outcomes need a decision rather than a rewrite: two old anchors whose materials now share one identity (typically materials that differed only by an input the analysis now drops), and one old anchor whose material now splits into several (an input it now keeps differs between them), where the override belongs on each.

### Options

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3MicVolatileConstantDetection` | True | Leave frame-varying constant registers out of identity |
| `rtx.d3d9.ue3MicExcludeRenderTargetsFromIdentity` | True | Leave render targets out of the texture set |
| `rtx.d3d9.ue3MicIdentityExcludedTextureDescHashes` | | Texture descriptors identified by their shape rather than their contents |
| `rtx.d3d9.ue3MicConstantIdentityExcludedMaterials` | | Material families (`textureSetShaderHash`) whose constants tier is dropped |
| `rtx.d3d9.ue3MicConstantIdentityExcludedShaders` | | Pixel shaders whose constants tier is dropped for every material |
| `rtx.d3d9.ue3ReportMicIdentityChurn` | True | Warn once per family that keeps minting identities |
| `rtx.d3d9.ue3LogMaterialInstanceHash` | False | Log each material's identity breakdown |
| `rtx.d3d9.ue3LogTextureHashProvenance` | False | Log how each texture's image hash was derived |

## Replacement anchor diagnostics

When an authored enhancement does not appear (or appears intermittently), enable `rtx.logReplacementResolution = True` for one session and reproduce briefly. The log names the failing material and the drifting identity tier directly:

- `[RTX-ReplacementResolve]`: how each material/mesh resolved against the mod's anchors (which lookup tier matched, or `NO MATCH`), plus a per-mod anchor dump at load.
- `[RTX-ReplacementFlap]`: a material family that previously matched stopped matching (or vice versa) mid-session, with old/new hashes for every tier.
- `[RTX-MicDrift]`: a material family minted a new identity, attributed to the tier that moved: per-sampler image hash diffs (with `desc:0x...` and RT flags) or changed constant registers with old/new values. This is the full-detail form of `[RTX-MicChurn]`, which is on by default and covers the constants tier only.
- `[RTX-MicRtPoisoning]`: a material identity still embeds a render-target image hash (only possible with RT exclusion disabled).
- `[RTX-MeshAnchorDrift]`: a mesh replacement key moved, attributed to its geometry part (unstable vertex data, e.g. CPU-morphed skinned meshes) vs its material part (mesh keys are `geometryHash XOR materialHash`).

`rtx.replacementDebugHashes` tracks specific hashes in detail (matched against texture, material, textureSet+shader, geometry, and mesh-key hashes) without the full-scene log volume. Toggling enhanced assets on/off in the UI intentionally shows up as synchronised matched/`NO MATCH` flaps with unchanged hashes.

## Direct sun through wrapping-mesh windows

UE3 interiors are often a one-sided exterior static-mesh shell around BSP rooms with window openings. Rasterisation, primary rays, and GI already cull the shell's inward backfaces, so you see sky. Shadow/NEE visibility rays do not (`rtx.enableCullingInSecondaryRays` is off), so the same shell blocks the sun.

The Triangle Culling (Override Secondary Rays) option could mitigate this, but that also globally culls backfaces on every opaque mesh and weakens prop, foliage and character shadows. Instead, tag the wrapping shell as **Cull Backfaces in Shadows** (`rtx.cullBackfacesInShadowTextures` / `rtx.cullBackfacesInShadowGeometries`; geometry hashes when materials are shared).

Optionally enable `rtx.d3d9.ue3AutoCullEnclosingMeshShadowBackfaces` to flag one-sided opaque meshes whose object AABB contains the camera and whose world-space extents fall between `rtx.d3d9.ue3AutoCullEnclosingMeshMinExtentMeters` (2 m) and `rtx.d3d9.ue3AutoCullEnclosingMeshMaxExtentMeters` (150 m). Tagging is more precise if auto misses a hangar or flags the wrong mesh. Do not tag thin floors or whole-level BSP, or rooms below can leak sun.

While any surface is tagged, shadow and NEE visibility rays use closest-hit traversal instead of stopping at the first hit, which costs a little GPU time.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.cullBackfacesInShadowTextures` / `rtx.cullBackfacesInShadowGeometries` | | Shells whose backfaces shadow and NEE rays ignore |
| `rtx.d3d9.ue3AutoCullEnclosingMeshShadowBackfaces` | False | Flag one-sided opaque meshes that enclose the camera automatically |
| `rtx.d3d9.ue3AutoCullEnclosingMeshMinExtentMeters` / `...MaxExtentMeters` | 2 / 150 | World-space extents an enclosing mesh must fall between |

## Game executable patches

Several Mirror's Edge behaviours that matter to Remix are decided inside the game process, where the runtime does not run: under the bridge it is hosted by `.trex\NvRemixBridge.exe`, and the only Remix code in `MirrorsEdge.exe` is the bridge client (`d3d9.dll`). The client therefore patches the executable's code in memory, at the runtime's request. Nothing on disk changes.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3DisableFrustumCulling` | False (True in the Mirror's Edge profile) | The renderer stops culling primitives outside the view frustum, so off-screen geometry stays in the ray traced scene |
| `rtx.d3d9.ue3FrustumBypassMaxDistanceMeters` | 0 (no limit) | Off-screen primitives are kept only within this distance of the camera |
| `rtx.d3d9.ue3FrustumBypassMinRadiusMeters` | 0 (off) | With a max distance, off-screen primitives with at least this bounding radius are kept at any distance |
| `rtx.d3d9.ue3ShowThirdPersonModel` | False (True in the Mirror's Edge profile) | The third-person body and weapon (`Mesh3p`) also draw in first person, as player-model geometry |
| `rtx.d3d9.ue3DisableOcclusionQueries` | False (True in the Mirror's Edge profile) | No hardware occlusion queries, as with `toggleocclusion` |
| `rtx.d3d9.ue3DisableSceneCaptures` | False (True in the Mirror's Edge profile) | No scene capture updates, as with `show scenecapture` |
| `rtx.d3d9.ue3DisableDynamicShadows` | False (True in the Mirror's Edge profile) | No dynamic shadow depths or projections, as with `show dynamicshadows` |
| `rtx.d3d9.ue3DisableDynamicLighting` | False (True in the Mirror's Edge profile) | No per-light passes, modulated shadows or lighting-only post process effects, as with `viewmode unlit` |
| `rtx.d3d9.ue3DisableVelocityPass` | False (True in the Mirror's Edge profile) | No velocity pass, as with `MotionBlur=False` |
| `rtx.d3d9.ue3DisableDistortion` | False (True in the Mirror's Edge profile) | No distortion pass, as with `Distortion=False` |

Check each patch's status under **Rendering > Mirror's Edge Game Patches**. Remix requests patches only for `MirrorsEdge.exe` with UE3 mode and ray tracing enabled. Turning off ray tracing reverts the patches.

### Request and status

`D3D9Rtx::EndFrame` sends the wanted patches to the bridge client as a `GamePatchBits` mask, with the frustum bypass limits packed into the message's `lParam`, whenever either changes (see `src/util/util_game_patches.h`). It uses the window-message channel that also carries `UWM_REMIX_UIACTIVE_MSG`. The client handles the request on the game's window thread: on the first one it locates every patch's sites, then it applies or reverts each patch to match the mask and answers with which patches are active and which it could not find. An answer sent before the channel's handshake completes is lost, so the runtime repeats its request every 2 seconds until the first answer arrives. The client logs the sites it finds and every change it makes to `bridge32.log`, prefixed `[GamePatch]`.

The sites are found by code signature, which matches the GOG, Steam, retail and DLC executables. The EA app executable is encrypted on disk, so its signatures are unverified; the client only scans it after it has decrypted. A patch with several sites is only used when all of them are found. Every change to code a thread can reach is one or two bytes within an instruction, written by a single interlocked store, so a thread executing it fetches either the old instruction or the new one and never a mix. That is what lets the patches toggle while the rendering thread is drawing. The one longer write is covered under [Range-limited bypass](#range-limited-bypass).

### Frustum culling

`FSceneRenderer::InitViews` tests every primitive with `View.ViewFrustum.IntersectSphere(Bounds.Origin, Bounds.SphereRadius)` and skips one that fails, before occlusion and view relevance are considered. The patch turns that skip, a `jz rel32`, into a short jump over its own operand, so every primitive carries on as if it had passed.

Primitives are still culled by distance (`CullDistance`, cull distance volumes). Occlusion culling is covered by `rtx.d3d9.ue3DisableOcclusionQueries` (see [Raster-only passes](#raster-only-passes)) and `rtx.d3d9.conservativeOcclusionQueries`. While the patch is active the Remix free camera sees the whole level, not just what the game's camera can.

### Range-limited bypass

Every primitive the bypass lets through costs CPU time in UE3's render thread, over the bridge and in the runtime. `rtx.d3d9.ue3FrustumBypassMaxDistanceMeters` trades some of that back: a primitive outside the view frustum is then kept only within that distance of the camera, or when its bounding sphere's radius is at least `rtx.d3d9.ue3FrustumBypassMinRadiusMeters`, which keeps the large buildings that fill distant reflections and cast long shadows. Primitives inside the frustum are unaffected. Distances are compared with InitViews' own `DistanceSquared`, so like the game's cull distances they scale with the field of view. Off-screen geometry the limits drop is gone from the ray traced scene unless `rtx.antiCulling.object.enable` retains it from when it was last seen.

With a limit set, the jz points at a small stub generated in its own page instead of becoming a short jump. The jz is only taken for a primitive outside the frustum, and the stub sends it on to the visible path or the cull path by comparing the primitive's `Bounds.SphereRadius` and `DistanceSquared` with the two thresholds. The InitViews stack slots it reads them from are taken from the code around the test rather than assumed. Changing a limit is an interlocked store to its threshold, so no code is rewritten.

Switching between the stock jz, the short jump and the stub-bound jz means rewriting the jz's 4-byte operand, which no single store can do atomically at its alignment. Every switch therefore passes through the short jump: the operand is only rewritten while the short jump keeps every thread off it, with `FlushProcessWriteBuffers` before and after, and only then is the jz restored. If the stack slots cannot be found, the limit reports as not found and the unlimited bypass still works.

### Third-person model

In first person `TdPawn.SetFirstPerson` and `TdWeapon.SetFirstPerson` set `Mesh3p`'s `bOwnerNoSeeWithShadow`, a DICE addition to `PrimitiveComponent` that both `Mesh3p` archetypes also default to true. Rather than hiding the component from its owner's views, which would also drop its shadow, four of the renderer's draw loops check the flag: they skip a primitive whose component has it set when the view's `ViewActor` is among its scene proxy's `Owners`. The proxy's own copy of the flag only decides whether `Owners` is collected, and the shadow passes draw the primitive regardless.

The patch zeroes the mask of each loop's `test byte ptr [reg+0xFC], 0x10`, so the test fails and the loop draws the primitive without looking for its owner. The flags stay as the game sets them, and only whether the renderer honours them changes, so the patch takes effect on the next frame either way. The body still needs the player-model tagging described in the README to stay out of the camera's view while it casts shadows and appears in reflections.

### Raster-only passes

The runtime drops the draws of several UE3 passes as soon as they arrive (see `D3D9Rtx::classifyUe3Pass`), but the game still issues each one, the bridge still carries it, and the runtime still processes it far enough to classify it. The frustum bypass multiplies them, because each pass covers everything the bypass lets through: a scene capture renders the whole level again, every off-screen primitive is occlusion tested, and off-screen shadow casters and movers add shadow and velocity draws. Each of these patches skips one pass at its source, through a branch the game already has, with the same render-side effect as a console command, so none of them depends on how the game was launched.

- Occlusion queries (`toggleocclusion`): `GIgnoreAllOcclusionQueries` is read from both InitViews variants' tests of it and confirmed as the flag the `TOGGLEOCCLUSION` command toggles. Its three branches, two in InitViews and the one that sets `Render`'s `bIsOcclusionTesting`, become unconditional, so no queries are issued, and neither is the depth prepass UE3 only draws for occlusion testing (with `DirectionalLightmaps`). Remix answers queries as unoccluded while ray tracing anyway, so the patch changes what is drawn, not what is culled.
- Scene captures (`show scenecapture`): the `SHOW_SceneCaptureUpdates` test before `RenderSceneCaptures` in the render thread's view family entry.
- Dynamic shadows (`show dynamicshadows`): the `bAllowDynamicShadows` tests before `InitDynamicShadows` at the end of InitViews and before `RenderModulatedShadows`. Without the first no projected shadows exist, so no shadow depth or projection pass runs.
- Dynamic lighting (the light-pass half of `viewmode unlit`): `Render`'s `SHOW_Lighting` block, which holds `RenderLights`, the modulated shadows and the lighting-only post process effects. Its `jz rel32` becomes a `nop` and an unconditional `jmp` with the same operand and target. Base pass shaders keep their lit permutations; only `viewmode unlit` itself changes those.
- Velocity pass (`MotionBlur=False`): the `bAllowMotionBlur` test before `RenderVelocities`.
- Distortion (`Distortion=False`): the `bAllowDistortion` test at the start of `RenderDistortion`, the only rendering code that reads the flag. The runtime drops only this pass's fullscreen apply draw as it arrives. The accumulate pass draws every mesh that has a distortion material a second time, with that material's `DistortAccumulate` pixel shader, and those draws classify as material draws, so each would add an extra copy of its mesh to the ray traced scene. The copy's material hash differs from that of the mesh's translucency draw, which is the hash replacements authored with distortion off are anchored to.

## First person and the player model

Games draw the player twice: a view model for the first-person camera (arms and the held weapon) and a third-person body that casts the player's shadow and appears in reflections. In first person the body stays off primary rays; once the camera leaves the player it moves onto them. One decision per frame makes that switch, read by the ray tracing constants, view-model instance creation, held-equipment detection and the UE3 foreground draws.

Three rules can make it automatically. Frames with no ViewModel camera, such as cutscenes and flyovers that draw no view model, count as external, except where the absence is Remix's own doing: on external cameras UE3 foreground draws are rendered as world geometry, which itself removes the ViewModel camera. A camera farther from the player than a set distance counts too, which catches cameras that detach while the game still draws the first-person overlay. The player position is the nearest tagged player-model instance, so check the distance the game actually reports first: where the pawn is parked away from the camera during scripted sequences, or extra copies of the player mesh share its tags, the distance leaves the first-person range during ordinary play and any threshold inside that spread flickers the body in and out. Entering the external state can wait for several frames of agreement, so a camera cut that costs one frame of overlay geometry does not flip the body into view; leaving it is immediate.

A body far from the first-person camera is not the player's own shadow caster. Scripted sequences move the pawn to where it needs to be and fly the camera in separately, and a game modified to always draw its third-person mesh leaves that copy standing in the scene, casting a shadow nobody is there to cast. Such instances can be dropped entirely until the camera reaches them.

**Leave weapon meshes untagged** when `rtx.playerModel.autoDetectHeldEquipment` is enabled. Remix pairs the weapon in the hands with the copy on the third-person body. In first person the body's copy casts shadows and appears in reflections. If several world copies match a view-model section, Remix chooses the nearest one within `rtx.playerModel.heldEquipmentMaxDistance`. This leaves other copies, such as dropped weapons, visible.

In Mirror's Edge the weapon follows the hands between Foreground and Intermediate. The body can keep its own copy in Foreground even when the hands disappear during scoped zoom or in `FreeFlightCamera`. A weapon alone therefore cannot establish a view-model camera. When both copies draw in Intermediate, Remix continues pairing a previously held weapon only if it finds two nearby copies.

A camera cut can reverse the draw order or put both copies in Foreground. `InstanceManager::detectHeldEquipmentInstances` tracks the first-person grip relative to the camera. While the hands are hidden it records the body's weapon in world space so it can recognise that copy on return. One position per original mesh section and replacement prim survives the cut, even if Remix rebuilds every instance.

A character mesh draws each of its sections separately, and sections are often alike across characters. They share materials such as eyes, and even identical geometry such as eyeballs, so a tag on one character's section can match another character's too. Tags are therefore settled per mesh, which the runtime tells apart by the static index buffer that all sections of a UE3 mesh LOD draw from. A mesh with most of the sections it draws tagged is the player's, and its untagged sections are player model too. On any other mesh, a tagged section whose geometry or material is also on the player's mesh stays world geometry, as the tag was meant for the player's copy. Tagging most of the player's mesh is therefore enough, and a section or material it shares with other characters can be tagged without hiding theirs. Each frame applies the decisions made from the frame before, and a mesh keeps its decision through frames that do not draw it. A mesh that has just appeared is only decided after its second frame, since its first can miss sections drawn ahead of its first tagged one. Foreground sections skip this vote. Their depth group and the held-equipment pairing determine how they render. The runtime logs each mesh it finds to be the player's, and once each section whose category it changes, with the prefix `[RTX-PlayerModel]`.

UE3 CPU-skins some skeletal meshes, the first person arms among them, into a pair of dedicated dynamic vertex buffers that it alternates between every frame. Draws that change from frame to frame are matched to last frame's instances by proximity, and only against instances from the same source buffer, so these meshes give their index buffer as that source instead, since it stays the same. A dedicated buffer is told from a ring pool's shared one by the draw reading it from the start, with an index buffer that is static or that the draw mostly covers. Without this, the arms would be recreated every frame without a previous-frame transform, and motion blur would smear them like static world geometry.

Games hide the view model during scoped zoom through raster tricks that ray tracing ignores, such as pushing the near plane past it. The field of view is the more robust signal, since it holds however the game or a mod manages its clipping planes, but cinematics narrow it too. A threshold between the zoomed field of view and the narrowest one the game's scripted sequences use hides the view model only while zoomed.

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.playerModel.enableInPrimarySpace` | False | Always show the player model on primary rays, and hide the view model |
| `rtx.playerModel.autoEnableInPrimarySpaceWhenNoViewModel` | False | Show it in frames with no ViewModel camera |
| `rtx.playerModel.autoEnableInPrimarySpaceBodyDistance` | 0 | Show it while the camera is farther than this from the player; 0 disables |
| `rtx.playerModel.autoEnableInPrimarySpaceDelayFrames` | 0 | Frames the automatic rules must agree before the body appears |
| `rtx.playerModel.firstPersonMaxDistance` | 0 | In first person, drop player-model instances farther than this; 0 disables |
| `rtx.playerModel.enablePrimaryShadows` | True | Allow the hidden body to cast shadows on surfaces visible to the camera |
| `rtx.playerModel.shadowContactFadeMeters` | 0 | Fade the hidden body's shadow over this distance along the shadow ray in meters |
| `rtx.playerModel.viewModelContactShadows` | False | Blend first-person ground contact into the third-person shadow across the fade distance |
| `rtx.playerModel.autoDetectHeldEquipment` | True | Pair held weapons with their third-person copies for shadows and reflections |
| `rtx.playerModel.heldEquipmentMaxDistance` | 200 | Maximum camera distance for matching world copies, in world units |
| `rtx.playerModel.autoDetectMeshSections` | True | In UE3 mode, treat the untagged sections of a mostly tagged mesh as player model and ignore its tags on other meshes |
| `rtx.viewModel.hideBelowFovDegrees` | 0 | Hide the view model below this vertical FOV; 0 disables |
| `rtx.viewModel.maxNearPlane` | 0 | Hide the view model while the near plane exceeds this; unreliable when mods rewrite the near plane |
| `rtx.d3d9.ue3ForegroundDpgIsViewModel` | True | Use UE3 foreground draws to identify the view model and pair held equipment |
| `rtx.viewModel.ue3ForegroundRangeMeters` | 0 | Give solid foreground draws priority within this distance of the camera in meters |

### Depth priority and contact shadows

Mirror's Edge changes depth priority independently for the upper body, including the weapon, and the legs. Walking usually puts the upper body in Foreground and the legs in Intermediate. A coil brings the legs into Foreground. A ledge grab can switch the arms to Intermediate partway through the move. **Keep both halves tagged as first-person geometry** so Remix can identify them even when the entire body draws in Intermediate.

The Mirror's Edge profile enables three settings that default to off in other games.

- **View Model → Foreground Range** is 2.5 m. Opaque Foreground sections within this range draw over the world and Intermediate sections. Intermediate keeps world depth. Set the range to zero to restore ordinary depth testing. This requires view models and UE3 foreground detection.
- **Player Model → Shadow Contact Fade** is 0.08 m. The hidden body's shadow reaches full strength at this distance along the shadow ray. A longer fade softens intersections with walls but also weakens foot contact. Set the distance to zero to disable both the fade and first-person contact shadows.
- **Player Model → View Model Contact Shadows** adds short direct shadows from the visible mesh on nearby ground. It requires Primary Shadows, a nonzero fade distance and both player meshes. Turn it off to use only the third-person shadow.

Foreground priority and first-person contact shadows stay off for a hidden view model, an external camera, the free camera or a scene with active ray portals. The fade applies only to opaque surfaces on the hidden body. It leaves reflections intact.

### Foreground lighting

The game draws Intermediate against the world's depth buffer. A full viewport depth clear on that same image starts Foreground. Clears of another full-sized image, such as the first-person self-shadow target, do not count. Remix tracks each section every frame. If a section draws in both groups, Foreground wins for that frame.

In scenes without portals, solid Foreground instances also carry the virtual view model mask. When a camera ray hits something within range, Remix uses that mask to find the nearest solid Foreground hit. A nearer view model cutout resolves normally. If the ray continues, the range and lighting distances still start at the camera.

If a wall or floor hides the limb, Remix places the origin for indirect rays just in front of the obstruction. An intervening pane of glass or Intermediate limb prompts a second check for a solid surface behind it. The original triangle still supplies the material, normals, depth, motion and raw world position.

Direct shading and RTXDI recover the point on the limb from the original hit distance. This keeps the direction, falloff and highlights of a nearby lamp tied to the limb. A shadow ray can start just outside the wall where the path from the limb to the light exits it. Remix accepts that exit only if the segment from the camera-side origin is clear. A front-facing hit, a blocked segment or a missing exit keeps the camera-side origin. At grazing angles the correction fades out between two and three times the distance from that origin to the limb.

ReSTIR GI uses the camera-side origin for indirect light. Temporal reuse follows the limb's motion because the history buffer stores limb depth. Bounced light and shadow edges can still shift during deep intersections, especially near corners and bright surfaces.

Visibility rays count the deepest crossing of the hidden body once. Near the ground, the first-person contribution decreases as the third-person shadow takes over. The two contributions share one shadow, so overlapping poses cannot darken the ground twice. The poses can still differ. Other blockers retain their own shadows.

### Checking depth priority and lighting

- Equip a weapon and cycle `FreeFlightCamera`. Check that the body holds the weapon in free flight and a single weapon lines up with the hands on return. Repeat while looking down and when moving into Intermediate.
- Zoom the Barrett in and out after a camera cut. Check that the rifle stays out of the scope view and returns to the same grip. Pause on a held pose to check that the weapon stays visible.
- Compare walking, coiling and grabbing a ledge with Foreground Range enabled and set to zero. Only the sections in Foreground should change occlusion. Check the log for the scene depth boundary and the `[RTX-PlayerModel]` foreground message.
- Freeze a foreground pose under a sphere light and disable secondary bounces. Increase `rtx.viewModel.scale` until the limb crosses the floor. Scale the lamp's radius and offset from the camera by the same factor, keeping its radiance fixed and the lamp above the floor. The lit area should retain its brightness. Moving the lamp below the floor should block its light. Repeat with `rtx.useRTXDI` off.
- Place a stationary character between the sun and the foot. Hold exposure, sun direction and camera fixed while varying the scale. Compare the shadow edge on the shoe with a second run that hides the floor and keeps the character visible.

## Per-map settings

In Mirror's Edge, while a map is loaded, the runtime applies that map's settings file over `rtx.conf`, so any setting the game can change at runtime can differ per map, such as the Physical Atmosphere sun's `rtx.atmosphere.sunElevation`, `sunRotation` and `sunIlluminance` (its colour in the default Manual coefficient mode).

| Option | Default | Effect |
| --- | --- | --- |
| `rtx.d3d9.ue3MapSettings` | True | Detects the loaded map and applies its settings file |
| `rtx.d3d9.ue3MapSettingsDirectory` | `rtx-remix/maps` | Folder of the settings files, relative to the game's working directory (`Binaries`) |

Remix polls the bridge for the map only in `MirrorsEdge.exe` with UE3 mode and **Apply Per-Map Settings** enabled. **Rendering > Mirror's Edge Map Settings** shows the detected map and its file.

### Map files

A map's file is named after its package in lowercase: `tdmainmenu.conf` for the main menu, `edge_p.conf` for the Prologue, etc. It holds ordinary `rtx.conf` lines:

```ini
rtx.atmosphere.sunElevation = 32
rtx.atmosphere.sunRotation = 145
rtx.atmosphere.sunIlluminance = 20, 18.5, 16
```

Cloud options work the same way. A map under a stratocumulus deck blowing in off the water would add:

```ini
rtx.clouds.genus = 4
rtx.clouds.windSpeed = 8
rtx.clouds.windDirection = 200
```

and a map with a nearly clear sky would set the shape itself, since a genus preset overrides the shape options it carries:

```ini
rtx.clouds.genus = 0
rtx.clouds.coverage = 0.15
rtx.clouds.cellSizeKm = 2
```

A change of genus or shape re-bakes the clouds' body field over the few frames after the load, behind the game's fade in, while the previous map's field keeps rendering; a change of coverage shows at once. `rtx.clouds.enable` and `rtx.clouds.quality` are user settings: the developer menu saves them to `user.conf` even while it edits a map's file, and `user.conf` overrides the map files.

Each file is an option layer at priority 1000: above `rtx.conf`, and below Remix Logic's default (10000), so a Logic graph can still override a map's settings in one area of it. `user.conf` and the graphics presets override map files as they do `rtx.conf`. Settings read only at startup cannot change per map, and an option flagged `NoReset` keeps a map's value after the map unloads. Lines setting `rtx.d3d9.ue3EngineMode` or the two options above are ignored with a warning, since a map file switching map settings off would unload itself and so switch them back on.

### Editing a map's settings

Turn on **Edit This Map's Settings** to send developer menu changes such as **Sky Tuning** to the current map's file. The banner names the file. **Save** creates it if needed. Graphics preferences still go to `user.conf`.

The toggle stays on across map loads. Remix reads each map's file when it loads and restores any unsaved edits for that map. Save your edits before exiting the game or changing **Settings Folder**. Both discard unsaved map edits.

The routing is `RtxOptionLayerTarget`'s two-argument constructor, which `ImGUI::showMainMenu` passes the map's layer while it is being edited.

### Detecting the map

The name is `UGameEngine::LastURL.Map`, which `UGameEngine::LoadMap` assigns once the new world has begun play. It is the persistent map, which streaming levels do not change, and the package `WorldInfo.GetMapName` takes its name from. Loading screens therefore keep the previous map, and the first frame or two after a load can still show its settings, behind the game's fade in.

The bridge client reads it on the game's window thread whenever the runtime asks, every 250 ms, over the window-message channel the [game executable patches](#game-executable-patches) use. It finds `GNames` and `GObjects` by code signature (verified against the GOG executable), then the `TdGameEngine` object that is not the class default object, and reads `LastURL.Map` only while `LastURL.Protocol` reads `unreal`, which guards the SDK offsets it relies on. A window message carries two 32-bit values, so the answer carries the name's hash, its length and a status, and the name follows in chunks when its hash differs from the query's. One query is in flight at a time, repeated after 2 seconds without an answer, which covers an answer lost before the channel's handshake as well as a game thread busy loading. The client logs to `bridge32.log` with the prefix `[GameMap]`, and the runtime logs each switch with `[UE3 Map]`.
