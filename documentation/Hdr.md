# HDR

HDR output on the NGX passthrough branch has two halves:

- **Runtime output** (`src/dxvk/rtx_render/rtx_hdr.*`, `src/util/util_hdr_display.*`) is generic. It decides whether a session is HDR, creates the HDR swap chain, and encodes the game's HDR intermediate for it. It also adapts the upscalers and frame generation.
- **Content** (`src/d3d9/d3d9_hdr.*`) is specific to Mirror's Edge. It makes the game render an HDR intermediate by replacing its post-processing pixel shaders with those of the RenoDX Mirror's Edge mod, and by rendering its 8-bit render targets in 16-bit float.

A game without content (anything but `MirrorsEdge.exe`, whose profile sets `rtx.hdr.mirrorsEdge.enable`) never runs any of it.

## Launch decision

`RtxHdr::decideLaunch` runs once, when the game creates its D3D9 device and before any back buffer exists, because the decision changes how the game's resources are created. The session runs the HDR pipeline when all of these hold:

- the game has content;
- `rtx.hdr.enable` is on;
- Windows has HDR on for the display the game's window is on;
- the Vulkan instance offers `VK_EXT_swapchain_colorspace`.

Otherwise the session is SDR and stays SDR, and the HDR tab says why. A session that starts in HDR follows the display afterwards:

- When Windows turns HDR off, or the user turns `rtx.hdr.enable` off, the swap chain goes back to SDR and the content shows the SDR picture (see "SDR fallback").
- When HDR comes back, so does the HDR swap chain.

A session that started in SDR doesn't switch to HDR, since its render targets and shaders are already the game's. The HDR tab asks for a restart instead.

## Display detection

`util_hdr_display` reads the display's HDR state from the system `dxgi.dll` and the display configuration API, whatever graphics API the game uses:

- `IDXGIOutput6::GetDesc1` gives the luminance range, the primaries, and whether Windows composes the display in HDR (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
- `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2` (Windows 11 24H2) or `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO` must agree that HDR is on. `DISPLAYCONFIG_SDR_WHITE_LEVEL` gives the Windows SDR content brightness, which the HDR tab shows for reference only.

The swap chain polls the state each present. A full query only runs when the DXGI factory reports that the display configuration changed, when the window moves to another monitor, or every few seconds.

## The HDR intermediate

The replacement shaders leave the game's frame in the back buffer as RenoDX's intermediate:

- BT.709 colour, encoded with gamma 2.2;
- 1.0 is UI white;
- the scene is scaled by game brightness over UI brightness, so the game's white lands at game brightness once the encode pass multiplies by UI brightness;
- highlights go above 1, up to the peak in the same units.

The game's UI draws over it unchanged, in the same encoding, which is how its menus and HUD end up at UI brightness. Everything downstream relies on this:

- the encode pass;
- the late upscaler path;
- frame generation's HUD-less input;
- the SDR picture DLSS-NR takes, and its restore.

## Content

### Shader replacement

`D3D9ShaderModuleSet::GetShaderModule` computes the CRC32 of each pixel shader the game creates. The CRC32 covers the whole bytecode, from the version token to the end token, the same range RenoDX hashes. When a replacement exists for that CRC32, the replacement's bytecode is compiled in place of the game's.

The shader object keeps the game's bytecode and its XXH3 hash, so these keep seeing the game's shader:

- `GetFunction`;
- the UE3 classification from the constant table;
- the `ScreenPositionScaleBias` patch;
- shader hashes in user configuration.

The module cache keys the replacement by its own bytecode.

Faithful Luma's shaders are recognized by the CRC32s RenoDX lists, for each of its releases. When one is created, the injected settings tell the replacements, and any model set to Auto switches to Faithful Luma's. They are recognized in SDR sessions too, so the developer menu reports them whatever the output.

`rtx.hdr.mirrorsEdge.logShaderHashes` logs the CRC32 and constant table of every pixel shader the game creates, with or without HDR. That is how new replacement targets are found. Whether or not it is on, an HDR session warns once about each pixel shader that has the gamma correction pass's constants but no replacement, since that shader writes the back buffer and scene captures as the game does.

### Render target upgrade

While the session is HDR, every default-pool A8R8G8B8 or X8R8G8B8 render target is created as `VK_FORMAT_R16G16B16A16_SFLOAT`. That includes the back buffer, which carries the finished HDR image even though UE3 makes it lockable for screenshots. These keep their format:

- other lockable render targets (`CreateRenderTarget` with `Lockable`), which games read back on the CPU;
- dynamic textures;
- shared textures.

The D3D9 format stays the game's. The X8 swizzle still reads alpha as 1. The float format has no sRGB variant, so sRGB reads and writes of these targets are linear, and the log warns once if the game uses either.

The D3D9 paths that move texels between an upgraded target and 8-bit data convert through an image of the D3D9 format:

- locks, whose buffer has the D3D9 format's layout;
- `UpdateSurface`, `UpdateTexture` and `GetRenderTargetData`;
- `GetFrontBufferData`;
- `StretchRect` between an upgraded and an 8-bit surface, which blits instead of copying.

### Injected settings

The replacement shaders read their settings from `float4 shader_injection[13] : register(c50)`, the `ShaderInjectData` block in RenoDX's `shared.h`. `UploadConstantSet` writes the block into the uploaded copy of the pixel shader constants while a replacement is bound. The game's own constant state is never changed. The block is rebuilt every present, and the constants are uploaded again when it changes or when a replacement is bound or unbound. One value, `render_to_texture`, describes the draw rather than the frame, so the device sets it as it uploads the block (see "Scene captures").

`d3d9_hdr_injection.h` builds the block. Only the calibration (`rtx.hdr.peakBrightness`, `gameBrightness` and `uiBrightness`) and the developer overrides vary. Every other value is fixed at the one that reproduces the shipped picture below display white:

| Setting | Value |
| --- | --- |
| Tone mapping | RenoDRT (Neutwo) at its neutral grade, scene grading at 100% |
| Look | Faithful Luma's: bright colours keep their hue and only light sources whiten |
| Auto exposure, bloom extraction | Faithful Luma |
| Vanilla look's saturation and hue clip | 100%, the shipped per-channel clip in full |
| Faithful Luma look's authored hue | 100%, as in Faithful Luma's shaders |
| Gamma correction | 2.2, the picture as the PC SDR displays the game was made for showed it |
| Vanilla grade and curves | full strength, no highlight saturation restore |
| Effects | bloom, speed lines, sky, world flares, sun glare and lens flare at 1, fake wide gamut, flare shaping and the added sun disc off |
| Movies | at game brightness, since movie white was game white in the original |

The in-game Brightness slider still sets the game's own gamma.

Two of these fix defects of the shipped shaders, so they apply whatever shaders are installed:

- **Auto exposure:** the shipped exposure step falls below one code of the 16-bit exposure store before the gap to the target closes, and the store rounds it away. The same place then settles 9 to 33% short of its target, depending on the direction it was approached from and on the frame rate. High frame rates, such as those of upscaling and frame generation, make it worse. Faithful Luma's model keeps the shipped meter, key, per-level clamps and speed caps, and always lands on the target.
- **Bloom extraction:** the shipped gate blooms the whole colour, at full strength, once any one channel passes 1 in pre-exposure scene units. The per-channel clip of SDR hid much of that, but HDR shows it as coloured halos and a hard threshold. Faithful Luma's model blooms only the luminance above display white, through a soft knee, in the light's own colour. In exchange, the haze in bright exteriors is thinner, and runner vision's red doesn't glow.

`rtx.hdr.mirrorsEdge.lookModel`, `exposureModel` and `bloomModel` override the three models for comparisons (0 Auto, 1 Vanilla, 2 Faithful Luma).

#### SDR fallback

While the swap chain is SDR in an HDR session, the block switches to the settings that reproduce an SDR launch, up to 16-bit float rounding:

- RenoDX's SDR tone mapping;
- no gamma correction;
- one white for the game and the UI;
- all three models on Auto.

#### SDR reference

`rtx.hdr.mirrorsEdge.sdrReference` shows the SDR picture inside the HDR output, at game brightness, with the same exposure and bloom models. Compared with the HDR picture, everything below display white should match, and only the highlights should differ.

### Scene captures

A scene capture, such as a planar reflection, renders the scene without post processing or exposure. The game's gamma correction pass then writes it into a texture that world materials sample. Those materials expect the shipped encoding and its clip at 1. Given the HDR intermediate instead, a reflection comes out brighter than what it reflects.

So while a replacement draws into anything other than a back buffer, the device sets `render_to_texture` in the uploaded block. The gamma correction replacement then writes what the game's shader writes, vanilla's or Faithful Luma's, without Faithful Luma's output dither. Only the back buffer gets the HDR intermediate. RenoDX doesn't track render targets and leaves the value at 0.

Clipping the capture at 1 also flattens the reflections of highlights, which HDR shows next to the highlights themselves. The clip can't simply be lifted, because the capture isn't exposed. The game's exposure aims at 0.25 over the metered brightness, so in bright exteriors it can fall to about 0.25, and the clip at 1 then falls up to two stops below the main view's white, on ordinary content. In dark interiors the clip falls on real highlights.

The capture's highlights are therefore judged with the main view's exposure. The device records the 1×1 exposure texture the tone mapper samples from s3, and binds it to s15 for a gamma correction draw into a float capture, with `render_to_texture` at 2. The draw samples s15 as a plain 2D texture, so s15 is left out of the fetch4, depth comparison and sampler type specialization for it. The game's own binding of s15 comes back with the next draw that samples it. Where the main view would show the captured scene at or below SDR white, the capture keeps the shipped value. Above it, the shipped value is multiplied by how many times brighter the HDR tone mapping shows that light than SDR's white. Each reflection then keeps the brightness it has relative to its source in SDR.

The gain is worked out from the source alone. The capture pass can't see how strongly the material reflects, and the gain follows the tone mapping's peak handling without the scene's colour grading. Captures in 8 or 16-bit fixed point can't hold the extended values and stay as shipped. `rtx.hdr.mirrorsEdge.hdrReflections` turns the extension off for comparison.

In daylight, exposure is low, so most of what a capture clips is light the main view shows below SDR white. That part of a reflection stays flat, as it is in SDR, and only light brighter than the main view's white is extended. `rtx.hdr.mirrorsEdge.showReflectionHighlights` paints float captures to show which is which: magenta where highlights are extended, brighter for more gain, and cyan where the capture clips light that stays as shipped. The log names each capture the first time it is written, with its target, its source and whether its highlights are extended.

### Shader sources

`src/d3d9/shaders/renodx` holds copies of RenoDX's shader library and the Mirror's Edge mod's `shared.h` and shaders, in RenoDX's layout so their relative includes resolve. `scripts-common/sync_renodx_shaders.py` copies them again from a RenoDX checkout. The build compiles each `<name>_0x<CRC32>.ps_3_0.hlsl` with `scripts-common/compile_d3d9_shaders.py`, the way RenoDX compiles them:

- the system's `d3dcompiler_47.dll`;
- `ps_3_0`, optimization level 3 and backwards compatibility;
- `__SHADER_TARGET_MAJOR=3` and `__SHADER_TARGET_MINOR=0`.

The script writes the bytecode into `d3d9_hdr_shaders.h`, keyed by the CRC32 in each file name.

## Encode pass

`RtxHdr::encode` replaces the swap chain blitter while the swap chain is HDR. It is a fullscreen pass in `shaders/rtx/pass/hdr` that matches RenoDX's `SwapChainPass` with the Mirror's Edge mod's configuration:

1. Sample the back buffer, with the same source and destination rectangles as the blitter.
2. Blend in the overlay (see below) in the intermediate's encoding.
3. Decode gamma 2.2, convert to BT.2020 and clip to its gamut, and multiply by UI brightness.
4. For scRGB, convert back to BT.709.
5. Scale the colour down so that no channel exceeds the peak, which keeps its hue.
6. Encode: scRGB divides by 80 nits. HDR10 applies PQ and a dither with a 12-bit amplitude on its 10-bit codes, the same dither RenoDX uses.

HDR10 is the default. It is the signal HDR displays receive, at half the bandwidth of scRGB, and it is the encoding Microsoft suggests for fullscreen games that target an HDR display. DLSS Frame Generation also requires it, because it only takes display-referred colour in 0 to 1 (its programming guide lists scRGB as unsupported). The intermediate is 16-bit float up to the encode, so the 10-bit encode is the only quantization, and the dither covers it. `rtx.hdr.outputFormat` selects scRGB instead. scRGB falls back to HDR10 when the surface doesn't offer it, and while DLSS Frame Generation is on. The gamma ramp doesn't apply in HDR.

The DXVK HUD and the Remix menu draw into an SDR RGBA8 overlay instead of the swap chain image, and the encode blends it over the intermediate as the game's UI is blended. That puts the Remix menu at UI brightness too.

`RtxHdr::encodeCompute` runs the same encode without the overlay as a compute pass, for images that must match the presented frame in the middle of the game's frame.

### Metadata

`VK_EXT_hdr_metadata` sends metadata with every HDR swap chain, the frame generation swap chains included. The picture is tone mapped for the display, so the metadata describes the display as its mastering display:

- the display's primaries, or BT.709 when it reports none;
- maximum luminance and MaxCLL at the peak;
- minimum luminance at the display's;
- MaxFALL at the display's full-frame luminance, within the peak.

The metadata is applied when the presenter acquires an image, so frame generation's present threads never race it.

## Upscalers and frame generation

- **Scene colour classification.** Upgraded render targets are float, but they hold display-encoded colour. Linear scene colour is float colour ahead of the game's post chain, or any float colour outside an HDR session. That rule drives the upscalers' HDR flags, the scene colour source the D3D9 layer picks, and Remix bloom.
- **Late path.** While the swap chain is HDR, the colour at the late injection point is the intermediate. Every upscaler takes it linearized with gamma 2.2 and runs in HDR mode. The merge pass encodes it again, without clipping at 1, and then applies a suppressed composite's transform.
- **DLSS-NR** takes SDR colour. While the swap chain is HDR, it gets the SDR picture, with the game's white at 1 and each channel clipped there, as an SDR swap chain clips it. Below the game's white, its result is used as it is, and colours outside BT.709 keep the negative channels the SDR picture clipped. Above it, DLSS-NR only saw the clip, so its change to the clip scales the original value, and its errors keep the relative size they have in SDR. The brightest highlights blend back to the original, as upstream's highlight recovery for DLSS-NR does, between the game's white and `rtx.hdr.dlssNrHighlightRecoveryEnd` times it. `rtx.hdr.dlssNrHighlightRecovery` turns that blend off.
- **HUD-less input.** Frame generation's HUD-less copy must match the presented image. While the swap chain is HDR, the compute encode converts it into the swap chain's format and encoding. In the SDR fallback, a blit converts it into the swap chain's 8-bit format.
- **DLSS Frame Generation** presents HDR10, since it doesn't take scRGB: with values above 1, its standard model darkens the generated frames, which flickers. It sets `colorBuffersHDR` while the swap chain is HDR, and recreates its feature when the swap chain's format or encoding changes.
- **AMD FSR Frame Generation** takes either encoding. It sets `FFX_FRAMEGENERATION_ENABLE_HIGH_DYNAMIC_RANGE` for HDR swap chains, its swap chain reads the transfer function from the colour space, and the HDR metadata gives it the luminance range. Its context is recreated with the swap chain anyway.

## Diagnostics

The developer menu's Rendering > HDR section has the HDR tab's calibration settings, and tables of:

- the session's launch decision, and the swap chain's encoding and format;
- the display's report;
- the output's effective peak, game white and UI white, and the HDR metadata;
- the content's look, whether Faithful Luma's shaders were detected, and how many shaders were replaced and render targets upgraded.

Its Overrides hold the HDR10 override, the SDR reference toggle, the model overrides, the HDR reflections toggle and its paint view, DLSS-NR's highlight recovery, and the shader hash log. The log lines all start with `[RTX HDR]`.
