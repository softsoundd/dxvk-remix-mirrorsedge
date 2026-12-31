# Hair cards

The fork can align reflections with the strands painted on a hair card and animate a more detailed mesh with the game's existing hair. You can use either feature on its own. Both work independently of UE3 mode.

## For modders

Tag the game's original hair texture hashes in `rtx.hairCardTextures`. Include the cap and the outer cards if they use separate textures. Use an opaque replacement material with the cutout in its albedo alpha channel.

### Strand reflections on hair cards

Add these custom inputs to the replacement's USD shader prim. Check the names in the saved layer. The Toolkit preview controls `anisotropy_texture` and `anisotropy_constant` use different names.

```usda
custom asset inputs:tangent_texture = @./assets/ingested/hair_tangent.rtex.dds@
custom float inputs:anisotropy = 0.7
```

- Paint the direction **along** each lock in UV space. For a direction measured in pixels, divide its components by the texture width and height before normalising.
- For a unit direction `(u, v)`, store `0.5 + 0.5 * (u*u - v*v, 2*u*v)` in red and green. Reversing the strand gives the same value. Use linear data and filter the encoded channels when building mipmaps. BC5 UNORM works well.
- Use neutral grey `(0.5, 0.5)` where no direction dominates. The encoded vectors cancel where strands cross, which softens the effect in smaller mip levels.
- Adjust the roughness map to set the overall highlight width. Positive anisotropy narrows the highlight along the strand. The runtime caps the strength at 0.7, scales it by the length of the decoded vector and rounds to tenths. Set it to zero for isotropic reflections.

Check debug views 27 (anisotropy) and 28 (roughness across and along the strand). Turn the camera and move the character to check that highlights follow the locks on both sides of a UV seam. View models and materials without a tangent map keep the ordinary material anisotropy.

### Hair geometry driven by the game pose

Enable mesh replacements. For each tagged section, append `.<index hash>.hair` to the **loose albedo filename**. Use the 16-digit uppercase hexadecimal value of `HashComponents::Indices`. For example, a section using `hair.a.rtex.dds` could load `hair.a.rtex.dds.50058D5CB1A1EFE0.hair` from the same directory. A USD mesh replacement takes precedence.

Ship the binding files beside the DDS. The Toolkit, USDG packager and stock runtime do not handle these files. Restart the game after adding, changing or removing a binding. Look for `[HairGeometry] Bound` in the runtime log and check each section's vertex and triangle counts. An absent or incompatible binding leaves the game's mesh in place.

## For developers

### Shading and storage

[hair_card.slangh](../src/dxvk/shaders/rtx/concept/surface_material/hair_card.slangh) maps the decoded axis through the triangle's UV derivatives and projects it onto the shading plane. The narrower GGX axis follows the strand. Sampling, probability density and direct evaluation use the same rotated frame. The reduced RTXDI candidate surface still uses an isotropic estimate.

The opaque G-buffer stores the strength level in bits 27–29 of `data0`. A nonzero level repurposes bits 0–7 for an angle modulo half a turn relative to the shading normal's tangent frame. Level zero preserves the usual signed anisotropy byte. Decals update the strength after roughness blending and clear the frame at full coverage.

With `rtx.shadowTerminator.soften` enabled, primary direct lighting attenuates the specular reflection when the underlying card turns away from the light before the mapped normal does. This reduces bright lines along the shadow boundary. Gaps in the silhouette still need a geometry or opacity fix.

### Binding format

[HairGeometry](../src/dxvk/rtx_render/rtx_hair_geometry.cpp) reads the game's posed positions before the geometry cache records the current and previous frames. The draw must be an indexed triangle list with readable float3 or float4 storage, one UV set and no remaining skinning, vertex colours or UV bounds. The original geometry remains the reference for picking. The runtime caches both loaded bindings and misses.

The [reader](../src/dxvk/rtx_render/rtx_hair_binding.h) expects these little-endian fields in order, with no padding or trailing data.

| Block | Layout |
| --- | --- |
| Header, 40 bytes | Eight ASCII bytes `RTXHAIR1`, two 64-bit hashes (source indices and primary UVs), then four unsigned 32-bit counts (source vertices, source indices, replacement vertices, replacement indices) |
| [HairVertex](../src/dxvk/shaders/rtx/pass/hair_geometry.h), 44 bytes each | Three unsigned 32-bit source vertex indices A, B and C, then eight 32-bit floats for barycentric coefficients `u, v`, signed lift, local normal `nx, ny, nz` and final UVs `s, t` |
| Triangles | Unsigned 32-bit indices into the replacement vertices, three per triangle |

Use the live source vertex order. Pick three distinct vertices on a well-shaped triangle that moves with the lock. The [compute pass](../src/dxvk/shaders/rtx/pass/hair_geometry.comp.slang) places the vertex at `A + u*(B-A) + v*(C-A) + lift*Z`. X follows AB, Z is the normalised cross product of AB and AC, and Y is Z cross X. Express the unit normal in this frame.

The reader allows 3–262,144 replacement vertices and up to 1,572,864 indices. All floats must be finite. The magnitudes of `u` and `v` must each be at most 4, and the lift at most 5 in object units. The squared normal length must be strictly between 0.99 and 1.01.
