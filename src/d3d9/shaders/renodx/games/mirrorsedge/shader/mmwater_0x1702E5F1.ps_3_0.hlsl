// GammaCorrectionPixelShader.usf: the plain scene -> display pass used when the TdToneMapping
// post process is not active (main menu, some transitions). Linear HDR scene in, display encoded out.
float3 ColorScale : register( c0 );
float InverseGamma : register( c3 );
float4 OverlayColor : register( c2 );
sampler2D SceneColorTexture : register( s0 );
// The main view's exposure, as the tone mapper samples it from its s3. Only bound when RENDER_TO_TEXTURE is 2 or 3.
sampler2D MainViewExposureTexture : register( s15 );
#include "./common.hlsl"

// Faithful Luma's encode: a linear toe below 1e-4 where vanilla clamps to it.
float3 SafePow(float3 x, float e) {
  const float eps = 1e-4f;
  return (x > eps) ? pow(x, e) : x * (pow(eps, e) / eps);
}

// The HDR path's peak handling, which the highlights of scene captures follow too.
float3 RollOffToPeak(float3 color) {
  if (TONE_MAP_TYPE == 3) {
    return renodx::draw::ToneMapPass(color);
  }
  if (TONE_MAP_TYPE == 2) {
    const float p = PEAK_WHITE_NITS / DIFFUSE_WHITE_NITS;
    const float e = EXPECTED_WHITE_NITS / DIFFUSE_WHITE_NITS;
    return renodx::tonemap::HermiteSplineLuminanceRolloff(color, p, e);
  }
  return color;
}

float4 main(float2 texcoord : TEXCOORD) : COLOR
{
  float4 o;
  o.w = 1;

  float4 r0;
  float3 r1;
  float3 r2;
  r0 = tex2D(SceneColorTexture, texcoord);

  // LinearColor = lerp(scene * ColorScale, OverlayColor.rgb, OverlayColor.a)
  r1.xyz = r0.xyz * ColorScale.xyz;
  r2.xyz = ColorScale.xyz;

  r0.xyz = r0.xyz * -r2.xyz + OverlayColor.xyz;
  r0.xyz = OverlayColor.w * r0.xyz + r1.xyz;

  // A scene capture, such as a planar reflection, renders without post processing, and this pass
  // writes it into a texture that world materials sample. They expect the shipped encoding and clip,
  // so it is written as the game's shader writes it, without Faithful Luma's output dither.
  if (RENDER_TO_TEXTURE != 0) {
#if FAITHFUL_LUMA_COMPILED
    o.xyz = SafePow(saturate(r0.xyz), InverseGamma);
#else
    o.xyz = pow(max(saturate(r0.xyz), 1e-4f), InverseGamma);
#endif

    // The capture is not exposed, so its clip at 1 falls on ordinary content in bright scenes and on
    // highlights in dark ones. With the main view's exposure, a float capture brightens the reflection
    // of a highlight by as much as HDR brightens the highlight, so the reflection keeps the brightness
    // it has relative to its source in SDR. What the main view shows below SDR white stays as shipped.
    if (RENDER_TO_TEXTURE > 1.5f && TONE_MAP_TYPE != 0) {
      const float exposure = tex2Dlod(MainViewExposureTexture, float4(0.5f, 0.5f, 0.f, 0.f)).x * 64.f * VCG_EXPOSURE;
      const float exposed = renodx::color::y::from::BT709(max(r0.xyz, 0)) * exposure;
      // HDR shows the source this many times brighter than SDR, which clips it at white.
      const float gain = (exposed > 1.f) ? max(renodx::color::y::from::BT709(RollOffToPeak(exposed.xxx)), 1.f) : 1.f;
      o.xyz *= gain;

      // Diagnostic view (3): magenta where highlights are extended, brighter for more gain, and cyan
      // where the capture clips light the main view shows below SDR white, which stays as shipped.
      if (RENDER_TO_TEXTURE > 2.5f) {
        if (gain > 1.f) {
          o.xyz = float3(1.f, 0.f, 1.f) * gain;
        } else if (max(r0.x, max(r0.y, r0.z)) > 1.f) {
          o.xyz = float3(0.f, 1.f, 1.f);
        }
      }
    }
    return o;
  }

  // UE3 sets InverseGamma to 1 when the post chain has already display-encoded the scene (the
  // tone mapper wrote this mod's intermediate), which makes this pass a copy.
  if (abs(InverseGamma - 1.f) < 1e-4f) {
    o.xyz = r0.xyz;
    return o;
  }

  r0.xyz = max(r0.xyz, 0);

  const float gamma = 1 / InverseGamma;

  if (TONE_MAP_TYPE == 0) {
    // vanilla: pow(saturate(LinearColor), InverseGamma), then presented like the tonemap SDR path
    o.xyz = pow(saturate(r0.xyz), InverseGamma);
    o.xyz = renodx::color::srgb::Decode(o.xyz);
    o.xyz = renodx::draw::RenderIntermediatePass(o.xyz);
    return o;
  }

  // HDR: no clip; game gamma as shown by an sRGB display, then the same peak handling as the tonemap
  o.xyz = RollOffToPeak(renodx::color::correct::Gamma(r0.xyz, true, gamma));
  o.xyz = renodx::draw::RenderIntermediatePass(o.xyz);
  return o;
}

/*
    ps_3_0
      0x00000130:     def c1, 9.99999975e-005, 1, 0, 0
      0x00000148:     dcl_texcoord v0.xy
      0x00000154:     dcl_2d s0
   0  0x00000160:     texld_pp r0, v0, s0
   0  0x00000170:     mul_pp r1.xyz, r0, c0
   1  0x00000180:     mov_pp r2.xyz, c0
   2  0x0000018C:     mad_pp r0.xyz, r0, -r2, c2
   3  0x000001A0:     mad_sat r0.xyz, c2.w, r0, r1
   4  0x000001B4:     max r1.xyz, r0, c1.x
   5  0x000001C4:     log r0.x, r1.x
   6  0x000001D0:     log r0.y, r1.y
   7  0x000001DC:     log r0.z, r1.z
   8  0x000001E8:     mul r0.xyz, r0, c3.x
   9  0x000001F8:     exp oC0.x, r0.x
  10  0x00000204:     exp oC0.y, r0.y
  11  0x00000210:     exp oC0.z, r0.z
  12  0x0000021C:     mov oC0.w, c1.y

*/
