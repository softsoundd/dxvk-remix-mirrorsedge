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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../test_utils.h"
#include "../../../src/dxvk/rtx_render/rtx_hdr_helpers.h"
#include "../../../src/d3d9/d3d9_hdr_injection.h"

using namespace dxvk;

namespace {

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void expectNear(double actual, double expected, double tolerance, const std::string& label) {
    if (std::abs(actual - expected) > tolerance) {
      std::ostringstream message;
      message << label << ": expected " << expected << ", got " << actual;
      throw std::runtime_error(message.str());
    }
  }

  uint32_t crcOf(const char* text) {
    return hdr::crc32(text, std::strlen(text));
  }

  // The replacement shaders are named by the CRC32 RenoDX computes, which is the zlib one.
  void testCrc32MatchesRenoDx() {
    expect(crcOf("") == 0x00000000u, "CRC32 of nothing");
    expect(crcOf("123456789") == 0xCBF43926u, "CRC32 check value");
    expect(crcOf("The quick brown fox jumps over the lazy dog") == 0x414FA339u, "CRC32 of the pangram");

    // A D3D9 shader is hashed whole, from its version token to its end token.
    const uint32_t tokens[] = { 0xFFFF0300u, 0x0000FFFFu };
    expect(hdr::crc32(tokens, sizeof(tokens)) == hdr::crc32(reinterpret_cast<const uint8_t*>(tokens), 8),
           "CRC32 over the token bytes");
  }

  void testPeakFallback() {
    expectNear(hdr::resolvePeakNits(0.0f, true, 800.0f), 800.0, 0.0, "The display's peak");
    expectNear(hdr::resolvePeakNits(1500.0f, true, 800.0f), 1500.0, 0.0, "The option wins");
    expectNear(hdr::resolvePeakNits(0.0f, false, 800.0f), 1000.0, 0.0, "No peak without HDR");
    expectNear(hdr::resolvePeakNits(0.0f, true, 0.0f), 1000.0, 0.0, "No reported peak");
    expectNear(hdr::resolvePeakNits(0.0f, true, 50.0f), 1000.0, 0.0, "An implausible peak");
  }

  void testMasteringValues() {
    hdr::HdrPrimaries display;
    display.red[0] = 0.68f;
    display.red[1] = 0.32f;
    display.green[0] = 0.265f;
    display.green[1] = 0.69f;
    display.blue[0] = 0.15f;
    display.blue[1] = 0.06f;
    display.white[0] = 0.3127f;
    display.white[1] = 0.329f;

    const hdr::HdrMasteringValues reported = hdr::buildMasteringValues(display, 0.005f, 600.0f, 1000.0f);
    expectNear(reported.primaries.green[1], 0.69, 1e-6, "The display's primaries");
    expectNear(reported.maxLuminance, 1000.0, 0.0, "Max luminance is the peak");
    expectNear(reported.minLuminance, 0.005, 1e-6, "Min luminance is the display's");
    expectNear(reported.maxContentLightLevel, 1000.0, 0.0, "MaxCLL is the peak");
    expectNear(reported.maxFrameAverageLightLevel, 600.0, 0.0, "MaxFALL is the full-frame luminance");

    // A peak below the display's full-frame luminance bounds the frame average too.
    expectNear(hdr::buildMasteringValues(display, 0.0f, 600.0f, 400.0f).maxFrameAverageLightLevel, 400.0, 0.0,
               "MaxFALL within the peak");

    const hdr::HdrMasteringValues unreported = hdr::buildMasteringValues(hdr::HdrPrimaries(), -1.0f, 0.0f, 1000.0f);
    expectNear(unreported.primaries.red[0], 0.64, 1e-6, "BT.709 red without reported primaries");
    expectNear(unreported.primaries.white[1], 0.329, 1e-6, "D65 without reported primaries");
    expectNear(unreported.minLuminance, 0.0, 0.0, "No negative min luminance");
    expectNear(unreported.maxFrameAverageLightLevel, 1000.0, 0.0, "MaxFALL without full-frame luminance");
  }

  // The shaders address the block by register and component, as shared.h's macros do.
  float registerComponent(const ShaderInjectData& data, uint32_t reg, uint32_t component) {
    float value;
    std::memcpy(&value, reinterpret_cast<const uint8_t*>(&data) + (reg * 4 + component) * sizeof(float), sizeof(float));
    return value;
  }

  void testInjectionLayout() {
    ShaderInjectData data = { };
    data.peak_white_nits = 1.0f;
    data.graphics_white_nits = 2.0f;
    data.diffuse_white_nits = 3.0f;
    data.tone_map_type = 4.0f;
    data.c_mov = 5.0f;
    data.tone_map_look = 6.0f;
    data.exposure_model = 7.0f;
    data.bloom_model = 8.0f;
    data.faithful_luma_detected = 9.0f;
    data.custom_hue_clip = 10.0f;
    data.render_to_texture = 11.0f;

    expect(registerComponent(data, 1, 2) == 1.0f, "PEAK_WHITE_NITS is c51.z");
    expect(registerComponent(data, 1, 3) == 2.0f, "GRAPHICS_WHITE_NITS is c51.w");
    expect(registerComponent(data, 2, 0) == 3.0f, "DIFFUSE_WHITE_NITS is c52.x");
    expect(registerComponent(data, 2, 2) == 4.0f, "TONE_MAP_TYPE is c52.z");
    expect(registerComponent(data, 8, 1) == 5.0f, "C_MOV is c58.y");
    expect(registerComponent(data, 8, 3) == 6.0f, "TONE_MAP_LOOK is c58.w");
    expect(registerComponent(data, 9, 0) == 7.0f, "EXPOSURE_MODEL is c59.x");
    expect(registerComponent(data, 9, 1) == 8.0f, "BLOOM_MODEL is c59.y");
    expect(registerComponent(data, 9, 3) == 9.0f, "FAITHFUL_LUMA_DETECTED is c59.w");
    expect(registerComponent(data, 12, 3) == 10.0f, "CUSTOM_HUE_CLIP is c62.w");
    expect(registerComponent(data, 7, 3) == 11.0f, "RENDER_TO_TEXTURE is c57.w");
  }

  hdr::MirrorsEdgeInjectionInputs hdrInputs() {
    hdr::MirrorsEdgeInjectionInputs inputs;
    inputs.hdrOutput = true;
    inputs.peakNits = 800.0f;
    inputs.gameNits = 203.0f;
    inputs.uiNits = 250.0f;
    return inputs;
  }

  void testFaithfulInjection() {
    const ShaderInjectData data = hdr::buildMirrorsEdgeInjection(hdrInputs());

    expect(data.tone_map_type == 3.0f, "RenoDRT in HDR");
    expect(data.gamma_correction == 1.0f, "Gamma 2.2 correction in HDR");
    expect(data.tone_map_look == float(int(hdr::MirrorsEdgeModel::Auto)), "The look follows the installed shaders");
    expect(data.exposure_model == float(int(hdr::MirrorsEdgeModel::FaithfulLuma)), "Faithful Luma exposure");
    expect(data.bloom_model == float(int(hdr::MirrorsEdgeModel::FaithfulLuma)), "Faithful Luma bloom");
    expect(data.faithful_luma_detected == 0.0f, "Faithful Luma not detected");
    expect(data.peak_white_nits == 800.0f, "Peak");
    expect(data.diffuse_white_nits == 203.0f, "Game brightness");
    expect(data.graphics_white_nits == 250.0f, "UI brightness");
    expect(data.c_mov == 203.0f, "Movies at game brightness");
    expect(data.swap_chain_encoding == 5.0f && data.swap_chain_encoding_color_space == 0.0f, "scRGB encoding");
    expect(data.render_to_texture == hdr::kRenderToBackBuffer, "The back buffer until the device describes the draw");

    // The neutral RenoDRT grade and the shipped look.
    expect(data.tone_map_exposure == 1.0f && data.tone_map_highlights == 1.0f && data.tone_map_shadows == 1.0f &&
           data.tone_map_contrast == 1.0f && data.tone_map_saturation == 1.0f &&
           data.tone_map_highlight_saturation == 1.0f, "Neutral RenoDRT grade");
    expect(data.tone_map_blowout == 0.0f && data.tone_map_flare == 0.0f, "No blowout or flare");
    expect(data.color_grade_strength == 1.0f, "Full scene grading");
    expect(data.custom_saturation_clip == 1.0f && data.custom_hue_clip == 1.0f, "The vanilla clip in full");
    expect(data.fl_authored_hue == 1.0f, "The authored hue in full");
    expect(data.vcg_exposure == 1.0f && data.vcg_lut == 1.0f && data.vcg_other == 1.0f && data.vcg_colornwc == 1.0f,
           "The vanilla grade and curves");

    // Effects at their shipped strength, without the HDR additions.
    expect(data.fakewcgcorrect_gamma == 0.0f, "No fake wide gamut");
    expect(data.c_bloom == 1.0f && data.c_speedlines == 1.0f && data.c_sky == 1.0f && data.c_worldflare == 1.0f &&
           data.c_sunglare == 1.0f && data.c_sunlens == 1.0f, "Effects at shipped strength");
    expect(data.c_worldflare_addblur == 0.0f && data.c_sunsize == 0.0f, "No HDR-only effects");

    hdr::MirrorsEdgeInjectionInputs pq = hdrInputs();
    pq.pqEncoding = true;
    pq.faithfulLumaDetected = true;
    const ShaderInjectData pqData = hdr::buildMirrorsEdgeInjection(pq);
    expect(pqData.swap_chain_encoding == 4.0f && pqData.swap_chain_encoding_color_space == 1.0f, "HDR10 encoding");
    expect(pqData.faithful_luma_detected == 1.0f, "Faithful Luma detected");
  }

  void testSdrFallbackAndReference() {
    hdr::MirrorsEdgeInjectionInputs fallback = hdrInputs();
    fallback.hdrOutput = false;
    fallback.look = hdr::MirrorsEdgeModel::Vanilla;
    fallback.faithfulLumaDetected = true;
    const ShaderInjectData sdr = hdr::buildMirrorsEdgeInjection(fallback);

    // An SDR swap chain gets the picture an SDR launch shows.
    expect(sdr.tone_map_type == 0.0f, "SDR tone mapping in the fallback");
    expect(sdr.gamma_correction == 0.0f, "No gamma correction in the fallback");
    expect(sdr.graphics_white_nits == sdr.diffuse_white_nits, "One white in the fallback");
    expect(sdr.tone_map_look == 0.0f && sdr.exposure_model == 0.0f && sdr.bloom_model == 0.0f,
           "The fallback follows the installed shaders");
    expect(sdr.faithful_luma_detected == 1.0f, "The fallback still knows the installed shaders");

    hdr::MirrorsEdgeInjectionInputs reference = hdrInputs();
    reference.sdrReference = true;
    const ShaderInjectData referenceData = hdr::buildMirrorsEdgeInjection(reference);

    // The reference shows the SDR picture on the HDR display, with the same exposure and bloom for comparison.
    expect(referenceData.tone_map_type == 0.0f, "SDR tone mapping in the reference");
    expect(referenceData.gamma_correction == 1.0f, "Gamma 2.2 correction in the reference");
    expect(referenceData.exposure_model == 2.0f && referenceData.bloom_model == 2.0f, "The reference keeps the models");
    expect(referenceData.graphics_white_nits == 250.0f, "The reference keeps the UI brightness");
  }

}

int main() {
  try {
    std::cout << std::endl << "Begin HDR helper tests" << std::endl;
    testCrc32MatchesRenoDx();
    testPeakFallback();
    testMasteringValues();
    testInjectionLayout();
    testFaithfulInjection();
    testSdrFallbackAndReference();
    std::cout << "All HDR helper tests passed" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}
