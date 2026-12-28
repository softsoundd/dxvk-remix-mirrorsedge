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

#include <iostream>
#include <optional>
#include <stdexcept>

#include "../../../src/d3d9/d3d9_rtx_ue3.h"

namespace dxvk {
  Logger Logger::s_instance("test_ue3_deferred_ui.log");

  namespace {
    constexpr D3DVIEWPORT9 kView = { 0, 0, 960, 540, 0.f, 1.f };

    void expect(bool condition, const char* pMessage) {
      if (!condition) {
        throw std::runtime_error(pMessage);
      }
    }

    Ue3ShaderFeatureInfo makeToneMapShader() {
      Ue3ShaderFeatureInfo shader;
      shader.hasToneMapConstants = true;
      shader.hasGammaConstants = true;
      shader.toneMapSceneShadowsReg = 0;
      shader.toneMapMidTonesReg = 1;
      shader.toneMapGammaColorScaleReg = 2;
      return shader;
    }

    void testReplayOrder() {
      constexpr auto kScene = D3D9Format::A16B16G16R16F;
      constexpr auto kDisplay = D3D9Format::A8R8G8B8;
      std::optional<Ue3MainView> view;
      expect(isSceneLinearOverlay(kScene, view), "Without a main view, FP16 must default to scene-linear.");
      expect(!isSceneLinearOverlay(kDisplay, view), "An 8-bit target must default to display colour.");

      view.emplace().viewport = kView;
      expect(!isSceneLinearOverlay(kDisplay, view), "An 8-bit target must stay in display colour before tone mapping.");

      Ue3ShaderFeatureInfo exposure;
      exposure.hasToneMapConstants = true;
      exposure.hasExposureOrToneSampler = true;
      view->trackPostProcess(exposure, kView);
      expect(isSceneLinearOverlay(kScene, view), "The exposure pass alone must leave FP16 overlays in HDR.");

      Ue3ShaderFeatureInfo calibration;
      calibration.hasGammaConstants = true;
      calibration.toneMapGammaColorScaleReg = 0;
      calibration.colorCurvesKSamplerIndex = 1;
      calibration.colorCurvesMSamplerIndex = 2;
      view->trackPostProcess(calibration, kView);
      expect(isSceneLinearOverlay(kScene, view), "Calibration has curve samplers but does not tone map the view.");

      Ue3ShaderFeatureInfo toneMap = makeToneMapShader();
      toneMap.colorCurvesKSamplerIndex = 1;
      toneMap.colorCurvesMSamplerIndex = 2;
      view->trackPostProcess(toneMap, kView);
      expect(!isSceneLinearOverlay(kDisplay, view), "The final fade must replay after tone mapping.");
      expect(!isSceneLinearOverlay(kScene, view), "A fade followed by TdMotionBlur must also replay after tone mapping.");

      view->trackPostProcess({}, kView);
      expect(!isSceneLinearOverlay(kScene, view), "Later passes must preserve display colour for stacked overlays.");

      view.emplace().viewport = kView;
      expect(isSceneLinearOverlay(kScene, view), "Reaction Time must start in HDR again on the next frame.");
    }

    void testViewportSize() {
      Ue3MainView view;
      view.viewport = kView;
      const Ue3ShaderFeatureInfo uber = makeToneMapShader();
      D3DVIEWPORT9 pass = kView;
      --pass.Width;
      view.trackPostProcess(uber, pass);
      pass = kView;
      --pass.Height;
      view.trackPostProcess(uber, pass);
      expect(!view.toneMapped, "A smaller post-process pass must leave the main view unchanged.");

      // At ScreenPercentage=75 the 960x540 view occupies part of a 1280x720 buffer.
      view.trackPostProcess(uber, { 0, 0, 1280, 720, 0.f, 1.f });
      expect(view.toneMapped, "UberPostProcessBlend must count even without the Mirror's Edge curve samplers.");
    }
  }
}

int main() {
  try {
    dxvk::testReplayOrder();
    dxvk::testViewportSize();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "UE3 deferred overlay test failed: " << error.what() << '\n';
    return -1;
  }
}
