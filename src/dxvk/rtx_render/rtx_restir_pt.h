/*
* Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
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
#pragma once

#include "rtx_option.h"
#include "rtx_resources.h"

namespace dxvk {
  class DxvkPipelineManager;
  class RtxContext;

  class ReSTIRPT final : public RtxPass {
  public:
    explicit ReSTIRPT(DxvkDevice* pDevice) : RtxPass(pDevice) { }

    static bool checkIsSupported(const DxvkDevice* pDevice, const VkExtent3D& extent);
    static void prewarmShaders(DxvkPipelineManager& pipelineManager, bool serSupported, bool ommSupported);
    static void showImguiSettings();
    static uint32_t getInitialSampleCount();
    static bool useInterleavedReuse(bool rayReconstruction);
    void dispatch(RtxContext& ctx, const Resources::RaytracingOutput& rtOutput);

    static constexpr int kMaxInitialSamples = 4;
    static constexpr int kMaxHistoryLength = 64;
    static constexpr float kMaxFireflyThreshold = 64.f;

    RTX_OPTION_ARGS("rtx.restirPT", int, initialSamples, 1,
      "Traces 1 to 4 fresh paths per eligible pixel. More paths can reduce noise at the cost of extra tracing.\n"
      "One path enables interleaved reuse with Ray Reconstruction and the default reuse settings.\n"
      "Disabling both temporal and spatial reuse forces one fresh path per pixel.",
      args.minValue = 1, args.maxValue = kMaxInitialSamples);
    RTX_OPTION("rtx.restirPT", bool, refineDarkSurfaces, true,
      "Traces four extra paths on surfaces with low diffuse reflectance when Initial Paths is 4. This can reduce noise.");
    RTX_OPTION("rtx.restirPT", bool, reorderInitialPaths, false,
      "Use shader execution reordering for fresh Trace Ray paths when enabled for indirect lighting. Replay keeps the indirect lighting setting.");
    RTX_OPTION("rtx.restirPT", bool, temporalReuse, true,
      "Reuses indirect light paths from the previous frame. Disabling temporal reuse discards path history.");
    RTX_OPTION("rtx.restirPT", bool, signalDisocclusions, true,
      "Asks Ray Reconstruction to discard foreground history when motion reveals a thin edge or a much darker surface.\n"
      "All four samples from the previous frame must be closer to the camera than the newly visible surface.");
    RTX_OPTION("rtx.restirPT", bool, spatialReuse, true,
      "Pairs nearby pixels so each can reuse the other pixel's indirect light path.");
    RTX_OPTION("rtx.restirPT", bool, spatialFeedback, false,
      "Saves spatial samples for reuse in later frames. This can spread persistent noise under Ray Reconstruction.");
    RTX_OPTION_ARGS("rtx.restirPT", int, maxHistoryLength, 2,
      "Caps incoming history at 1 to 64 samples. Lower values respond faster to lighting changes.",
      args.minValue = 1, args.maxValue = kMaxHistoryLength);
    RTX_OPTION("rtx.restirPT", bool, reduceDuplication, true,
      "Shortens history where many neighboring pixels reuse the same path to break up persistent noise.");
    RTX_OPTION_ARGS("rtx.restirPT", float, fireflyThreshold, 2.5f,
      "Limits the brightness ratio between paired pixels when either path comes from history.\n"
      "With Ray Reconstruction, it also limits bright outliers when mixing fresh and reused lighting.\n"
      "Lower values reject smaller brightness differences. Set to zero to disable both checks.",
      args.minValue = 0.f, args.maxValue = kMaxFireflyThreshold);
    RTX_OPTION_ARGS("rtx.restirPT", float, rrDecorrelation, 0.85f,
      "Sets the base weight of fresh lighting for Ray Reconstruction. Use 0 for reuse or 1 for fresh paths only.",
      args.minValue = 0.f, args.maxValue = 1.f);

  private:
    bool isEnabled() const override;
    void onFrameBegin(Rc<DxvkContext>& ctx, const FrameBeginContext& frame) override;
    void createDownscaledResource(Rc<DxvkContext>& ctx, const VkExtent3D& extent) override;
    void releaseDownscaledResource() override;

    Rc<DxvkBuffer> m_history;
    Rc<DxvkBuffer> m_current;
    Resources::Resource m_duplication;
    uint32_t m_lastFrame = 0;
    uint32_t m_lastMaxBounces = 0;
    bool m_historyValid = false;
    bool m_hasDuplication = false;
  };
}
