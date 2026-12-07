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
#pragma once

#include <array>
#include <chrono>
#include <cstdint>

#include "../../util/sync/sync_signal.h"
#include "../dxvk_include.h"
#include "rtx/pass/hdr_analysis/hdr_analysis_args.h"
#include "rtx_common_object.h"
#include "rtx_option.h"

namespace dxvk {

  class DxvkContext;
  class RtxHdr;

  /**
   * \brief HDR/SDR analysis overlay
   *
   * Measures the game's frame on the back buffer before the Remix menu draws,
   * and shows the results in developer panels. See documentation/Hdr.md, "Analysis".
   */
  class RtxHdrAnalysis : public CommonDeviceObject {
  public:
    explicit RtxHdrAnalysis(DxvkDevice* pDevice);

    void process(DxvkContext* pCtx,
                 const Rc<DxvkImage>& swapImage,
                 const Rc<DxvkImageView>& swapImageView,
                 const VkRect2D& srcRect);

    void showImguiSettings();
    void showOverlay();

    bool enabled() const;

    RTX_OPTION("rtx.hdrAnalysis", bool, enable, false,
               "Measures the game's frame and shows the HDR/SDR analysis panels over it.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showStats, true, "Shows the statistics panel.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showCie, true, "Shows the CIE chromaticity diagram panel.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showWaveform, true, "Shows the waveform panel.");
    RTX_OPTION("rtx.hdrAnalysis", float, textSize, 1.0f, "Scales the text of the analysis panels.");
    RTX_OPTION("rtx.hdrAnalysis", float, backgroundOpacity, 0.85f, "Opacity of the analysis panels' backgrounds.");
    RTX_OPTION("rtx.hdrAnalysis", float, brightness, 1.0f,
               "Brightness of the analysis panels and the per-pixel views, as a fraction of UI white.");
    RTX_OPTION("rtx.hdrAnalysis", int, updateIntervalMs, 500,
               "How often the panels refresh their numbers, in milliseconds. The CIE diagram and the waveform update every frame.");
    RTX_OPTION("rtx.hdrAnalysis", int, cieSpace, 0, "CIE diagram space. 0: CIE 1931 xy, 1: CIE 1976 u'v'.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showLocus, true, "Draws the spectral locus on the CIE diagram.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showBt709, true, "Draws the BT.709 gamut on the CIE diagram.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showDciP3, true, "Draws the DCI-P3 gamut on the CIE diagram in HDR.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showBt2020, true, "Draws the BT.2020 gamut on the CIE diagram in HDR.");
    RTX_OPTION("rtx.hdrAnalysis", int, waveformMode, 0,
               "Waveform mode. 0: Luminance, 1: Max channel, 2: RGB overlay, 3: RGB parade.");
    RTX_OPTION("rtx.hdrAnalysis", int, waveformCutoff, 0,
               "Top of the waveform's scale and of the heatmap in HDR. 0: 10000 nits, 1: 4000 nits, 2: 2000 nits, 3: 1000 nits.\n"
               "In SDR both top out at white.");
    RTX_OPTION("rtx.hdrAnalysis", bool, waveformHeatmap, false,
               "Colours the luminance and max channel waveforms with the heatmap's colours.");
    RTX_OPTION("rtx.hdrAnalysis", bool, waveformOutline, true,
               "Outlines the highest and lowest level in each column of the waveform.");
    RTX_OPTION("rtx.hdrAnalysis", bool, viewHeatmap, false, "Paints the picture with a heatmap of its luminance.");
    RTX_OPTION("rtx.hdrAnalysis", bool, viewGamutMap, false,
               "Paints each pixel of the picture with the narrowest gamut that holds it. HDR only.");
    RTX_OPTION("rtx.hdrAnalysis", bool, viewHighlight, false,
               "Pulses the pixels whose luminance lies between the highlight's lower and upper levels.");
    RTX_OPTION("rtx.hdrAnalysis", bool, viewBlackAbove, false,
               "Draws the pixels whose luminance is above the black-above level as black.");
    RTX_OPTION("rtx.hdrAnalysis", bool, viewBlackBelow, false,
               "Draws the pixels whose luminance is below the black-below level as black.");
    RTX_OPTION("rtx.hdrAnalysis", float, highlightMin, 400.0f,
               "Lower level of the highlight, in nits in HDR and in percent of white in SDR.");
    RTX_OPTION("rtx.hdrAnalysis", float, highlightMax, 1000.0f,
               "Upper level of the highlight, in nits in HDR and in percent of white in SDR.");
    RTX_OPTION("rtx.hdrAnalysis", float, blackAbove, 0.5f,
               "Level above which pixels are drawn black, in nits in HDR and in percent of white in SDR.");
    RTX_OPTION("rtx.hdrAnalysis", float, blackBelow, 0.1f,
               "Level below which pixels are drawn black, in nits in HDR and in percent of white in SDR.");
    RTX_OPTION("rtx.hdrAnalysis", float, cropLeft, 0.0f,
               "Percent of the picture's width the analysis leaves out at its left edge, such as a letterbox bar.");
    RTX_OPTION("rtx.hdrAnalysis", float, cropRight, 0.0f,
               "Percent of the picture's width the analysis leaves out at its right edge, such as a letterbox bar.");
    RTX_OPTION("rtx.hdrAnalysis", float, cropTop, 0.0f,
               "Percent of the picture's height the analysis leaves out at its top edge, such as a letterbox bar.");
    RTX_OPTION("rtx.hdrAnalysis", float, cropBottom, 0.0f,
               "Percent of the picture's height the analysis leaves out at its bottom edge, such as a letterbox bar.");
    RTX_OPTION("rtx.hdrAnalysis", bool, statsOnRight, false, "Places the statistics panel in the top right corner.");
    RTX_OPTION("rtx.hdrAnalysis", bool, showRgbColumns, false,
               "Shows each channel's max, average and min in the statistics panel, instead of its CLL column.");

  private:
    static constexpr uint32_t kReadbackSlots = 3;

    // Describes the frame a readback slot holds, beyond what the GPU writes to it.
    struct ReadbackFrame {
      ivec2 probePixel = { 0, 0 };
      bool probeFollowsCursor = false;
      bool hdr = false;
    };

    struct CachedStats {
      HdrAnalysisStats values = { };
      ReadbackFrame frame;
      bool valid = false;
    };

    void ensureResources(DxvkContext* pCtx, const VkExtent3D& extent);
    void registerPanelTextures();
    // Builds the passes' args for the part of the back buffer srcRect presents, and describes the frame for its readback.
    HdrAnalysisArgs buildArgs(const RtxHdr& hdr, const VkExtent3D& extent, const VkRect2D& srcRect, ReadbackFrame& frame) const;
    void dispatchMeasure(DxvkContext* pCtx, const HdrAnalysisArgs& args, const Rc<DxvkImageView>& sourceView);
    void dispatchPeak(DxvkContext* pCtx, const HdrAnalysisArgs& args);
    void dispatchReduce(DxvkContext* pCtx);
    void dispatchRenderCie(DxvkContext* pCtx, const HdrAnalysisArgs& args);
    void dispatchRenderWaveform(DxvkContext* pCtx, const HdrAnalysisArgs& args);
    void dispatchView(DxvkContext* pCtx, const Rc<DxvkImageView>& sourceView);
    void blitViewToSwap(DxvkContext* pCtx, const Rc<DxvkImage>& swapImage);
    // Takes the newest finished readback once the update interval has passed.
    // A readback from the other output mode is taken at once, so the panels never mix up nits and percent.
    void refreshCachedStats(bool hdrOutput);
    // Returns whether the cached statistics are valid for the current output mode.
    bool hasStats(bool hdrOutput) const;
    float panelBrightness() const;
    // Opens a panel window with the panels' style, and any ImGuiWindowFlags the panel adds to theirs.
    // Returns false when the window is collapsed, which needs no endPanel.
    bool beginPanel(const char* name, bool* pOpen, int extraFlags) const;
    void endPanel() const;
    // Closing a panel with its close button turns its option off, so the settings show it as hidden.
    void syncPanelOption(bool& open, RtxOption<bool>& showOption);
    // These draw the panels. With applyLayout, they move to their default places and sizes.
    void drawStatsPanel(const RtxHdr& hdr, bool hdrOutput, bool applyLayout);
    void drawCiePanel(bool hdrOutput, bool applyLayout);
    void drawWaveformPanel(const RtxHdr& hdr, bool hdrOutput, bool applyLayout);

    Rc<DxvkBuffer> m_argsBuffer;
    Rc<DxvkBuffer> m_partialsBuffer;
    Rc<DxvkBuffer> m_statsBuffer;
    Rc<DxvkBuffer> m_cieHistogramBuffer;
    Rc<DxvkBuffer> m_waveformHistogramBuffer;
    std::array<Rc<DxvkBuffer>, kReadbackSlots> m_statsReadbackBuffers;

    Rc<DxvkImage> m_cieImage;
    Rc<DxvkImageView> m_cieImageView;
    Rc<DxvkImage> m_waveformImage;
    Rc<DxvkImageView> m_waveformImageView;
    Rc<DxvkImage> m_viewImage;
    Rc<DxvkImageView> m_viewImageView;

    Rc<DxvkSampler> m_panelSampler;
    // Holds ImGui texture IDs for the CIE and waveform panels.
    void* m_cieTextureId = nullptr;
    void* m_waveformTextureId = nullptr;

    Rc<sync::Fence> m_readbackFence;
    std::array<uint64_t, kReadbackSlots> m_readbackFenceValues = { };
    std::array<ReadbackFrame, kReadbackSlots> m_readbackFrames = { };
    uint32_t m_readbackWriteSlot = 0;
    uint64_t m_readbackCounter = 0;

    // Holds the back buffer's size, which the partials and the per-pixel view image are sized for.
    VkExtent3D m_extent = { 0, 0, 0 };

    // The panels report the pixels the CIE diagram and the waveform cover, which the next frame renders them at.
    VkExtent2D m_cieTargetExtent = { 0, 0 };
    VkExtent2D m_waveformTargetExtent = { 0, 0 };
    // These hold the sizes the images were last rendered at, which are the parts of them the panels show.
    VkExtent2D m_cieRenderedExtent = { 0, 0 };
    VkExtent2D m_waveformRenderedExtent = { 0, 0 };
    // Holds the CIE plot area's size in pixels from the previous frame, which sets its axes to an equal scale.
    float m_ciePlotWidth = 0.0f;
    float m_ciePlotHeight = 0.0f;

    CachedStats m_cachedStats;
    std::chrono::steady_clock::time_point m_lastStatsUpdate = { };

    // Holds whether the panels move to their default places and sizes the next time they draw.
    bool m_layoutReset = true;
    // Holds the side the statistics panel was last placed on.
    bool m_statsOnRight = false;
    // These hold whether each panel's close button has left it open.
    bool m_statsOpen = true;
    bool m_cieOpen = true;
    bool m_waveformOpen = true;
    // These hold the CIE and waveform panels' default sizes, which follow the screen's size.
    float m_cieWidth = 0.0f;
    float m_cieHeight = 0.0f;
    float m_waveformWidth = 0.0f;
    float m_waveformHeight = 0.0f;
  };

}