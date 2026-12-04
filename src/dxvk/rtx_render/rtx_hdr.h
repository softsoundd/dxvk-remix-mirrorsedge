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

#include <atomic>
#include <string>

#include "../dxvk_include.h"
#include "rtx_common_object.h"
#include "rtx_option.h"
#include "../../util/util_hdr_display.h"
#include "../../util/thread.h"

namespace dxvk {

  class DxvkContext;
  class DxvkDevice;

  // Says why the HDR pipeline is off. It is decided once, when the game creates its device.
  enum class HdrLaunchState : uint32_t {
    Undecided,
    Active,
    NoContent,
    Disabled,
    DisplayNotHdr,
    NoColorSpaceSupport,
  };

  // Lets the content provider report what it changed, for the menus.
  struct HdrContentStatus {
    // Names the tone-mapping look in effect.
    std::string look;
    bool faithfulLumaDetected = false;
    uint32_t replacedShaders = 0;
    uint32_t upgradedTargets = 0;
  };

  // Holds the options of the Mirror's Edge content provider, which live here so the menus can show them.
  struct HdrMirrorsEdgeOptions {
    RTX_OPTION("rtx.hdr.mirrorsEdge", bool, enable, false,
               "Lets HDR replace Mirror's Edge's post-processing shaders and render its 8-bit targets in 16-bit float. "
               "The Mirror's Edge profile turns it on.");
    RTX_OPTION("rtx.hdr.mirrorsEdge", bool, sdrReference, false,
               "Diagnostic: shows the game's shipped SDR picture at game brightness inside the HDR output, "
               "for comparison with the HDR picture.");
    RTX_OPTION("rtx.hdr.mirrorsEdge", int, lookModel, 2,
               "Diagnostic override of the tone-mapping look. 0: Auto (follows the installed shaders), 1: Vanilla, 2: Faithful Luma.\n"
               "Faithful Luma keeps the hue of bright colours and whitens only light sources, where the vanilla look clips each "
               "channel as the shipped game did.");
    RTX_OPTION("rtx.hdr.mirrorsEdge", int, exposureModel, 2,
               "Diagnostic override of the auto exposure. 0: Auto (follows the installed shaders), 1: Vanilla, 2: Faithful Luma.\n"
               "Faithful Luma keeps the shipped meter and clamps but lands on its target, where the shipped exposure "
               "settles short of it by an amount that depends on history and frame rate.");
    RTX_OPTION("rtx.hdr.mirrorsEdge", int, bloomModel, 2,
               "Diagnostic override of the bloom extraction. 0: Auto (follows the installed shaders), 1: Vanilla, 2: Faithful Luma.\n"
               "Faithful Luma blooms only the light above display white, in its own colour.");
    RTX_OPTION("rtx.hdr.mirrorsEdge", bool, hdrReflections, true,
               "Extends the highlights of planar reflections and other scene captures: the reflection of a highlight is brightened "
               "by as much as HDR brightens the highlight itself, judged with the main view's exposure. "
               "What the main view shows below SDR white stays as the game writes it.\n"
               "Off, for comparison, keeps scene captures exactly as the game writes them, clipped at SDR white.");
    RTX_OPTION("rtx.hdr.mirrorsEdge", bool, showReflectionHighlights, false,
               "Diagnostic: paints scene captures in 16-bit float while HDR reflections are on. Magenta marks the highlights "
               "they extend, brighter for more gain. Cyan marks light the capture clips that the main view shows below "
               "SDR white, which stays as the game writes it.");
    RTX_OPTION("rtx.hdr.mirrorsEdge", bool, logShaderHashes, false,
               "Diagnostic: writes the CRC32 and constant names of every pixel shader the game creates to the log, "
               "the IDs replacement shaders are keyed on.");
  };

  /**
   * \brief HDR output
   *
   * Owns the HDR state of the runtime: the launch decision, the display's HDR state,
   * the swap chain encoding, and the pass that encodes the game's HDR intermediate for it.
   * See documentation/Hdr.md.
   */
  class RtxHdr : public CommonDeviceObject {
  public:
    explicit RtxHdr(DxvkDevice* device);

    // Decides whether the HDR pipeline runs for this session, and returns the decision.
    // The content provider calls this once, before the game creates any render target.
    bool decideLaunch(HWND window, bool hasContent);

    // Returns whether this session runs the HDR pipeline, whatever the swap chain currently is.
    bool pipelineActive() const {
      return m_launchState.load() == HdrLaunchState::Active;
    }

    // Returns whether the game has HDR content, so the HDR settings apply to it.
    bool hasContent() const {
      const HdrLaunchState state = m_launchState.load();
      return state != HdrLaunchState::Undecided && state != HdrLaunchState::NoContent;
    }

    // Polls the display of the window. A full query only runs when the display configuration changed,
    // the window changed monitors, or a few seconds passed.
    // Returns true when the swap chain has to be recreated because HDR output was turned on or off.
    bool updateDisplay(HWND window);

    // Returns whether the next swap chain should be HDR.
    bool wantsHdrOutput() const;

    // Writes the HDR surface formats to place ahead of the SDR ones, and returns their count (at most 3).
    // displayReferredOnly puts HDR10 first, for a presenter whose consumer only takes colour in 0 to 1,
    // such as DLSS Frame Generation, which does not take scRGB.
    uint32_t getHdrSurfaceFormats(VkSurfaceFormatKHR* pFormats, bool displayReferredOnly) const;

    // Records the format of the swap chain the presenter created.
    void setOutputSurfaceFormat(const VkSurfaceFormatKHR& format);

    VkSurfaceFormatKHR outputSurfaceFormat() const;

    // Returns whether the swap chain is HDR, which is when the encode pass runs.
    bool isOutputHdr() const;

    // Returns the peak the output rolls off toward, which is the option when it is set.
    // Returns the display's peak when the option is not set.
    // Returns 1000 nits when the display reports no plausible peak either.
    float peakNits() const;

    // Returns the brightness of the game's white, clamped to the peak.
    float gameNits() const;

    // Returns the brightness of UI white, clamped to the peak.
    float uiNits() const;

    VkHdrMetadataEXT buildMetadata() const;

    void setContentStatus(const HdrContentStatus& status);

    // Clears the SDR overlay that ImGui and the HUD draw into while HDR output is on, and binds it as the render target.
    void beginOverlay(DxvkContext* ctx, VkExtent2D extent);

    // Encodes the intermediate in srcView into dstView for the current swap chain, over the overlay if asked.
    // An empty rectangle covers its whole image.
    void encode(DxvkContext* ctx,
                const Rc<DxvkImageView>& dstView, VkRect2D dstRect,
                const Rc<DxvkImageView>& srcView, VkRect2D srcRect,
                bool useOverlay);

    // Encodes srcView into dstView of the same size, without the overlay. It is a compute pass,
    // so it can run in the middle of the game's frame. dstView needs storage usage.
    void encodeCompute(DxvkContext* ctx, const Rc<DxvkImageView>& dstView, const Rc<DxvkImageView>& srcView);

    // Turns the HDR intermediate in view into the SDR picture in place, for a pass that takes SDR colour.
    // The game's white becomes 1, and each channel clips there, as an SDR swap chain clips it.
    // view needs storage usage.
    void prepareSdrPass(DxvkContext* ctx, const Rc<DxvkImageView>& view);

    // Turns the result of a pass that took the SDR picture back into the HDR intermediate in place.
    // original is the intermediate the picture was prepared from, which the pass's change is applied to.
    // view needs storage usage, and original needs sampled usage.
    void restoreSdrPass(DxvkContext* ctx, const Rc<DxvkImageView>& view, const Rc<DxvkImageView>& original);

    // Shows the HDR tab of the user menu.
    void showImguiUserSettings();

    // Shows the HDR section of the developer menu, which has the user menu's calibration too.
    void showImguiSettings();

    RTX_OPTION_ARGS("rtx.hdr", bool, enable, true,
                    "Uses HDR when Windows has HDR turned on for the game's display and the game has an HDR content provider. "
                    "Turning it off switches to the SDR picture. Turning it back on works straight away if the game started in HDR, "
                    "and otherwise at the next launch.",
                    args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION_ARGS("rtx.hdr", float, peakBrightness, 0.0f,
                    "Peak brightness of the display in nits, which highlights roll off toward. "
                    "0 uses the peak the display reports, which includes the Windows HDR Calibration result, or 1000 when it reports none.",
                    args.minValue = 0.0f,
                    args.maxValue = 10000.0f,
                    args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION_ARGS("rtx.hdr", float, gameBrightness, 203.0f,
                    "Brightness of the game's white in nits (paper white). 203 is the BT.2408 HDR reference white.",
                    args.minValue = 80.0f,
                    args.maxValue = 500.0f,
                    args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION_ARGS("rtx.hdr", float, uiBrightness, 203.0f,
                    "Brightness of the game's HUD and menus, and of the Remix menu, in nits. "
                    "The default equals the game's white, as in the SDR original.",
                    args.minValue = 80.0f,
                    args.maxValue = 500.0f,
                    args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION("rtx.hdr", bool, dlssNrHighlightRecovery, true,
               "Blends the highlights above the game's white back toward their original values after DLSS-NR runs on the HDR image, "
               "reaching them at rtx.hdr.dlssNrHighlightRecoveryEnd. DLSS-NR takes SDR colour, so it only sees these highlights "
               "clipped at the game's white.");
    RTX_OPTION_ARGS("rtx.hdr", float, dlssNrHighlightRecoveryEnd, 1.25f,
                    "Where DLSS-NR highlight recovery reaches the original, in multiples of the game's white in the gamma 2.2 "
                    "intermediate. Recovery starts at the game's white. 1.25 is about 1.6 times the game's white in light.",
                    args.minValue = 1.01f,
                    args.maxValue = 4.0f);
    RTX_OPTION("rtx.hdr", int, outputFormat, 1,
               "HDR swap chain encoding. 0: scRGB (16-bit float), falling back to HDR10 when the display does not offer scRGB, "
               "and HDR10 while DLSS Frame Generation is on, which does not take scRGB. 1: HDR10 (10-bit PQ, dithered), the "
               "signal HDR displays receive, at half the bandwidth of scRGB.");

  private:
    HdrDisplayCache m_displayCache;
    std::atomic<HdrLaunchState> m_launchState = { HdrLaunchState::Undecided };
    std::atomic<bool> m_lastWantsHdr = { false };
    std::atomic<int> m_lastOutputFormatOption = { 0 };
    std::atomic<VkFormat> m_outputFormat = { VK_FORMAT_UNDEFINED };
    std::atomic<VkColorSpaceKHR> m_outputColorSpace = { VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };

    mutable dxvk::mutex m_statusMutex;
    HdrContentStatus m_contentStatus;

    Rc<DxvkImage> m_overlayImage;
    Rc<DxvkImageView> m_overlayView;

    void createOverlay(VkExtent2D extent);

    void dispatchSdrBridge(DxvkContext* ctx, const Rc<DxvkImageView>& view, const Rc<DxvkImageView>& original);

    // Shows the calibration settings, which both menus have.
    void showImguiCalibration();
  };

}
