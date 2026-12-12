/*
* Copyright (c) 2021-2026, NVIDIA CORPORATION. All rights reserved.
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

#include "dxvk_imgui.h"
#include "dxvk_imgui_first_use_guide.h"
#include "imgui.h"
#include "rtx_render/rtx_imgui.h"
#include "dxvk_device.h"
#include "rtx_render/rtx_context.h"
#include "rtx_render/rtx_options.h"
#include "rtx_render/rtx_dlss.h"
#include "rtx_render/rtx_dlss_neural_rendering.h"
#include "rtx_render/rtx_dlfg.h"
#include "rtx_render/rtx_fsr.h"
#include "rtx_render/rtx_fsr_framegen.h"
#include "rtx_render/rtx_ngx_passthrough.h"
#include "rtx_render/rtx_reflex.h"
#include "rtx_render/rtx_anti_lag.h"
#include "rtx_render/rtx_xess.h"
#include "rtx_render/rtx_postFx.h"
#include "rtx_render/rtx_option_layer_gui.h"
#include "../util/util_string.h"

namespace ImGui {
  // Forward declarations for TextSeparator from dxvk_imgui.cpp
  void TextSeparator(const char* text, float pre_width = 10.0f);
}

namespace dxvk {

  // Combo boxes shared with dxvk_imgui.cpp
  extern RemixGui::ComboWithKey<DLSSProfile> dlssProfileCombo;
  extern RemixGui::ComboWithKey<DxvkDLSS::DLSSPreset> dlssRenderPresetCombo;
  extern RemixGui::ComboWithKey<XeSSPreset> xessPresetCombo;
  extern RemixGui::ComboWithKey<FSRPreset> fsrPresetCombo;

  // Combo boxes used only by the user menu
  static RemixGui::ComboWithKey<DlssPreset> dlssPresetCombo{
    "DLSS Preset",
    RemixGui::ComboWithKey<DlssPreset>::ComboEntries{ {
        {DlssPreset::Off, "Disabled"},
        {DlssPreset::On, "Enabled"},
        {DlssPreset::Custom, "Custom"},
    } }
  };

  static RemixGui::ComboWithKey<NisPreset> nisPresetCombo{
    "NIS Preset",
    RemixGui::ComboWithKey<NisPreset>::ComboEntries{ {
        {NisPreset::Performance, "Performance"},
        {NisPreset::Balanced, "Balanced"},
        {NisPreset::Quality, "Quality"},
        {NisPreset::Fullscreen, "Fullscreen"},
    } }
  };

  static RemixGui::ComboWithKey<TaauPreset> taauPresetCombo{
    "TAA-U Preset",
    RemixGui::ComboWithKey<TaauPreset>::ComboEntries{ {
        {TaauPreset::UltraPerformance, "Ultra Performance"},
        {TaauPreset::Performance, "Performance"},
        {TaauPreset::Balanced, "Balanced"},
        {TaauPreset::Quality, "Quality"},
        {TaauPreset::Fullscreen, "Fullscreen"},
    } }
  };

  // Helper functions defined in dxvk_imgui.cpp
  RemixGui::ComboWithKey<UpscalerType>& getUpscalerCombo(DxvkDLSS& dlss, DxvkFSR& fsr);

  void ImGUI::showUserMenu(const Rc<DxvkContext>& ctx) {
    // Target user.conf layer for user menu changes
    RtxOptionLayerTarget layerTarget(RtxOptionEditTarget::User);

    const ImGuiViewport* viewport = ImGui::GetMainViewport();

    ImGui::OpenPopup(m_userGraphicsWindowTitle, ImGuiPopupFlags_NoOpenOverExistingPopup);

    ImGui::SetNextWindowPos(ImVec2(viewport->Size.x * 0.5f - m_userWindowWidth * 0.5f, viewport->Size.y * 0.5f - m_userWindowHeight * 0.5f));
    ImGui::SetNextWindowSize(ImVec2(m_userWindowWidth, 0));
    ImGui::SetNextWindowSizeConstraints(ImVec2(m_userWindowWidth, 0), ImVec2(m_userWindowWidth, m_userWindowHeight));

    // Note: When changing this padding consider:
    // - Checking to ensure text including less visible instances from hover tooltips and etc do not take up more
    // lines such that empty text lines become ineffective (to prevent jittering when text changes).
    // - Updating Dummy elements as they currently are based on half the y padding for spacing consistency.
    constexpr float windowPaddingX = 74.0f;
    constexpr float windowPaddingHalfX = windowPaddingX * 0.5f;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(windowPaddingX, 10));

    // Use the same background color and alpha as other menus, PopupBg has alpha 1 because it's used for combobox popups etc. 
    ImGui::PushStyleColor(ImGuiCol_PopupBg, ImGui::GetStyleColorVec4(ImGuiCol_WindowBg));
    bool pushedPopupBg = true;

    bool basicMenuOpen = RtxOptions::showUI() == UIType::Basic;
    if (ImGui::BeginPopupModal(m_userGraphicsWindowTitle, &basicMenuOpen, ImGuiWindowFlags_AlwaysAutoResize)) {
      // Restore PopupBg
      ImGui::PopStyleColor();
      pushedPopupBg = false;

      // Always display memory stats to user.
      showMemoryStats();

      const int itemWidth = static_cast<int>(largeUiMode() ? m_largeUserWindowWidgeWidth : m_regularUserWindowWidgetWidth);
      const int subItemWidth = static_cast<int>(ImCeil(itemWidth * 0.86f));
      const int subItemIndent = (itemWidth > subItemWidth) ? (itemWidth - subItemWidth) : 0;

      const ImVec2 childSize = ImVec2(ImGui::GetContentRegionAvail().x + windowPaddingX, m_userWindowHeight * 0.63f);
      const static ImGuiTabBarFlags tab_bar_flags = ImGuiTabBarFlags_NoCloseWithMiddleMouseButton;
      const static ImGuiTabItemFlags tab_item_flags = ImGuiTabItemFlags_NoCloseWithMiddleMouseButton;

      ImGui::PopStyleVar();

      auto beginTabChild = [&windowPaddingHalfX, &childSize, &itemWidth](const char* tabID) -> void {
        // Make child window start at the same X offset as the tab bar separator
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() - windowPaddingHalfX);

        // Make widgets within the child start at the same X offset as widgets outside of the child
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(windowPaddingHalfX, 10));
        ImGui::BeginChild(tabID, childSize, true);

        ImGui::PushItemWidth(static_cast<float>(itemWidth));
        };

      auto endTabChild = []() -> void {
        ImGui::PopItemWidth();
        ImGui::PopStyleVar();
        ImGui::EndChild();
        };


      if (ImGui::BeginTabBar("Settings Tabs", tab_bar_flags)) {
        if (ImGui::BeginTabItem("General", nullptr, tab_item_flags)) {
          beginTabChild("##tab_child_general");
          showUserGeneralSettings(ctx, subItemWidth, subItemIndent);
          endTabChild();
          ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Graphics", nullptr, tab_item_flags)) {
          beginTabChild("##tab_child_graphics");
          showUserRenderingSettings(ctx, subItemWidth, subItemIndent);
          endTabChild();
          ImGui::EndTabItem();
        }

        RtxHdr& hdr = ctx->getCommonObjects()->metaHdr();
        if (hdr.hasContent() && ImGui::BeginTabItem("HDR", nullptr, tab_item_flags)) {
          beginTabChild("##tab_child_hdr");
          hdr.showImguiUserSettings();
          endTabChild();
          ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Permissions", nullptr, tab_item_flags)) {
          beginTabChild("##tab_child_permissions");
          ImGuiFirstUseGuide::showPermissionsUI();
          endTabChild();
          ImGui::EndTabItem();
        }

        ImGui::EndTabBar();
      }

      ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(windowPaddingHalfX, 10));
      ImGui::Dummy(ImVec2(0.0f, 0.0f));

      // Center align - 3 buttons now
      const ImVec2 buttonSize = ImVec2((ImGui::GetWindowSize().x - windowPaddingX) / 3 - ImGui::GetStyle().ItemSpacing.x * 2 / 3, 36);

      // Make child window start at X offset of tab bar separator
      ImGui::SetCursorPosX(ImGui::GetCursorPosX() - windowPaddingHalfX);

      if (ImGui::Button("Developer Settings Menu", buttonSize)) {
        switchMenu(UIType::Advanced);
      }

      ImGui::SameLine();

      const RtxOptionLayer* userLayer = RtxOptionLayer::getUserLayer();
      const bool unsavedChanges = userLayer && userLayer->hasUnsavedChanges();
      
      // Disable button when no unsaved changes
      ImGui::BeginDisabled(!unsavedChanges);
      
      if (unsavedChanges) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.7f, 0.35f, 0.14f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.78f, 0.43f, 0.22f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyle().Colors[ImGuiCol_ButtonHovered]);
      }

      if (ImGui::Button("Save Settings", buttonSize)) {
        const_cast<RtxOptionLayer*>(userLayer)->save();
      }

      if (unsavedChanges) {
        ImGui::PopStyleColor(3);
      }
      
      ImGui::EndDisabled();
      
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        if (unsavedChanges) {
          // Only build the expensive tooltip when hovered
          std::string tooltip = OptionLayerUI::renderToString(userLayer, "user.conf");
          tooltip += "\nSome settings may only take effect on next launch.";
          RemixGui::SetTooltipUnformatted(tooltip.c_str());
        } else {
          RemixGui::SetTooltipUnformatted("No unsaved changes in user.conf.\nSome settings may only take effect on next launch.");
        }
      }
      
      ImGui::SameLine();
      
      // Clear User Settings button
      if (ImGui::Button("Delete All User Settings", buttonSize)) {
        if (userLayer) {
          userLayer->removeFromAllOptions();
        }
      }
      RemixGui::SetTooltipToLastWidgetOnHover("Resets all user settings to their default values.");

      ImGui::EndPopup();
    }

    if (pushedPopupBg) {
      ImGui::PopStyleColor();
    }

    // Close via titlebar close button
    if (!basicMenuOpen) {
      switchMenu(UIType::None);
    }

    ImGui::PopStyleVar();
  }

  void ImGUI::showUserGeneralSettings(
    const Rc<DxvkContext>& ctx,
    const int subItemWidth,
    const int subItemIndent) {
    auto common = ctx->getCommonObjects();
    DxvkDLSS& dlss = common->metaDLSS();
    DxvkDLFG& dlfg = common->metaDLFG();
    DxvkFSR& fsr = common->metaFSR();
    DlssNeuralRendering& dlssNeuralRendering = common->metaDlssNeuralRendering();
    const RtxReflex& reflex = m_device->getCommon()->metaReflex();

    const bool ngxInitializing = !common->metaNGXContext().isInitializationComplete();
    const bool dlssSupported = ngxInitializing || dlss.supportsDLSS();
    const bool dlfgSupported = ngxInitializing || dlfg.supportsDLFG();
    const bool fsrFrameGenSupported = common->metaFSRFrameGen().isSupported();
    const bool dlssNeuralRenderingSupported = ngxInitializing || dlssNeuralRendering.supportsDlssNeuralRendering();
    const bool reflexInitialized = reflex.reflexInitialized();
    const bool antiLagSupported = common->metaAntiLag().isSupported();

    // Describe the tab

    ImGui::TextWrapped("Anti-aliasing, upscaling, neural rendering, frame generation and latency reduction settings.");

    ImGui::Dummy(ImVec2(0.0f, 5.0f));

    // Preset Settings

    if (dlssSupported) {
      const DlssPreset prevDlssPreset = RtxOptions::dlssPreset();

      ImGui::TextSeparator("Preset Settings");

      dlssPresetCombo.getKey(&RtxOptions::dlssPresetObject());

      // Revert back to default DLSS settings when switch from Off to Custom
      if (prevDlssPreset == DlssPreset::Off && RtxOptions::dlssPreset() == DlssPreset::Custom) {
        RtxOptions::resetUpscaler();
      }

      RtxOptions::updateUpscalerFromDlssPreset();
    }

    // Note: Disable all settings in this section beyond the preset when a non-Custom DLSS preset is in use,
    // but only when DLSS is actually supported.
    // Note: This is stored as a bool and applied in a SetDisabled per-section so that the section labels do not get disabled
    // (as this changes the color of the line and text which is undesirable).
    const bool disableNonPresetSettings = RtxOptions::dlssPreset() != DlssPreset::Custom && dlssSupported;

    // Upscaling Settings

    ImGui::Dummy(ImVec2(0.0f, 3.0f));
    ImGui::TextSeparator("Upscaling Settings");

    {
      ImGui::BeginDisabled(disableNonPresetSettings);

      // Upscaler Type

      // Note: Use a different combo box without DLSS's upscaler listed if DLSS overall is unsupported.
      if (dlss.supportsDLSS()) {
        getUpscalerCombo(dlss, fsr).getKey(&RtxOptions::upscalerTypeObject());
      }
      
      ImGui::PushItemWidth(static_cast<float>(subItemWidth));
      ImGui::Indent(static_cast<float>(subItemIndent));

      if (!dlss.supportsDLSS()) {
        getUpscalerCombo(dlss, fsr).getKey(&RtxOptions::upscalerTypeObject());
      }

      // Upscaler Preset


      switch (RtxOptions::upscalerType()) {
        case UpscalerType::DLSS: {
          // Keep these editable when the combined DLSS preset grays the section out.
          // The mode drives ScreenPercentage through rtx.ngxPassthrough.driveGameScreenPercentage.
          ImGui::EndDisabled();
          dlssRenderPresetCombo.getKey(&DxvkDLSS::presetObject());

          {
            RemixGui::RtxOptionUxWrapper wrapper(&RtxOptions::qualityDLSSObject());
            DLSSProfile mode = RtxOptions::qualityDLSS();

            // The combo also reports picking the current mode, which changes nothing.
            if (dlssProfileCombo.getKey(&mode) && mode != RtxOptions::qualityDLSS()) {
              RemixGui::CheckRtxOptionPopups(&RtxOptions::qualityDLSSObject());
              RtxOptions::qualityDLSS.setDeferred(mode);

              // The DLSS preset reapplies its mode every frame, so another mode switches it to Custom.
              if (RtxOptions::dlssPreset() == DlssPreset::On) {
                RemixGui::CheckRtxOptionPopups(&RtxOptions::dlssPresetObject());
                RtxOptions::dlssPreset.setDeferred(DlssPreset::Custom);
              }
            }
          }

          common->metaNgxPassthrough().showImguiStatusLine();
          ImGui::BeginDisabled(disableNonPresetSettings);
          break;
        }
        case UpscalerType::NIS: {
          nisPresetCombo.getKey(&RtxOptions::nisPresetObject());
          RtxOptions::updateUpscalerFromNisPreset();

          // Display NIS Upscaling Information

          auto resolutionScale = RtxOptions::resolutionScale();

          ImGui::TextWrapped(str::format("NIS Resolution Scale: ", resolutionScale).c_str());

          break;
        }
        case UpscalerType::TAAU: {
          taauPresetCombo.getKey(&RtxOptions::taauPresetObject());
          RtxOptions::updateUpscalerFromTaauPreset();

          // Display TAA-U Upscaling Information

          auto resolutionScale = RtxOptions::resolutionScale();

          ImGui::TextWrapped(str::format("TAA-U Resolution Scale: ", resolutionScale).c_str());

          break;
        }
        case UpscalerType::XeSS: {
          xessPresetCombo.getKey(&DxvkXeSS::XessOptions::presetObject());

          // Show resolution slider only for Custom preset
          if (DxvkXeSS::XessOptions::preset() == XeSSPreset::Custom) {
            RemixGui::SliderFloat("Resolution Scale", &RtxOptions::resolutionScaleObject(), 0.1f, 1.0f, "%.2f");
          }

          // Display XeSS internal resolution
          uint32_t inputWidth;
          uint32_t inputHeight;
          ctx->getCommonObjects()->metaNgxPassthrough().getXeSSInputResolution(
            uint32_t(ImGui::GetIO().DisplaySize.x),
            uint32_t(ImGui::GetIO().DisplaySize.y),
            inputWidth, inputHeight);
          ImGui::TextWrapped("Render Resolution: %s", RemixGui::FormatResolution(inputWidth, inputHeight).c_str());

          break;
        }
        case UpscalerType::FSR: {
          fsrPresetCombo.getKey(&DxvkFSR::presetObject());
          // AMD recommends a sharpening slider next to the quality mode.
          RemixGui::SliderFloat("Sharpness", &DxvkFSR::sharpnessObject(), 0.0f, 1.0f, "%.2f");
          common->metaNgxPassthrough().showImguiStatusLine();

          break;
        }
        case UpscalerType::None: {
          // No custom UI here.
          break;
        }
      }

      ImGui::Unindent(static_cast<float>(subItemIndent));
      ImGui::PopItemWidth();

      ImGui::EndDisabled();
    }

    // Neural Rendering Settings

    const std::string& dlssNeuralRenderingReason = common->metaNGXContext().getDlssNeuralRenderingNotSupportedReason();

    if (dlssNeuralRenderingSupported) {
      ImGui::Dummy(ImVec2(0.0f, 3.0f));
      ImGui::TextSeparator("Neural Rendering Settings");

      RemixGui::Checkbox("Enable DLSS Neural Rendering", &DlssNeuralRendering::enableObject());

      if (DlssNeuralRendering::enable()) {
        ImGui::PushItemWidth(static_cast<float>(subItemWidth));
        ImGui::Indent(static_cast<float>(subItemIndent));

        dlssNeuralRendering.showDlssNeuralRenderingImguiTuning();

        ImGui::Unindent(static_cast<float>(subItemIndent));
        ImGui::PopItemWidth();
      }
    } else if (!dlssNeuralRenderingReason.empty()) {
      ImGui::Dummy(ImVec2(0.0f, 3.0f));
      ImGui::TextSeparator("Neural Rendering Settings");
      ImGui::TextWrapped("%s", dlssNeuralRenderingReason.c_str());
    }

    // Frame Generation Settings

    if (dlfgSupported || fsrFrameGenSupported) {
      ImGui::Dummy(ImVec2(0.0f, 3.0f));
      ImGui::TextSeparator("Frame Generation Settings");
      showFrameGenerationOptions(ctx);
    }

    // Latency Reduction Settings

    if (reflexInitialized || antiLagSupported) {
      ImGui::Dummy(ImVec2(0.0f, 3.0f));
      ImGui::TextSeparator("Latency Reduction Settings");

      {
        ImGui::BeginDisabled(disableNonPresetSettings);

        // Note: Option to toggle the stats window is set to false here as this window is currently
        // set up to display only when the "advanced" developer settings UI is active.
        showReflexOptions(ctx, false);
        showAntiLagOptions();

        ImGui::EndDisabled();
      }

      // The DLSS presets do not set Frame Warp, so it stays editable while one is selected.
      common->metaFrameWarp().showImguiUserSettings();
    }

    ImGui::Dummy(ImVec2(0.0f, 5.0f));
  }

  void ImGUI::showUserRenderingSettings(
    const Rc<DxvkContext>& ctx,
    const int subItemWidth,
    const int subItemIndent) {
    auto common = ctx->getCommonObjects();
    DxvkPostFx& postFx = common->metaPostFx();

    ImGui::TextWrapped("Post-processing and display settings for the NGX passthrough pipeline.");

    ImGui::Dummy(ImVec2(0.0f, 5.0f));

    ImGui::TextSeparator("Post Effect Settings");

    {
      RemixGui::Checkbox("Enable Post Effects", &postFx.enableObject());

      ImGui::PushItemWidth(static_cast<float>(subItemWidth));
      ImGui::Indent(static_cast<float>(subItemIndent));

      ImGui::BeginDisabled(!postFx.enable());

      RemixGui::Checkbox("Enable Motion Blur", &postFx.enableMotionBlurObject());
      if (postFx.enableMotionBlur()) {
        ImGui::Indent(static_cast<float>(subItemIndent));
        RemixGui::Combo("Motion Blur Quality", &postFx.motionBlurModeObject(), "Legacy\0Cinematic\0");
        if (postFx.motionBlurMode() == MotionBlurMode::Cinematic) {
          RemixGui::DragFloat("Shutter Angle", &postFx.motionBlurShutterAngleObject(), 1.0f, 0.0f, 360.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
        }
        ImGui::Unindent(static_cast<float>(subItemIndent));
      }
      RemixGui::Checkbox("Enable Chromatic Aberration", &postFx.enableChromaticAberrationObject());
      RemixGui::Checkbox("Enable Vignette", &postFx.enableVignetteObject());

      ImGui::EndDisabled();

      ImGui::Unindent(static_cast<float>(subItemIndent));
      ImGui::PopItemWidth();
    }

    ImGui::Dummy(ImVec2(0.0f, 3.0f));
    ImGui::TextSeparator("Other Settings");

    {
      showVsyncOptions(true);
    }

    ImGui::Dummy(ImVec2(0.0f, 5.0f));
  }

} // namespace dxvk
