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

#include <exception>
#include <iostream>

#include "../../../src/d3d9/d3d9_rtx.h"
#include "../../../src/dxvk/rtx_render/rtx_option_manager.h"
#include "../../../src/dxvk/rtx_render/rtx_pathtracer_gbuffer.h"
#include "../../../src/dxvk/rtx_render/rtx_resources.h"
#include "../../test_utils.h"

namespace dxvk {
  Logger Logger::s_instance("test_rtx_feature_options.log");

  namespace {
    void require(bool condition, const char* message) {
      if (!condition) {
        throw DxvkError(message);
      }
    }

    void testMirrorsEdgeOptions() {
      require(D3D9Rtx::isMirrorsEdgeExecutable("MiRrOrSeDgE.EXE"), "Game detection must ignore case");
      for (const char* pName : { "MirrorsEdgeCatalyst.exe", "NotMirrorsEdge.exe", "MirrorsEdge.exe.bak", "" }) {
        require(!D3D9Rtx::isMirrorsEdgeExecutable(pName), "Game detection must match the complete executable name");
      }

      const auto* pLayer = RtxOptionLayer::getRtxConfLayer();
      auto& mode = RtxOptions::tonemappingModeObject();
      const bool mirrorsEdge = D3D9Rtx::isMirrorsEdgeExecutable(env::getExeName());
      mode.setDeferred(TonemappingMode::MirrorsEdge, pLayer);
      for (bool ue3 : { true, false, true }) {
        D3D9Rtx::ue3EngineMode.setDeferred(ue3, pLayer);
        RtxOptionManager::applyPendingValues(nullptr, false);
        const bool enabled = ue3 && mirrorsEdge;
        require(D3D9Rtx::isMirrorsEdgeEnabled() == enabled, "Mirror's Edge requires both the game executable and UE3 mode");
        require(mode() == (enabled ? TonemappingMode::MirrorsEdge : TonemappingMode::Local), "Unexpected tonemapping fallback");
        const auto* pStored = mode.getGenericValue(pLayer);
        require(pStored && pStored->i == static_cast<int>(TonemappingMode::MirrorsEdge), "Fallback changed the configured mode");
      }

      for (const auto sharedMode : { TonemappingMode::Global, TonemappingMode::Local }) {
        mode.setDeferred(sharedMode, pLayer);
        RtxOptionManager::applyPendingValues(nullptr, false);
        require(mode() == sharedMode, "Global and Local must remain available in UE3 mode");
      }
      D3D9Rtx::ue3EngineMode.disableLayerValue(pLayer);
      mode.disableLayerValue(pLayer);
      RtxOptionManager::applyPendingValues(nullptr, false);
      std::cout << "Mirror's Edge option availability: PASSED" << std::endl;
    }

    void testTextureCategorySnapshots() {
      constexpr XXH64_hash_t kMaterial = 0xfedcba9876543210ull;
      const auto* pLayer = RtxOptionLayer::getRtxConfLayer();
      auto& glass = RtxOptions::glassPanelTexturesObject();
      auto& shadows = RtxOptions::cullBackfacesInShadowTexturesObject();
      auto& mode = RtxOptions::tonemappingModeObject();
      const auto rebuild = [](TextureCategoryTable& table) {
        std::lock_guard<std::mutex> lock(RtxOptionImpl::getUpdateMutex());
        table.rebuild();
      };

      const uint64_t generation = RtxOptionImpl::getHashSetGeneration();
      glass.addHash(kMaterial, pLayer);
      shadows.addHash(kMaterial, pLayer);
      RtxOptionManager::applyPendingValues(nullptr, false);
      const uint64_t taggedGeneration = RtxOptionImpl::getHashSetGeneration();
      require(taggedGeneration != generation, "New tags should invalidate the frame snapshot");

      TextureCategoryTable first;
      rebuild(first);
      DrawCallState draw;
      draw.modifyCategoryFlags().set(InstanceCategories::WorldUI);
      draw.modifyMaterialData().setHashOverride(kMaterial);
      draw.isUsingRaytracedRenderTarget = true;
      draw.setupCategoriesForTexture(first);
      require(draw.getCategoryFlags().all(InstanceCategories::GlassPanels, InstanceCategories::CullBackfacesInShadows,
                                          InstanceCategories::WorldUI, InstanceCategories::IgnoreOpacityMicromap),
              "Texture tags must preserve existing categories and render target flags");
      require(first.getCategories(kEmptyHash).isClear(), "An empty hash must never match a texture tag");

      mode.setDeferred(mode() == TonemappingMode::Global ? TonemappingMode::Local : TonemappingMode::Global, pLayer);
      RtxOptionManager::applyPendingValues(nullptr, false);
      require(RtxOptionImpl::getHashSetGeneration() == taggedGeneration, "Scalar changes should not invalidate tags");

      glass.clearHash(kMaterial, pLayer);
      RtxOptionManager::applyPendingValues(nullptr, false);
      TextureCategoryTable second;
      rebuild(second);
      require(!second.getCategories(kMaterial).test(InstanceCategories::GlassPanels)
              && second.getCategories(kMaterial).test(InstanceCategories::CullBackfacesInShadows),
              "Removing a tag must preserve the other tags for the same material");
      require(first.getCategories(kMaterial).test(InstanceCategories::GlassPanels),
              "Refreshing one device must not change another device's snapshot");

      shadows.clearHash(kMaterial, pLayer);
      mode.disableLayerValue(pLayer);
      RtxOptionManager::applyPendingValues(nullptr, false);
      std::cout << "Texture category snapshots: PASSED" << std::endl;
    }

    void testAovRequestsPreserveUserOptions() {
      Resources resources(nullptr);
      const auto* userLayer = RtxOptionLayer::getUserLayer();
      for (bool configured : { false, true }) {
        Resources::enableRawAovOutputs.setDeferred(configured, userLayer);
        Resources::enableCoverageAov.setDeferred(configured, userLayer);
        RtxOptionManager::applyPendingValues(nullptr, false);
        resources.setAovRequests(kRawAovNormal, false);
        require(resources.rawAovEnabled(kRawAovNormal)
                && resources.rawAovEnabled(kRawAovWorldPosition) == configured
                && resources.rawAovEnabled(kRawAovTexcoords) == configured,
                "Normal-only requests must not enable unused raw AOVs");
        resources.setAovRequests(kRawAovAll, true);
        require(resources.rawAovEnabled(kRawAovAll) && resources.coverageAovEnabled(), "Bound AOVs must be enabled");
        require(Resources::enableRawAovOutputs() == configured && Resources::enableCoverageAov() == configured,
                "AOV requests must not modify user settings");
        Resources::enableRawAovOutputs.setDeferred(!configured, userLayer);
        Resources::enableCoverageAov.setDeferred(!configured, userLayer);
        RtxOptionManager::applyPendingValues(nullptr, false);
        require(resources.rawAovEnabled(kRawAovAll) && resources.coverageAovEnabled(),
                "Bound AOVs must remain enabled when user settings change");
        resources.setAovRequests(0, true);
        require(resources.rawAovEnabled(kRawAovAll) == !configured && resources.coverageAovEnabled(),
                "Raw and coverage requests must be independent");
        resources.setAovRequests(0, false);
        require(resources.rawAovEnabled(kRawAovAll) == !configured && resources.coverageAovEnabled() == !configured,
                "Releasing AOVs must preserve configured outputs");
      }
      Resources::enableRawAovOutputsObject().disableLayerValue(userLayer);
      Resources::enableCoverageAovObject().disableLayerValue(userLayer);
      RtxOptionManager::applyPendingValues(nullptr, false);
      std::cout << "AOV requests preserve user settings: PASSED" << std::endl;
    }

    void testGbufferPSRMode() {
      using Mode = DxvkPathtracerGbuffer::PSRMode;
      RaytraceArgs args = {};
      const auto check = [&args](Mode uncached, Mode cached, const char* message, bool hasPortals = false) {
        require(DxvkPathtracerGbuffer::selectPSRMode(args, false, hasPortals) == uncached &&
                DxvkPathtracerGbuffer::selectPSRMode(args, true, hasPortals) == cached, message);
      };

      args.enableSeparateUnorderedApproximations = true;
      check(Mode::Disabled, Mode::Disabled, "PSR must be off without either lobe");

      args.enablePSRR = true;
      check(Mode::Prepare, Mode::DenseInline, "Only uncached rays can defer PSR");
      args.enablePSRR = false;
      args.enablePSTR = true;
      check(Mode::Prepare, Mode::DenseInline, "Transmission alone can use the dense shader");
      args.waterSimArgs.enable = true;
      check(Mode::Inline, Mode::DenseInline, "Water refraction must sample inline");
      args.waterSimArgs.enable = false;

      args.enablePSRR = true;
      check(Mode::Prepare, Mode::DenseInline, "Both PSR lobes can use the dense shader");
      check(Mode::Prepare, Mode::Inline, "An unpaired portal still needs its mask shaded", /* hasPortals = */ true);
      args.eyeArgs.enableEyes = true;
      check(Mode::Prepare, Mode::Inline, "Eye shading rules out the dense shader");
      args.eyeArgs.enableEyes = false;
      args.enableSeparateUnorderedApproximations = false;
      check(Mode::Prepare, Mode::Inline, "The dense shader needs a separate unordered scene");
      args.enableSeparateUnorderedApproximations = true;

      args.enableRaytracedRenderTarget = true;
      check(Mode::Inline, Mode::Inline, "Camera surfaces need their own payload");
      args.enableRaytracedRenderTarget = false;
      for (const auto mode : { SparseRenderingMode::Uniform, SparseRenderingMode::Importance }) {
        args.sparseRenderingArgs.mode = mode;
        check(Mode::Inline, Mode::Inline, "Inactive pixels have no GBuffer material");
      }
      std::cout << "GBuffer PSR mode selection: PASSED" << std::endl;
    }
  }
}

int main() {
  try {
    dxvk::RtxOptionLayer::initializeSystemLayers();
    dxvk::RtxOptionImpl::setInitialized(true);
    dxvk::RtxOptionManager::markOptionsWithCallbacksDirty();
    dxvk::RtxOptionManager::applyPendingValues(nullptr, true);
    dxvk::testMirrorsEdgeOptions();
    dxvk::testTextureCategorySnapshots();
    dxvk::testAovRequestsPreserveUserOptions();
    dxvk::testGbufferPSRMode();
  } catch (const dxvk::DxvkError& error) {
    std::cerr << "TEST FAILED: " << error.message() << std::endl;
    return -1;
  } catch (const std::exception& error) {
    std::cerr << "TEST FAILED: " << error.what() << std::endl;
    return -1;
  }
  return 0;
}
