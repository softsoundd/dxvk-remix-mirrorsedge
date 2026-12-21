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
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "rtx_option.h"
#include "rtx_resources.h"
#include "rtx_texture.h"
#include "rtx/pass/glass_panel_args.h"
#include "rtx/pass/glass_panels/glass_pane_map.h"

namespace dxvk {

  class DxvkContext;

  // Distorts the mirror-like glass of materials tagged as glass panels (rtx.glassPanelTextures), and bakes the pane maps
  // the distortion finds each pane by out of their roughness textures. See GlassPanels.md.
  class GlassPanels {
  public:
    RTX_OPTION("rtx.glassPanels", bool, enable, true,
               "Distorts the reflections in the mirror-like glass of materials tagged as glass panels (rtx.glassPanelTextures), as real building glass does. "
               "When off, those materials render as they are authored.");
    RTX_OPTION_ARGS("rtx.glassPanels", float, strength, 1.0f,
                    "Scales every distortion of glass panels at once. 0 renders them flat.",
                    args.minValue = 0.0f, args.maxValue = 10.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", float, roughnessThreshold, 0.05f,
                    "The perceptual roughness below which a glass panel material counts as glass. The panes are the areas of the roughness texture below it, "
                    "separated by rougher frames, and the distortion fades out as the roughness rises from half of it to it. "
                    "Mirror reflections (rtx.enablePSRR) need a roughness of about 0.03 or less. Changes bake the pane maps again.",
                    args.minValue = 0.001f, args.maxValue = 1.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", int, paneMapResolution, 512,
                    "The longest side, in texels, of the map of panes baked from each glass panel roughness texture. Higher values keep thinner frames "
                    "between panes, at 8 bytes of video memory per texel. Changes bake the pane maps again.",
                    args.minValue = 64, args.maxValue = GLASS_PANE_MAP_MAX_SIZE);
    RTX_OPTION_ARGS("rtx.glassPanels", int, speckSize, 16,
                    "The size, in pane map texels, up to which a rough speck or scratch inside the glass counts as glass. A speck that counts as a "
                    "frame splits its pane, which shows as thin lines across the pane's reflection. Rough areas longer than this along either axis "
                    "still separate panes, as do frames, which join other frames or the wall around the glass. 0 counts every rough texel as a "
                    "frame. Changes bake the pane maps again.",
                    args.minValue = 0, args.maxValue = GLASS_PANE_MAP_MAX_SPECK_SIZE);
    RTX_OPTION_ARGS("rtx.glassPanels", float, pillowDepthMillimeters, 2.0f,
                    "How far the middle of each pane bows in or out, in millimeters, which bends reflections towards the frames. "
                    "Insulated building glass typically bows a few millimeters.",
                    args.minValue = 0.0f, args.maxValue = 100.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", float, pillowOutwardFraction, 0.5f,
                    "The share of the panes that bow outwards rather than inwards, from 0 to 1.",
                    args.minValue = 0.0f, args.maxValue = 1.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", float, paneTiltMilliradians, 1.0f,
                    "The largest random tilt of each pane in its frame, in milliradians, which offsets each pane's reflection from its neighbours'.",
                    args.minValue = 0.0f, args.maxValue = 50.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", float, rollerWaveAmplitudeMillimeters, 0.05f,
                    "The height of the parallel ripples that tempering rolls into glass (roller waves), in millimeters. They wobble reflected straight lines.",
                    args.minValue = 0.0f, args.maxValue = 10.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", float, rollerWaveLengthMeters, 0.3f,
                    "The distance between roller wave crests, in meters.",
                    args.minValue = 0.01f, args.maxValue = 10.0f);
    RTX_OPTION("rtx.glassPanels", GlassPanelRollerWaveAxis, rollerWaveAxis, GlassPanelRollerWaveAxis::Horizontal,
               "Which way roller wave crests run across each pane. 0: Horizontal, 1: Vertical.");
    RTX_OPTION_ARGS("rtx.glassPanels", float, wavinessMilliradians, 0.5f,
                    "The steepest slope of the slow, irregular warping of each pane, in milliradians.",
                    args.minValue = 0.0f, args.maxValue = 50.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", float, wavinessScaleMeters, 1.5f,
                    "The size of the warps of the waviness, in meters.",
                    args.minValue = 0.01f, args.maxValue = 100.0f);
    RTX_OPTION_ARGS("rtx.glassPanels", float, interiorBrightness, 1.0f,
                    "Scales the brightness of the interior seen through glass panels. The diffuse color that metallic below 1 leaves on mirror-like glass "
                    "stands for that interior. Glass panels keep their mirror reflections over it, which other materials lose with any diffuse color, "
                    "and light it from the volumetric lighting, so it stays free of noise. 0 shows no interior.",
                    args.minValue = 0.0f, args.maxValue = 100.0f);

    struct Status {
      uint32_t paneMapCount = 0;
      uint32_t pendingCount = 0;
      VkDeviceSize bytes = 0;
    };

    // Returns the pane map baked from a roughness texture.
    // Returns an empty TextureRef while it is not baked, and queues the bake.
    // Call it on the CS thread.
    TextureRef getPaneMap(const TextureRef& roughnessTexture, uint32_t frame);

    // Bakes the queued pane maps. Call it once per frame on the CS thread.
    void onFrameEnd(Rc<DxvkContext> ctx, uint32_t frame);

    // Drops the queued bakes, and later releases the pane maps that the next scene's materials do not ask for.
    // Call it on the CS thread when the scene clears.
    void clear(uint32_t frame);

    // Returns a value that changes whenever a pane map is baked. Tagged draws hash it into their preserve path identity,
    // so that their materials pick up a pane map baked after they were created.
    static uint64_t getGeneration() {
      return s_generation.load(std::memory_order_relaxed);
    }

    static void fillShaderParams(GlassPanelArgs& args);

    static void showImguiSettings();

  private:
    struct PaneMapLayout {
      VkExtent3D extent = { 0, 0, 1 };
      VkExtent3D sourceExtent = { 0, 0, 1 };
      uint32_t sourceMip = 0;
      uint32_t sourceFootprint = 1;
    };

    struct Entry {
      Resources::Resource paneMap;
      TextureRef texture;
      // Is kept to bake again once the texture streams in finer mips, which static draws on the preserve path never ask for.
      TextureRef roughnessTexture;
      VkExtent3D extent = { 0, 0, 1 };
      uint32_t sourceFootprint = 1;
      float roughnessThreshold = 0.0f;
      uint32_t speckSize = 0;
      VkDeviceSize bytes = 0;
      // Is m_clearCount when a material last asked for the map.
      uint32_t lastRequestClearCount = 0;
    };

    struct Request {
      TextureRef roughnessTexture;
      uint32_t firstRequestedFrame = 0;
      uint32_t lastRequestedFrame = 0;
    };

    static PaneMapLayout getPaneMapLayout(const DxvkImageView& roughnessView);
    static bool hasBakeMips(const TextureRef& roughnessTexture);
    static bool isBakeOutdated(const Entry& entry, const PaneMapLayout& layout);
    void bake(Rc<DxvkContext>& ctx, XXH64_hash_t key, const Request& request);
    void publishStatus() const;

    std::unordered_map<XXH64_hash_t, Entry> m_entries;
    std::unordered_map<XXH64_hash_t, Request> m_requests;
    VkDeviceSize m_totalBytes = 0;

    // These track the last scene clear. The maps that no material asks for in the frames after it are released.
    uint32_t m_clearCount = 0;
    uint32_t m_lastClearFrame = 0;
    bool m_releaseUnrequestedPending = false;

    inline static std::atomic<uint64_t> s_generation { 0 };
    inline static std::atomic<bool> s_rebakeRequested { false };
    inline static std::mutex s_statusMutex;
    inline static Status s_status;
  };

}
