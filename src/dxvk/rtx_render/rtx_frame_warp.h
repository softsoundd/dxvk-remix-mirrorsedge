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
#include <atomic>
#include <cstdint>
#include <memory>

#include "../dxvk_include.h"
#include "../util/util_export_macros.h"
#include "rtx_common_object.h"
#include "rtx_constants.h"
#include "rtx_option.h"
#include "rtx_resources.h"

// The bridge server calls this before each present, with the times the game read the mouse as QPC ticks.
// Zero stands for no read, and for a read the Remix menu emptied.
extern "C" REMIXAPI void REMIXAPI_CALL remixinternal_SetFrameWarpMouseReads(int64_t latestTicks, int64_t previousTicks);

namespace dxvk {

  class DxvkBarrierSet;
  class NGXLatewarpContext;
  class RtCamera;
  class RtxContext;
  class RtxFrameWarpGate;
  class RtxFrameWarpMouse;

  /**
   * \brief NVIDIA Reflex Frame Warp
   *
   * Turns each finished frame to a newer camera right before it is presented, with NVIDIA's
   * Frame Warp runtime (nvngx_latewarp.dll). The game's UI and the first person meshes stay
   * where they were drawn. See documentation/FrameWarp.md.
   */
  class RtxFrameWarp : public CommonDeviceObject {
  public:
    // Holds when the game read the mouse for a frame, and the read before that, as QPC ticks.
    // Zero stands for no read, and for a read the Remix menu emptied.
    struct MouseReads {
      int64_t latest = 0;
      int64_t previous = 0;
    };

    explicit RtxFrameWarp(DxvkDevice* device);
    ~RtxFrameWarp();

    // Releases the NGX feature and stops the gate thread, which opens any gate the GPU still waits at.
    // NGX shuts down after this.
    void onDestroy();

    // Returns whether the warp runs, which needs it enabled and supported, with no frame generation in use.
    bool isActive() const;

    // Returns the reads the bridge reported with the present being processed. The D3D9 layer passes them to apply.
    static MouseReads getReportedMouseReads();

    // Adds a raw input report to the mouse history, once Frame Warp follows the mouse.
    // The UI's overlay window passes on each report it receives, because a process can register only one window for the mouse's raw input.
    static void recordRawInput(HRAWINPUT input);

    // Copies the back buffer before the game draws its UI.
    // The D3D9 layer emits this wherever it takes the HUD-less copy for frame generation.
    void captureHudless(RtxContext* ctx, const Rc<DxvkImage>& backbufferImage);

    // Warps the finished back buffer in place, as the frame's last work ahead of its present.
    void apply(RtxContext* ctx, DxvkBarrierSet& barriers, const Rc<DxvkImage>& backbufferImage, const MouseReads& mouseReads,
               uint64_t reflexFrameId);

    // Returns whether the warp turned the frame, whose present is then also marked as the late warp's for PC latency tools.
    // The submission thread calls this, which can be after the next frame's warp was recorded.
    bool isLateWarped(uint64_t reflexFrameId) const;

    // Shows the Frame Warp toggle in the user menu.
    void showImguiUserSettings();

    // Shows the Frame Warp section of the developer menu, which has the user menu's toggle too.
    void showImguiSettings();

    // Shows how much sooner camera turns reach the screen, from the camera's age with and without the warp,
    // in the Frame Warp settings and the Reflex latency stats.
    void showLatencySaving() const;

    RTX_OPTION("rtx.frameWarp", bool, enable, false,
               "Turns each frame to the newest mouse position right before it is presented, with NVIDIA Reflex Frame Warp.\n"
               "Camera turns reach the screen sooner. Clicks and movement are unchanged.\n"
               "Needs nvngx_latewarp.dll next to the Remix runtime, as described in documentation/FrameWarp.md. It does not run while frame generation is on.");
    RTX_OPTION("rtx.frameWarp", bool, followMouse, true,
               "Turns each frame by the mouse movement the game had not read when it drew the frame.\n"
               "When disabled, only the debug yaw and pitch apply.");
    RTX_OPTION("rtx.frameWarp", bool, lateCamera, true,
               "Reads the mouse for the warp when the GPU reaches it, rather than when the frame's commands are recorded.\n"
               "The GPU waits at the warp for that read, which costs a fraction of a millisecond.");
    RTX_OPTION_ARGS("rtx.frameWarp", float, inputDelayMs, 0.0f,
                    "Aims the warp where the mouse pointed this many milliseconds ago, rather than where it points now.\n"
                    "Higher values make smaller warps with narrower edge artifacts, and a later turn on screen. 0 makes up all of the game's delay.",
                    args.minValue = 0.0f, args.maxValue = 50.0f);
    RTX_OPTION("rtx.frameWarp", bool, maskFirstPerson, true,
               "Keeps the first person arms and legs where they were drawn, so they do not swing with the warp.");
    RTX_OPTION("rtx.frameWarp", bool, zUp, true,
               "Makes Z the up axis of the game's world, as in UE3 games, so the warp turns the camera about it as the game does.\n"
               "When disabled, Y is up.");
    RTX_OPTION_ARGS("rtx.frameWarp", float, debugYawDegrees, 0.0f,
                    "Turns every warp by this many degrees about the world's up axis, on top of the mouse, as a diagnostic.\n"
                    "It checks the warp's direction, and that the UI and the first person meshes stay where they were drawn.",
                    args.minValue = -45.0f, args.maxValue = 45.0f);
    RTX_OPTION_ARGS("rtx.frameWarp", float, debugPitchDegrees, 0.0f,
                    "Turns every warp up by this many degrees, on top of the mouse, as a diagnostic.",
                    args.minValue = -45.0f, args.maxValue = 45.0f);

    // Holds what turns a frame by the mouse: the read it was drawn from, the input delay and the trusted measures.
    // A measure is zero on an axis the model does not trust.
    struct TurnModel {
      int64_t readTicks = 0;
      int64_t delayTicks = 0;
      double headingPerCount = 0.0;
      double pitchPerCount = 0.0;
    };

  private:
    // Measures how far one mouse count turns the camera about one axis, from the frames the game drew.
    // See documentation/FrameWarp.md, "Following the mouse".
    struct AxisModel {
      // Holds the radians one count turns the camera, once enough frames agree on it.
      double perCount = 0.0;
      bool known = false;
      // Holds the angle per count of each of the last frames the mouse moved in.
      std::array<double, 15> window = {};
      uint32_t windowCount = 0;
      uint32_t windowNext = 0;
      // Rises with each frame the measure foretold and falls with each it missed.
      // The axis is warped while it is high.
      int trust = 0;
    };

    // Measures the mouse against one choice of the read each frame was drawn from.
    // The first takes the latest read before the frame's present, and the second the read before that.
    struct ReadModel {
      std::array<AxisModel, 2> axes;
      // Holds the average miss of the heading predictions, in radians, over frames the mouse turned.
      double error = 0.0;
      uint32_t errorFrames = 0;
    };

    // Holds what the model compares the next frame against.
    struct FrameRecord {
      bool valid = false;
      double heading = 0.0;
      double pitch = 0.0;
      MouseReads reads;
    };

    // Holds how old the camera is when the warp reads the mouse, in milliseconds, averaged over about half a second.
    // Without the warp, the frame shows the camera from the game's own read, and with it the camera from the warp's read.
    // See documentation/FrameWarp.md, "What to expect".
    struct CameraAges {
      float withoutWarpMs = 0.0f;
      float withWarpMs = 0.0f;
      // Set once the warp has turned frames by the mouse.
      bool measured = false;
      // Set while the mouse is read as the GPU reaches the warp, which is when the age with the warp is measured.
      bool measuredWithWarp = false;
    };

    // Matches the warp's images to the back buffer.
    // Returns false when the back buffer cannot be warped.
    bool ensureResources(RtxContext* ctx, const Rc<DxvkImage>& backbufferImage);
    // Creates the feature for the output's size.
    // Returns false when NGX refuses it.
    bool ensureFeature(RtxContext* ctx, const VkExtent2D& extent);
    void dispatchUiAlpha(RtxContext* ctx);
    // Feeds the model the turn between the previous frame and this one, against the counts the game read in between.
    void updateMouseModel(const RtCamera& camera, const MouseReads& mouseReads, bool cameraCut);
    // Returns the frame's read and the measures the model trusts.
    TurnModel currentTurnModel(const MouseReads& mouseReads);
    void measureAxis(AxisModel& axis, double counts, double angle) const;
    CameraAges getCameraAges() const;

    // Points to the process's mouse history once Frame Warp follows the mouse.
    RtxFrameWarpMouse* m_pMouse = nullptr;
    std::unique_ptr<RtxFrameWarpGate> m_gate;
    std::array<ReadModel, 2> m_readModels;
    // Indexes the read model that predicts the frames best.
    uint32_t m_readChoice = 0;
    FrameRecord m_previousFrame;
    uint32_t m_lastLogFrameId = 0;
    // Holds the read the camera ages were last taken for, without the gate.
    int64_t m_ageReadTicks = 0;

    std::unique_ptr<NGXLatewarpContext> m_feature;
    VkExtent2D m_featureExtent = { 0, 0 };
    // Set when NGX refused the feature. A new back buffer size tries again.
    bool m_featureFailed = false;

    // These hold the back buffer from before the game drew its UI, and the finished back buffer, both in its format.
    Resources::Resource m_hudless;
    Resources::Resource m_backbufferCopy;

    Resources::Resource m_uiColorAlpha;
    // Uses the back buffer's format when that format can be written as a storage image, and RGBA16F otherwise.
    Resources::Resource m_output;
    VkFormat m_backbufferFormat = VK_FORMAT_UNDEFINED;
    VkExtent3D m_backbufferExtent = { 0, 0, 0 };

    // Holds the frame the HUD-less copy was taken on, which the warp checks against its own.
    uint32_t m_hudlessFrameId = kInvalidFrameIndex;

    // Holds the Reflex frame IDs of the frames warped last, each in the slot its ID picks.
    std::array<std::atomic<uint64_t>, 8> m_lateWarpedFrames;

    // These are written on the CS thread and read by the menus.
    std::atomic<const char*> m_status = { "Waiting for a frame" };
    std::atomic<uint64_t> m_warpCount = { 0 };
    std::atomic<uint32_t> m_lastResult = { 0 };

    // These describe the read model in use, in degrees a count and trust out of its maximum.
    std::atomic<float> m_statDegreesPerCount[2] = { 0.0f, 0.0f };
    std::atomic<int> m_statTrust[2] = { 0, 0 };
    std::atomic<uint32_t> m_statReadChoice = { 0 };

    // These hold the camera ages, as CameraAges describes them, and the turn the warp makes, in degrees.
    std::atomic<float> m_statFrameAgeMs = { 0.0f };
    std::atomic<float> m_statWarpAgeMs = { 0.0f };
    std::atomic<bool> m_statWarpAgeMeasured = { false };
    std::atomic<float> m_statTurnDegrees = { 0.0f };
  };

}
