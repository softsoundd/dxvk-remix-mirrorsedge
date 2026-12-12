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

// Holds the mouse's cumulative counts at one moment, and that moment as QPC ticks.
// For a report of the mouse, the counts are those after it.
// For one of the game's reads, the counts are those of the reports the game had taken by then.
struct RemixFrameWarpMouseCounts {
  int64_t ticks;
  int64_t x;
  int64_t y;
};

// Copies the mouse's reports from *pNext onward into pReports, oldest first, as many as fit, and moves *pNext past them.
// Returns how many it copied, which is fewer than the capacity once there are no more.
typedef uint32_t (REMIXAPI_CALL* PFN_remixinternal_ReadFrameWarpMouseTrack)(uint64_t* pNext, RemixFrameWarpMouseCounts* pReports, uint32_t capacity);

// The bridge server calls one of these two before each present, with the game's latest read of the mouse and the read before it.
// Zero ticks stand for no read, and for a read the Remix menu emptied.
// A server that keeps a track of the mouse gives the reads' counts in that track. An older one gives their times alone.
extern "C" REMIXAPI void REMIXAPI_CALL remixinternal_SetFrameWarpMouseReadCounts(const RemixFrameWarpMouseCounts* pLatest,
                                                                                const RemixFrameWarpMouseCounts* pPrevious);
extern "C" REMIXAPI void REMIXAPI_CALL remixinternal_SetFrameWarpMouseReads(int64_t latestTicks, int64_t previousTicks);

// The bridge server calls this once, with the way to read the track of the mouse it shares with the game's process.
// See documentation/FrameWarp.md, "Following the mouse".
extern "C" REMIXAPI void REMIXAPI_CALL remixinternal_SetFrameWarpMouseTrack(PFN_remixinternal_ReadFrameWarpMouseTrack pfnRead);

namespace dxvk {

  class DxvkBarrierSet;
  class NGXLatewarpContext;
  class RtxContext;
  class RtxFrameWarpGate;
  class RtxFrameWarpMouse;

  namespace frameWarp {
    class MouseModel;
    struct CameraAngles;
  }

  /**
   * \brief NVIDIA Reflex Frame Warp
   *
   * Turns each finished frame to a newer camera right before it is presented, with NVIDIA's
   * Frame Warp runtime (nvngx_latewarp.dll). The game's UI and the first person meshes stay
   * where they were drawn. See documentation/FrameWarp.md.
   */
  class RtxFrameWarp : public CommonDeviceObject {
  public:
    // Holds one of the game's reads of the mouse.
    struct MouseRead {
      // Holds when the game read the mouse as QPC ticks. Zero stands for no read, and for a read the Remix menu emptied.
      int64_t ticks = 0;
      // These hold the mouse's cumulative counts the game had taken by the read, in the count of the bridge's mouse track.
      int64_t x = 0;
      int64_t y = 0;
      // Cleared when the bridge gave the read's time alone. The counts are then where the mouse's history has the mouse at that time.
      bool counted = false;
    };

    // Holds the game's latest read of the mouse when it presented a frame, and the read before that.
    struct MouseReads {
      MouseRead latest;
      MouseRead previous;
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
    // The reports are left out while the bridge's track of the mouse feeds the history.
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
    RTX_OPTION_ARGS("rtx.frameWarp", float, steepPitchDegrees, 63.0f,
                    "Keeps a second measure of how far a mouse count turns the camera sideways, for frames pitched more than this many degrees up or down.\n"
                    "Mirror's Edge turns the camera 0.4 times as far past 63 degrees. A game with no such change measures the same on both sides, and 0 keeps a single measure.",
                    args.minValue = 0.0f, args.maxValue = 89.0f);
    RTX_OPTION("rtx.frameWarp", bool, resampleMouse, true,
               "Places the mouse between its reports by the hand's speed when the warp reads it, so each frame's turn is as long as the time it covers.\n"
               "When disabled, the warp takes the mouse's whole reports, and a steady turn steps unevenly by up to a report's worth.");
    RTX_OPTION_ARGS("rtx.frameWarp", float, debugYawDegrees, 0.0f,
                    "Turns every warp by this many degrees about the world's up axis, on top of the mouse, as a diagnostic.\n"
                    "It checks the warp's direction, and that the UI and the first person meshes stay where they were drawn.",
                    args.minValue = -45.0f, args.maxValue = 45.0f);
    RTX_OPTION_ARGS("rtx.frameWarp", float, debugPitchDegrees, 0.0f,
                    "Turns every warp up by this many degrees, on top of the mouse, as a diagnostic.",
                    args.minValue = -45.0f, args.maxValue = 45.0f);
    RTX_OPTION("rtx.frameWarp", bool, debugShowUnrendered, false,
               "Shows each warped frame without the runtime's inpainting, as a diagnostic.\n"
               "The areas a turn brings into view that the game never drew are painted white: what lay outside the drawn frame, and what the first person meshes hid.\n"
               "The runtime dithers its fill a little way into the picture beside those areas, and those pixels are white too.");
    RTX_OPTION_FLAG_ENV("rtx.frameWarp", bool, logFrames, false, RtxOptionFlags::NoSave, "RTX_FRAME_WARP_LOG_FRAMES",
                        "Writes every mouse report, and each frame's mouse reads, camera and turn, to frame_warp.csv in the log folder, with times in QueryPerformanceCounter ticks.\n"
                        "This is a development aid for judging how evenly the warp follows the mouse. documentation/FrameWarp.md describes the rows.");

    // Holds what turns a frame by the mouse: the read it was drawn from, the input delay and the trusted measures.
    // A measure is zero on an axis the model does not trust.
    struct TurnModel {
      MouseRead read;
      int64_t delayTicks = 0;
      // Set when the mouse is placed between its reports, as rtx.frameWarp.resampleMouse describes.
      bool resample = true;
      double headingPerCount = 0.0;
      double pitchPerCount = 0.0;
    };

  private:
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
    // Makes the marker pictures for rtx.frameWarp.debugShowUnrendered, once for each back buffer size.
    void ensureUnrenderedResources(RtxContext* ctx);
    // Paints white the areas of the warped frame that the game never drew, and the pixels the runtime filled in the warped marker.
    // matrices holds the frame's turn as the warp's matrix buffer does, and the mask is the warp's own, which may be null.
    void dispatchUnrendered(RtxContext* ctx, const Rc<DxvkBuffer>& matrices,
                            const Rc<DxvkImageView>& noWarpMask, const VkExtent2D& noWarpMaskExtent);
    // Feeds the model the turn between the previous frame and this one, against the counts the game read in between.
    void updateMouseModel(const frameWarp::CameraAngles& angles, const MouseReads& mouseReads, bool cameraCut);
    // Returns the frame's read and the measures the model trusts for a frame drawn at the given pitch, in radians.
    TurnModel currentTurnModel(double pitch, const MouseReads& mouseReads);
    CameraAges getCameraAges() const;

    // Points to the process's mouse history once Frame Warp follows the mouse.
    RtxFrameWarpMouse* m_pMouse = nullptr;
    std::unique_ptr<RtxFrameWarpGate> m_gate;
    // Learns how the mouse turns the camera. See documentation/FrameWarp.md, "Following the mouse".
    std::unique_ptr<frameWarp::MouseModel> m_mouseModel;
    // Holds the reads of the frame the model saw last, which the next frame's counts are taken from.
    MouseReads m_previousReads;
    uint32_t m_lastLogFrameId = 0;
    // Set while the frame log is being written, so it is closed once when it stops.
    bool m_logsFrames = false;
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
    // These hold a picture whose every pixel is colored by its own place, and that picture as the runtime warped it by a frame's turn.
    // A warped pixel that kept its place is one the runtime filled, and any other tells which pixel the runtime warps there.
    Resources::Resource m_marker;
    Resources::Resource m_warpedMarker;
    // Holds the turn of a frame warped without the gate, for the pass that shows the unrendered areas.
    // A gated frame's turn is in the gate's matrix buffer.
    Rc<DxvkBuffer> m_recordedMatrices;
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

    // These index the measures of the read model in use, one for the yaw on each side of the steep pitch and one for the pitch.
    static constexpr uint32_t kStatLevelYaw = 0;
    static constexpr uint32_t kStatSteepYaw = 1;
    static constexpr uint32_t kStatPitch = 2;
    static constexpr uint32_t kStatCount = 3;

    // These hold those measures in degrees a count, and each one's trust out of its maximum.
    std::atomic<float> m_statDegreesPerCount[kStatCount] = { 0.0f, 0.0f, 0.0f };
    std::atomic<int> m_statTrust[kStatCount] = { 0, 0, 0 };

    // These hold the read the frames are taken to be drawn from, and how many votes the previous read leads the latest by.
    // The votes are negative while the latest read leads.
    std::atomic<uint32_t> m_statReadChoice = { 0 };
    std::atomic<int> m_statReadVotes = { 0 };

    // These hold the camera ages, as CameraAges describes them, and the turn the warp makes, in degrees.
    std::atomic<float> m_statFrameAgeMs = { 0.0f };
    std::atomic<float> m_statWarpAgeMs = { 0.0f };
    std::atomic<bool> m_statWarpAgeMeasured = { false };
    std::atomic<float> m_statTurnDegrees = { 0.0f };
  };

}
