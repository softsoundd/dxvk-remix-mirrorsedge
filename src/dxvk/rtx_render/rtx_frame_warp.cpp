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
#include "rtx_frame_warp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <vector>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_defs.h>

#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_camera.h"
#include "rtx_context.h"
#include "rtx_dlfg.h"
#include "rtx_frame_warp_helpers.h"
#include "rtx_fsr_framegen.h"
#include "rtx_imgui.h"
#include "rtx_ngx_passthrough.h"
#include "rtx_ngx_wrapper.h"
#include "rtx_reflex.h"
#include "rtx_scene_manager.h"
#include "rtx_semaphore.h"
#include "rtx_render/rtx_shader_manager.h"
#include "rtx/pass/frame_warp/frame_warp.h"
#include "../util/thread.h"
#include "../util/util_env.h"
#include "../util/util_filesys.h"

#include <rtx_shaders/frame_warp_marker.h>
#include <rtx_shaders/frame_warp_overlay_compose.h>
#include <rtx_shaders/frame_warp_scale.h>
#include <rtx_shaders/frame_warp_ui_alpha.h>
#include <rtx_shaders/frame_warp_unrendered.h>

namespace {
  // The bridge server reports these on its command thread, which is the thread the D3D9 layer reads them on.
  dxvk::mutex s_reportedReadsMutex;
  dxvk::RtxFrameWarp::MouseReads s_reportedReads;

  // Holds the bridge server's way to the mouse track, once it has one.
  std::atomic<PFN_remixinternal_ReadFrameWarpMouseTrack> s_readMouseTrack = { nullptr };
}

void REMIXAPI_CALL remixinternal_SetFrameWarpMouseReads(int64_t latestTicks, int64_t previousTicks) {
  std::lock_guard<dxvk::mutex> lock(s_reportedReadsMutex);
  s_reportedReads.latest = { latestTicks, 0, 0, false };
  s_reportedReads.previous = { previousTicks, 0, 0, false };
}

void REMIXAPI_CALL remixinternal_SetFrameWarpMouseReadCounts(const RemixFrameWarpMouseCounts* pLatest,
                                                             const RemixFrameWarpMouseCounts* pPrevious) {
  if (pLatest == nullptr || pPrevious == nullptr) {
    return;
  }

  std::lock_guard<dxvk::mutex> lock(s_reportedReadsMutex);
  s_reportedReads.latest = { pLatest->ticks, pLatest->x, pLatest->y, true };
  s_reportedReads.previous = { pPrevious->ticks, pPrevious->x, pPrevious->y, true };
}

void REMIXAPI_CALL remixinternal_SetFrameWarpMouseTrack(PFN_remixinternal_ReadFrameWarpMouseTrack pfnRead) {
  s_readMouseTrack.store(pfnRead);
}

namespace dxvk {

  // Keeps the mouse's cumulative counts as its reports arrive, for where the mouse was at any moment since.
  // The bridge's track of the mouse feeds it, which holds every report the game's own process took.
  // While that track holds none, the overlay window's raw input feeds it. See documentation/FrameWarp.md, "Following the mouse".
  class RtxFrameWarpMouse {
  public:
    using Report = frameWarp::MouseHistory::Report;

    RtxFrameWarpMouse()
      : m_history(ticksPerSecond()) { }

    // Writes where the mouse was at the time, in cumulative counts.
    // The mouse is placed between its reports by the hand's speed, or at the newest report by the time when betweenReports is clear.
    // Returns false when the history no longer reaches back that far.
    bool positionAt(int64_t ticks, bool betweenReports, double& x, double& y) const {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      if (betweenReports) {
        return m_history.positionAt(ticks, x, y);
      }

      int64_t wholeX = 0;
      int64_t wholeY = 0;
      const bool reached = m_history.countsAt(ticks, wholeX, wholeY);
      x = double(wholeX);
      y = double(wholeY);
      return reached;
    }

    uint64_t reportCount() const {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      return m_history.count();
    }

    // Returns whether the bridge's track feeds the history, whose counts the game's reads are then given in.
    bool followsTrack() const {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      return m_followsTrack;
    }

    // Appends the reports from the given count of them onward, as far back as the history reaches.
    // Returns the count to continue from.
    uint64_t copySince(uint64_t first, std::vector<Report>& reports) const {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      return m_history.copySince(first, reports);
    }

    // Chooses what feeds the history. The game's reads come counted in the bridge's track once that track holds the mouse's reports,
    // and the overlay window feeds the history until then. The two count from different starts, so a change empties the history.
    void setFeed(bool fromTrack) {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      const bool followsTrack = fromTrack && s_readMouseTrack.load() != nullptr;
      if (followsTrack != m_followsTrack) {
        m_history.clear();
        m_followsTrack = followsTrack;
        m_trackNext = 0;
      }
    }

    // Takes in the reports the bridge's track has gained. The warp calls this right before it reads the mouse.
    void sync() {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      const PFN_remixinternal_ReadFrameWarpMouseTrack readTrack = s_readMouseTrack.load();
      if (!m_followsTrack || readTrack == nullptr) {
        return;
      }

      std::array<RemixFrameWarpMouseCounts, 256> reports;
      uint32_t count = 0;
      do {
        count = readTrack(&m_trackNext, reports.data(), uint32_t(reports.size()));
        for (uint32_t i = 0; i < count; i++) {
          m_history.add(reports[i].ticks, reports[i].x, reports[i].y);
        }
      } while (count == reports.size());
    }

    // Adds a relative mouse movement from the overlay window's raw input. Other reports are ignored.
    // These are left out while the bridge's track feeds the history.
    void record(HRAWINPUT input) {
      RAWINPUT raw;
      UINT size = sizeof(raw);
      if (GetRawInputData(input, RID_INPUT, &raw, &size, sizeof(RAWINPUTHEADER)) == UINT(-1) ||
          raw.header.dwType != RIM_TYPEMOUSE ||
          (raw.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) != 0 ||
          (raw.data.mouse.lLastX == 0 && raw.data.mouse.lLastY == 0)) {
        return;
      }

      LARGE_INTEGER now;
      QueryPerformanceCounter(&now);

      std::lock_guard<dxvk::mutex> lock(m_mutex);
      if (m_followsTrack) {
        return;
      }
      m_x += raw.data.mouse.lLastX;
      m_y += raw.data.mouse.lLastY;
      m_history.add(now.QuadPart, m_x, m_y);
    }

  private:
    static double ticksPerSecond() {
      LARGE_INTEGER frequency;
      QueryPerformanceFrequency(&frequency);
      return double(frequency.QuadPart);
    }

    mutable dxvk::mutex m_mutex;
    frameWarp::MouseHistory m_history;
    // These hold the counts of the overlay window's reports, which arrive as movements.
    int64_t m_x = 0;
    int64_t m_y = 0;
    // Set while the bridge's track feeds the history.
    bool m_followsTrack = false;
    // Holds the number of the track's next report to take in.
    uint64_t m_trackNext = 0;
  };

  namespace {
    // Set once Frame Warp follows the mouse. The overlay window's raw input feeds the history from then on.
    std::atomic<bool> s_mouseHistoryWanted = { false };

    // The overlay window's thread can deliver input while the process exits, so the history is never destroyed.
    RtxFrameWarpMouse& mouseHistory() {
      static RtxFrameWarpMouse* const pHistory = new RtxFrameWarpMouse();
      return *pHistory;
    }
  }

  namespace {

    class FrameWarpUiAlphaShader : public ManagedShader {
      SHADER_SOURCE(FrameWarpUiAlphaShader, VK_SHADER_STAGE_COMPUTE_BIT, frame_warp_ui_alpha)

      PUSH_CONSTANTS(FrameWarpUiAlphaArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(FRAME_WARP_UI_ALPHA_BACKBUFFER)
        TEXTURE2D(FRAME_WARP_UI_ALPHA_HUDLESS)
        RW_TEXTURE2D(FRAME_WARP_UI_ALPHA_OUTPUT)
        TEXTURE2D(FRAME_WARP_UI_ALPHA_OVERLAY_OVER_WHITE_INPUT)
        TEXTURE2D(FRAME_WARP_UI_ALPHA_OVERLAY_OVER_GREY_INPUT)
        TEXTURE2D(FRAME_WARP_UI_ALPHA_OVERLAY_OVER_BLACK_INPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(FrameWarpUiAlphaShader);

    class FrameWarpOverlayComposeShader : public ManagedShader {
      SHADER_SOURCE(FrameWarpOverlayComposeShader, VK_SHADER_STAGE_COMPUTE_BIT, frame_warp_overlay_compose)

      PUSH_CONSTANTS(FrameWarpOverlayComposeArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(FRAME_WARP_OVERLAY_COMPOSE_BACKBUFFER_INPUT)
        TEXTURE2D(FRAME_WARP_OVERLAY_COMPOSE_HUDLESS_INPUT)
        TEXTURE2D(FRAME_WARP_OVERLAY_COMPOSE_OVER_WHITE_INPUT)
        TEXTURE2D(FRAME_WARP_OVERLAY_COMPOSE_OVER_GREY_INPUT)
        TEXTURE2D(FRAME_WARP_OVERLAY_COMPOSE_OVER_BLACK_INPUT)
        RW_TEXTURE2D(FRAME_WARP_OVERLAY_COMPOSE_OUTPUT_INPUT_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(FrameWarpOverlayComposeShader);

    class FrameWarpMarkerShader : public ManagedShader {
      SHADER_SOURCE(FrameWarpMarkerShader, VK_SHADER_STAGE_COMPUTE_BIT, frame_warp_marker)

      PUSH_CONSTANTS(FrameWarpMarkerArgs)

      BEGIN_PARAMETER()
        RW_TEXTURE2D(FRAME_WARP_MARKER_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(FrameWarpMarkerShader);

    class FrameWarpScaleShader : public ManagedShader {
      SHADER_SOURCE(FrameWarpScaleShader, VK_SHADER_STAGE_COMPUTE_BIT, frame_warp_scale)

      PUSH_CONSTANTS(FrameWarpScaleArgs)

      BEGIN_PARAMETER()
        RW_TEXTURE2D(FRAME_WARP_SCALE_IMAGE_INPUT_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(FrameWarpScaleShader);

    class FrameWarpUnrenderedShader : public ManagedShader {
      SHADER_SOURCE(FrameWarpUnrenderedShader, VK_SHADER_STAGE_COMPUTE_BIT, frame_warp_unrendered)

      PUSH_CONSTANTS(FrameWarpUnrenderedArgs)

      BEGIN_PARAMETER()
        STRUCTURED_BUFFER(FRAME_WARP_UNRENDERED_MATRICES)
        TEXTURE2D(FRAME_WARP_UNRENDERED_HUDLESS)
        TEXTURE2D(FRAME_WARP_UNRENDERED_WARPED_MARKER)
        TEXTURE2D(FRAME_WARP_UNRENDERED_NO_WARP_MASK)
        TEXTURE2D(FRAME_WARP_UNRENDERED_UI_ALPHA)
        RW_TEXTURE2D(FRAME_WARP_UNRENDERED_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(FrameWarpUnrenderedShader);

    using frameWarp::kRadiansPerDegree;

    // This is half of an 8-bit step, so any change the UI made to the back buffer counts as UI.
    constexpr float kUiThreshold = 0.5f / 255.0f;
    // The overlays' response explains a pixel to within the rounding of the 8-bit back buffer and of the response.
    constexpr float kOverlayResponseTolerance = 2.5f / 255.0f;
    constexpr float kOverlayResponseGrey = float(RtxFrameWarp::kOverlayResponseGreyLevel) / 255.0f;

    // The runtime clamps the pixels it moves to 0 to 1, so an HDR picture is scaled down by this for the warp and back up after it.
    // It is a power of two, so that the scaling is exact. See documentation/FrameWarp.md, "How it works".
    constexpr float kHdrRangeScale = 16.0f;

    // The unrendered areas pass takes a warped pixel for one the runtime filled when it is less than one 8-bit step
    // from the drawn frame's pixel at its place.
    constexpr float kSameColor = 0.75f / 255.0f;
    // The runtime takes each warped pixel from this near where the turn puts its source, in pixels along either axis.
    // Version 310.7.0.0 strays by 1.65 pixels at most, on a turn of 40 degrees, and by half a pixel on turns under a degree.
    constexpr uint32_t kMaxSourceMissPixels = 2;

    // The warp reads a frame's turn from its matrix buffer as frameWarp::writeTurnMatrices writes it.
    constexpr VkDeviceSize kTurnMatricesSize = frameWarp::kTurnMatrixFloats * sizeof(float);
    static_assert(sizeof(FrameWarpMatrices) == kTurnMatricesSize);

    // A smaller turn leaves the frame as it was drawn, and the warp is skipped.
    constexpr double kMinTurnRadians = 1e-5;

    // A larger warp means the model has gone wrong, and the frame is shown as drawn.
    constexpr double kMaxWarpRadians = 20.0 * kRadiansPerDegree;

    // A frame drawn from an older read is shown as drawn.
    // A game that stopped reading the mouse is not turning the camera with it, as when its window loses focus.
    constexpr double kMaxReadAgeMs = 200.0;

    // The mouse model is logged about every ten seconds at 62 frames a second.
    constexpr uint32_t kLogIntervalFrames = 620;

    // The camera ages in the menus follow the frames' ages over about half a second at 62 frames a second.
    constexpr float kAgeSmoothing = 1.0f / 32.0f;

    const VkComponentMapping kIdentityMapping = {
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
      VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
    };

    // Copies the whole of one image into another of the same size.
    // A blit converts the format when the two differ.
    void copyWholeImage(RtxContext* ctx, const Rc<DxvkImage>& dst, const Rc<DxvkImage>& src) {
      const VkExtent3D& extent = src->info().extent;
      const VkImageSubresourceLayers subresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };

      if (dst->info().format == src->info().format) {
        ctx->copyImage(dst, subresource, VkOffset3D { 0, 0, 0 }, src, subresource, VkOffset3D { 0, 0, 0 }, extent);
        return;
      }

      VkImageBlit region = {};
      region.srcSubresource = subresource;
      region.dstSubresource = subresource;
      region.srcOffsets[1] = { int32_t(extent.width), int32_t(extent.height), 1 };
      region.dstOffsets[1] = region.srcOffsets[1];
      ctx->blitImage(dst, kIdentityMapping, src, kIdentityMapping, region, VK_FILTER_NEAREST);
    }

    double ticksPerMs() {
      static const double kTicksPerMs = [] {
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        return double(frequency.QuadPart) / 1000.0;
      }();
      return kTicksPerMs;
    }

    double ticksToMs(int64_t ticks) {
      return double(ticks) / ticksPerMs();
    }

    int64_t qpcNow() {
      LARGE_INTEGER now;
      QueryPerformanceCounter(&now);
      return now.QuadPart;
    }

    // Returns the average moved toward the age.
    // Returns the age itself while there is no average yet.
    float smoothedAge(float average, float age) {
      return average > 0.0f ? average + (age - average) * kAgeSmoothing : age;
    }

    // Returns the pitch past which the yaw has its own measure, in radians.
    double steepPitchRadians() {
      return double(RtxFrameWarp::steepPitchDegrees()) * kRadiansPerDegree;
    }

    // Gives a warp its cameras, as the turn between them in the matrix buffer the warp reads.
    // The gate thread writes a gated warp's buffer from the host. The CS thread passes its context, which records the write ahead of the warp.
    // See documentation/FrameWarp.md, "NVIDIA's SDK".
    void publishCameras(const frameWarp::CameraData& cameras, const Rc<DxvkBuffer>& matrixBuffer, RtxContext* pRecordingCtx) {
      float matrices[frameWarp::kTurnMatrixFloats];
      frameWarp::writeTurnMatrices(cameras, matrices);

      if (pRecordingCtx != nullptr) {
        pRecordingCtx->updateBuffer(matrixBuffer, 0, sizeof(matrices), matrices);
      } else {
        std::memcpy(matrixBuffer->mapPtr(0), matrices, sizeof(matrices));
      }
    }

    // Writes the mouse's cumulative counts the game had taken by one of its reads.
    // A bridge that keeps a track of the mouse gives them with the read.
    // Otherwise they are where the history has the mouse at the read's time, placed between its reports like the warp's own read.
    // The overlay window feeds the history then, and Windows hands it the mouse in batches that the game's process took one by one.
    // Returns false when there is no read, or when the history does not hold the read's counts.
    bool countsAtRead(const RtxFrameWarp::MouseRead& read, const RtxFrameWarpMouse& mouse, bool betweenReports, double& x, double& y) {
      if (read.ticks == 0 || read.counted != mouse.followsTrack()) {
        return false;
      }

      if (!read.counted) {
        return mouse.positionAt(read.ticks, betweenReports, x, y);
      }

      x = double(read.x);
      y = double(read.y);
      return true;
    }

    // Holds how far the mouse turned the camera after a frame's read, in radians, and the counts the turn was taken from.
    struct MouseTurn {
      // Holds the time the turn is current to as QPC ticks, which is now less any input delay, but no earlier than the frame's read.
      // Zero means there is no usable sample, including a stale read or a turn beyond the warp limit.
      int64_t aimTicks = 0;
      double heading = 0.0;
      double pitch = 0.0;

      // These hold the mouse's cumulative counts the game had taken by the frame's read,
      // and where the mouse was at the time the turn is current to, in the same counts.
      double readX = 0.0;
      double readY = 0.0;
      double aimX = 0.0;
      double aimY = 0.0;
    };

    MouseTurn turnFromMouse(const RtxFrameWarp::TurnModel& model, RtxFrameWarpMouse* pMouse) {
      MouseTurn turn;
      if (pMouse == nullptr) {
        return turn;
      }

      // The bridge's track has the mouse's reports up to this moment.
      pMouse->sync();
      if (!countsAtRead(model.read, *pMouse, model.resample, turn.readX, turn.readY)) {
        return turn;
      }

      const int64_t now = qpcNow();
      if (ticksToMs(now - model.read.ticks) > kMaxReadAgeMs) {
        return turn;
      }

      // The warp never turns the frame back past the camera it was drawn with.
      const int64_t aimTicks = std::max(now - model.delayTicks, model.read.ticks);
      if (!pMouse->positionAt(aimTicks, model.resample, turn.aimX, turn.aimY)) {
        return turn;
      }

      turn.aimTicks = aimTicks;
      turn.heading = model.headingPerCount * (turn.aimX - turn.readX);
      turn.pitch = model.pitchPerCount * (turn.aimY - turn.readY);

      if (std::abs(turn.heading) > kMaxWarpRadians || std::abs(turn.pitch) > kMaxWarpRadians) {
        return MouseTurn();
      }

      return turn;
    }

    // Writes the frame log of rtx.frameWarp.logFrames. See documentation/FrameWarp.md, "The frame log".
    // The CS thread writes the frames and the mouse's reports, and the gate thread writes the turns of gated warps.
    class FrameLog {
    public:
      struct Frame {
        uint32_t frameId = 0;
        uint64_t reflexFrameId = 0;
        RtxFrameWarp::MouseReads reads;
        bool cameraCut = false;
        frameWarp::CameraAngles angles;
        uint32_t readChoice = 0;
        RtxFrameWarp::TurnModel turn;
      };

      // Writes the reports the mouse sent since the last frame, then the frame.
      void writeFrame(const RtxFrameWarpMouse& mouse, const Frame& frame) {
        std::lock_guard<dxvk::mutex> lock(m_mutex);
        if (!open()) {
          return;
        }

        // A history that changed its feed counts its reports from the start again.
        if (mouse.reportCount() < m_nextReport) {
          m_nextReport = 0;
        }

        m_reports.clear();
        m_nextReport = mouse.copySince(m_nextReport, m_reports);
        for (const RtxFrameWarpMouse::Report& report : m_reports) {
          m_file << "mouse," << report.ticks << ',' << report.x << ',' << report.y << '\n';
        }

        m_file << "frame," << frame.frameId << ',' << frame.reflexFrameId << ',' << frame.reads.latest.counted << ','
               << frame.reads.latest.ticks << ',' << frame.reads.latest.x << ',' << frame.reads.latest.y << ','
               << frame.reads.previous.ticks << ',' << frame.reads.previous.x << ',' << frame.reads.previous.y << ','
               << frame.cameraCut << ',' << frame.angles.heading << ',' << frame.angles.rightHeading << ',' << frame.angles.pitch << ','
               << frame.readChoice << ',' << frame.turn.headingPerCount << ',' << frame.turn.pitchPerCount << '\n';
        m_file.flush();
      }

      // Writes the turn a frame was warped by, and the time the turn was taken as QPC ticks.
      void writeTurn(uint64_t reflexFrameId, int64_t ticks, const MouseTurn& turn, bool gated, bool repeat = false) {
        std::lock_guard<dxvk::mutex> lock(m_mutex);
        if (!m_file.is_open()) {
          return;
        }

        m_file << (repeat ? "repeat," : "turn,") << reflexFrameId << ',' << ticks << ',' << turn.aimTicks << ','
               << turn.readX << ',' << turn.readY << ',' << turn.aimX << ',' << turn.aimY << ','
               << turn.heading << ',' << turn.pitch << ',' << gated << '\n';
      }

      // Closes the log, so that the next frame written starts a new one.
      void close() {
        std::lock_guard<dxvk::mutex> lock(m_mutex);
        if (m_file.is_open()) {
          m_file.close();
        }
      }

    private:
      bool open() {
        if (m_file.is_open()) {
          return true;
        }

        const auto path = util::RtxFileSys::path(util::RtxFileSys::Logs) / "frame_warp.csv";
        m_file.open(path, std::ios::out | std::ios::trunc);
        if (!m_file.is_open()) {
          ONCE(Logger::warn(str::format("Unable to open ", path.string(), " for the Frame Warp frame log.")));
          return false;
        }

        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        m_file << std::setprecision(12);
        m_file << "# qpc_frequency=" << frequency.QuadPart << "\n";
        m_file << "# mouse,ticks,x,y\n";
        m_file << "# frame,frame_id,reflex_frame_id,reads_counted,latest_read,latest_x,latest_y,previous_read,previous_x,previous_y,"
                  "camera_cut,heading,right_heading,pitch,read_choice,heading_per_count,pitch_per_count\n";
        m_file << "# turn,reflex_frame_id,ticks,aim,read_x,read_y,aim_x,aim_y,heading,pitch,gated\n";
        m_file << "# repeat,reflex_frame_id,ticks,aim,read_x,read_y,aim_x,aim_y,heading,pitch,gated\n";
        return true;
      }

      dxvk::mutex m_mutex;
      std::ofstream m_file;
      std::vector<RtxFrameWarpMouse::Report> m_reports;
      uint64_t m_nextReport = 0;
    };

    // The gate thread can write a turn while the process exits, so the log is never destroyed.
    FrameLog& frameLog() {
      static FrameLog* const pLog = new FrameLog();
      return *pLog;
    }
  }

  // Holds the GPU at the warp until the newest camera is written into the matrix buffer the warp reads.
  // See documentation/FrameWarp.md, "The late camera".
  class RtxFrameWarpGate {
  public:
    struct Job {
      uint64_t value = 0;
      uint64_t reflexFrameId = 0;
      Rc<DxvkBuffer> matrixBuffer;

      // These hold the camera the frame was drawn with.
      Matrix4d worldToView;
      Matrix4d viewToWorld;
      Matrix4d viewToClip;
      bool isLHS = true;

      Vector3d worldUp;
      RtxFrameWarpMouse* pMouse = nullptr;
      RtxFrameWarp::TurnModel turn;
      double debugHeading = 0.0;
      double debugPitch = 0.0;
      // Set while rtx.frameWarp.logFrames is on, for the turn to go to the frame log.
      bool logTurn = false;
      // The extra presentations wait for their turn relative to the first sample.
      int64_t latestRead = 0;
      double repeatIntervalMs = 0.0;
      int updateCount = 1;
      int updateIndex = 0;
    };

    explicit RtxFrameWarpGate(DxvkDevice* device)
      : m_device(device) {
      m_inputsReady = RtxSemaphore::createTimeline(device, "Frame Warp inputs ready", 0);
      m_gate = RtxSemaphore::createTimeline(device, "Frame Warp gate", 0);

      for (uint32_t i = 0; i < m_matrixBuffers.size(); i++) {
        DxvkBufferCreateInfo info = {};
        info.size = kMatrixBufferSize;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
        info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
        m_matrixBuffers[i] = device->createBuffer(info,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          DxvkMemoryStats::Category::RTXBuffer, "Frame Warp matrix buffer");

        // The runtime takes the buffer's address from its handle, so the matrices sit at its start.
        m_usable &= m_matrixBuffers[i]->getSliceHandle().offset == 0 && m_matrixBuffers[i]->mapPtr(0) != nullptr;
      }

      if (!m_usable) {
        Logger::warn("[Frame Warp] The matrix buffers do not start their allocation, so the camera is written when the frame is recorded.");
      }

      m_thread = dxvk::thread([this] { run(); });
    }

    ~RtxFrameWarpGate() {
      {
        std::lock_guard<dxvk::mutex> lock(m_mutex);
        m_stopping = true;
      }
      m_condition.notify_one();

      // The thread opens every gate pushed so far before it stops, so no GPU work is left waiting.
      if (m_thread.joinable()) {
        m_thread.join();
      }
      if (m_timer != nullptr) {
        CloseHandle(m_timer);
      }
    }

    bool canSchedule() const {
      // Four views can use the entire ring in one frame. A watchdog timeout may release the
      // next gate before the GPU has finished reading this slot, so check before queuing a write.
      return m_usable && !matrixBuffer(m_lastValue + 1)->isInUse();
    }

    VkSemaphore inputsReadySemaphore() const {
      return m_inputsReady->handle();
    }

    VkSemaphore gateSemaphore() const {
      return m_gate->handle();
    }

    // The CS thread reserves the first value. The presenter reserves any others in submission order.
    uint64_t nextValue() {
      return ++m_lastValue;
    }

    const Rc<DxvkBuffer>& matrixBuffer(uint64_t value) const {
      return m_matrixBuffers[value % m_matrixBuffers.size()];
    }

    // Every value the GPU waits on needs its job, or the GPU waits until the device is lost.
    void push(Job job) {
      {
        std::lock_guard<dxvk::mutex> lock(m_mutex);
        m_jobs.push_back(std::move(job));
      }
      m_condition.notify_one();
    }

    float lastTurnDegrees() const {
      return m_lastTurnDegrees.load();
    }

    float frameAgeMs() const {
      return m_frameAgeMs.load();
    }

    float warpAgeMs() const {
      return m_warpAgeMs.load();
    }

    uint64_t watchdogCount() const {
      return m_watchdogCount.load();
    }

  private:
    // Each buffer holds one camera update, as frameWarp::writeTurnMatrices writes it.
    static constexpr VkDeviceSize kMatrixBufferSize = kTurnMatricesSize;
    // A frame whose GPU work runs longer than this gets the camera as it stands then, so a stall cannot hold the GPU forever.
    static constexpr uint64_t kWatchdogNs = 100'000'000ull;

    void run() {
      env::setThreadName("rtx-frame-warp-gate");
      // The GPU idles at the gate until this thread wakes, so the game's threads must not keep it waiting.
      SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);

      while (true) {
        Job job;
        {
          std::unique_lock<dxvk::mutex> lock(m_mutex);
          m_condition.wait(lock, [this] { return m_stopping || !m_jobs.empty(); });
          if (m_jobs.empty()) {
            break;
          }
          job = std::move(m_jobs.front());
          m_jobs.pop_front();
        }

        if (job.updateIndex) {
          waitForRepeat(job);
        } else {
          waitForInputs(job.value);
          m_firstSample = qpcNow();
        }
        open(job);
      }
    }

    void waitForInputs(uint64_t value) {
      const VkSemaphore semaphore = m_inputsReady->handle();
      VkSemaphoreWaitInfo waitInfo = {};
      waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
      waitInfo.semaphoreCount = 1;
      waitInfo.pSemaphores = &semaphore;
      waitInfo.pValues = &value;

      if (m_device->vkd()->vkWaitSemaphores(m_device->handle(), &waitInfo, kWatchdogNs) == VK_TIMEOUT) {
        m_watchdogCount++;
      }
    }

    void waitForRepeat(const Job& job) {
      const double delayMs = frameWarp::repeatDelayMs(job.repeatIntervalMs, ticksToMs(m_firstSample - job.latestRead),
                                                      job.updateIndex, job.updateCount);
      const double remainingMs = delayMs - ticksToMs(qpcNow() - m_firstSample);
      if (remainingMs <= 0.0) {
        return;
      }

      if (m_timer == nullptr) {
        m_timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE);
      }
      LARGE_INTEGER due;
      due.QuadPart = -std::max<int64_t>(1, int64_t(remainingMs * 10000.0));
      if (m_timer != nullptr && SetWaitableTimer(m_timer, &due, 0, nullptr, nullptr, FALSE)) {
        WaitForSingleObject(m_timer, 10);
      } else {
        Sleep(DWORD(remainingMs));
      }
    }

    void open(const Job& job) {
      const bool repeat = job.updateIndex > 0;
      MouseTurn mouseTurn = turnFromMouse(job.turn, job.pMouse);
      if (repeat && !mouseTurn.aimTicks) {
        // Crossing the warp limit between samples must not snap the view back to the original camera.
        mouseTurn = m_lastTurn;
      } else {
        m_lastTurn = mouseTurn;
      }
      const double heading = mouseTurn.heading + job.debugHeading;
      const double pitch = mouseTurn.pitch + job.debugPitch;

      // The camera the frame shows is built here.
      if (!repeat) {
        RtxReflex::setLateWarpMarker(job.reflexFrameId, RtxReflex::LateWarpMarker::CameraConstructed);
      }

      const Matrix4d targetWorldToView =
        frameWarp::turnedWorldToView(job.worldToView, job.viewToWorld, job.isLHS, job.worldUp, heading, pitch);
      publishCameras(frameWarp::makeCameraData(job.worldToView, targetWorldToView, job.viewToClip), job.matrixBuffer, nullptr);

      // Opening the gate releases the warp to the GPU, which is the late warp's submission.
      if (repeat) {
        m_gate->signal(job.value);
      } else {
        RtxReflex::setLateWarpMarker(job.reflexFrameId, RtxReflex::LateWarpMarker::SubmitStart);
        m_gate->signal(job.value);
        RtxReflex::setLateWarpMarker(job.reflexFrameId, RtxReflex::LateWarpMarker::SubmitEnd);
      }

      const int64_t now = qpcNow();
      m_lastTurnDegrees = float(std::sqrt(heading * heading + pitch * pitch) / kRadiansPerDegree);

      // A frame drawn from the same read as the frame before means the game stopped reading the mouse, as on a loading screen.
      if (!repeat && mouseTurn.aimTicks && job.turn.read.ticks != m_ageReadTicks) {
        m_ageReadTicks = job.turn.read.ticks;
        m_frameAgeMs = smoothedAge(m_frameAgeMs.load(), float(ticksToMs(now - job.turn.read.ticks)));
        m_warpAgeMs = smoothedAge(m_warpAgeMs.load(), float(ticksToMs(now - mouseTurn.aimTicks)));
      }

      if (job.logTurn) {
        frameLog().writeTurn(job.reflexFrameId, now, mouseTurn, true, repeat);
      }
    }

    DxvkDevice* m_device;
    Rc<RtxSemaphore> m_inputsReady;
    Rc<RtxSemaphore> m_gate;
    std::array<Rc<DxvkBuffer>, 4> m_matrixBuffers;
    bool m_usable = true;
    uint64_t m_lastValue = 0;

    dxvk::mutex m_mutex;
    dxvk::condition_variable m_condition;
    std::deque<Job> m_jobs;
    bool m_stopping = false;
    dxvk::thread m_thread;
    HANDLE m_timer = nullptr;
    int64_t m_firstSample = 0;
    MouseTurn m_lastTurn;

    // Holds the read the camera ages were last taken for, on the gate thread.
    int64_t m_ageReadTicks = 0;

    // These are written on the gate thread and read on the CS thread.
    // The ages are how old the frame's camera and the warp's camera are as the gate opens, in milliseconds.
    std::atomic<float> m_lastTurnDegrees = { 0.0f };
    std::atomic<float> m_frameAgeMs = { 0.0f };
    std::atomic<float> m_warpAgeMs = { 0.0f };
    std::atomic<uint64_t> m_watchdogCount = { 0 };
  };

  struct RtxFrameWarp::Warp {
    NGXLatewarpContext::Inputs inputs;
    RtxFrameWarpGate::Job job;
    OverlayResponse overlays;
    bool showsUnrendered = false;
  };

  RtxFrameWarp::RtxFrameWarp(DxvkDevice* device)
    : CommonDeviceObject(device)
    , m_mouseModel(std::make_unique<frameWarp::MouseModel>()) {
    for (std::atomic<uint64_t>& reflexFrameId : m_lateWarpedFrames) {
      reflexFrameId = UINT64_MAX;
    }
  }

  bool RtxFrameWarp::isLateWarped(uint64_t reflexFrameId) const {
    return m_lateWarpedFrames[reflexFrameId % m_lateWarpedFrames.size()].load() == reflexFrameId;
  }

  RtxFrameWarp::~RtxFrameWarp() = default;

  void RtxFrameWarp::onDestroy() {
    m_repeat.reset();
    // The gate opens its pending warps as it stops, ahead of the device's idle wait.
    m_gate = nullptr;

    if (m_feature != nullptr) {
      m_feature->releaseNGXFeature();
      m_feature = nullptr;
    }
  }

  bool RtxFrameWarp::isActive() const {
    if (!enable()) {
      return false;
    }

    DxvkObjects* common = m_device->getCommon();
    if (!common->metaNGXContext().supportsLatewarp()) {
      return false;
    }

    // NVIDIA's Frame Warp does not run with frame generation.
    const bool dlfgInUse = DxvkDLFG::enable() && common->metaNGXContext().supportsDLFG();
    return !dlfgInUse && !common->metaFSRFrameGen().isActive();
  }

  RtxFrameWarp::MouseReads RtxFrameWarp::getReportedMouseReads() {
    std::lock_guard<dxvk::mutex> lock(s_reportedReadsMutex);
    return s_reportedReads;
  }

  void RtxFrameWarp::recordRawInput(HRAWINPUT input) {
    if (s_mouseHistoryWanted.load(std::memory_order_relaxed)) {
      mouseHistory().record(input);
    }
  }

  bool RtxFrameWarp::ensureResources(RtxContext* ctx, const Rc<DxvkImage>& backbufferImage) {
    const DxvkImageCreateInfo& info = backbufferImage->info();
    if (info.sampleCount != VK_SAMPLE_COUNT_1_BIT || info.type != VK_IMAGE_TYPE_2D) {
      m_status = "The back buffer is multisampled";
      return false;
    }

    if (m_hudless.image != nullptr && info.format == m_backbufferFormat &&
        info.extent.width == m_backbufferExtent.width && info.extent.height == m_backbufferExtent.height) {
      return true;
    }

    m_backbufferFormat = info.format;
    m_backbufferExtent = { info.extent.width, info.extent.height, 1 };
    m_hudlessFrameId = kInvalidFrameIndex;

    const VkFormatFeatureFlags features = m_device->adapter()->formatProperties(info.format).optimalTilingFeatures;
    const VkFormat outputFormat = (features & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0
      ? info.format
      : VK_FORMAT_R16G16B16A16_SFLOAT;

    // An HDR picture's copies are scaled in place for the warp, so they are storage images, in the output's format.
    // Any other picture's copies are only sampled, so their format needs no storage support.
    m_scalesHdr = RtxNgxPassthrough::isHdrColorFormat(info.format);
    const VkFormat copyFormat = m_scalesHdr ? outputFormat : info.format;
    const VkImageUsageFlags copyUsage = m_scalesHdr ? VK_IMAGE_USAGE_STORAGE_BIT : 0;

    Rc<DxvkContext> dxvkCtx = ctx;
    m_hudless = Resources::createImageResource(dxvkCtx, "Frame Warp HUD-less", m_backbufferExtent, copyFormat,
                                               1, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 0, copyUsage);
    m_backbufferCopy = Resources::createImageResource(dxvkCtx, "Frame Warp back buffer", m_backbufferExtent, copyFormat,
                                                      1, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 0, copyUsage);
    m_uiColorAlpha = Resources::createImageResource(dxvkCtx, "Frame Warp UI alpha", m_backbufferExtent, VK_FORMAT_R8G8B8A8_UNORM);
    m_output = Resources::createImageResource(dxvkCtx, "Frame Warp output", m_backbufferExtent, outputFormat);

    // The marker pictures are made again for the new back buffer the next time the unrendered areas are shown.
    m_marker = Resources::Resource();
    m_warpedMarker = Resources::Resource();

    Logger::info(str::format("[Frame Warp] Created resources for a ", m_backbufferExtent.width, "x", m_backbufferExtent.height,
                             " back buffer, output format ", outputFormat,
                             m_scalesHdr
                               ? ", with the HDR picture scaled into 0 to 1 for the warp."
                               : "."));
    return true;
  }

  bool RtxFrameWarp::ensureFeature(RtxContext* ctx, const VkExtent2D& extent) {
    const bool sameExtent = m_featureExtent.width == extent.width && m_featureExtent.height == extent.height;
    if (m_feature != nullptr && m_feature->isInitialized() && sameExtent) {
      return true;
    }

    if (m_featureFailed && sameExtent) {
      return false;
    }

    if (m_feature == nullptr) {
      m_feature = m_device->getCommon()->metaNGXContext().createLatewarpContext();
    }

    m_featureExtent = extent;

    if (m_feature == nullptr) {
      m_featureFailed = true;
      m_status = "NGX could not provide parameters for the feature";
      return false;
    }

    // The previous feature may still be in flight.
    if (m_feature->isInitialized()) {
      m_device->waitForIdle();
    }

    m_featureFailed = !m_feature->initialize(ctx, extent.width, extent.height);

    if (m_featureFailed) {
      m_status = "NGX refused to create the feature";
      return false;
    }

    return true;
  }

  void RtxFrameWarp::captureHudless(RtxContext* ctx, const Rc<DxvkImage>& backbufferImage) {
    if (backbufferImage == nullptr || !ensureResources(ctx, backbufferImage)) {
      return;
    }

    copyWholeImage(ctx, m_hudless.image, backbufferImage);
    m_hudlessFrameId = m_device->getCurrentFrameId();
  }

  void RtxFrameWarp::setOverlayResponse(OverlayResponse response) {
    m_overlayResponse = std::move(response);
    m_overlayResponseFrameId = m_device->getCurrentFrameId();
  }

  void RtxFrameWarp::dispatchUiAlpha(RtxContext* ctx, const OverlayResponse& overlays) {
    ScopedGpuProfileZone(ctx, "Frame Warp UI Alpha");

    const bool overlayResponse = overlays.overWhite != nullptr;

    FrameWarpUiAlphaArgs args = {};
    args.resolution.x = m_backbufferExtent.width;
    args.resolution.y = m_backbufferExtent.height;
    args.threshold = kUiThreshold;
    args.overlayResponse = overlayResponse;
    args.overlayTolerance = kOverlayResponseTolerance;
    args.greyLevel = kOverlayResponseGrey;
    args.clampsToOne = !m_scalesHdr;

    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_BACKBUFFER, m_backbufferCopy.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_HUDLESS, m_hudless.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_OUTPUT, m_uiColorAlpha.view, nullptr);
    // Without a response, the HUD-less copy fills the shader's inputs for it, which it does not read then.
    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_OVERLAY_OVER_WHITE_INPUT, overlayResponse ? overlays.overWhite : m_hudless.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_OVERLAY_OVER_GREY_INPUT, overlayResponse ? overlays.overGrey : m_hudless.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_OVERLAY_OVER_BLACK_INPUT, overlayResponse ? overlays.overBlack : m_hudless.view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, FrameWarpUiAlphaShader::getShader());
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(m_backbufferExtent, VkExtent3D { 16, 16, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxFrameWarp::dispatchOverlayCompose(DxvkContext* ctx, const OverlayResponse& overlays) {
    ScopedGpuProfileZone(ctx, "Frame Warp Overlay Compose");

    FrameWarpOverlayComposeArgs args = {};
    args.resolution.x = m_backbufferExtent.width;
    args.resolution.y = m_backbufferExtent.height;
    args.threshold = kUiThreshold;
    args.tolerance = kOverlayResponseTolerance;
    args.greyLevel = kOverlayResponseGrey;
    args.copyScale = m_scalesHdr ? kHdrRangeScale : 1.0f;
    args.clampsToOne = !m_scalesHdr;

    ctx->bindResourceView(FRAME_WARP_OVERLAY_COMPOSE_BACKBUFFER_INPUT, m_backbufferCopy.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_OVERLAY_COMPOSE_HUDLESS_INPUT, m_hudless.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_OVERLAY_COMPOSE_OVER_WHITE_INPUT, overlays.overWhite, nullptr);
    ctx->bindResourceView(FRAME_WARP_OVERLAY_COMPOSE_OVER_GREY_INPUT, overlays.overGrey, nullptr);
    ctx->bindResourceView(FRAME_WARP_OVERLAY_COMPOSE_OVER_BLACK_INPUT, overlays.overBlack, nullptr);
    ctx->bindResourceView(FRAME_WARP_OVERLAY_COMPOSE_OUTPUT_INPUT_OUTPUT, m_output.view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, FrameWarpOverlayComposeShader::getShader());
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(m_backbufferExtent, VkExtent3D { 16, 16, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxFrameWarp::dispatchScale(DxvkContext* ctx, const Resources::Resource& image, float scale) {
    ScopedGpuProfileZone(ctx, "Frame Warp HDR Scale");

    FrameWarpScaleArgs args = {};
    args.resolution.x = m_backbufferExtent.width;
    args.resolution.y = m_backbufferExtent.height;
    args.scale = scale;

    ctx->bindResourceView(FRAME_WARP_SCALE_IMAGE_INPUT_OUTPUT, image.view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, FrameWarpScaleShader::getShader());
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(m_backbufferExtent, VkExtent3D { 16, 16, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxFrameWarp::ensureUnrenderedResources(RtxContext* ctx) {
    if (m_marker.image != nullptr) {
      return;
    }

    // The runtime takes the marker in place of the frame's pictures and writes it warped, so both share the output's format.
    Rc<DxvkContext> dxvkCtx = ctx;
    const VkFormat format = m_output.image->info().format;
    m_marker = Resources::createImageResource(dxvkCtx, "Frame Warp marker", m_backbufferExtent, format);
    m_warpedMarker = Resources::createImageResource(dxvkCtx, "Frame Warp warped marker", m_backbufferExtent, format);

    ScopedGpuProfileZone(ctx, "Frame Warp Marker");

    FrameWarpMarkerArgs args = {};
    args.resolution.x = m_backbufferExtent.width;
    args.resolution.y = m_backbufferExtent.height;

    ctx->bindResourceView(FRAME_WARP_MARKER_OUTPUT, m_marker.view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, FrameWarpMarkerShader::getShader());
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(m_backbufferExtent, VkExtent3D { 16, 16, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxFrameWarp::dispatchUnrendered(DxvkContext* ctx, const Rc<DxvkBuffer>& matrices,
                                        const Rc<DxvkImageView>& noWarpMask, const VkExtent2D& noWarpMaskExtent) {
    ScopedGpuProfileZone(ctx, "Frame Warp Unrendered Areas");

    const bool hasMask = noWarpMask != nullptr;

    FrameWarpUnrenderedArgs args = {};
    args.resolution.x = m_backbufferExtent.width;
    args.resolution.y = m_backbufferExtent.height;
    args.maskResolution.x = hasMask ? noWarpMaskExtent.width : 0;
    args.maskResolution.y = hasMask ? noWarpMaskExtent.height : 0;
    args.sameColor = kSameColor;
    args.maxSourceMissPixels = kMaxSourceMissPixels;
    args.hudlessScale = m_scalesHdr ? kHdrRangeScale : 1.0f;

    ctx->bindResourceBuffer(FRAME_WARP_UNRENDERED_MATRICES, DxvkBufferSlice(matrices, 0, kTurnMatricesSize));
    ctx->bindResourceView(FRAME_WARP_UNRENDERED_HUDLESS, m_hudless.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UNRENDERED_WARPED_MARKER, m_warpedMarker.view, nullptr);
    // The pass reads nothing from the mask's binding when there is no mask, and the binding still has to hold an image.
    ctx->bindResourceView(FRAME_WARP_UNRENDERED_NO_WARP_MASK, hasMask ? noWarpMask : m_uiColorAlpha.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UNRENDERED_UI_ALPHA, m_uiColorAlpha.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UNRENDERED_OUTPUT, m_output.view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, FrameWarpUnrenderedShader::getShader());
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(m_backbufferExtent, VkExtent3D { 16, 16, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxFrameWarp::updateMouseModel(const frameWarp::CameraAngles& angles, const MouseReads& mouseReads, bool cameraCut) {
    const MouseReads previousReads = m_previousReads;
    m_previousReads = mouseReads;

    // Each read model takes the counts between the reads that it says the two frames were drawn from.
    const bool betweenReports = resampleMouse();
    frameWarp::ReadCounts counts;
    for (uint32_t read = 0; read < counts.size(); read++) {
      const MouseRead& from = read == frameWarp::kLatestRead ? previousReads.latest : previousReads.previous;
      const MouseRead& to = read == frameWarp::kLatestRead ? mouseReads.latest : mouseReads.previous;

      double fromX = 0.0;
      double fromY = 0.0;
      double toX = 0.0;
      double toY = 0.0;
      if (!countsAtRead(from, *m_pMouse, betweenReports, fromX, fromY) || !countsAtRead(to, *m_pMouse, betweenReports, toX, toY)) {
        continue;
      }

      counts[read].valid = true;
      counts[read].x = toX - fromX;
      counts[read].y = toY - fromY;
    }

    m_mouseModel->update(angles, counts, cameraCut, steepPitchRadians());
  }

  RtxFrameWarp::TurnModel RtxFrameWarp::currentTurnModel(double pitch, const MouseReads& mouseReads) {
    const uint32_t readChoice = m_mouseModel->readChoice();
    const frameWarp::ReadModel& model = m_mouseModel->readModel(readChoice);
    m_statReadChoice = readChoice;
    m_statReadVotes = m_mouseModel->readVotes();

    const auto storeAxis = [this](uint32_t stat, const frameWarp::AxisModel& axis) {
      m_statDegreesPerCount[stat] = axis.known ? float(axis.perCount / kRadiansPerDegree) : 0.0f;
      m_statTrust[stat] = axis.trust;
    };
    storeAxis(kStatLevelYaw, model.yaw[frameWarp::kLevelYaw]);
    storeAxis(kStatSteepYaw, model.yaw[frameWarp::kSteepYaw]);
    storeAxis(kStatPitch, model.pitch);

    const frameWarp::TurnPerCount perCount = m_mouseModel->turnPerCount(pitch, steepPitchRadians());

    TurnModel turn;
    turn.read = readChoice == frameWarp::kLatestRead ? mouseReads.latest : mouseReads.previous;
    turn.delayTicks = int64_t(double(inputDelayMs()) * ticksPerMs());
    turn.resample = resampleMouse();
    turn.headingPerCount = perCount.heading;
    turn.pitchPerCount = perCount.pitch;
    return turn;
  }

  void RtxFrameWarp::apply(RtxContext* ctx, DxvkBarrierSet& barriers, const Rc<DxvkImage>& backbufferImage,
                           const MouseReads& mouseReads, uint64_t reflexFrameId) {
    ScopedCpuProfileZone();
    // All views of this frame use the same overlay response.
    const uint32_t frameId = m_device->getCurrentFrameId();
    OverlayResponse overlays;
    if (m_overlayResponseFrameId == frameId) {
      overlays = std::move(m_overlayResponse);
    }
    m_overlayResponse = OverlayResponse();

    if (!isActive() || backbufferImage == nullptr) {
      return;
    }

    if (m_hudlessFrameId != frameId) {
      m_status = "Waiting for a frame with a HUD-less copy";
      return;
    }

    RtxNgxPassthrough::FrameWarpInputs scene;
    if (!m_device->getCommon()->metaNgxPassthrough().getFrameWarpInputs(scene)) {
      m_status = "Waiting for a frame with scene depth";
      return;
    }

    const RtCamera& camera = ctx->getSceneManager().getCamera();
    if (!camera.isValid(frameId)) {
      m_status = "Waiting for a frame with a camera";
      return;
    }

    const double debugHeading = double(debugYawDegrees()) * kRadiansPerDegree;
    const double debugPitch = double(debugPitchDegrees()) * kRadiansPerDegree;
    const frameWarp::WorldAxes axes = frameWarp::worldAxes(zUp());

    // The frame log holds what the warp follows the mouse with, so it is written only while the warp does.
    const bool logsFrames = logFrames() && followMouse();
    if (m_logsFrames && !logsFrames) {
      frameLog().close();
    }
    m_logsFrames = logsFrames;

    TurnModel turn;
    if (followMouse()) {
      if (m_pMouse == nullptr) {
        s_mouseHistoryWanted.store(true);
        m_pMouse = &mouseHistory();
      }

      // The game's reads come counted in the bridge's track once that track holds the mouse's reports.
      m_pMouse->setFeed(mouseReads.latest.counted);
      m_pMouse->sync();

      const frameWarp::CameraAngles angles = frameWarp::cameraAngles(camera.getViewToWorld(), camera.isLHS(), axes);
      updateMouseModel(angles, mouseReads, scene.cameraCut);
      turn = currentTurnModel(angles.pitch, mouseReads);

      if (logsFrames) {
        FrameLog::Frame frame;
        frame.frameId = frameId;
        frame.reflexFrameId = reflexFrameId;
        frame.reads = mouseReads;
        frame.cameraCut = scene.cameraCut;
        frame.angles = angles;
        frame.readChoice = m_statReadChoice.load();
        frame.turn = turn;
        frameLog().writeFrame(*m_pMouse, frame);
      }

      if (frameId - m_lastLogFrameId >= kLogIntervalFrames) {
        m_lastLogFrameId = frameId;
        const int readVotes = m_statReadVotes.load();
        Logger::info(str::format("[Frame Warp] ", m_warpCount.load(), " frames warped. Reads: ", mouseReads.latest.ticks != 0 ? "reported" : "missing",
                                 ", mouse from the ", m_pMouse->followsTrack() ? "bridge's track" : "overlay window",
                                 ", frames drawn from the ", m_statReadChoice.load() == frameWarp::kLatestRead ? "latest" : "previous",
                                 " read, with the previous read ", std::abs(readVotes), " votes ", readVotes > 0 ? "ahead" : "behind",
                                 ". Yaw ", m_statDegreesPerCount[kStatLevelYaw].load(), " degrees a count, trust ", m_statTrust[kStatLevelYaw].load(), ".",
                                 steepPitchDegrees() > 0.0f
                                   ? str::format(" Steep yaw ", m_statDegreesPerCount[kStatSteepYaw].load(), " degrees a count, trust ",
                                                 m_statTrust[kStatSteepYaw].load(), ".")
                                   : "",
                                 " Pitch ", m_statDegreesPerCount[kStatPitch].load(), " degrees a count, trust ", m_statTrust[kStatPitch].load(),
                                 ". Read model misses ", m_mouseModel->readModel(frameWarp::kLatestRead).error / kRadiansPerDegree, " and ",
                                 m_mouseModel->readModel(frameWarp::kPreviousRead).error / kRadiansPerDegree,
                                 " degrees. Camera age ", m_statFrameAgeMs.load(),
                                 " ms without Frame Warp",
                                 m_statWarpAgeMeasured.load() ? str::format(" and ", m_statWarpAgeMs.load(), " ms with it.") : ".",
                                 m_gate != nullptr ? str::format(" Gate watchdog fired ", m_gate->watchdogCount(), " times.") : "",
                                 cameraUpdatesPerFrame() > 1 ? str::format(" Extra warps: ", m_repeatCount.load(), ".") : ""));
      }
    } else {
      // The camera ages describe the mouse, which the warp is not following.
      m_statFrameAgeMs = 0.0f;
      m_statWarpAgeMeasured = false;
    }

    const bool turnsWithMouse = turn.headingPerCount != 0.0 || turn.pitchPerCount != 0.0;
    const bool turnsForDebug = std::abs(debugHeading) >= kMinTurnRadians || std::abs(debugPitch) >= kMinTurnRadians;
    if (!turnsWithMouse && !turnsForDebug) {
      if (!followMouse()) {
        m_status = "Active, with no turn to make";
      } else if (m_mouseModel->hasMeasure()) {
        m_status = "Active, waiting for the camera to follow the mouse";
      } else {
        m_status = "Active, learning how the mouse turns the camera";
      }
      return;
    }

    if (lateCamera() && m_gate == nullptr) {
      m_gate = std::make_unique<RtxFrameWarpGate>(m_device);
    }

    // A gated warp runs on every frame the model trusts, because the mouse may still move before the GPU reaches it.
    // Otherwise the turn is known now, and a frame without one is left as it was drawn.
    const bool gated = lateCamera() && m_gate->canSchedule();
    double heading = debugHeading;
    double pitch = debugPitch;
    if (!gated) {
      const MouseTurn mouseTurn = turnFromMouse(turn, m_pMouse);
      heading += mouseTurn.heading;
      pitch += mouseTurn.pitch;

      if (logsFrames) {
        frameLog().writeTurn(reflexFrameId, qpcNow(), mouseTurn, false);
      }

      // The GPU reaches the warp at a time this thread does not know, so the age with the warp goes unmeasured.
      // A frame drawn from the same read as the frame before means the game stopped reading the mouse, as on a loading screen.
      if (turn.read.ticks != 0 && turn.read.ticks != m_ageReadTicks) {
        m_ageReadTicks = turn.read.ticks;
        m_statFrameAgeMs = smoothedAge(m_statFrameAgeMs.load(), float(ticksToMs(qpcNow() - turn.read.ticks)));
      }
      m_statWarpAgeMeasured = false;

      if (std::abs(heading) < kMinTurnRadians && std::abs(pitch) < kMinTurnRadians) {
        m_status = "Active, with no turn to make";
        return;
      }
    }

    if (!ensureResources(ctx, backbufferImage) ||
        !ensureFeature(ctx, VkExtent2D { m_backbufferExtent.width, m_backbufferExtent.height })) {
      return;
    }

    const bool showsUnrendered = debugShowUnrendered();

    // With overlays drawn after the HUD-less copy, the runtime turns the scene alone and the overlays are put back over it.
    // See documentation/FrameWarp.md, "How it works".
    const auto fitsBackbuffer = [&](const Rc<DxvkImageView>& view) {
      return view != nullptr &&
             view->imageInfo().extent.width == m_backbufferExtent.width &&
             view->imageInfo().extent.height == m_backbufferExtent.height;
    };
    if (!fitsBackbuffer(overlays.overWhite) || !fitsBackbuffer(overlays.overGrey) || !fitsBackbuffer(overlays.overBlack)) {
      overlays = OverlayResponse();
    }
    const bool composesOverlays = overlays.overWhite != nullptr;

    {
      ScopedGpuProfileZone(ctx, "Frame Warp Inputs");
      copyWholeImage(ctx, m_backbufferCopy.image, backbufferImage);
      dispatchUiAlpha(ctx, overlays);

      if (m_scalesHdr) {
        dispatchScale(ctx, m_hudless, 1.0f / kHdrRangeScale);
        dispatchScale(ctx, m_backbufferCopy, 1.0f / kHdrRangeScale);
      }

      if (showsUnrendered) {
        ensureUnrenderedResources(ctx);
      }
    }

    const Matrix4d& renderedWorldToView = camera.getWorldToView();
    const Matrix4d& viewToClip = camera.getViewToProjection();

    Warp warp;
    warp.showsUnrendered = showsUnrendered;
    warp.overlays = std::move(overlays);
    warp.job.reflexFrameId = reflexFrameId;
    auto& inputs = warp.inputs;
    inputs.hudlessColor = m_hudless.view;
    inputs.backbuffer = composesOverlays ? m_hudless.view : m_backbufferCopy.view;
    inputs.uiColorAlpha = m_uiColorAlpha.view;
    inputs.depth = scene.depth;
    inputs.depthExtent = scene.renderExtent;
    inputs.depthInverted = scene.depthReversed;
    camera.getJittering(inputs.jitter);
    if (maskFirstPerson()) {
      inputs.noWarpMask = scene.firstPersonMask;
      inputs.noWarpMaskExtent = scene.renderExtent;
    }
    inputs.output = m_output.view;
    inputs.frameId = uint32_t(reflexFrameId);

    // These hand the runtime the cameras themselves when the recorded matrix buffer cannot hold the turn.
    float targetWorldToViewData[16];
    float renderedWorldToViewData[16];
    float viewToClipData[16];

    // The runtime reads the turn from a matrix buffer as the GPU runs the warp.
    // The gate thread writes a gated warp's turn there. Any other turn is known now, and its write is recorded ahead of the warp.
    if (gated) {
      // The frame so far goes to the GPU and tells the gate thread when it is done.
      // The warp waits for the gate thread, which writes the camera into the matrix buffer as late as it can.
      const uint64_t value = m_gate->nextValue();
      ctx->getCommandList()->addSignalSemaphore(m_gate->inputsReadySemaphore(), value);
      ctx->flushCommandList();
      ctx->getCommandList()->addWaitSemaphore(m_gate->gateSemaphore(), value);

      auto& job = warp.job;
      job.value = value;
      job.matrixBuffer = m_gate->matrixBuffer(value);
      job.worldToView = renderedWorldToView;
      job.viewToWorld = camera.getViewToWorld();
      job.viewToClip = viewToClip;
      job.isLHS = camera.isLHS();
      job.worldUp = axes.up;
      job.pMouse = m_pMouse;
      job.turn = turn;
      job.debugHeading = debugHeading;
      job.debugPitch = debugPitch;
      job.logTurn = logsFrames;
      inputs.matrixBuffer = job.matrixBuffer;
      m_gate->push(job);
    } else {
      if (m_recordedMatrices == nullptr) {
        DxvkBufferCreateInfo info = {};
        // Writing the whole of a small buffer can move it to new memory.
        // Writing part of it keeps the turn at the start of the allocation, where the runtime looks for it.
        info.size = 2 * kTurnMatricesSize;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        m_recordedMatrices = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                    DxvkMemoryStats::Category::RTXBuffer, "Frame Warp recorded matrices");
      }

      const Matrix4d targetWorldToView =
        frameWarp::turnedWorldToView(renderedWorldToView, camera.getViewToWorld(), camera.isLHS(), axes.up, heading, pitch);
      const auto& turnMatrices = m_recordedMatrices;
      publishCameras(frameWarp::makeCameraData(renderedWorldToView, targetWorldToView, viewToClip), turnMatrices, ctx);

      // The runtime takes the buffer's address from its handle.
      if (turnMatrices->getSliceHandle().offset == 0) {
        inputs.matrixBuffer = turnMatrices;
      } else {
        ONCE(Logger::warn("[Frame Warp] The recorded matrix buffer does not start its allocation, so the runtime is handed the cameras directly."));
        frameWarp::toNgxMatrix(targetWorldToViewData, targetWorldToView);
        frameWarp::toNgxMatrix(renderedWorldToViewData, renderedWorldToView);
        frameWarp::toNgxMatrix(viewToClipData, viewToClip);
        inputs.targetWorldToView = targetWorldToViewData;
        inputs.targetViewToClip = viewToClipData;
        inputs.renderedWorldToView = renderedWorldToViewData;
        inputs.renderedViewToClip = viewToClipData;
      }
    }

    if (!evaluate(ctx, barriers, warp)) {
      return;
    }

    {
      ScopedGpuProfileZone(ctx, "Frame Warp Output");
      copyWholeImage(ctx, backbufferImage, m_output.image);
    }

    // Reuse only the gated path. The recorded path can point at matrices on this stack.
    const auto& latest = mouseReads.latest;
    if (cameraUpdatesPerFrame() > 1 && gated && turnsWithMouse && !scene.cameraCut && !showsUnrendered && latest.counted &&
        latest.ticks > mouseReads.previous.ticks && mouseReads.previous.ticks > 0 && turn.read.ticks > 0) {
      warp.job.latestRead = latest.ticks;
      warp.job.updateCount = std::clamp(cameraUpdatesPerFrame(), 1, 4);
      warp.job.repeatIntervalMs = ticksToMs(latest.ticks - mouseReads.previous.ticks);
      m_repeat = std::make_unique<Warp>(std::move(warp));
    }

    // The ages describe the mouse, so they are left as they stand while the warp is not following it.
    if (gated && followMouse()) {
      m_statFrameAgeMs = m_gate->frameAgeMs();
      m_statWarpAgeMs = m_gate->warpAgeMs();
      m_statWarpAgeMeasured = true;
    }

    m_lateWarpedFrames[reflexFrameId % m_lateWarpedFrames.size()] = reflexFrameId;
    m_warpCount++;
    m_status = gated ? "Active, reading the mouse at the GPU" : "Active";
  }

  bool RtxFrameWarp::hasRepeatInterval() {
    const MouseReads reads = getReportedMouseReads();
    const double intervalMs = ticksToMs(reads.latest.ticks - reads.previous.ticks);
    return reads.latest.counted && reads.previous.ticks > 0 &&
           frameWarp::repeatDelayMs(intervalMs, ticksToMs(qpcNow() - reads.latest.ticks), 1, cameraUpdatesPerFrame()) >= 3.0;
  }

  bool RtxFrameWarp::canRepeat(uint64_t reflexFrameId) const {
    if (m_repeat == nullptr || m_repeat->job.reflexFrameId != reflexFrameId || !m_gate->canSchedule()) {
      return false;
    }
    const auto& job = m_repeat->job;
    const double ageMs = ticksToMs(qpcNow() - job.latestRead);
    return frameWarp::repeatDelayMs(job.repeatIntervalMs, ageMs, job.updateIndex + 1, job.updateCount) >= 3.0;
  }

  void RtxFrameWarp::discardRepeats() {
    m_repeat.reset();
  }

  Rc<DxvkImageView> RtxFrameWarp::repeat(DxvkContext* ctx) {
    ScopedCpuProfileZone();
    auto& job = m_repeat->job;
    job.updateIndex++;
    job.value = m_gate->nextValue();
    job.matrixBuffer = m_gate->matrixBuffer(job.value);
    m_repeat->inputs.matrixBuffer = job.matrixBuffer;
    ctx->getCommandList()->addWaitSemaphore(m_gate->gateSemaphore(), job.value);
    m_gate->push(job);

    // This is the first work in a fresh present command list. The original inputs are still intact.
    DxvkBarrierSet barriers(DxvkCmdBuffer::ExecBuffer);
    const bool success = evaluate(ctx, barriers, *m_repeat);
    if (!success || job.updateIndex + 1 == job.updateCount) {
      m_repeat.reset();
    }
    if (!success) {
      return nullptr;
    }

    // Both the SDR blit and the HDR encode sample the result in a fragment shader.
    ctx->emitMemoryBarrier(0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    m_repeatCount++;
    return m_output.view;
  }

  bool RtxFrameWarp::evaluate(DxvkContext* ctx, DxvkBarrierSet& barriers, const Warp& warp) {
    const auto& inputs = warp.inputs;
    const uint64_t reflexFrameId = warp.job.reflexFrameId;
    const bool gated = warp.job.value != 0;
    const bool showsUnrendered = warp.showsUnrendered;
    if (gated) {
      // The gate thread can write after submission, before the semaphore releases the compute pass.
      barriers.accessMemory(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(inputs.matrixBuffer);
    }

    // To show the unrendered areas, the runtime also warps the marker picture, as it warps the frame.
    const std::array<Rc<DxvkImageView>, 6> sampledViews = {
      inputs.hudlessColor, inputs.backbuffer, inputs.uiColorAlpha, inputs.depth, inputs.noWarpMask,
      showsUnrendered ? m_marker.view : nullptr
    };
    const std::array<Rc<DxvkImageView>, 2> writtenViews = {
      inputs.output, showsUnrendered ? m_warpedMarker.view : nullptr
    };

    // The copy and the UI alpha pass leave their own barriers pending, which go out ahead of NGX's reads.
    barriers.recordCommands(ctx->getCommandList());

    for (const Rc<DxvkImageView>& view : sampledViews) {
      if (view == nullptr) {
        continue;
      }

      const Rc<DxvkImage>& image = view->image();
      barriers.accessImage(image, view->imageSubresources(),
                           image->info().layout, image->info().stages, image->info().access,
                           image->info().layout, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    for (const Rc<DxvkImageView>& view : writtenViews) {
      if (view == nullptr) {
        continue;
      }

      const Rc<DxvkImage>& image = view->image();

      // The last presentation could still be sampling the output or copying it back.
      const VkPipelineStageFlags readers = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      barriers.accessImage(image, view->imageSubresources(),
                           image->info().layout, image->info().stages | readers,
                           image->info().access | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                           image->info().layout, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    barriers.recordCommands(ctx->getCommandList());

    // Without the gate, the camera is built and the warp recorded now. The gate thread marks a gated warp as it opens the gate.
    if (!gated) {
      RtxReflex::setLateWarpMarker(reflexFrameId, RtxReflex::LateWarpMarker::CameraConstructed);
      RtxReflex::setLateWarpMarker(reflexFrameId, RtxReflex::LateWarpMarker::SubmitStart);
    }

    bool evaluated;
    {
      ScopedGpuProfileZone(ctx, "Frame Warp (NGX)");
      evaluated = m_feature->evaluate(ctx, inputs);

      // The marker picture stands in for both of the frame's pictures, and is warped by the same turn.
      if (evaluated && showsUnrendered) {
        NGXLatewarpContext::Inputs markerInputs = inputs;
        markerInputs.hudlessColor = m_marker.view;
        markerInputs.backbuffer = m_marker.view;
        markerInputs.output = m_warpedMarker.view;
        evaluated = m_feature->evaluate(ctx, markerInputs);
      }
    }

    if (!gated) {
      RtxReflex::setLateWarpMarker(reflexFrameId, RtxReflex::LateWarpMarker::SubmitEnd);
    }

    for (const Rc<DxvkImageView>& view : sampledViews) {
      if (view == nullptr) {
        continue;
      }

      const Rc<DxvkImage>& image = view->image();
      barriers.accessImage(image, view->imageSubresources(),
                           image->info().layout, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                           image->info().layout, image->info().stages, image->info().access);
      // NGX records the Vulkan view handles. Keep the views alive through GPU completion even across a resize.
      ctx->getCommandList()->trackResource<DxvkAccess::None>(view);
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(image);
    }

    for (const Rc<DxvkImageView>& view : writtenViews) {
      if (view == nullptr) {
        continue;
      }

      const Rc<DxvkImage>& image = view->image();
      barriers.accessImage(image, view->imageSubresources(),
                           image->info().layout, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                           image->info().layout, image->info().stages, image->info().access);
      ctx->getCommandList()->trackResource<DxvkAccess::None>(view);
      ctx->getCommandList()->trackResource<DxvkAccess::Write>(image);
    }

    // The next frame's write of a recorded turn has to wait for the runtime's read.
    if (!gated && inputs.matrixBuffer != nullptr) {
      barriers.accessBuffer(inputs.matrixBuffer->getSliceHandle(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                            inputs.matrixBuffer->info().stages, inputs.matrixBuffer->info().access);
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(inputs.matrixBuffer);
    }
    barriers.recordCommands(ctx->getCommandList());

    if (!evaluated) {
      m_status = "NGX failed to evaluate the feature";
      return false;
    }

    if (m_scalesHdr) {
      dispatchScale(ctx, m_output, kHdrRangeScale);
    }

    if (showsUnrendered) {
      // The pass reads the turn the warp ran with from the buffer it was published to.
      dispatchUnrendered(ctx, gated ? inputs.matrixBuffer : m_recordedMatrices, inputs.noWarpMask, inputs.noWarpMaskExtent);
    }

    if (warp.overlays.overWhite != nullptr) {
      dispatchOverlayCompose(ctx, warp.overlays);
    }
    return true;
  }

  void RtxFrameWarp::showImguiUserSettings() {
    ImGui::BeginDisabled(!m_device->getCommon()->metaNGXContext().supportsLatewarp());
    // The option takes its new value after the frame, so a change made now turns it to the opposite of its current value.
    const bool switchedOn = RemixGui::Checkbox("NVIDIA Reflex Frame Warp", &enableObject()) && !enable();
    ImGui::EndDisabled();

    // Frame Warp keeps Reflex on, so the Reflex setting is turned on with it to show the mode that runs.
    if (switchedOn && m_device->getCommon()->metaReflex().reflexInitialized() && RtxOptions::reflexMode() == ReflexMode::None) {
      RtxOptions::reflexMode.setDeferred(ReflexMode::LowLatency);
    }
  }

  void RtxFrameWarp::showImguiSettings() {
    showImguiUserSettings();

    NGXContext& ngx = m_device->getCommon()->metaNGXContext();
    if (!ngx.supportsLatewarp()) {
      ImGui::TextWrapped("Frame Warp is unavailable. %s", ngx.getLatewarpNotSupportedReason().c_str());
      return;
    }

    if (!enable()) {
      return;
    }

    ImGui::Indent();

    if (!isActive()) {
      ImGui::TextWrapped("Frame generation is on, so Frame Warp stays off.");
    } else {
      ImGui::TextWrapped("Status: %s", m_status.load());
      if (followMouse()) {
        showLatencySaving();
      }
    }

    RemixGui::SliderInt("Camera Updates per Frame (62 FPS)", &cameraUpdatesPerFrameObject(), 1, 4);
    RemixGui::Checkbox("Keep First Person Meshes Still", &maskFirstPersonObject());
    RemixGui::SliderFloat("Input Delay (ms)", &inputDelayMsObject(), 0.0f, 50.0f, "%.1f");

    if (RemixGui::CollapsingHeader("Frame Warp Diagnostics")) {
      ImGui::Indent();
      RemixGui::Checkbox("Follow the Mouse", &followMouseObject());
      RemixGui::Checkbox("Read the Mouse at the GPU", &lateCameraObject());
      RemixGui::Checkbox("Place the Mouse Between Its Reports", &resampleMouseObject());
      RemixGui::SliderFloat("Debug Yaw (Degrees)", &debugYawDegreesObject(), -45.0f, 45.0f, "%.2f");
      RemixGui::SliderFloat("Debug Pitch (Degrees)", &debugPitchDegreesObject(), -45.0f, 45.0f, "%.2f");
      RemixGui::Checkbox("Show Unrendered Areas in White", &debugShowUnrenderedObject());
      RemixGui::Checkbox("World Up Is Z", &zUpObject());
      RemixGui::SliderFloat("Steep Pitch (Degrees)", &steepPitchDegreesObject(), 0.0f, 89.0f, "%.1f");
      RemixGui::Checkbox("Log Frames", &logFramesObject());
      if (m_gate != nullptr && m_gate->watchdogCount() > 0) {
        ImGui::Text("Gate watchdog fired: %llu times", static_cast<unsigned long long>(m_gate->watchdogCount()));
      }
      ImGui::Unindent();
    }

    ImGui::Unindent();
  }

  RtxFrameWarp::CameraAges RtxFrameWarp::getCameraAges() const {
    CameraAges ages;
    ages.withoutWarpMs = m_statFrameAgeMs.load();
    ages.withWarpMs = m_statWarpAgeMs.load();
    ages.measured = ages.withoutWarpMs > 0.0f;
    ages.measuredWithWarp = m_statWarpAgeMeasured.load();
    return ages;
  }

  void RtxFrameWarp::showLatencySaving() const {
    const CameraAges ages = getCameraAges();
    if (!ages.measured) {
      ImGui::TextDisabled("The time saved shows once Frame Warp follows the mouse.");
      return;
    }

    if (!ages.measuredWithWarp) {
      ImGui::TextDisabled("The time saved is measured while the mouse is read at the GPU.");
      return;
    }

    const float savingMs = std::max(ages.withoutWarpMs - ages.withWarpMs, 0.0f);
    if (savingMs >= 1.0f) {
      ImGui::Text("Camera turns reach the screen about %.0f ms sooner", savingMs);
    } else {
      ImGui::Text("Camera turns reach the screen less than 1 ms sooner");
    }

    char tooltip[512];
    std::snprintf(tooltip, sizeof(tooltip),
                  "The game's camera is %.2f ms old where Frame Warp reads the mouse. With Frame Warp it is %.2f ms old there, including Input Delay. Both are averaged over about half a second.\n"
                  "The time from that read to the screen is the same either way, plus about 0.5 ms of GPU work for the warp.",
                  ages.withoutWarpMs, ages.withWarpMs);
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    // RemixGui's delayed tooltip times the hover by item ID, which plain text lacks, so this one shows as soon as the text is hovered.
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("%s", tooltip);
    }
  }

}
