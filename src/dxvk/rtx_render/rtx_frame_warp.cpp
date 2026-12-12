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
#include <vector>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_defs.h>

#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_camera.h"
#include "rtx_context.h"
#include "rtx_dlfg.h"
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

#include <rtx_shaders/frame_warp_ui_alpha.h>

namespace {
  // The bridge server reports these on its command thread, which is the thread the D3D9 layer reads them on.
  std::atomic<int64_t> s_reportedLatestRead = { 0 };
  std::atomic<int64_t> s_reportedPreviousRead = { 0 };
}

void REMIXAPI_CALL remixinternal_SetFrameWarpMouseReads(int64_t latestTicks, int64_t previousTicks) {
  s_reportedLatestRead.store(latestTicks, std::memory_order_relaxed);
  s_reportedPreviousRead.store(previousTicks, std::memory_order_relaxed);
}

namespace dxvk {

  // Keeps the mouse's cumulative counts as its raw input reports arrive.
  // The game reads the same mouse, so the counts at the time of one of its reads are the counts it had taken by then.
  class RtxFrameWarpMouse {
  public:
    // Returns the cumulative counts of the newest sample at or before the time.
    // Returns false when the history no longer reaches back that far.
    bool countsAt(int64_t ticks, int64_t& x, int64_t& y) const {
      std::lock_guard<dxvk::mutex> lock(m_mutex);

      x = 0;
      y = 0;

      const uint64_t oldest = m_sampleCount > kCapacity ? m_sampleCount - kCapacity : 0;
      if (m_sampleCount == 0 || ticks < sample(oldest).ticks) {
        // Before the first sample ever, the mouse had not moved.
        return oldest == 0;
      }

      // Finds the last sample at or before the time.
      uint64_t low = oldest;
      uint64_t high = m_sampleCount - 1;
      while (low < high) {
        const uint64_t middle = low + (high - low + 1) / 2;
        if (sample(middle).ticks <= ticks) {
          low = middle;
        } else {
          high = middle - 1;
        }
      }

      x = sample(low).x;
      y = sample(low).y;
      return true;
    }

    void newest(int64_t& x, int64_t& y, int64_t& ticks) const {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      x = m_x;
      y = m_y;
      ticks = m_sampleCount > 0 ? sample(m_sampleCount - 1).ticks : 0;
    }

    uint64_t sampleCount() const {
      std::lock_guard<dxvk::mutex> lock(m_mutex);
      return m_sampleCount;
    }

    // Adds a relative mouse movement. Other reports are ignored.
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
      m_x += raw.data.mouse.lLastX;
      m_y += raw.data.mouse.lLastY;
      m_samples[m_sampleCount % kCapacity] = { now.QuadPart, m_x, m_y };
      m_sampleCount++;
    }

  private:
    struct Sample {
      int64_t ticks;
      int64_t x;
      int64_t y;
    };

    // Holds about two seconds of an 8 kHz mouse.
    static constexpr uint64_t kCapacity = 16384;

    const Sample& sample(uint64_t index) const {
      return m_samples[index % kCapacity];
    }

    mutable dxvk::mutex m_mutex;
    std::vector<Sample> m_samples = std::vector<Sample>(kCapacity);
    uint64_t m_sampleCount = 0;
    int64_t m_x = 0;
    int64_t m_y = 0;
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
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(FrameWarpUiAlphaShader);

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kRadiansPerDegree = kPi / 180.0;

    // This is half of an 8-bit step, so any change the UI made to the back buffer counts as UI.
    constexpr float kUiThreshold = 0.5f / 255.0f;

    // A smaller turn leaves the frame as it was drawn, and the warp is skipped.
    constexpr double kMinTurnRadians = 1e-5;

    // The warp's pitch stops short of straight up and down.
    constexpr double kMaxPitchRadians = 89.0 * kRadiansPerDegree;

    // A larger turn between two frames is a cut, which the mouse model leaves out.
    constexpr double kMaxFrameTurnRadians = 30.0 * kRadiansPerDegree;

    // A larger warp means the model has gone wrong, and the frame is shown as drawn.
    constexpr double kMaxWarpRadians = 20.0 * kRadiansPerDegree;

    // These tune the mouse model. See documentation/FrameWarp.md, "Following the mouse".
    // A frame tests the measure once the mouse moved this many counts.
    constexpr double kMinTrustCounts = 2.0;
    // A frame adds to the measure once the mouse moved this many counts and the camera this far.
    constexpr double kMinMeasureCounts = 6.0;
    constexpr double kMinMeasureRadians = 1e-4;
    // A prediction holds when it misses by no more than this share of the turn, plus the floor.
    // The floor covers the game's own camera motion, as the head bob of a run.
    constexpr double kMissShare = 0.25;
    constexpr double kMissFloorRadians = 0.004;
    // A prediction that holds adds one to the axis's trust, up to the maximum, and a miss takes away the cut.
    // The axis is warped while its trust is at least kTrustOn.
    constexpr int kTrustMax = 24;
    constexpr int kTrustOn = 8;
    constexpr int kTrustCut = 6;
    // The measure needs this many frames in its window, most of them agreeing.
    constexpr uint32_t kMinWindowFrames = 8;
    // A read model is compared with the other once it has missed or met this many predictions.
    constexpr uint32_t kMinErrorFrames = 30;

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

    double wrappedAngle(double angle) {
      return std::remainder(angle, 2.0 * kPi);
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

    // Rotates v about the unit axis by angle, in radians, counter-clockwise as seen with the axis pointing at the viewer.
    Vector3d rotated(const Vector3d& v, const Vector3d& axis, double angle) {
      const double c = std::cos(angle);
      const double s = std::sin(angle);
      return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
    }

    // Holds the world's up axis and the horizontal axis a heading of zero points along.
    // Turning about the up axis takes the first horizontal axis toward the second.
    struct WorldAxes {
      Vector3d up;
      Vector3d first;
      Vector3d second;
    };

    WorldAxes worldAxes(bool zUp) {
      WorldAxes axes;
      axes.up = zUp ? Vector3d(0.0, 0.0, 1.0) : Vector3d(0.0, 1.0, 0.0);
      axes.first = zUp ? Vector3d(1.0, 0.0, 0.0) : Vector3d(0.0, 0.0, 1.0);
      axes.second = cross(axes.up, axes.first);
      return axes;
    }

    // The camera looks along +Z in a left-handed view space, and along -Z in a right-handed one.
    Vector3d cameraForward(const Matrix4d& viewToWorld, bool isLHS) {
      const Vector3d viewZ = viewToWorld[2].xyz();
      return normalize(isLHS ? viewZ : -viewZ);
    }

    // Returns the camera's heading about the world's up axis and its pitch toward it, in radians.
    void headingAndPitch(const RtCamera& camera, const WorldAxes& axes, double& heading, double& pitch) {
      const Vector3d forward = cameraForward(camera.getViewToWorld(), camera.isLHS());
      heading = std::atan2(dot(forward, axes.second), dot(forward, axes.first));
      pitch = std::asin(std::clamp(dot(forward, axes.up), -1.0, 1.0));
    }

    // Returns the world to view matrix of the camera turned by heading about the world's up axis,
    // then by pitch toward that axis, both in radians.
    // The turn pivots on the camera's position and keeps its roll.
    Matrix4d turnedWorldToView(const Matrix4d& worldToView, const Matrix4d& viewToWorld, bool isLHS,
                               const Vector3d& worldUp, double heading, double pitch) {
      const Vector3d position = viewToWorld[3].xyz();
      const Vector3d forward = cameraForward(viewToWorld, isLHS);

      const double currentPitch = std::asin(std::clamp(dot(forward, worldUp), -1.0, 1.0));
      const double pitchLimit = std::max(kMaxPitchRadians, std::abs(currentPitch));
      const double clampedPitch = std::clamp(currentPitch + pitch, -pitchLimit, pitchLimit) - currentPitch;

      // The rotation's columns are where it takes the world's axes.
      std::array<Vector3d, 3> columns = { Vector3d(1.0, 0.0, 0.0), Vector3d(0.0, 1.0, 0.0), Vector3d(0.0, 0.0, 1.0) };
      for (Vector3d& column : columns) {
        column = rotated(column, worldUp, heading);
      }

      // Turning about the axis across the forward direction and the world's up raises the pitch.
      const Vector3d pitchAxis = cross(rotated(forward, worldUp, heading), worldUp);
      if (dot(pitchAxis, pitchAxis) > 1e-12) {
        const Vector3d unitPitchAxis = normalize(pitchAxis);
        for (Vector3d& column : columns) {
          column = rotated(column, unitPitchAxis, clampedPitch);
        }
      }

      // Turning the camera is turning the world the other way about the camera's position.
      Matrix4d inverseTurn;
      for (uint32_t i = 0; i < 3; i++) {
        for (uint32_t j = 0; j < 3; j++) {
          inverseTurn[j][i] = columns[i][j];
        }
      }
      inverseTurn[3] = Vector4d(position.x - dot(columns[0], position),
                                position.y - dot(columns[1], position),
                                position.z - dot(columns[2], position),
                                1.0);

      return worldToView * inverseTurn;
    }

    // Stores a matrix as NGX takes it, row-major with row vectors, which is the column-major storage of these column-vector matrices.
    void toNgxMatrix(float* pOut, const Matrix4d& matrix) {
      const Matrix4 single(matrix);
      static_assert(sizeof(single) == 16 * sizeof(float));
      std::memcpy(pOut, &single, sizeof(single));
    }

    // Writes how far the mouse turned the camera after the frame's read, in radians.
    // Returns the time the turn is current to, which is now less any input delay, but no earlier than the frame's read.
    // Returns zero when the history holds no turn for the frame.
    int64_t turnFromMouse(const RtxFrameWarp::TurnModel& model, const RtxFrameWarpMouse* pMouse, double& heading, double& pitch) {
      heading = 0.0;
      pitch = 0.0;

      int64_t readX = 0;
      int64_t readY = 0;
      if (pMouse == nullptr || model.readTicks == 0 || !pMouse->countsAt(model.readTicks, readX, readY)) {
        return 0;
      }

      const int64_t now = qpcNow();
      int64_t aimX = 0;
      int64_t aimY = 0;
      int64_t aimTicks = now;
      if (model.delayTicks > 0) {
        // The warp never turns the frame back past the camera it was drawn with.
        aimTicks = std::max(now - model.delayTicks, model.readTicks);
        if (!pMouse->countsAt(aimTicks, aimX, aimY)) {
          return 0;
        }
      } else {
        // The newest counts take in every report so far, so the turn is current even when the mouse has been still.
        int64_t newestTicks = 0;
        pMouse->newest(aimX, aimY, newestTicks);
      }

      heading = model.headingPerCount * double(aimX - readX);
      pitch = model.pitchPerCount * double(aimY - readY);

      if (std::abs(heading) > kMaxWarpRadians || std::abs(pitch) > kMaxWarpRadians) {
        heading = 0.0;
        pitch = 0.0;
      }

      return aimTicks;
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
      const RtxFrameWarpMouse* pMouse = nullptr;
      RtxFrameWarp::TurnModel turn;
      double debugHeading = 0.0;
      double debugPitch = 0.0;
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
    }

    bool isUsable() const {
      return m_usable;
    }

    VkSemaphore inputsReadySemaphore() const {
      return m_inputsReady->handle();
    }

    VkSemaphore gateSemaphore() const {
      return m_gate->handle();
    }

    // Returns the timeline value of the next gated warp. Only the CS thread calls this.
    uint64_t nextValue() {
      return ++m_lastValue;
    }

    const Rc<DxvkBuffer>& matrixBuffer(uint64_t value) const {
      return m_matrixBuffers[value % m_matrixBuffers.size()];
    }

    // Every value the GPU waits on needs its job, or the GPU waits until the device is lost.
    void push(Job&& job) {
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
    // Each buffer holds M, which maps the target camera's clip space to the drawn camera's, followed by the inverse of M.
    static constexpr VkDeviceSize kMatrixBufferSize = 32 * sizeof(float);
    // A frame whose GPU work runs longer than this gets the camera as it stands then, so a stall cannot hold the GPU forever.
    static constexpr uint64_t kWatchdogNs = 50'000'000ull;

    void run() {
      env::setThreadName("rtx-frame-warp-gate");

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

        waitForInputs(job.value);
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

    void open(const Job& job) {
      double heading = 0.0;
      double pitch = 0.0;
      const int64_t currentTicks = turnFromMouse(job.turn, job.pMouse, heading, pitch);
      heading += job.debugHeading;
      pitch += job.debugPitch;

      // The camera the frame shows is built here.
      RtxReflex::setLateWarpMarker(job.reflexFrameId, RtxReflex::LateWarpMarker::CameraConstructed);

      const Matrix4d targetWorldToView = turnedWorldToView(job.worldToView, job.viewToWorld, job.isLHS, job.worldUp, heading, pitch);
      const Matrix4d targetToRendered = job.viewToClip * job.worldToView * inverse(targetWorldToView) * inverse(job.viewToClip);

      float matrices[32];
      toNgxMatrix(matrices, targetToRendered);
      toNgxMatrix(matrices + 16, inverse(targetToRendered));
      std::memcpy(job.matrixBuffer->mapPtr(0), matrices, sizeof(matrices));

      // Opening the gate releases the warp to the GPU, which is the late warp's submission.
      RtxReflex::setLateWarpMarker(job.reflexFrameId, RtxReflex::LateWarpMarker::SubmitStart);
      m_gate->signal(job.value);
      RtxReflex::setLateWarpMarker(job.reflexFrameId, RtxReflex::LateWarpMarker::SubmitEnd);

      const int64_t now = qpcNow();
      m_lastTurnDegrees = float(std::sqrt(heading * heading + pitch * pitch) / kRadiansPerDegree);

      // A frame drawn from the same read as the frame before means the game stopped reading the mouse, as on a loading screen.
      if (currentTicks != 0 && job.turn.readTicks != m_ageReadTicks) {
        m_ageReadTicks = job.turn.readTicks;
        m_frameAgeMs = smoothedAge(m_frameAgeMs.load(), float(ticksToMs(now - job.turn.readTicks)));
        m_warpAgeMs = smoothedAge(m_warpAgeMs.load(), float(ticksToMs(now - currentTicks)));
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

    // Holds the read the camera ages were last taken for, on the gate thread.
    int64_t m_ageReadTicks = 0;

    // These are written on the gate thread and read on the CS thread.
    // The ages are how old the frame's camera and the warp's camera are as the gate opens, in milliseconds.
    std::atomic<float> m_lastTurnDegrees = { 0.0f };
    std::atomic<float> m_frameAgeMs = { 0.0f };
    std::atomic<float> m_warpAgeMs = { 0.0f };
    std::atomic<uint64_t> m_watchdogCount = { 0 };
  };

  RtxFrameWarp::RtxFrameWarp(DxvkDevice* device)
    : CommonDeviceObject(device) {
    for (std::atomic<uint64_t>& reflexFrameId : m_lateWarpedFrames) {
      reflexFrameId = UINT64_MAX;
    }
  }

  bool RtxFrameWarp::isLateWarped(uint64_t reflexFrameId) const {
    return m_lateWarpedFrames[reflexFrameId % m_lateWarpedFrames.size()].load() == reflexFrameId;
  }

  RtxFrameWarp::~RtxFrameWarp() = default;

  void RtxFrameWarp::onDestroy() {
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
    MouseReads reads;
    reads.latest = s_reportedLatestRead.load(std::memory_order_relaxed);
    reads.previous = s_reportedPreviousRead.load(std::memory_order_relaxed);
    return reads;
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

    // The copies of the back buffer are only sampled, so their format needs no storage support.
    Rc<DxvkContext> dxvkCtx = ctx;
    m_hudless = Resources::createImageResource(dxvkCtx, "Frame Warp HUD-less", m_backbufferExtent, info.format,
                                               1, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 0, 0);
    m_backbufferCopy = Resources::createImageResource(dxvkCtx, "Frame Warp back buffer", m_backbufferExtent, info.format,
                                                      1, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 0, 0);
    m_uiColorAlpha = Resources::createImageResource(dxvkCtx, "Frame Warp UI alpha", m_backbufferExtent, VK_FORMAT_R8G8B8A8_UNORM);
    m_output = Resources::createImageResource(dxvkCtx, "Frame Warp output", m_backbufferExtent, outputFormat);

    Logger::info(str::format("[Frame Warp] Created resources for a ", m_backbufferExtent.width, "x", m_backbufferExtent.height,
                             " back buffer, output format ", outputFormat, "."));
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
    m_lastResult = m_feature->getLastResult();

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

  void RtxFrameWarp::dispatchUiAlpha(RtxContext* ctx) {
    ScopedGpuProfileZone(ctx, "Frame Warp UI Alpha");

    FrameWarpUiAlphaArgs args = {};
    args.resolution.x = m_backbufferExtent.width;
    args.resolution.y = m_backbufferExtent.height;
    args.threshold = kUiThreshold;

    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_BACKBUFFER, m_backbufferCopy.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_HUDLESS, m_hudless.view, nullptr);
    ctx->bindResourceView(FRAME_WARP_UI_ALPHA_OUTPUT, m_uiColorAlpha.view, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, FrameWarpUiAlphaShader::getShader());
    ctx->pushConstants(0, sizeof(args), &args);

    const VkExtent3D workgroups = util::computeBlockCount(m_backbufferExtent, VkExtent3D { 16, 16, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, 1);
  }

  void RtxFrameWarp::measureAxis(AxisModel& axis, double counts, double angle) const {
    // The camera also turns with no mouse movement, as the head bob of a run, which tests nothing.
    if (std::abs(counts) < kMinTrustCounts) {
      return;
    }

    if (axis.known) {
      const double predicted = axis.perCount * counts;
      const double miss = std::abs(angle - predicted);
      const bool foretold = miss <= kMissShare * std::abs(predicted) + kMissFloorRadians;
      axis.trust = foretold ? std::min(kTrustMax, axis.trust + 1) : std::max(0, axis.trust - kTrustCut);
    }

    // A mouse that moves while the camera stays put is not turning it, as in a menu, and tells nothing about the ratio.
    if (std::abs(counts) < kMinMeasureCounts || std::abs(angle) < kMinMeasureRadians) {
      return;
    }

    axis.window[axis.windowNext] = angle / counts;
    axis.windowNext = (axis.windowNext + 1) % axis.window.size();
    axis.windowCount = std::min<uint32_t>(axis.windowCount + 1, uint32_t(axis.window.size()));

    if (axis.windowCount < kMinWindowFrames) {
      return;
    }

    auto sorted = axis.window;
    std::sort(sorted.begin(), sorted.begin() + axis.windowCount);
    const double median = sorted[axis.windowCount / 2];

    uint32_t agreeing = 0;
    for (uint32_t i = 0; i < axis.windowCount; i++) {
      agreeing += std::abs(sorted[i] - median) <= 0.15 * std::abs(median) ? 1 : 0;
    }

    // Most of the window agreeing on a ratio makes it the measure.
    if (std::abs(median) > 1e-7 && agreeing * 10 >= axis.windowCount * 6) {
      axis.perCount = median;
      axis.known = true;
    }
  }

  void RtxFrameWarp::updateMouseModel(const RtCamera& camera, const MouseReads& mouseReads, bool cameraCut) {
    const WorldAxes axes = worldAxes(zUp());
    FrameRecord current;
    current.valid = true;
    current.reads = mouseReads;
    headingAndPitch(camera, axes, current.heading, current.pitch);

    const FrameRecord previous = m_previousFrame;
    m_previousFrame = current;

    if (!previous.valid || cameraCut) {
      return;
    }

    const double headingTurn = wrappedAngle(current.heading - previous.heading);
    const double pitchTurn = current.pitch - previous.pitch;
    if (std::abs(headingTurn) > kMaxFrameTurnRadians || std::abs(pitchTurn) > kMaxFrameTurnRadians) {
      return;
    }

    for (uint32_t choice = 0; choice < m_readModels.size(); choice++) {
      const int64_t from = choice == 0 ? previous.reads.latest : previous.reads.previous;
      const int64_t to = choice == 0 ? current.reads.latest : current.reads.previous;

      int64_t fromX = 0;
      int64_t fromY = 0;
      int64_t toX = 0;
      int64_t toY = 0;
      if (from == 0 || to == 0 || !m_pMouse->countsAt(from, fromX, fromY) || !m_pMouse->countsAt(to, toX, toY)) {
        continue;
      }

      const double countsX = double(toX - fromX);
      const double countsY = double(toY - fromY);
      ReadModel& model = m_readModels[choice];

      if (model.axes[0].known && std::abs(countsX) >= kMinMeasureCounts) {
        const double miss = std::abs(headingTurn - model.axes[0].perCount * countsX);
        model.error = model.errorFrames == 0 ? miss : model.error + (miss - model.error) * 0.05;
        model.errorFrames++;
      }

      measureAxis(model.axes[0], countsX, headingTurn);
      measureAxis(model.axes[1], countsY, pitchTurn);
    }

    // The other read model takes over only when it clearly predicts better.
    const uint32_t other = 1 - m_readChoice;
    const ReadModel& chosen = m_readModels[m_readChoice];
    const ReadModel& alternative = m_readModels[other];
    if (alternative.errorFrames >= kMinErrorFrames &&
        (chosen.errorFrames < kMinErrorFrames || alternative.error < 0.7 * chosen.error)) {
      m_readChoice = other;
    }
  }

  RtxFrameWarp::TurnModel RtxFrameWarp::currentTurnModel(const MouseReads& mouseReads) {
    const ReadModel& model = m_readModels[m_readChoice];
    m_statReadChoice = m_readChoice;
    for (uint32_t axis = 0; axis < 2; axis++) {
      m_statDegreesPerCount[axis] = model.axes[axis].known ? float(model.axes[axis].perCount / kRadiansPerDegree) : 0.0f;
      m_statTrust[axis] = model.axes[axis].trust;
    }

    TurnModel turn;
    turn.readTicks = m_readChoice == 0 ? mouseReads.latest : mouseReads.previous;
    turn.delayTicks = int64_t(double(inputDelayMs()) * ticksPerMs());

    const AxisModel& yaw = model.axes[0];
    const AxisModel& tilt = model.axes[1];
    turn.headingPerCount = yaw.known && yaw.trust >= kTrustOn ? yaw.perCount : 0.0;
    turn.pitchPerCount = tilt.known && tilt.trust >= kTrustOn ? tilt.perCount : 0.0;
    return turn;
  }

  void RtxFrameWarp::apply(RtxContext* ctx, DxvkBarrierSet& barriers, const Rc<DxvkImage>& backbufferImage,
                           const MouseReads& mouseReads, uint64_t reflexFrameId) {
    ScopedCpuProfileZone();

    if (!isActive() || backbufferImage == nullptr) {
      return;
    }

    const uint32_t frameId = m_device->getCurrentFrameId();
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

    TurnModel turn;
    if (followMouse()) {
      if (m_pMouse == nullptr) {
        s_mouseHistoryWanted.store(true);
        m_pMouse = &mouseHistory();
      }

      updateMouseModel(camera, mouseReads, scene.cameraCut);
      turn = currentTurnModel(mouseReads);

      if (frameId - m_lastLogFrameId >= kLogIntervalFrames) {
        m_lastLogFrameId = frameId;
        Logger::info(str::format("[Frame Warp] ", m_warpCount.load(), " frames warped. Reads: ", mouseReads.latest != 0 ? "reported" : "missing",
                                 ", frames drawn from the ", m_readChoice == 0 ? "latest" : "previous", " read. Yaw ",
                                 m_statDegreesPerCount[0].load(), " degrees a count, trust ", m_statTrust[0].load(),
                                 ". Pitch ", m_statDegreesPerCount[1].load(), " degrees a count, trust ", m_statTrust[1].load(),
                                 ". Read model misses ", m_readModels[0].error / kRadiansPerDegree, " and ",
                                 m_readModels[1].error / kRadiansPerDegree, " degrees. Camera age ", m_statFrameAgeMs.load(),
                                 " ms without Frame Warp",
                                 m_statWarpAgeMeasured.load() ? str::format(" and ", m_statWarpAgeMs.load(), " ms with it.") : ".",
                                 m_gate != nullptr ? str::format(" Gate watchdog fired ", m_gate->watchdogCount(), " times.") : ""));
      }
    } else {
      // The camera ages describe the mouse, which the warp is not following.
      m_statFrameAgeMs = 0.0f;
      m_statWarpAgeMeasured = false;
    }

    const bool turnsWithMouse = turn.headingPerCount != 0.0 || turn.pitchPerCount != 0.0;
    const bool turnsForDebug = std::abs(debugHeading) >= kMinTurnRadians || std::abs(debugPitch) >= kMinTurnRadians;
    if (!turnsWithMouse && !turnsForDebug) {
      m_status = followMouse() ? "Active, learning how the mouse turns the camera" : "Active, with no turn to make";
      return;
    }

    if (lateCamera() && m_gate == nullptr) {
      m_gate = std::make_unique<RtxFrameWarpGate>(m_device);
    }

    // A gated warp runs on every frame the model trusts, because the mouse may still move before the GPU reaches it.
    // Otherwise the turn is known now, and a frame without one is left as it was drawn.
    const bool gated = lateCamera() && m_gate->isUsable();
    double heading = debugHeading;
    double pitch = debugPitch;
    if (!gated) {
      double mouseHeading = 0.0;
      double mousePitch = 0.0;
      turnFromMouse(turn, m_pMouse, mouseHeading, mousePitch);
      heading += mouseHeading;
      pitch += mousePitch;
      m_statTurnDegrees = float(std::sqrt(heading * heading + pitch * pitch) / kRadiansPerDegree);

      // The GPU reaches the warp at a time this thread does not know, so the age with the warp goes unmeasured.
      // A frame drawn from the same read as the frame before means the game stopped reading the mouse, as on a loading screen.
      if (turn.readTicks != 0 && turn.readTicks != m_ageReadTicks) {
        m_ageReadTicks = turn.readTicks;
        m_statFrameAgeMs = smoothedAge(m_statFrameAgeMs.load(), float(ticksToMs(qpcNow() - turn.readTicks)));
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

    {
      ScopedGpuProfileZone(ctx, "Frame Warp Inputs");
      copyWholeImage(ctx, m_backbufferCopy.image, backbufferImage);
      dispatchUiAlpha(ctx);
    }

    const WorldAxes axes = worldAxes(zUp());
    const Matrix4d& renderedWorldToView = camera.getWorldToView();
    const Matrix4d& viewToClip = camera.getViewToProjection();

    float targetWorldToViewData[16];
    float renderedWorldToViewData[16];
    float viewToClipData[16];
    toNgxMatrix(targetWorldToViewData,
                turnedWorldToView(renderedWorldToView, camera.getViewToWorld(), camera.isLHS(), axes.up, heading, pitch));
    toNgxMatrix(renderedWorldToViewData, renderedWorldToView);
    toNgxMatrix(viewToClipData, viewToClip);

    NGXLatewarpContext::Inputs inputs;
    inputs.hudlessColor = m_hudless.view;
    inputs.backbuffer = m_backbufferCopy.view;
    inputs.uiColorAlpha = m_uiColorAlpha.view;
    inputs.depth = scene.depth;
    inputs.depthExtent = scene.renderExtent;
    inputs.depthInverted = scene.depthReversed;
    if (maskFirstPerson()) {
      inputs.noWarpMask = scene.firstPersonMask;
      inputs.noWarpMaskExtent = scene.renderExtent;
    }
    inputs.output = m_output.view;
    inputs.targetWorldToView = targetWorldToViewData;
    inputs.targetViewToClip = viewToClipData;
    inputs.renderedWorldToView = renderedWorldToViewData;
    inputs.renderedViewToClip = viewToClipData;

    if (gated) {
      // The frame so far goes to the GPU and tells the gate thread when it is done.
      // The warp waits for the gate thread, which writes the camera into the matrix buffer as late as it can.
      const uint64_t value = m_gate->nextValue();
      ctx->getCommandList()->addSignalSemaphore(m_gate->inputsReadySemaphore(), value);
      ctx->flushCommandList();
      ctx->getCommandList()->addWaitSemaphore(m_gate->gateSemaphore(), value);

      RtxFrameWarpGate::Job job;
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
      job.reflexFrameId = reflexFrameId;
      inputs.matrixBuffer = job.matrixBuffer;
      m_gate->push(std::move(job));

      // The gate thread's write happens on the host, after this command buffer was submitted.
      barriers.accessMemory(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(inputs.matrixBuffer);
    }

    const std::array<Rc<DxvkImageView>, 5> sampledViews = {
      inputs.hudlessColor, inputs.backbuffer, inputs.uiColorAlpha, inputs.depth, inputs.noWarpMask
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

    barriers.accessImage(m_output.image, m_output.view->imageSubresources(),
                         m_output.image->info().layout, m_output.image->info().stages, m_output.image->info().access,
                         m_output.image->info().layout, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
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
    }
    m_lastResult = m_feature->getLastResult();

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
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(image);
    }

    barriers.accessImage(m_output.image, m_output.view->imageSubresources(),
                         m_output.image->info().layout, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         m_output.image->info().layout, m_output.image->info().stages, m_output.image->info().access);
    barriers.recordCommands(ctx->getCommandList());
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(m_output.image);

    if (!evaluated) {
      m_status = "NGX failed to evaluate the feature";
      return;
    }

    {
      ScopedGpuProfileZone(ctx, "Frame Warp Output");
      copyWholeImage(ctx, backbufferImage, m_output.image);
    }

    if (gated) {
      m_statTurnDegrees = m_gate->lastTurnDegrees();

      // The gate keeps its last camera ages while the warp is not following the mouse.
      if (followMouse()) {
        m_statFrameAgeMs = m_gate->frameAgeMs();
        m_statWarpAgeMs = m_gate->warpAgeMs();
        m_statWarpAgeMeasured = true;
      }
    }

    m_lateWarpedFrames[reflexFrameId % m_lateWarpedFrames.size()] = reflexFrameId;
    m_warpCount++;
    m_status = gated ? "Active, with the camera read as the GPU reaches the warp" : "Active";
  }

  void RtxFrameWarp::showImguiUserSettings() {
    ImGui::BeginDisabled(!m_device->getCommon()->metaNGXContext().supportsLatewarp());
    RemixGui::Checkbox("NVIDIA Reflex Frame Warp", &enableObject());
    ImGui::EndDisabled();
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
      ImGui::TextWrapped("Frame generation is on, and Frame Warp does not run with it.");
    } else {
      ImGui::TextWrapped("Status: %s", m_status.load());
      if (followMouse()) {
        showLatencySaving();
      }
    }

    RemixGui::Checkbox("Keep First Person Meshes Still", &maskFirstPersonObject());
    RemixGui::SliderFloat("Input Delay (ms)", &inputDelayMsObject(), 0.0f, 50.0f, "%.1f");

    if (RemixGui::CollapsingHeader("Frame Warp Diagnostics")) {
      ImGui::Indent();
      RemixGui::Checkbox("Follow the Mouse", &followMouseObject());
      RemixGui::Checkbox("Read the Mouse as the GPU Reaches the Warp", &lateCameraObject());
      RemixGui::SliderFloat("Debug Yaw (Degrees)", &debugYawDegreesObject(), -45.0f, 45.0f, "%.2f");
      RemixGui::SliderFloat("Debug Pitch (Degrees)", &debugPitchDegreesObject(), -45.0f, 45.0f, "%.2f");
      RemixGui::Checkbox("World Up Is Z", &zUpObject());
      ImGui::Text("Frames warped: %llu", static_cast<unsigned long long>(m_warpCount.load()));
      ImGui::Text("Last NGX result: 0x%08X", m_lastResult.load());
      const uint64_t mouseReports = s_mouseHistoryWanted.load() ? mouseHistory().sampleCount() : 0;
      ImGui::Text("Mouse reports received: %llu", static_cast<unsigned long long>(mouseReports));
      ImGui::Text("Frames drawn from the %s read", m_statReadChoice.load() == 0 ? "latest" : "previous");
      ImGui::Text("Yaw: %.5f degrees a count, trust %d of %d", m_statDegreesPerCount[0].load(), m_statTrust[0].load(), kTrustMax);
      ImGui::Text("Pitch: %.5f degrees a count, trust %d of %d", m_statDegreesPerCount[1].load(), m_statTrust[1].load(), kTrustMax);
      ImGui::Text("Last turn: %.3f degrees", m_statTurnDegrees.load());
      if (m_gate != nullptr) {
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
      ImGui::TextDisabled("The time Frame Warp saves shows once it turns frames by the mouse.");
      return;
    }

    if (!ages.measuredWithWarp) {
      ImGui::TextDisabled("The time Frame Warp saves is measured while the mouse is read as the GPU reaches the warp.");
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
                  "Without Frame Warp, the frame shows the camera from the game's own mouse read, which is %.2f ms old where Frame Warp reads the mouse.\n"
                  "With Frame Warp, the camera is %.2f ms old at that point, including any Input Delay. Both are averaged over about half a second.\n"
                  "The time from there to the screen is the same either way, apart from about half a millisecond of GPU work for the warp itself.",
                  ages.withoutWarpMs, ages.withWarpMs);
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    // RemixGui's delayed tooltip times the hover by item ID, which plain text lacks, so this one shows as soon as the text is hovered.
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("%s", tooltip);
    }
  }

}
