/*
* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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
#include <cstdint>
#include <fstream>
#include <vulkan/vulkan.h>

#include "rtx_resources.h"
#include "rtx_options.h"

namespace dxvk {

  // A set of various Reflex-related stats. Note that duration values are floating point millisecond times (due to being mostly near 0),
  // wereas all other times are integer microsecond time values.
  struct LatencyStats {
    static constexpr std::size_t statFrames = 64;

    std::uint64_t frameID[statFrames];
    std::uint64_t frameIDMin;
    std::uint64_t frameIDMax;

    std::uint64_t inputSampleCurrentTime;
    std::uint64_t inputSampleTimeMin;
    std::uint64_t inputSampleTimeMax;

    std::uint64_t simCurrentStartTime;
    std::uint64_t simCurrentEndTime;
    float simDuration[statFrames];
    float simDurationMin;
    float simDurationMax;

    std::uint64_t renderSubmitCurrentStartTime;
    std::uint64_t renderSubmitCurrentEndTime;
    float renderSubmitDuration[statFrames];
    float renderSubmitDurationMin;
    float renderSubmitDurationMax;

    std::uint64_t presentCurrentStartTime;
    std::uint64_t presentCurrentEndTime;
    float presentDuration[statFrames];
    float presentDurationMin;
    float presentDurationMax;

    std::uint64_t driverCurrentStartTime;
    std::uint64_t driverCurrentEndTime;
    float driverDuration[statFrames];
    float driverDurationMin;
    float driverDurationMax;

    std::uint64_t osRenderQueueCurrentStartTime;
    std::uint64_t osRenderQueueCurrentEndTime;
    float osRenderQueueDuration[statFrames];
    float osRenderQueueDurationMin;
    float osRenderQueueDurationMax;

    std::uint64_t gpuRenderCurrentStartTime;
    std::uint64_t gpuRenderCurrentEndTime;
    float gpuRenderDuration[statFrames];
    float gpuRenderDurationMin;
    float gpuRenderDurationMax;

    // Note: The difference between renderSubmitCurrentStartTime and gpuRenderCurrentEndTime
    // as this is classified as the game to render latency. It has been observed that the driver
    // end time occasionally ends beyond the GPU render end time, but not sure if this should be
    // counted as latency or not (might just be a measuring artifact).
    float gameToRenderDuration[statFrames];
    float gameToRenderDurationMin;
    float gameToRenderDurationMax;

    // Note: Does not include input sampling time.
    std::uint64_t combinedCurrentTimeMin;
    std::uint64_t combinedCurrentTimeMax;
    // Note: Does not include the "total" GPU render duration, only the various other region durations.
    float combinedDurationMin;
    float combinedDurationMax;
  };

  class RtxReflex : public CommonDeviceObject {
  public:
    explicit RtxReflex(DxvkDevice* device);
    ~RtxReflex();

    /**
      * \brief: Performs a Reflex sleep, should be placed typically right before the present function finishes to block the
      * application from starting its next frame (since input sampling typically happens near the start of an application frame).
      */
    void sleep() const;
    /**
      * \brief: Sets the thread latency ping requests will be sent to. Should match the thread latencyPing is called from.
      */
    void setLatencyPingThread() const;
    /**
      * \brief: Handles the addition of a latency ping if requested externally. Should only be called from the thread specified by setLatencyPingThread.
      */
    void latencyPing(std::uint64_t frameId) const;
    /**
      * \brief: Adds a marker for the start of the simulation. Thread-safe with respect to Reflex.
      */
    void beginSimulation(std::uint64_t frameId) const;
    /**
      * \brief: Adds a marker for the end of the simulation. Thread-safe with respect to Reflex.
      */
    void endSimulation(std::uint64_t frameId) const;
    /**
      * \brief: Adds a marker for the start of render command submission. Thread-safe with respect to Reflex.
      */
    void beginRendering(std::uint64_t frameId) const;
    /**
      * \brief: Adds a marker for the end of render command submission. Thread-safe with respect to Reflex.
      */
    void endRendering(std::uint64_t frameId) const;
    /**
      * \brief: Adds a marker for the start of presentation. Thread-safe with respect to Reflex.
      */
    void beginPresentation(std::uint64_t frameId) const;
    /**
      * \brief: Adds a marker for the end of presentation. Thread-safe with respect to Reflex.
      */
    void endPresentation(std::uint64_t frameId) const;
    void beginOutOfBandRendering(std::uint64_t frameId) const;
    void endOutOfBandRendering(std::uint64_t frameId) const;
    void beginOutOfBandPresent(std::uint64_t frameId) const;
    void endOutOfBandPresent(std::uint64_t frameId) const;

    // These are NVIDIA's PCL Stats markers for a late warp, which the PCL Stats header in external/reflex predates.
    // They mark a frame that Frame Warp turned. See documentation/FrameWarp.md, "PC latency".
    enum class LateWarpMarker : std::uint32_t {
      PresentStart = 15,
      PresentEnd = 16,
      CameraConstructed = 17,
      SubmitStart = 18,
      SubmitEnd = 19,
    };

    // Sends the marker to PCL Stats only, because the driver's Vulkan Reflex markers have no late warp. Any thread may call this.
    static void setLateWarpMarker(std::uint64_t frameId, LateWarpMarker marker);

    void updateMode();

    /**
      * \brief: Gets latency stats from Reflex. Stats are initialized to all zeros when Reflex has not been initialized (due to
      * failing to initialize or due to being disabled), if stats fail to be acquired, or if Reflex has not run for enough
      * frames to generate reliable stats.
      */
    LatencyStats getLatencyStats() const;
    /**
      * \brief: Appends the latency reports of finished frames to reflex_latency.csv while logLatencyReports is on.
      * Call it once per frame from the presenting thread, right before beginSimulation for the next frame.
      */
    void updateLatencyLog(std::uint64_t nextFrameId);

    RTX_OPTION_FLAG("rtx.reflex", bool, logLatencyReports, false, RtxOptionFlags::NoSave,
                    "Writes Reflex's latency report for each frame to reflex_latency.csv in the log folder, with the simulation, render submit, present, driver, OS queue and GPU render times in microseconds on Reflex's clock.\n"
                    "Each row also holds its simulation start in QueryPerformanceCounter ticks, the clock of the bridge's Present timeline (logPresentTimeline in bridge.conf), so the two logs line up exactly.");

    /**
      * \brief: Returns true if Reflex is requested to be enabled. This does not mean Reflex is in use
      * as it may be using the None Reflex mode or was unable to initialize successfully.
      */
    bool reflexEnabled() const { return m_enabled; }
    /**
      * \brief: Returns true if Reflex is enabled and was initialized successfully. Much like the enabled
      * check this does not mean Reflex is in use as it may be using the None Reflex mode.
      */
    bool reflexInitialized() const { return m_initialized; }

    /**
      * \brief: Marks a specified queue as the out of band present queue, indicating to Reflex that out of band
      * presents will come from this queue (typically from a frame interpolation method like DLFG).
      */
    void markOutOfBandPresentQueue(VkQueue queueHandle);
  
  private:
    VkSemaphore m_lowLatencySemaphore;

    // Note: The ID of this Reflex instance refcount wise, needed for some singleton-esque behavior. Not needed
    // if this Reflex class is ever reworked to more of a singleton itself.
    std::uint32_t m_instanceId;
    // Note: Cached from options determining this state on construction as Reflex currently only has 1
    // chance to be initialized, meaning this state cannot be changed at runtime past the point of construction.
    bool m_enabled = false;
    bool m_initialized = false;

    // Note: Cached mode to track mode changes. Set to None initially as presumably this is the state
    // Reflex starts in by default (low latency mode disabled and boost disabled, the documentation doesn't
    // say this anywhere but it is reasonable to assume).
    ReflexMode m_currentReflexMode = ReflexMode::None;

    // Holds a frame's simulation start on the QueryPerformanceCounter clock.
    struct SimulationStart {
      std::uint64_t frameId = 0;
      std::int64_t ticks = 0;
    };

    // Reflex keeps the last 64 frames, so reading its reports every 16th frame never misses one.
    static constexpr std::uint32_t kFramesPerLatencyRead = 16;

    // These hold the latency log, the recent frames' simulation starts, the newest frame written to the log,
    // and the frames since Reflex's reports were last read.
    std::ofstream m_latencyLog;
    std::array<SimulationStart, LatencyStats::statFrames> m_simulationStarts;
    std::uint64_t m_lastLoggedFrameId = 0;
    std::uint32_t m_framesSinceLatencyRead = 0;

    void writeLatencyReports();
    void setMarker(std::uint64_t frameId, std::uint32_t marker) const;
  };

}
