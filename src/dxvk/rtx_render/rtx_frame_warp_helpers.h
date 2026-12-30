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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../../util/util_matrix.h"
#include "../../util/util_vector.h"

// Holds Frame Warp's camera math and its model of the mouse, which need neither a device nor the mouse's raw input,
// so the unit tests can cover them. See documentation/FrameWarp.md, "Following the mouse".

namespace dxvk {

  namespace frameWarp {

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kRadiansPerDegree = kPi / 180.0;

    // The first turn starts the clock. Space the others across the idle part of a capped frame.
    // With three or four turns, allow up to two milliseconds of the next tick's CPU work.
    inline double repeatDelayMs(double readIntervalMs, double firstAgeMs, int index, int count) {
      if (readIntervalMs < 14.0 || readIntervalMs > 18.0 || firstAgeMs < 0.0 || index < 1 || index >= count || count > 4) {
        return 0.0;
      }

      const double period = std::min(readIntervalMs, 1000.0 / 60.0);
      const double budget = period - firstAgeMs + (count > 2 ? 2.0 : -1.0);
      const double spacing = std::clamp(budget / (count - 1), 0.0, period / count);
      return index * spacing;
    }

    // The warp's pitch stops this far from level. Past it, the pitch is neither measured nor warped,
    // because the game stops the camera there and the axis the pitch turns about is lost in the camera's noise.
    constexpr double kMaxPitchRadians = 89.0 * kRadiansPerDegree;

    // These tune the mouse model. See documentation/FrameWarp.md, "Following the mouse".
    // A larger turn between two frames is a cut, which the model leaves out.
    constexpr double kMaxFrameTurnRadians = 30.0 * kRadiansPerDegree;
    // From this pitch, the heading is read from the camera's right axis.
    // The view direction's horizontal part shrinks toward straight up and down, and its heading turns to noise.
    constexpr double kRightAxisPitchRadians = 60.0 * kRadiansPerDegree;
    // Frames this close to the steep pitch neither test nor teach the yaw,
    // because the camera's own animation hides which side of it the game's controller is on.
    constexpr double kSteepGuardRadians = 1.5 * kRadiansPerDegree;
    // A frame tests a measure once the mouse moved this many counts.
    constexpr double kMinTrustCounts = 2.0;
    // A frame adds to a measure once the mouse moved this many counts and the camera this far.
    constexpr double kMinMeasureCounts = 6.0;
    constexpr double kMinMeasureRadians = 1e-4;
    // A prediction holds when it misses by no more than this share of the turn, plus the floor.
    // The floor covers the game's own camera motion, as the head bob of a run.
    constexpr double kMissShare = 0.25;
    constexpr double kMissFloorRadians = 0.004;
    // A camera that did not move at all misses a predicted turn of at least this much, which the floor would let through.
    constexpr double kStillMissRadians = 0.001;
    // A prediction that holds adds one to the axis's trust, up to the maximum, and a miss takes away the cut.
    // The axis is warped while its trust is at least kTrustOn.
    constexpr int kTrustMax = 24;
    constexpr int kTrustOn = 8;
    constexpr int kTrustCut = 6;
    // A measure is the median of a window of frames, once the window holds the minimum and enough of it agrees.
    constexpr uint32_t kWindowFrames = 15;
    constexpr uint32_t kMinWindowFrames = 8;
    // A frame agrees when its ratio is within this share of the median, and this percentage of the window has to agree.
    constexpr double kAgreeShare = 0.15;
    constexpr uint32_t kMinAgreePercent = 60;
    // A frame votes between the read models when the camera turned this far and their predictions are this far apart.
    constexpr double kVoteMinRadians = 0.012;
    // The previous read is used once it leads the latest by this many votes.
    constexpr int kReadVotesMax = 16;

    // These index the read models, by the read each takes a frame to be drawn from.
    constexpr uint32_t kLatestRead = 0;
    constexpr uint32_t kPreviousRead = 1;
    constexpr uint32_t kReadCount = 2;

    // These index a read model's yaw measures, by the side of the steep pitch they are taken on.
    constexpr uint32_t kLevelYaw = 0;
    constexpr uint32_t kSteepYaw = 1;
    constexpr uint32_t kYawSideCount = 2;

    // Holds the world's up axis and the horizontal axis a heading of zero points along.
    // Turning about the up axis takes the first horizontal axis toward the second.
    struct WorldAxes {
      Vector3d up;
      Vector3d first;
      Vector3d second;
    };

    inline WorldAxes worldAxes(bool zUp) {
      WorldAxes axes;
      axes.up = zUp ? Vector3d(0.0, 0.0, 1.0) : Vector3d(0.0, 1.0, 0.0);
      axes.first = zUp ? Vector3d(1.0, 0.0, 0.0) : Vector3d(0.0, 0.0, 1.0);
      axes.second = cross(axes.up, axes.first);
      return axes;
    }

    inline double wrappedAngle(double angle) {
      return std::remainder(angle, 2.0 * kPi);
    }

    // Rotates v about the unit axis by angle, in radians, counter-clockwise as seen with the axis pointing at the viewer.
    inline Vector3d rotated(const Vector3d& v, const Vector3d& axis, double angle) {
      const double c = std::cos(angle);
      const double s = std::sin(angle);
      return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
    }

    // The camera looks along +Z in a left-handed view space, and along -Z in a right-handed one.
    inline Vector3d cameraForward(const Matrix4d& viewToWorld, bool isLHS) {
      const Vector3d viewZ = viewToWorld[2].xyz();
      return normalize(isLHS ? viewZ : -viewZ);
    }

    // Holds a camera's heading about the world's up axis and its pitch toward that axis, in radians.
    struct CameraAngles {
      // Holds the heading of the view direction.
      double heading = 0.0;
      // Holds the heading of the camera's right axis, which stays horizontal at any pitch while the camera does not roll.
      // It sits a quarter turn from the view direction's, so only its change between two frames is used.
      double rightHeading = 0.0;
      double pitch = 0.0;
    };

    inline CameraAngles cameraAngles(const Matrix4d& viewToWorld, bool isLHS, const WorldAxes& axes) {
      const Vector3d forward = cameraForward(viewToWorld, isLHS);
      const Vector3d right = viewToWorld[0].xyz();

      CameraAngles angles;
      angles.heading = std::atan2(dot(forward, axes.second), dot(forward, axes.first));
      angles.rightHeading = std::atan2(dot(right, axes.second), dot(right, axes.first));
      angles.pitch = std::asin(std::clamp(dot(forward, axes.up), -1.0, 1.0));
      return angles;
    }

    // Returns the world to view matrix of the camera turned by heading about the world's up axis,
    // then by pitch toward that axis, both in radians.
    // The turn pivots on the camera's position and keeps its roll.
    inline Matrix4d turnedWorldToView(const Matrix4d& worldToView, const Matrix4d& viewToWorld, bool isLHS,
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

    // Holds the cameras of a warp in the order of the four matrices in NVIDIA Streamline's sl::ReflexCameraData.
    // The first two are the camera the frame is turned to, and the last two the camera it was drawn with.
    // These matrices multiply column vectors and are stored by column, which is how Streamline's row-vector matrices lie in memory.
    // See documentation/FrameWarp.md, "NVIDIA's SDK".
    struct CameraData {
      Matrix4d worldToView;
      Matrix4d viewToClip;
      Matrix4d prevRenderedWorldToView;
      Matrix4d prevRenderedViewToClip;
    };

    // Returns the cameras of a warp that turns a frame drawn with renderedWorldToView to targetWorldToView.
    // A turn keeps the frame's projection.
    inline CameraData makeCameraData(const Matrix4d& renderedWorldToView, const Matrix4d& targetWorldToView, const Matrix4d& viewToClip) {
      CameraData cameras;
      cameras.worldToView = targetWorldToView;
      cameras.viewToClip = viewToClip;
      cameras.prevRenderedWorldToView = renderedWorldToView;
      cameras.prevRenderedViewToClip = viewToClip;
      return cameras;
    }

    // Stores a matrix as NGX takes it, row-major with row vectors, which is the column-major storage of these column-vector matrices.
    inline void toNgxMatrix(float* pOut, const Matrix4d& matrix) {
      const Matrix4 single(matrix);
      static_assert(sizeof(single) == 16 * sizeof(float));
      std::memcpy(pOut, &single, sizeof(single));
    }

    // The runtime reads a warp's turn from Latewarp.MatrixBuffer as two matrices of 16 floats.
    // The first, M, takes the clip space of the camera the frame is turned to into that of the camera it was drawn with.
    // The second is the inverse of M.
    constexpr uint32_t kTurnMatrixFloats = 32;

    // Writes the turn between the cameras as Latewarp.MatrixBuffer holds it.
    // The runtime reads the buffer as it is, so a turn that is not finite or has no inverse is written as none.
    inline void writeTurnMatrices(const CameraData& cameras, float* pOut) {
      const Matrix4d targetToRendered = cameras.prevRenderedViewToClip * cameras.prevRenderedWorldToView *
                                        inverse(cameras.worldToView) * inverse(cameras.viewToClip);
      std::array<float, kTurnMatrixFloats> matrices;
      bool valid = determinant(targetToRendered) != 0.0;
      if (valid) {
        toNgxMatrix(matrices.data(), targetToRendered);
        toNgxMatrix(matrices.data() + 16, inverse(targetToRendered));
        valid = std::all_of(matrices.begin(), matrices.end(), [](float value) { return std::isfinite(value); });
      }

      if (!valid) {
        toNgxMatrix(matrices.data(), Matrix4d());
        toNgxMatrix(matrices.data() + 16, Matrix4d());
      }

      std::memcpy(pOut, matrices.data(), sizeof(matrices));
    }

    // Measures how far one mouse count turns the camera about one axis, from the frames the game drew.
    struct AxisModel {
      // Holds the radians one count turns the camera, once enough frames agree on it.
      double perCount = 0.0;
      bool known = false;
      // Holds the angle per count of each of the last frames the mouse moved in.
      std::array<double, kWindowFrames> window = {};
      uint32_t windowCount = 0;
      uint32_t windowNext = 0;
      // Rises with each frame the measure foretold and falls with each it missed.
      // The axis is warped while it is high.
      int trust = 0;
    };

    // Returns whether the warp may turn frames by the axis's measure.
    inline bool isTrusted(const AxisModel& axis) {
      return axis.known && axis.trust >= kTrustOn;
    }

    // Returns the axis's measure while the axis is trusted.
    // Returns zero otherwise.
    inline double trustedPerCount(const AxisModel& axis) {
      return isTrusted(axis) ? axis.perCount : 0.0;
    }

    // Returns whether a predicted turn is close enough to the turn the camera made, both in radians.
    inline bool predictionHolds(double predicted, double angle) {
      return std::abs(angle - predicted) <= kMissShare * std::abs(predicted) + kMissFloorRadians;
    }

    // Holds what one read model foretold for one axis of a frame.
    struct Prediction {
      // Set when the frame was put to the axis.
      // Stays clear when the read model has no counts for the frame.
      // Stays clear when the axis leaves the frame out, as the yaw does near the steep pitch.
      bool made = false;
      // Holds the turn the measure foretold, in radians, which is zero while the axis has no measure.
      double turn = 0.0;
      bool held = false;
      // Set when the axis was trusted going into the frame.
      bool trusted = false;
    };

    // Tests the axis's measure against the turn between two frames, then adds that turn to the measure.
    // counts is how far the mouse moved between the two frames' reads, and angle is how far the camera turned, in radians.
    // cameraStill is set when the camera did not move at all between the two frames.
    // Returns what the measure foretold, as the measure stood before this frame was added.
    inline Prediction measureAxis(AxisModel& axis, double counts, double angle, bool cameraStill) {
      Prediction prediction;
      prediction.made = true;
      prediction.turn = axis.perCount * counts;
      prediction.trusted = isTrusted(axis);

      const bool ignoredMouse = cameraStill && std::abs(prediction.turn) >= kStillMissRadians;
      prediction.held = axis.known && !ignoredMouse && predictionHolds(prediction.turn, angle);

      // The camera also turns with no mouse movement, as the head bob of a run, which tests nothing.
      if (std::abs(counts) < kMinTrustCounts) {
        return prediction;
      }

      if (axis.known) {
        axis.trust = prediction.held ? std::min(kTrustMax, axis.trust + 1) : std::max(0, axis.trust - kTrustCut);
      }

      // A mouse that moves while the camera stays put is not turning it, as in a menu, and tells nothing about the ratio.
      if (std::abs(counts) < kMinMeasureCounts || std::abs(angle) < kMinMeasureRadians) {
        return prediction;
      }

      axis.window[axis.windowNext] = angle / counts;
      axis.windowNext = (axis.windowNext + 1) % kWindowFrames;
      axis.windowCount = std::min(axis.windowCount + 1, kWindowFrames);

      if (axis.windowCount < kMinWindowFrames) {
        return prediction;
      }

      auto sorted = axis.window;
      std::sort(sorted.begin(), sorted.begin() + axis.windowCount);
      const double median = sorted[axis.windowCount / 2];

      uint32_t agreeing = 0;
      for (uint32_t i = 0; i < axis.windowCount; i++) {
        agreeing += std::abs(sorted[i] - median) <= kAgreeShare * std::abs(median) ? 1 : 0;
      }

      // Enough of the window agreeing on a ratio makes it the measure.
      if (std::abs(median) > 1e-7 && agreeing * 100 >= axis.windowCount * kMinAgreePercent) {
        axis.perCount = median;
        axis.known = true;
      }

      return prediction;
    }

    // Holds how far the mouse moved between the reads that two frames in a row were drawn from.
    struct MouseCounts {
      // Cleared when either read is missing.
      // Cleared when the mouse's history no longer reaches back to a read.
      bool valid = false;
      double x = 0.0;
      double y = 0.0;
    };

    // Holds the counts each read model takes for a frame.
    using ReadCounts = std::array<MouseCounts, kReadCount>;

    // Measures the mouse against one choice of the read each frame was drawn from,
    // which is the latest read before the frame's present or the read before that.
    struct ReadModel {
      // Holds a yaw measure for each side of the steep pitch, where the game changes how far a count turns the camera.
      std::array<AxisModel, kYawSideCount> yaw;
      AxisModel pitch;
      // Holds the average miss of the heading predictions, in radians, over frames the mouse turned. Only the log reads it.
      double error = 0.0;
      uint32_t errorFrames = 0;
    };

    // Holds how far one mouse count turns a frame about each axis, in radians.
    // An axis the model does not trust holds zero.
    struct TurnPerCount {
      double heading = 0.0;
      double pitch = 0.0;
    };

    // Learns how the mouse turns the camera, from the frames the game drew and the counts it had read for each.
    // See documentation/FrameWarp.md, "Following the mouse".
    class MouseModel {
    public:
      // Feeds the model the turn between the previous frame and this one.
      // counts holds, for each read model, the counts between the reads that it takes the two frames to be drawn from.
      // steepPitch is the pitch, in radians, past which the yaw has its own measure. Zero or less keeps one measure.
      void update(const CameraAngles& angles, const ReadCounts& counts, bool cameraCut, double steepPitch) {
        const bool hadPreviousFrame = m_hasPreviousFrame;
        const CameraAngles previous = m_previousFrame;
        m_previousFrame = angles;
        m_hasPreviousFrame = true;

        if (!hadPreviousFrame || cameraCut) {
          return;
        }

        // Both frames of the pair give their heading the same way, which the first frame's pitch decides.
        const bool readsRightAxis = std::abs(previous.pitch) >= kRightAxisPitchRadians;
        const double headingTurn = readsRightAxis
          ? wrappedAngle(angles.rightHeading - previous.rightHeading)
          : wrappedAngle(angles.heading - previous.heading);
        const double pitchTurn = angles.pitch - previous.pitch;
        if (std::abs(headingTurn) > kMaxFrameTurnRadians || std::abs(pitchTurn) > kMaxFrameTurnRadians) {
          return;
        }

        // The comparison is exact, because a paused game draws the very same camera again and a turning one never repeats.
        const bool cameraStill = angles.heading == previous.heading && angles.rightHeading == previous.rightHeading &&
                                 angles.pitch == previous.pitch;

        // The game scales a tick's yaw by the pitch it had before the tick, which is the previous frame's.
        const bool hasSteepMeasure = steepPitch > 0.0;
        const uint32_t side = hasSteepMeasure && std::abs(previous.pitch) >= steepPitch ? kSteepYaw : kLevelYaw;
        const bool nearSteepPitch = hasSteepMeasure && std::abs(std::abs(previous.pitch) - steepPitch) < kSteepGuardRadians;
        const bool nearVertical = std::max(std::abs(previous.pitch), std::abs(angles.pitch)) > kMaxPitchRadians;

        std::array<Prediction, kReadCount> yawPredictions;
        std::array<Prediction, kReadCount> pitchPredictions;
        for (uint32_t read = 0; read < kReadCount; read++) {
          if (!counts[read].valid) {
            continue;
          }

          ReadModel& model = m_readModels[read];

          if (!nearSteepPitch) {
            AxisModel& yaw = model.yaw[side];
            if (yaw.known && std::abs(counts[read].x) >= kMinMeasureCounts) {
              const double miss = std::abs(headingTurn - yaw.perCount * counts[read].x);
              model.error = model.errorFrames == 0 ? miss : model.error + (miss - model.error) * 0.05;
              model.errorFrames++;
            }

            yawPredictions[read] = measureAxis(yaw, counts[read].x, headingTurn, cameraStill);

            // A side with no measure of its own starts from the other side's, and earns its own trust.
            AxisModel& otherSide = model.yaw[side == kLevelYaw ? kSteepYaw : kLevelYaw];
            if (hasSteepMeasure && yaw.known && !otherSide.known) {
              otherSide.perCount = yaw.perCount;
              otherSide.known = true;
            }
          }

          if (!nearVertical) {
            pitchPredictions[read] = measureAxis(model.pitch, counts[read].y, pitchTurn, cameraStill);
          }
        }

        voteOnReads(yawPredictions, headingTurn);
        voteOnReads(pitchPredictions, pitchTurn);

        // The previous read takes over once it leads by every vote, and gives way once it no longer leads.
        // A frame warped from the wrong read falls short with the latest read, and overshoots with the previous.
        if (m_readVotes >= kReadVotesMax) {
          m_readChoice = kPreviousRead;
        } else if (m_readVotes <= 0) {
          m_readChoice = kLatestRead;
        }
      }

      // Returns the measures that turn a frame drawn at the given pitch, from the read model in use.
      TurnPerCount turnPerCount(double pitch, double steepPitch) const {
        const ReadModel& model = m_readModels[m_readChoice];
        const double level = trustedPerCount(model.yaw[kLevelYaw]);
        const double steep = trustedPerCount(model.yaw[kSteepYaw]);
        const double absPitch = std::abs(pitch);

        TurnPerCount turn;
        if (steepPitch <= 0.0) {
          turn.heading = level;
        } else if (std::abs(absPitch - steepPitch) <= kSteepGuardRadians) {
          // The game may take the counts still to come on either side, and the smaller measure cannot overshoot.
          // It is zero while either side lacks trust.
          turn.heading = std::abs(level) < std::abs(steep) ? level : steep;
        } else {
          turn.heading = absPitch < steepPitch ? level : steep;
        }

        turn.pitch = absPitch > kMaxPitchRadians ? 0.0 : trustedPerCount(model.pitch);
        return turn;
      }

      // Returns whether the read model in use has a measure on any axis, trusted or not.
      bool hasMeasure() const {
        const ReadModel& model = m_readModels[m_readChoice];
        return model.yaw[kLevelYaw].known || model.yaw[kSteepYaw].known || model.pitch.known;
      }

      // Returns kLatestRead or kPreviousRead, for the read model that turns the frames.
      uint32_t readChoice() const {
        return m_readChoice;
      }

      // Returns how many votes the previous read leads the latest by, which is negative while the latest leads.
      int readVotes() const {
        return m_readVotes;
      }

      const ReadModel& readModel(uint32_t read) const {
        return m_readModels[read];
      }

    private:
      // Counts a frame's vote for the read model that foretold an axis's turn, when the other read model did not.
      void voteOnReads(const std::array<Prediction, kReadCount>& predictions, double angle) {
        const Prediction& latest = predictions[kLatestRead];
        const Prediction& previous = predictions[kPreviousRead];
        if (!latest.made || !previous.made || latest.held == previous.held) {
          return;
        }

        // A camera that hardly turned is foretold by whichever read has no counts, whether or not it follows the mouse.
        if (std::abs(angle) < kVoteMinRadians || std::abs(latest.turn - previous.turn) < kVoteMinRadians) {
          return;
        }

        // A camera the game steers itself matches one read's counts by chance now and then, and over a cutscene those add up.
        // Only a read model that has been foretelling the frames can claim one.
        if (!(previous.held ? previous : latest).trusted) {
          return;
        }

        m_readVotes = std::clamp(m_readVotes + (previous.held ? 1 : -1), -kReadVotesMax, kReadVotesMax);
      }

      std::array<ReadModel, kReadCount> m_readModels;
      uint32_t m_readChoice = kLatestRead;
      int m_readVotes = 0;
      CameraAngles m_previousFrame;
      bool m_hasPreviousFrame = false;
    };

    // These tune where the mouse is taken to be between its reports. See documentation/FrameWarp.md, "Following the mouse".
    // The hand's speed is the slope of a line through the newest reports, which reach back at least this long.
    constexpr double kSpeedWindowMs = 4.0;
    // A slow hand sends few counts, so the reports reach back until they hold this many, for up to this long.
    constexpr double kSpeedWindowCounts = 24.0;
    constexpr double kSpeedWindowMaxMs = 48.0;
    // The reports do not reach back across a rest of the hand, which is a gap longer than this,
    // and this many times as long as the gaps after it. A shorter gap is the mouse handing its reports over unevenly.
    constexpr double kMinRestMs = 4.0;
    constexpr double kRestGaps = 4.0;
    // The line passes within this many counts of the newest report, whose counts it only evens out.
    constexpr double kMaxLineOffsetCounts = 1.0;
    // A report that is due and has not come means the hand is stopping.
    // The mouse is taken back to its newest report over this many report intervals.
    constexpr double kStopIntervals = 2.0;

    // Holds the mouse's cumulative counts as each of its reports arrived, and places the mouse between the reports.
    // It is not synchronized.
    class MouseHistory {
    public:
      // Holds the cumulative counts after one report, and when the report arrived in ticks.
      struct Report {
        int64_t ticks = 0;
        int64_t x = 0;
        int64_t y = 0;
      };

      // Holds about two seconds of an 8 kHz mouse.
      static constexpr uint64_t kCapacity = 16384;

      // ticksPerSecond is the rate of the clock that times the reports.
      explicit MouseHistory(double ticksPerSecond)
        : m_ticksPerMs(ticksPerSecond / 1000.0)
        , m_reports(kCapacity) { }

      // Adds a report, with the mouse's cumulative counts after it.
      void add(int64_t ticks, int64_t x, int64_t y) {
        // The lookups need the times in order, and a clock read on another thread can be a little behind.
        const int64_t newestTicks = m_count > 0 ? report(m_count - 1).ticks : ticks;
        m_reports[m_count % kCapacity] = { std::max(ticks, newestTicks), x, y };
        m_count++;
      }

      void clear() {
        m_count = 0;
      }

      // Returns how many reports were ever added.
      uint64_t count() const {
        return m_count;
      }

      // Appends the reports from the given count of them onward, as far back as the history reaches.
      // Returns the count to continue from.
      uint64_t copySince(uint64_t first, std::vector<Report>& reports) const {
        for (uint64_t index = std::max(first, oldest()); index < m_count; index++) {
          reports.push_back(report(index));
        }
        return m_count;
      }

      // Writes the cumulative counts of the newest report at or before the time, which a read of the mouse then had taken.
      // Returns false when the history no longer reaches back that far.
      bool countsAt(int64_t ticks, int64_t& x, int64_t& y) const {
        x = 0;
        y = 0;

        uint64_t index = 0;
        if (!find(ticks, index)) {
          // Before the first report ever, the mouse had not moved.
          return oldest() == 0;
        }

        x = report(index).x;
        y = report(index).y;
        return true;
      }

      // Writes where the mouse was at the time, in counts.
      // Between two reports the hand is still moving, so the mouse is placed past the newest report at or before the time
      // by the hand's speed, for as long as the next report is not due. Reports after the time are not looked at.
      // Returns false when the history no longer reaches back that far.
      bool positionAt(int64_t ticks, double& x, double& y) const {
        x = 0.0;
        y = 0.0;

        uint64_t newestIndex = 0;
        if (!find(ticks, newestIndex)) {
          return oldest() == 0;
        }

        const Report& newestReport = report(newestIndex);
        x = double(newestReport.x);
        y = double(newestReport.y);

        // The reports that tell the hand's speed reach back until they span long enough and hold enough counts.
        uint64_t firstIndex = newestIndex;
        double counts = 0.0;
        double longestGap = 0.0;
        while (firstIndex > oldest()) {
          const Report& to = report(firstIndex);
          const Report& from = report(firstIndex - 1);
          const double span = double(newestReport.ticks - to.ticks);
          const double gap = double(to.ticks - from.ticks);
          if (span >= kSpeedWindowMs * m_ticksPerMs && counts >= kSpeedWindowCounts) {
            break;
          }
          if (double(newestReport.ticks - from.ticks) > kSpeedWindowMaxMs * m_ticksPerMs) {
            break;
          }
          const uint64_t gapsAfter = newestIndex - firstIndex;
          if (gapsAfter > 0 && gap > kMinRestMs * m_ticksPerMs && gap > kRestGaps * span / double(gapsAfter)) {
            break;
          }

          counts += double(std::abs(to.x - from.x) + std::abs(to.y - from.y));
          longestGap = std::max(longestGap, gap);
          firstIndex--;
        }

        // A report alone after a rest says nothing of the hand's speed.
        if (firstIndex == newestIndex) {
          return true;
        }

        // A least squares line through the reports evens out the whole counts each report is rounded to.
        // The times and counts are taken from the newest report, where the line's offset then is.
        const double points = double(newestIndex - firstIndex + 1);
        double sumT = 0.0;
        double sumTT = 0.0;
        double sumX = 0.0;
        double sumY = 0.0;
        double sumTX = 0.0;
        double sumTY = 0.0;
        for (uint64_t index = firstIndex; index <= newestIndex; index++) {
          const Report& point = report(index);
          const double t = double(point.ticks - newestReport.ticks);
          const double pointX = double(point.x - newestReport.x);
          const double pointY = double(point.y - newestReport.y);
          sumT += t;
          sumTT += t * t;
          sumX += pointX;
          sumY += pointY;
          sumTX += t * pointX;
          sumTY += t * pointY;
        }

        const double spread = points * sumTT - sumT * sumT;
        const double span = double(newestReport.ticks - report(firstIndex).ticks);
        if (spread <= 0.0 || span <= 0.0) {
          return true;
        }

        const double speedX = (points * sumTX - sumT * sumX) / spread;
        const double speedY = (points * sumTY - sumT * sumY) / spread;
        const double offsetX = std::clamp((sumX - speedX * sumT) / points, -kMaxLineOffsetCounts, kMaxLineOffsetCounts);
        const double offsetY = std::clamp((sumY - speedY * sumT) / points, -kMaxLineOffsetCounts, kMaxLineOffsetCounts);

        // A mouse can hand its reports over in pairs or bursts, so the next one is due by the longest gap between these reports.
        // Past that, the hand is stopping, and the mouse goes back to its newest report over kStopIntervals of their mean gap.
        const double interval = span / (points - 1.0);
        const double elapsed = double(ticks - newestReport.ticks);
        const double overdue = std::max(0.0, elapsed - longestGap);
        const double moving = std::max(0.0, 1.0 - overdue / (kStopIntervals * interval));

        x += moving * (offsetX + speedX * std::min(elapsed, longestGap));
        y += moving * (offsetY + speedY * std::min(elapsed, longestGap));
        return true;
      }

    private:
      uint64_t oldest() const {
        return m_count > kCapacity ? m_count - kCapacity : 0;
      }

      const Report& report(uint64_t index) const {
        return m_reports[index % kCapacity];
      }

      // Finds the newest report at or before the time.
      // Returns false when there is none, or when the history no longer reaches back to the time.
      bool find(int64_t ticks, uint64_t& index) const {
        if (m_count == 0 || ticks < report(oldest()).ticks) {
          return false;
        }

        uint64_t low = oldest();
        uint64_t high = m_count - 1;
        while (low < high) {
          const uint64_t middle = low + (high - low + 1) / 2;
          if (report(middle).ticks <= ticks) {
            low = middle;
          } else {
            high = middle - 1;
          }
        }

        index = low;
        return true;
      }

      double m_ticksPerMs;
      std::vector<Report> m_reports;
      uint64_t m_count = 0;
    };

  }

}
