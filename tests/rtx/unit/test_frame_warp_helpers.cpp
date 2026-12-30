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
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../test_utils.h"
#include "../../../src/dxvk/rtx_render/rtx_frame_warp_helpers.h"

namespace dxvk {
  // The matrix inverse in util_matrix.h reports a singular matrix through the Logger.
  Logger Logger::s_instance("test_frame_warp_helpers.log");
}

using namespace dxvk;
using namespace dxvk::frameWarp;

namespace {

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void expectNear(double actual, double expected, double tolerance, const std::string& label) {
    if (!(std::abs(actual - expected) <= tolerance)) {
      std::ostringstream message;
      message << label << ": expected " << expected << ", got " << actual;
      throw std::runtime_error(message.str());
    }
  }

  void expectAtLeast(double actual, double minimum, const std::string& label) {
    if (!(actual >= minimum)) {
      std::ostringstream message;
      message << label << ": expected at least " << minimum << ", got " << actual;
      throw std::runtime_error(message.str());
    }
  }

  void expectAtMost(double actual, double maximum, const std::string& label) {
    if (!(actual <= maximum)) {
      std::ostringstream message;
      message << label << ": expected at most " << maximum << ", got " << actual;
      throw std::runtime_error(message.str());
    }
  }

  void testRepeatDelay() {
    const double period = 1000.0 / 62.0;
    for (int count = 2; count <= 4; count++) {
      for (int index = 1; index < count; index++) {
        expectNear(repeatDelayMs(period, 5.0, index, count), period * index / count, 1e-8, "evenly spaced turns");
      }
    }
    expectNear(repeatDelayMs(period, 8.0, 1, 2), period - 9.0, 1e-8, "keeps time for the next game frame");
    expectNear(repeatDelayMs(period, 8.0, 3, 4), period - 6.0, 1e-8, "bounds overlap with the next tick");
    expectNear(repeatDelayMs(14.0, 5.0, 1, 2), 7.0, 1e-8, "fastest supported game tick");
    expectNear(repeatDelayMs(18.0, 5.0, 1, 2), 500.0 / 60.0, 1e-8, "bounds the wait on a slow tick");
    expect(repeatDelayMs(13.999, 5.0, 1, 2) == 0.0, "just below the supported interval");
    expect(repeatDelayMs(18.001, 5.0, 1, 2) == 0.0, "just above the supported interval");
    expect(repeatDelayMs(period, period, 1, 2) == 0.0, "late first turn cannot hold the next frame");
    expect(repeatDelayMs(period, -1.0, 1, 2) == 0.0, "future read");
    expect(repeatDelayMs(0.0, 5.0, 1, 2) == 0.0, "repeated game read");
    expect(repeatDelayMs(8.0, 5.0, 1, 2) == 0.0, "fast game");
    expect(repeatDelayMs(32.0, 5.0, 1, 2) == 0.0, "missed tick");
    expect(repeatDelayMs(period, 5.0, 1, 1) == 0.0, "no extra presentations");
    expect(repeatDelayMs(period, 5.0, 0, 4) == 0.0, "first sample has no delay");
    expect(repeatDelayMs(period, 5.0, 4, 4) == 0.0, "no fifth sample");
    expect(repeatDelayMs(period, 5.0, 1, 5) == 0.0, "unsupported presentation count");
  }

  // Turns an angle written in degrees into radians, as in 63.0 * kDegrees.
  constexpr double kDegrees = kRadiansPerDegree;

  // TdPlayerInput.PlayerInput turns the pitch this many times as far as the yaw.
  constexpr double kPitchScale = 1.78;

  // This is close to the yaw a mouse count makes in the Mirror's Edge install the model was tuned on, in radians.
  constexpr double kRatio = 0.0008;
  // A positive count turns the pitch down.
  constexpr double kPitchRatio = -kPitchScale * kRatio;

  // Returns the view to world matrix of a camera with no roll, at a heading about the world's up axis and a pitch toward it.
  // View space has X to the right and Y up. It has Z forward when left-handed, as UE3's has, and Z backward otherwise.
  Matrix4d viewToWorldAt(double heading, double pitch, const Vector3d& position, const WorldAxes& axes, bool isLHS) {
    const Vector3d level = axes.first * std::cos(heading) + axes.second * std::sin(heading);
    const Vector3d forward = level * std::cos(pitch) + axes.up * std::sin(pitch);
    const Vector3d right = axes.second * std::cos(heading) - axes.first * std::sin(heading);
    const Vector3d up = level * -std::sin(pitch) + axes.up * std::cos(pitch);
    const Vector3d viewZ = isLHS ? forward : -forward;

    Matrix4d viewToWorld;
    viewToWorld[0] = Vector4d(right.x, right.y, right.z, 0.0);
    viewToWorld[1] = Vector4d(up.x, up.y, up.z, 0.0);
    viewToWorld[2] = Vector4d(viewZ.x, viewZ.y, viewZ.z, 0.0);
    viewToWorld[3] = Vector4d(position.x, position.y, position.z, 1.0);
    return viewToWorld;
  }

  // Returns the angles of a camera whose right axis sits a quarter turn from its heading, as it does without roll.
  CameraAngles anglesAt(double heading, double pitch) {
    CameraAngles angles;
    angles.heading = wrappedAngle(heading);
    angles.rightHeading = wrappedAngle(heading + kPi / 2.0);
    angles.pitch = pitch;
    return angles;
  }

  // Returns counts that both read models take for the frame.
  ReadCounts sameCounts(double x, double y) {
    ReadCounts counts;
    counts[kLatestRead] = { true, x, y };
    counts[kPreviousRead] = { true, x, y };
    return counts;
  }

  // Returns counts that differ between the two reads.
  ReadCounts splitCounts(double latestX, double previousX, double latestY = 0.0, double previousY = 0.0) {
    ReadCounts counts;
    counts[kLatestRead] = { true, latestX, latestY };
    counts[kPreviousRead] = { true, previousX, previousY };
    return counts;
  }

  // Returns counts that only the latest read's model takes for the frame.
  ReadCounts latestCounts(double x, double y) {
    ReadCounts counts;
    counts[kLatestRead] = { true, x, y };
    return counts;
  }

  // Turns a camera frame by frame and feeds each frame to a model.
  struct ModelDriver {
    MouseModel model;
    double heading = 0.3;
    double pitch = 0.0;
    double steepPitch = 63.0 * kDegrees;

    // Feeds a frame in which the camera turned by the given angles, with the given counts.
    void turnBy(double headingTurn, double pitchTurn, const ReadCounts& counts, bool cameraCut = false) {
      heading += headingTurn;
      pitch += pitchTurn;
      model.update(anglesAt(heading, pitch), counts, cameraCut, steepPitch);
    }

    // Feeds a frame in which the camera followed the counts at the given yaw a count, with both reads taking them.
    void follow(double countsX, double countsY, double yawRatio) {
      turnBy(countsX * yawRatio, countsY * kPitchRatio, sameCounts(countsX, countsY));
    }

    // Moves the camera to a pitch without the mouse, in steps the model does not take for a cut.
    void pitchTo(double targetPitch) {
      while (std::abs(targetPitch - pitch) > 1e-12) {
        turnBy(0.0, std::clamp(targetPitch - pitch, -20.0 * kDegrees, 20.0 * kDegrees), sameCounts(0.0, 0.0));
      }
    }

    const AxisModel& yaw(uint32_t side, uint32_t read = kLatestRead) const {
      return model.readModel(read).yaw[side];
    }

    const AxisModel& tilt(uint32_t read = kLatestRead) const {
      return model.readModel(read).pitch;
    }
  };

  void testWorldAxes() {
    std::cout << "  testWorldAxes" << std::endl;

    for (const bool zUp : { true, false }) {
      const WorldAxes axes = worldAxes(zUp);
      const std::string name = zUp ? "Z up" : "Y up";

      expectNear(zUp ? axes.up.z : axes.up.y, 1.0, 0.0, name + ": the up axis");
      expectNear(dot(axes.up, axes.first), 0.0, 0.0, name + ": the first axis is not horizontal");
      expectNear(dot(axes.up, axes.second), 0.0, 0.0, name + ": the second axis is not horizontal");
      expectNear(dot(axes.first, axes.second), 0.0, 0.0, name + ": the horizontal axes are not square");
      expectNear(length(axes.second), 1.0, 1e-15, name + ": the second axis is not a unit");

      // Turning about the up axis takes the first horizontal axis toward the second.
      const Vector3d quarterTurn = rotated(axes.first, axes.up, kPi / 2.0);
      expectNear(length(quarterTurn - axes.second), 0.0, 1e-15, name + ": a quarter turn of the first axis");
    }
  }

  void testCameraAngles() {
    std::cout << "  testCameraAngles" << std::endl;

    const Vector3d position(18913.0, -3713.0, 8420.0);
    const double headings[] = { 0.0, 0.7, 2.9, -2.9, -1.2 };
    const double pitches[] = { 0.0, 20.0 * kDegrees, -45.0 * kDegrees, 75.0 * kDegrees, -88.0 * kDegrees };

    for (const bool zUp : { true, false }) {
      const WorldAxes axes = worldAxes(zUp);
      for (const bool isLHS : { true, false }) {
        for (const double heading : headings) {
          for (const double pitch : pitches) {
            const CameraAngles angles = cameraAngles(viewToWorldAt(heading, pitch, position, axes, isLHS), isLHS, axes);

            expectNear(wrappedAngle(angles.heading - heading), 0.0, 1e-12, "the heading of the view direction");
            expectNear(angles.pitch, pitch, 1e-12, "the pitch");
            expectNear(wrappedAngle(angles.rightHeading - heading - kPi / 2.0), 0.0, 1e-12, "the heading of the right axis");
          }
        }
      }
    }

    // Straight up, the view direction has no heading left, and the right axis still carries the camera's.
    const WorldAxes axes = worldAxes(true);
    const CameraAngles before = cameraAngles(viewToWorldAt(1.0, kPi / 2.0, position, axes, true), true, axes);
    const CameraAngles after = cameraAngles(viewToWorldAt(1.25, kPi / 2.0, position, axes, true), true, axes);
    expectNear(before.pitch, kPi / 2.0, 1e-7, "the pitch straight up");
    expectNear(wrappedAngle(after.rightHeading - before.rightHeading), 0.25, 1e-12, "the right axis's turn straight up");
  }

  void testTurnedWorldToView() {
    std::cout << "  testTurnedWorldToView" << std::endl;

    const Vector3d position(18913.0, -3713.0, 8420.0);

    for (const bool zUp : { true, false }) {
      const WorldAxes axes = worldAxes(zUp);
      for (const bool isLHS : { true, false }) {
        // Returns the angles of the camera at a heading and pitch after a turn.
        const auto turnedAngles = [&](double heading, double pitch, double headingTurn, double pitchTurn, Vector3d* pPosition = nullptr) {
          const Matrix4d viewToWorld = viewToWorldAt(heading, pitch, position, axes, isLHS);
          const Matrix4d turned = turnedWorldToView(inverse(viewToWorld), viewToWorld, isLHS, axes.up, headingTurn, pitchTurn);
          const Matrix4d turnedViewToWorld = inverse(turned);
          if (pPosition != nullptr) {
            *pPosition = turnedViewToWorld[3].xyz();
          }
          return cameraAngles(turnedViewToWorld, isLHS, axes);
        };

        // The turn adds to the heading and the pitch, and pivots on the camera's position.
        Vector3d turnedPosition;
        CameraAngles angles = turnedAngles(0.7, 20.0 * kDegrees, 0.1, 0.05, &turnedPosition);
        expectNear(wrappedAngle(angles.heading - 0.8), 0.0, 1e-10, "the turned heading");
        expectNear(angles.pitch, 20.0 * kDegrees + 0.05, 1e-10, "the turned pitch");
        expectNear(wrappedAngle(angles.rightHeading - 0.8 - kPi / 2.0), 0.0, 1e-10, "the turned right axis, which a roll would move");
        expectNear(length(turnedPosition - position), 0.0, 1e-6, "the turned camera's position");

        angles = turnedAngles(-2.9, -30.0 * kDegrees, -0.2, -0.1);
        expectNear(wrappedAngle(angles.heading + 3.1), 0.0, 1e-10, "the heading turned the other way");
        expectNear(angles.pitch, -30.0 * kDegrees - 0.1, 1e-10, "the pitch turned the other way");

        // No turn leaves the camera as it was.
        angles = turnedAngles(0.7, 20.0 * kDegrees, 0.0, 0.0);
        expectNear(wrappedAngle(angles.heading - 0.7), 0.0, 1e-12, "the heading without a turn");
        expectNear(angles.pitch, 20.0 * kDegrees, 1e-12, "the pitch without a turn");

        // The pitch stops one degree short of straight up and down.
        angles = turnedAngles(0.7, 86.0 * kDegrees, 0.0, 10.0 * kDegrees);
        expectNear(angles.pitch, kMaxPitchRadians, 1e-9, "the pitch turned past the upper stop");
        angles = turnedAngles(0.7, -86.0 * kDegrees, 0.0, -10.0 * kDegrees);
        expectNear(angles.pitch, -kMaxPitchRadians, 1e-9, "the pitch turned past the lower stop");

        // A camera already past the stop is not turned back to it, and can still turn away from it.
        angles = turnedAngles(0.7, 89.5 * kDegrees, 0.0, 5.0 * kDegrees);
        expectNear(angles.pitch, 89.5 * kDegrees, 1e-9, "the pitch of a camera past the stop");
        angles = turnedAngles(0.7, 89.5 * kDegrees, 0.0, -5.0 * kDegrees);
        expectNear(angles.pitch, 84.5 * kDegrees, 1e-9, "the pitch turned down from past the stop");

        // Straight up there is no axis to pitch about, and the yaw still turns the camera.
        angles = turnedAngles(0.7, kPi / 2.0, 0.3, -0.2);
        expectNear(angles.pitch, kPi / 2.0, 1e-7, "the pitch of a camera that looks straight up");
        expectNear(wrappedAngle(angles.rightHeading - 1.0 - kPi / 2.0), 0.0, 1e-10, "the yaw of a camera that looks straight up");
      }
    }
  }

  // Returns a perspective projection to clip space with depth from 0 to 1, looking along +Z when left-handed and along -Z otherwise.
  Matrix4d viewToClipWith(double focalX, double focalY, bool isLHS) {
    const double nearPlane = 10.0;
    const double farPlane = 100000.0;
    const double forward = isLHS ? 1.0 : -1.0;
    Matrix4d viewToClip(0.0);
    viewToClip[0][0] = focalX;
    viewToClip[1][1] = focalY;
    viewToClip[2][2] = forward * farPlane / (farPlane - nearPlane);
    viewToClip[2][3] = forward;
    viewToClip[3][2] = -nearPlane * farPlane / (farPlane - nearPlane);
    return viewToClip;
  }

  // Reads one of the matrices writeTurnMatrices writes.
  Matrix4d turnMatrixAt(const float* pData) {
    Matrix4 single;
    std::memcpy(&single, pData, sizeof(single));
    return Matrix4d(single);
  }

  void expectIdentity(const Matrix4d& matrix, double tolerance, const std::string& label) {
    for (uint32_t i = 0; i < 4; i++) {
      for (uint32_t j = 0; j < 4; j++) {
        expectNear(matrix[i][j], i == j ? 1.0 : 0.0, tolerance, label);
      }
    }
  }

  // Expects the matrices writeTurnMatrices wrote to hold no turn, with M and its inverse both identity matrices.
  void expectNoTurn(const float* pMatrices, const std::string& label) {
    expectIdentity(turnMatrixAt(pMatrices), 1e-6, label);
    expectIdentity(turnMatrixAt(pMatrices + 16), 1e-6, label);
  }

  // The warp's matrix buffer holds M, which takes the turned camera's clip space into the drawn camera's, and then the inverse of M.
  void testTurnMatrices() {
    std::cout << "  testTurnMatrices" << std::endl;

    const Vector3d position(18913.0, -3713.0, 8420.0);
    const double focalX = 1.2;
    const double focalY = 2.1;
    float matrices[kTurnMatrixFloats];

    for (const bool zUp : { true, false }) {
      const WorldAxes axes = worldAxes(zUp);
      for (const bool isLHS : { true, false }) {
        const Matrix4d viewToWorld = viewToWorldAt(0.7, 0.0, position, axes, isLHS);
        const Matrix4d worldToView = inverse(viewToWorld);
        const Matrix4d viewToClip = viewToClipWith(focalX, focalY, isLHS);

        writeTurnMatrices(makeCameraData(worldToView, worldToView, viewToClip), matrices);
        expectNoTurn(matrices, "the turn from a camera to itself");

        // The centre of the turned camera's picture lands where the drawn camera sees the direction the turned camera looks.
        const double yaw = 10.0 * kDegrees;
        const Matrix4d targetWorldToView = turnedWorldToView(worldToView, viewToWorld, isLHS, axes.up, yaw, 0.0);
        writeTurnMatrices(makeCameraData(worldToView, targetWorldToView, viewToClip), matrices);
        const Matrix4d targetToRendered = turnMatrixAt(matrices);
        const Matrix4d renderedToTarget = turnMatrixAt(matrices + 16);

        const double distance = 500.0;
        const Vector3d lookedAt = position + cameraForward(inverse(targetWorldToView), isLHS) * distance;
        const Vector4d seen = viewToClip * worldToView * Vector4d(lookedAt, 1.0);
        const Vector4d centre = targetToRendered * (viewToClip * Vector4d(0.0, 0.0, isLHS ? distance : -distance, 1.0));
        expectNear(centre.x / centre.w, seen.x / seen.w, 1e-5, "where across the drawn picture the turned camera's centre lands");
        expectNear(centre.y / centre.w, seen.y / seen.w, 1e-5, "where up the drawn picture the turned camera's centre lands");
        expectNear(std::abs(centre.x / centre.w), focalX * std::tan(yaw), 1e-5, "how far a yaw moves the turned camera's centre");
        expectNear(centre.y / centre.w, 0.0, 1e-5, "how far a yaw moves the turned camera's centre up or down");

        expectIdentity(renderedToTarget * targetToRendered, 1e-5, "the second matrix times the first");
      }
    }

    // The runtime reads the buffer as it is, so a turn that is not finite or has no inverse is written as none.
    const WorldAxes axes = worldAxes(true);
    const Matrix4d worldToView = inverse(viewToWorldAt(0.7, 0.0, position, axes, true));
    Matrix4d brokenWorldToView = worldToView;
    brokenWorldToView[3][0] = std::numeric_limits<double>::quiet_NaN();
    writeTurnMatrices(makeCameraData(worldToView, brokenWorldToView, viewToClipWith(focalX, focalY, true)), matrices);
    expectNoTurn(matrices, "a turn to a camera that is not finite");

    writeTurnMatrices(makeCameraData(worldToView, worldToView, Matrix4d(0.0)), matrices);
    expectNoTurn(matrices, "a turn through a projection without an inverse");
  }

  void testAxisMeasure() {
    std::cout << "  testAxisMeasure" << std::endl;

    AxisModel axis;

    // The eighth agreeing frame makes the measure, and that frame was not foretold.
    for (uint32_t frame = 0; frame + 1 < kMinWindowFrames; frame++) {
      const Prediction prediction = measureAxis(axis, 20.0, 20.0 * kRatio, false);
      expect(prediction.made && !prediction.held && prediction.turn == 0.0, "an axis with no measure foretold a turn");
    }
    expect(!axis.known && axis.trust == 0, "seven frames made a measure");

    Prediction prediction = measureAxis(axis, 20.0, 20.0 * kRatio, false);
    expect(axis.known, "eight agreeing frames made no measure");
    expectNear(axis.perCount, kRatio, 1e-15, "the measure");
    expect(!prediction.held && axis.trust == 0, "the frame that made the measure counted as foretold");
    expect(trustedPerCount(axis) == 0.0, "a measure without trust turns the frame");

    // Each frame the measure foretells adds one to its trust, up to the maximum.
    for (int frame = 0; frame < kTrustMax + 5; frame++) {
      prediction = measureAxis(axis, 30.0, 30.0 * kRatio, false);
      expect(prediction.held, "a frame that followed the measure was not foretold");
      expectNear(prediction.turn, 30.0 * kRatio, 1e-15, "the foretold turn");
      expect(axis.trust == std::min(frame + 1, kTrustMax), "the trust after a foretold frame");
      expect((trustedPerCount(axis) != 0.0) == (frame + 1 >= kTrustOn), "the trust at which the measure turns the frame");
    }

    // A frame under two counts tests nothing, whatever the camera did.
    prediction = measureAxis(axis, 1.0, 0.5, false);
    expect(prediction.made && !prediction.held && axis.trust == kTrustMax, "a frame of one count changed the trust");

    // A frame of two to five counts tests the measure without adding to it.
    const uint32_t windowNext = axis.windowNext;
    prediction = measureAxis(axis, 4.0, 4.0 * kRatio, false);
    expect(prediction.held && axis.trust == kTrustMax && axis.windowNext == windowNext, "a frame of four counts that followed the measure");

    // A miss takes away the cut, and the trust stops at zero.
    prediction = measureAxis(axis, 4.0, 0.01, false);
    expect(!prediction.held && axis.trust == kTrustMax - kTrustCut, "the trust after a miss");
    expect(axis.windowNext == windowNext, "a frame of four counts added to the measure");
    for (int frame = 0; frame < 6; frame++) {
      measureAxis(axis, 4.0, 0.01, false);
    }
    expect(axis.trust == 0, "the trust fell below zero or stayed above it");

    // The allowance is a quarter of the predicted turn plus the floor.
    expect(predictionHolds(0.024, 0.024 + 0.25 * 0.024 + kMissFloorRadians - 1e-9), "a miss just inside the allowance");
    expect(!predictionHolds(0.024, 0.024 + 0.25 * 0.024 + kMissFloorRadians + 1e-9), "a miss just outside the allowance");
    expect(predictionHolds(0.0, kMissFloorRadians - 1e-9) && !predictionHolds(0.0, -kMissFloorRadians - 1e-9), "the floor of the allowance");

    // A mouse that moves while the camera stays put misses, and tells nothing about the ratio.
    axis.trust = kTrustMax;
    prediction = measureAxis(axis, 20.0, 0.0, false);
    expect(!prediction.held && axis.trust == kTrustMax - kTrustCut && axis.windowNext == windowNext, "a camera that stayed put under a moving mouse");
  }

  void testAxisMeasureAgreement() {
    std::cout << "  testAxisMeasureAgreement" << std::endl;

    // Frames that disagree make no measure.
    AxisModel scattered;
    for (uint32_t frame = 0; frame < kWindowFrames * 2; frame++) {
      measureAxis(scattered, 20.0, 20.0 * kRatio * double(frame % 8 + 1), false);
    }
    expect(!scattered.known, "scattered ratios made a measure");

    // Six frames of ten agreeing is enough, and five is not.
    AxisModel split;
    for (uint32_t frame = 0; frame < 4; frame++) {
      measureAxis(split, 20.0, 20.0 * kRatio * 3.0, false);
    }
    for (uint32_t frame = 0; frame < 5; frame++) {
      measureAxis(split, 20.0, 20.0 * kRatio, false);
    }
    expect(!split.known, "five agreeing frames of nine made a measure");
    measureAxis(split, 20.0, 20.0 * kRatio, false);
    expect(split.known, "six agreeing frames of ten made no measure");
    expectNear(split.perCount, kRatio, 1e-15, "the measure most frames agree on");

    // Ratios a tenth apart agree with their median, and ratios a fifth apart do not.
    AxisModel close;
    AxisModel apart;
    for (uint32_t frame = 0; frame < 10; frame++) {
      measureAxis(close, 20.0, 20.0 * kRatio * (frame % 2 == 0 ? 1.0 : 1.1), false);
      measureAxis(apart, 20.0, 20.0 * kRatio * (frame % 2 == 0 ? 1.0 : 1.2), false);
    }
    expect(close.known, "ratios a tenth apart made no measure");
    expect(!apart.known, "ratios a fifth apart made a measure");

    // A new ratio costs the old measure its trust within four frames.
    AxisModel changed;
    for (uint32_t frame = 0; frame < 40; frame++) {
      measureAxis(changed, 20.0, 20.0 * kRatio, false);
    }
    expect(changed.known && changed.trust == kTrustMax, "the first ratio was not learned");
    for (uint32_t frame = 0; frame < 4; frame++) {
      measureAxis(changed, 20.0, 20.0 * kRatio * 0.4, false);
    }
    expectNear(changed.perCount, kRatio, 1e-15, "the measure four frames after the ratio changed");
    expect(changed.trust == 0, "the old measure kept its trust");

    // The new ratio replaces the measure within one window of frames, and then earns its own trust.
    for (uint32_t frame = 4; frame < kWindowFrames; frame++) {
      measureAxis(changed, 20.0, 20.0 * kRatio * 0.4, false);
    }
    expectNear(changed.perCount, kRatio * 0.4, 1e-15, "the measure after the ratio changed");
    expect(changed.trust < kTrustOn, "the new measure was trusted before it had held for eight frames");
    for (int frame = 0; frame < kTrustMax; frame++) {
      measureAxis(changed, 20.0, 20.0 * kRatio * 0.4, false);
    }
    expect(changed.trust == kTrustMax, "the new measure did not earn its trust");
  }

  // A camera that did not move at all did not follow the mouse, however small the turn the mouse asked for.
  void testStillCamera() {
    std::cout << "  testStillCamera" << std::endl;

    AxisModel axis;
    axis.known = true;
    axis.perCount = kRatio;
    axis.trust = kTrustMax;

    // Three counts ask for a turn the allowance's floor would pass.
    Prediction prediction = measureAxis(axis, 3.0, 0.0, false);
    expect(prediction.held && axis.trust == kTrustMax, "a small turn inside the floor missed");
    prediction = measureAxis(axis, 3.0, 0.0, true);
    expect(!prediction.held && axis.trust == kTrustMax - kTrustCut, "a still camera was taken to follow the mouse");

    // A turn under the still camera's limit is too small to tell.
    AxisModel slow;
    slow.known = true;
    slow.perCount = 0.0003;
    slow.trust = kTrustOn;
    prediction = measureAxis(slow, 3.0, 0.0, true);
    expect(std::abs(prediction.turn) < kStillMissRadians && prediction.held && slow.trust == kTrustOn + 1, "a turn too small to tell missed");

    // The model takes a camera for still only when neither heading nor pitch changed.
    ModelDriver still;
    ModelDriver moving;
    for (uint32_t frame = 0; frame < 40; frame++) {
      still.follow(20.0, 10.0, kRatio);
      moving.follow(20.0, 10.0, kRatio);
    }
    expect(still.yaw(kLevelYaw).trust == kTrustMax && still.tilt().trust == kTrustMax, "the model was not trained");

    for (uint32_t frame = 0; frame < 4; frame++) {
      still.turnBy(0.0, 0.0, sameCounts(3.0, 3.0));
      moving.turnBy(1e-9, 0.0, sameCounts(3.0, 3.0));
    }
    expect(still.yaw(kLevelYaw).trust == 0 && still.tilt().trust == 0, "a still camera kept the model's trust");
    expect(moving.yaw(kLevelYaw).trust == kTrustMax && moving.tilt().trust == kTrustMax, "a camera that moved a little lost the model's trust");
    expect(still.model.turnPerCount(0.0, still.steepPitch).heading == 0.0, "the model turns frames by the mouse over a still camera");
  }

  // The yaw has a measure for each side of the steep pitch, taken by the pitch of the earlier frame of each pair.
  void testSteepPitchSides() {
    std::cout << "  testSteepPitchSides" << std::endl;

    ModelDriver driver;
    expect(!driver.model.hasMeasure(), "a new model has a measure");
    driver.turnBy(0.0, 0.0, sameCounts(20.0, 0.0));
    expect(!driver.model.hasMeasure() && driver.yaw(kLevelYaw).windowCount == 0, "the first frame was measured");

    // Level frames teach the level side, and the steep side starts from its measure without its trust.
    driver.pitchTo(10.0 * kDegrees);
    for (uint32_t frame = 0; frame < 40; frame++) {
      driver.follow(20.0, 0.0, kRatio);
    }
    expect(driver.model.hasMeasure(), "the model has no measure after level frames");
    expect(driver.yaw(kLevelYaw).known && driver.yaw(kLevelYaw).trust == kTrustMax, "the level side was not learned");
    expectNear(driver.yaw(kLevelYaw).perCount, kRatio, 1e-12, "the level side's measure");
    expect(driver.yaw(kSteepYaw).known && driver.yaw(kSteepYaw).trust == 0 && driver.yaw(kSteepYaw).windowCount == 0,
           "the steep side did not start from the level side's measure alone");
    expectNear(driver.yaw(kSteepYaw).perCount, kRatio, 1e-12, "the steep side's first measure");
    expectNear(driver.model.turnPerCount(10.0 * kDegrees, driver.steepPitch).heading, kRatio, 1e-12, "the turn at a level pitch");
    expect(driver.model.turnPerCount(70.0 * kDegrees, driver.steepPitch).heading == 0.0, "an untrusted steep side turns the frame");
    expect(driver.model.turnPerCount(63.0 * kDegrees, driver.steepPitch).heading == 0.0,
           "the frame is turned at the steep pitch while one side lacks trust");

    // Steep frames teach the steep side its own measure, and leave the level side alone.
    driver.pitchTo(70.0 * kDegrees);
    for (uint32_t frame = 0; frame < 40; frame++) {
      driver.follow(20.0, 0.0, kRatio * 0.4);
    }
    expect(driver.yaw(kSteepYaw).trust == kTrustMax, "the steep side did not earn its trust");
    expectNear(driver.yaw(kSteepYaw).perCount, kRatio * 0.4, 1e-12, "the steep side's measure");
    expect(driver.yaw(kLevelYaw).trust == kTrustMax, "steep frames changed the level side's trust");
    expectNear(driver.yaw(kLevelYaw).perCount, kRatio, 1e-12, "steep frames changed the level side's measure");

    // The side follows the frame's pitch, up or down, and the smaller measure holds within the guard around the steep pitch.
    const struct {
      double pitchDegrees;
      double expected;
    } turns[] = {
      { 10.0, kRatio }, { -10.0, kRatio }, { 61.0, kRatio }, { -61.0, kRatio },
      { 62.0, kRatio * 0.4 }, { 63.0, kRatio * 0.4 }, { 64.4, kRatio * 0.4 }, { -62.0, kRatio * 0.4 },
      { 65.0, kRatio * 0.4 }, { 80.0, kRatio * 0.4 }, { -80.0, kRatio * 0.4 }, { 89.9, kRatio * 0.4 },
    };
    for (const auto& turn : turns) {
      expectNear(driver.model.turnPerCount(turn.pitchDegrees * kDegrees, driver.steepPitch).heading, turn.expected, 1e-12,
                 "the turn at " + std::to_string(turn.pitchDegrees) + " degrees of pitch");
    }

    // Without a steep pitch, the level side turns every frame.
    expectNear(driver.model.turnPerCount(80.0 * kDegrees, 0.0).heading, kRatio, 1e-12, "the turn without a steep pitch");

    // A frame within the guard neither tests nor teaches either side.
    driver.pitchTo(62.5 * kDegrees);
    const AxisModel levelBefore = driver.yaw(kLevelYaw);
    const AxisModel steepBefore = driver.yaw(kSteepYaw);
    for (uint32_t frame = 0; frame < 5; frame++) {
      driver.turnBy(0.2, 0.0, sameCounts(20.0, 0.0));
    }
    expect(driver.yaw(kLevelYaw).trust == levelBefore.trust && driver.yaw(kLevelYaw).windowNext == levelBefore.windowNext,
           "a frame near the steep pitch changed the level side");
    expect(driver.yaw(kSteepYaw).trust == steepBefore.trust && driver.yaw(kSteepYaw).windowNext == steepBefore.windowNext,
           "a frame near the steep pitch changed the steep side");

    // The earlier frame's pitch picks the side, because the game scales a tick's yaw by the pitch from before the tick.
    driver.pitchTo(50.0 * kDegrees);
    driver.turnBy(20.0 * kRatio, 20.0 * kDegrees, sameCounts(20.0, 0.0));
    expect(driver.yaw(kLevelYaw).windowNext == (levelBefore.windowNext + 1) % kWindowFrames &&
           driver.yaw(kSteepYaw).windowNext == steepBefore.windowNext, "a frame drawn from a level pitch did not go to the level side");
    driver.turnBy(20.0 * kRatio * 0.4, -20.0 * kDegrees, sameCounts(20.0, 0.0));
    expect(driver.yaw(kLevelYaw).windowNext == (levelBefore.windowNext + 1) % kWindowFrames &&
           driver.yaw(kSteepYaw).windowNext == (steepBefore.windowNext + 1) % kWindowFrames,
           "a frame drawn from a steep pitch did not go to the steep side");
    expect(driver.yaw(kLevelYaw).trust == kTrustMax && driver.yaw(kSteepYaw).trust == kTrustMax, "a frame went to the wrong side");

    // Without a steep pitch, steep frames go to the level side and the steep side stays empty.
    ModelDriver single;
    single.steepPitch = 0.0;
    single.turnBy(0.0, 0.0, sameCounts(0.0, 0.0));
    single.pitchTo(70.0 * kDegrees);
    for (uint32_t frame = 0; frame < 40; frame++) {
      single.follow(20.0, 0.0, kRatio);
    }
    expect(single.yaw(kLevelYaw).trust == kTrustMax && !single.yaw(kSteepYaw).known, "a model with one measure used the steep side");
    expectNear(single.model.turnPerCount(70.0 * kDegrees, 0.0).heading, kRatio, 1e-12, "the turn of a model with one measure");
  }

  // Past 60 degrees of pitch the model reads the heading from the camera's right axis, and below from the view direction.
  void testHeadingSource() {
    std::cout << "  testHeadingSource" << std::endl;

    const double steepPitch = 63.0 * kDegrees;

    // Returns the model's yaw measure after frames whose trusted heading follows the mouse and whose other heading is noise.
    const auto learn = [&](double pitch, bool noiseInViewDirection, uint32_t side) {
      MouseModel model;
      double heading = 0.3;
      for (uint32_t frame = 0; frame < 40; frame++) {
        heading += 20.0 * kRatio;
        CameraAngles angles = anglesAt(heading, pitch);
        const double noise = wrappedAngle(double(frame) * 2.399963);
        (noiseInViewDirection ? angles.heading : angles.rightHeading) = noise;
        model.update(angles, sameCounts(20.0, 0.0), false, steepPitch);
      }
      return model.readModel(kLatestRead).yaw[side];
    };

    const AxisModel steep = learn(75.0 * kDegrees, true, kSteepYaw);
    expect(steep.known && steep.trust == kTrustMax, "the steep side was not learned from the right axis");
    expectNear(steep.perCount, kRatio, 1e-12, "the steep side's measure from the right axis");

    const AxisModel level = learn(30.0 * kDegrees, false, kLevelYaw);
    expect(level.known && level.trust == kTrustMax, "the level side was not learned from the view direction");
    expectNear(level.perCount, kRatio, 1e-12, "the level side's measure from the view direction");

    // The right axis also carries the heading between 60 degrees and the steep pitch.
    const AxisModel between = learn(61.0 * kDegrees, true, kLevelYaw);
    expect(between.known && between.trust == kTrustMax, "the level side was not learned from the right axis past 60 degrees");

    // The other way round, neither is learned.
    expect(!learn(75.0 * kDegrees, false, kSteepYaw).known, "the steep side was learned from the view direction");
    expect(!learn(30.0 * kDegrees, true, kLevelYaw).known, "the level side was learned from the right axis");
  }

  // Within a degree of straight up and down the game holds the pitch, so the pitch is neither tested nor warped there.
  void testNearVertical() {
    std::cout << "  testNearVertical" << std::endl;

    ModelDriver driver;
    driver.turnBy(0.0, 0.0, sameCounts(0.0, 0.0));
    for (uint32_t frame = 0; frame < 40; frame++) {
      driver.follow(0.0, 10.0, kRatio);
      driver.follow(0.0, -10.0, kRatio);
    }
    expect(driver.tilt().trust == kTrustMax, "the pitch was not learned");
    const double pitchRatio = driver.tilt().perCount;
    expectNear(pitchRatio, kPitchRatio, 1e-12, "the pitch's measure");

    // The camera stays at the game's limit while the mouse pushes against it.
    driver.pitchTo(89.5 * kDegrees);
    for (uint32_t frame = 0; frame < 10; frame++) {
      driver.turnBy(0.0, 0.0, sameCounts(0.0, -20.0));
    }
    expect(driver.tilt().trust == kTrustMax, "the pitch was tested at the game's limit");
    expect(driver.model.turnPerCount(89.5 * kDegrees, driver.steepPitch).pitch == 0.0, "the pitch is warped at the game's limit");
    expect(driver.model.turnPerCount(-89.5 * kDegrees, driver.steepPitch).pitch == 0.0, "the pitch is warped at the game's lower limit");
    expectNear(driver.model.turnPerCount(88.0 * kDegrees, driver.steepPitch).pitch, pitchRatio, 1e-15, "the pitch's turn below the limit");

    // A frame that leaves or enters that last degree is not tested either.
    driver.turnBy(0.0, -1.0 * kDegrees, sameCounts(0.0, 400.0));
    driver.turnBy(0.0, 1.0 * kDegrees, sameCounts(0.0, 400.0));
    expect(driver.tilt().trust == kTrustMax, "the pitch was tested on the way into the last degree");

    // The yaw is still measured there, from the right axis.
    for (uint32_t frame = 0; frame < 40; frame++) {
      driver.turnBy(20.0 * kRatio * 0.4, 0.0, sameCounts(20.0, 0.0));
    }
    expect(driver.yaw(kSteepYaw).trust == kTrustMax, "the yaw was not learned at the game's limit");
    expectNear(driver.model.turnPerCount(89.5 * kDegrees, driver.steepPitch).heading, kRatio * 0.4, 1e-12, "the yaw's turn at the limit");

    // Below the last degree, a pitch that does not follow the mouse loses its trust.
    driver.pitchTo(80.0 * kDegrees);
    for (uint32_t frame = 0; frame < 4; frame++) {
      driver.turnBy(1e-9, 0.0, sameCounts(0.0, -20.0));
    }
    expect(driver.tilt().trust == 0, "a held pitch kept its trust below the last degree");
  }

  // Cuts and turns too large for the mouse are left out, and a read model without counts sits the frame out.
  void testFramesLeftOut() {
    std::cout << "  testFramesLeftOut" << std::endl;

    ModelDriver driver;
    driver.turnBy(0.0, 0.0, sameCounts(0.0, 0.0));
    for (uint32_t frame = 0; frame < 40; frame++) {
      driver.follow(20.0, 0.0, kRatio);
    }
    uint32_t windowNext = driver.yaw(kLevelYaw).windowNext;

    // A cut is not measured, however small its turn, and the next frame is measured against it.
    driver.turnBy(0.2, 0.0, sameCounts(20.0, 0.0), true);
    expect(driver.yaw(kLevelYaw).trust == kTrustMax && driver.yaw(kLevelYaw).windowNext == windowNext, "a cut was measured");
    driver.follow(20.0, 0.0, kRatio);
    windowNext = (windowNext + 1) % kWindowFrames;
    expect(driver.yaw(kLevelYaw).trust == kTrustMax && driver.yaw(kLevelYaw).windowNext == windowNext, "the frame after a cut was not measured against it");

    // A turn of more than 30 degrees is taken for a cut on either axis.
    driver.turnBy(31.0 * kDegrees, 0.0, sameCounts(20.0, 0.0));
    driver.turnBy(0.0, 31.0 * kDegrees, sameCounts(20.0, 20.0));
    driver.turnBy(0.0, -31.0 * kDegrees, sameCounts(20.0, 20.0));
    expect(driver.yaw(kLevelYaw).trust == kTrustMax && driver.yaw(kLevelYaw).windowNext == windowNext, "a turn too large for the mouse was measured");

    // The heading wraps, so a turn across it is measured as the small turn it is.
    driver.heading = kPi - 10.0 * kRatio;
    driver.model.update(anglesAt(driver.heading, driver.pitch), sameCounts(0.0, 0.0), true, driver.steepPitch);
    driver.follow(20.0, 0.0, kRatio);
    windowNext = (windowNext + 1) % kWindowFrames;
    expect(driver.yaw(kLevelYaw).trust == kTrustMax && driver.yaw(kLevelYaw).windowNext == windowNext, "a turn across the heading's wrap was not measured");

    // A read model without counts for the frame is left as it was.
    const uint32_t previousWindowNext = driver.yaw(kLevelYaw, kPreviousRead).windowNext;
    driver.turnBy(20.0 * kRatio, 0.0, latestCounts(20.0, 0.0));
    windowNext = (windowNext + 1) % kWindowFrames;
    expect(driver.yaw(kLevelYaw).windowNext == windowNext, "the read model with counts was not measured");
    expect(driver.yaw(kLevelYaw, kPreviousRead).windowNext == previousWindowNext, "the read model without counts was measured");
  }

  // Returns a driver whose two read models both know the ratio on both axes, with no votes cast.
  ModelDriver trainedOnBothReads() {
    ModelDriver driver;
    driver.turnBy(0.0, 0.0, sameCounts(0.0, 0.0));
    for (uint32_t frame = 0; frame < 20; frame++) {
      driver.follow(20.0, 10.0, kRatio);
      driver.follow(20.0, -10.0, kRatio);
    }
    expect(driver.model.readVotes() == 0 && driver.model.readChoice() == kLatestRead, "frames both reads foretell cast votes");
    return driver;
  }

  // A frame votes for the read model that foretold it when the other did not.
  // The previous read is used once it leads by every vote, and dropped once it no longer leads.
  void testReadVotes() {
    std::cout << "  testReadVotes" << std::endl;

    ModelDriver driver = trainedOnBothReads();

    // Feeds frames in which the camera followed one read's 40 counts, while the other read's counts were far off.
    // The other read's counts keep changing, so its model cannot settle on a ratio of its own for them.
    const double otherCounts[] = { 10.0, 90.0, 14.0, 70.0 };
    uint32_t fedFrames = 0;
    const auto feed = [&](uint32_t frames, uint32_t followedRead) {
      for (uint32_t frame = 0; frame < frames; frame++) {
        const double other = otherCounts[fedFrames++ % 4];
        driver.turnBy(40.0 * kRatio, 0.0, followedRead == kLatestRead ? splitCounts(40.0, other) : splitCounts(other, 40.0));
      }
    };

    feed(1, kLatestRead);
    expect(driver.model.readVotes() == -1, "a frame the latest read foretold did not vote for it");
    feed(25, kLatestRead);
    expect(driver.model.readVotes() == -kReadVotesMax && driver.model.readChoice() == kLatestRead, "the votes for the latest read");

    // The previous read's model lost its trust over those frames, and cannot claim a frame until it has earned it back.
    expect(driver.yaw(kLevelYaw, kPreviousRead).trust == 0, "the previous read's model kept its trust over frames it missed");
    feed(uint32_t(kTrustOn), kPreviousRead);
    expect(driver.model.readVotes() == -kReadVotesMax, "a read model without trust claimed a frame");

    feed(uint32_t(kReadVotesMax), kPreviousRead);
    expect(driver.model.readVotes() == 0 && driver.model.readChoice() == kLatestRead, "the previous read was used without a lead");
    feed(uint32_t(kReadVotesMax) - 1, kPreviousRead);
    expect(driver.model.readVotes() == kReadVotesMax - 1 && driver.model.readChoice() == kLatestRead, "the previous read was used one vote early");
    feed(1, kPreviousRead);
    expect(driver.model.readVotes() == kReadVotesMax && driver.model.readChoice() == kPreviousRead, "the previous read was not used with every vote");
    feed(5, kPreviousRead);
    expect(driver.model.readVotes() == kReadVotesMax, "the votes passed their maximum");

    // The turn now comes from the previous read's model, which holds the same ratio.
    expect(driver.yaw(kLevelYaw, kPreviousRead).trust == kTrustMax, "the previous read's model lacks trust after the frames it foretold");
    expectNear(driver.model.turnPerCount(0.0, driver.steepPitch).heading, kRatio, 1e-12, "the turn from the previous read's model");

    // The latest read's model has to earn its trust back in turn.
    feed(uint32_t(kTrustOn), kLatestRead);
    expect(driver.model.readVotes() == kReadVotesMax && driver.model.readChoice() == kPreviousRead, "the latest read's model claimed a frame without trust");
    feed(uint32_t(kReadVotesMax) - 1, kLatestRead);
    expect(driver.model.readVotes() == 1 && driver.model.readChoice() == kPreviousRead, "the previous read was dropped while it still led");
    feed(1, kLatestRead);
    expect(driver.model.readVotes() == 0 && driver.model.readChoice() == kLatestRead, "the previous read was kept without a lead");
  }

  void testFramesWithoutVote() {
    std::cout << "  testFramesWithoutVote" << std::endl;

    // A camera that hardly turned is foretold by whichever read has no counts, whether or not it follows the mouse.
    ModelDriver driver = trainedOnBothReads();
    driver.turnBy(0.003, 0.0, splitCounts(0.0, 40.0));
    expect(driver.model.readVotes() == 0, "a frame in which the camera hardly turned cast a vote");
    driver.turnBy(0.003, 0.0, splitCounts(40.0, 0.0));
    expect(driver.model.readVotes() == 0, "a frame in which the camera hardly turned cast a vote for the previous read");
    driver.turnBy(0.0, 0.0, splitCounts(0.0, 40.0));
    expect(driver.model.readVotes() == 0, "a still camera cast a vote");

    // The same frame with a real turn does vote.
    driver.turnBy(40.0 * kRatio, 0.0, splitCounts(40.0, 0.0));
    expect(driver.model.readVotes() == -1, "a frame that only the latest read foretold cast no vote");

    // Predictions closer together than the least turn that votes do not tell the reads apart.
    driver = trainedOnBothReads();
    driver.turnBy(25.0 * kRatio, 0.0, splitCounts(25.0, 13.0));
    expect(driver.model.readVotes() == 0, "two predictions that were close together cast a vote");

    // Both reads foretelling the frame, or neither, says nothing.
    driver = trainedOnBothReads();
    driver.turnBy(40.0 * kRatio, 0.0, splitCounts(40.0, 44.0));
    expect(driver.model.readVotes() == 0, "a frame both reads foretold cast a vote");
    driver.turnBy(0.1, 0.0, splitCounts(20.0, 60.0));
    expect(driver.model.readVotes() == 0, "a frame neither read foretold cast a vote");

    // A read without counts for the frame cannot be compared.
    driver = trainedOnBothReads();
    driver.turnBy(40.0 * kRatio, 0.0, latestCounts(40.0, 0.0));
    expect(driver.model.readVotes() == 0, "a frame with one read's counts cast a vote");

    // The pitch votes as the yaw does.
    driver = trainedOnBothReads();
    driver.turnBy(0.0, 40.0 * kPitchRatio, splitCounts(0.0, 0.0, 40.0, 5.0));
    expect(driver.model.readVotes() == -1, "a pitch turn only the latest read foretold cast no vote");
    driver.turnBy(0.0, 40.0 * kPitchRatio, splitCounts(0.0, 0.0, 5.0, 40.0));
    driver.turnBy(0.0, -40.0 * kPitchRatio, splitCounts(0.0, 0.0, -5.0, -40.0));
    expect(driver.model.readVotes() == 1, "a pitch turn only the previous read foretold cast no vote");

    // A frame near the steep pitch has no yaw to vote with.
    driver = trainedOnBothReads();
    driver.pitchTo(62.5 * kDegrees);
    driver.turnBy(40.0 * kRatio, 0.0, splitCounts(40.0, 0.0));
    expect(driver.model.readVotes() == 0, "a frame near the steep pitch voted with its yaw");
  }

  // documentation/FrameWarp.md, "Following the mouse", gives these numbers, so a change to one needs the document changed with it.
  void testDocumentedNumbers() {
    std::cout << "  testDocumentedNumbers" << std::endl;

    const auto expectDocumented = [](bool matches, const std::string& numbers) {
      expect(matches, "documentation/FrameWarp.md gives other numbers for " + numbers);
    };

    expectDocumented(kRightAxisPitchRadians == 60.0 * kDegrees, "the pitch from which the right axis gives the heading");
    expectDocumented(kWindowFrames == 15 && kMinWindowFrames == 8, "the frames a measure's window holds and needs");
    expectDocumented(kMinMeasureCounts == 6.0 && kMinMeasureRadians == 1e-4, "the least counts and turn that add to a measure");
    expectDocumented(kAgreeShare == 0.15 && kMinAgreePercent == 60, "the agreement a measure needs");
    expectDocumented(kSteepGuardRadians == 1.5 * kDegrees, "the guard around the steep pitch");
    expectDocumented(kMinTrustCounts == 2.0, "the least counts that test a measure");
    expectDocumented(kMissShare == 0.25 && kMissFloorRadians == 0.004, "the miss allowance");
    expectDocumented(kTrustMax == 24 && kTrustOn == 8 && kTrustCut == 6, "the trust a measure can hold, needs and loses");
    expectDocumented(kStillMissRadians == 0.001, "the least turn a still camera misses");
    expectDocumented(kMaxPitchRadians == 89.0 * kDegrees, "the pitch's stop");
    expectDocumented(kVoteMinRadians == 0.012 && kReadVotesMax == 16, "the least turn that votes and the lead the previous read needs");
    expectDocumented(kMaxFrameTurnRadians == 30.0 * kDegrees, "the largest turn between two frames");
    expectDocumented(kSpeedWindowMs == 4.0 && kSpeedWindowCounts == 24.0 && kSpeedWindowMaxMs == 48.0,
                     "the reports that tell the hand's speed");
    expectDocumented(kMinRestMs == 4.0 && kRestGaps == 4.0 && kMaxLineOffsetCounts == 1.0 && kStopIntervals == 2.0,
                     "the gap of a resting hand, the line's hold on the newest report and the intervals a stopping hand takes");
  }

  // The rest of the tests run the model against a simulation of Mirror's Edge.
  // The game turns the camera as TdPlayerInput.PlayerInput and TdPlayerController.UpdateRotation do, in whole rotator units.
  // The camera reaches the model as the runtime captures it, through UE3's trig table and a single-precision view projection.

  constexpr double kFramesPerSecond = 62.0;
  constexpr double kRadiansPerUnit = 2.0 * kPi / 65536.0;
  // This is MouseSensitivity times FOVScale in the install the model was tuned on, in rotator units a count.
  constexpr double kUnitsPerCount = 8.67 * 0.9999;

  // Generates the same numbers on every platform, which the standard library's distributions do not promise.
  class Random {
  public:
    explicit Random(uint64_t seed)
      : m_state(seed * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull) { }

    // Returns a number from 0 up to but not including 1.
    double uniform() {
      m_state += 0x9E3779B97F4A7C15ull;
      uint64_t bits = m_state;
      bits = (bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9ull;
      bits = (bits ^ (bits >> 27)) * 0x94D049BB133111EBull;
      bits ^= bits >> 31;
      return double(bits >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double low, double high) {
      return low + (high - low) * uniform();
    }

    double normal() {
      const double radius = std::sqrt(-2.0 * std::log(std::max(uniform(), 1e-300)));
      return radius * std::cos(2.0 * kPi * uniform());
    }

  private:
    uint64_t m_state;
  };

  // Returns UE3's GMath.SinTab for an angle in rotator units, which holds 16384 angles a turn.
  float tableSin(int angle) {
    const int index = int(uint32_t(angle) >> 2) & 16383;
    return float(std::sin(double(index) * (2.0 * kPi / 16384.0)));
  }

  // Writes the sine and cosine of a rotator axis as FInverseRotationMatrix takes them, from the table at the negated angle.
  void inverseRotationTrig(int angle, float& sine, float& cosine) {
    sine = -tableSin(-angle);
    cosine = tableSin(-angle + 16384);
  }

  // Returns UE3's player projection, FPerspectiveMatrix(FOV, Width, Height, MinZ), in the column-vector form the camera extraction produces.
  Matrix4 ue3Projection(double fovXDegrees, float aspectRatio, float nearPlane) {
    constexpr float kZPrecision = 0.001f;
    const float scaleX = float(1.0 / std::tan(fovXDegrees * kPi / 360.0));

    Matrix4 projection;
    projection[0] = Vector4(scaleX, 0.0f, 0.0f, 0.0f);
    projection[1] = Vector4(0.0f, scaleX * aspectRatio, 0.0f, 0.0f);
    projection[2] = Vector4(0.0f, 0.0f, 1.0f - kZPrecision, 1.0f);
    projection[3] = Vector4(0.0f, 0.0f, -nearPlane * (1.0f - kZPrecision), 0.0f);
    return projection;
  }

  // Returns the camera the runtime ends up with for a view rotation in rotator units.
  // The game uploads the view projection and the camera's position in single precision.
  // The D3D9 layer's UE3 camera extraction rebuilds the view axes from points it unprojects through that matrix.
  Matrix4d capturedViewToWorld(int pitchUnits, int yawUnits, const Vector3d& position) {
    float sinPitch;
    float cosPitch;
    float sinYaw;
    float cosYaw;
    inverseRotationTrig(pitchUnits, sinPitch, cosPitch);
    inverseRotationTrig(yawUnits, sinYaw, cosYaw);

    const Vector3 forward(cosPitch * cosYaw, cosPitch * sinYaw, sinPitch);
    const Vector3 right(-sinYaw, cosYaw, 0.0f);
    const Vector3 up(-(sinPitch * cosYaw), -(sinPitch * sinYaw), cosPitch);
    const Vector3 cameraPosition(float(position.x), float(position.y), float(position.z));

    Matrix4 worldToView;
    worldToView[0] = Vector4(right.x, up.x, forward.x, 0.0f);
    worldToView[1] = Vector4(right.y, up.y, forward.y, 0.0f);
    worldToView[2] = Vector4(right.z, up.z, forward.z, 0.0f);
    worldToView[3] = Vector4(-dot(right, cameraPosition), -dot(up, cameraPosition), -dot(forward, cameraPosition), 1.0f);

    static const Matrix4 kProjection = ue3Projection(90.0, 16.0f / 9.0f, 10.0f);
    const Matrix4 projectionToWorld = inverse(kProjection * worldToView);

    const auto unproject = [&](float x, float y) {
      const Vector4 world = projectionToWorld * Vector4(x, y, 0.5f, 1.0f);
      return Vector3(world.x, world.y, world.z) * (1.0f / world.w);
    };
    const Vector3 worldCenter = unproject(0.0f, 0.0f);
    const Vector3 worldAbove = unproject(0.0f, 1.0f);

    const Vector3 rebuiltForward = normalize(worldCenter - cameraPosition);
    const Vector3 rebuiltRight = normalize(cross(normalize(worldAbove - worldCenter), rebuiltForward));
    const Vector3 rebuiltUp = normalize(cross(rebuiltForward, rebuiltRight));

    Matrix4 viewToWorld;
    viewToWorld[0] = Vector4(rebuiltRight.x, rebuiltRight.y, rebuiltRight.z, 0.0f);
    viewToWorld[1] = Vector4(rebuiltUp.x, rebuiltUp.y, rebuiltUp.z, 0.0f);
    viewToWorld[2] = Vector4(rebuiltForward.x, rebuiltForward.y, rebuiltForward.z, 0.0f);
    viewToWorld[3] = Vector4(cameraPosition.x, cameraPosition.y, cameraPosition.z, 1.0f);

    // RtCamera keeps the double-precision inverse of the single-precision world to view matrix it is given.
    return inverse(Matrix4d(inverseAffine(viewToWorld)));
  }

  // Returns UpdateRotation's RotSpeedMod for the controller's pitch, in rotator units.
  // The Uniform Sensitivity patch of Mirror's Edge Tweaks changes the divisor to 66536, which keeps the scale at 1.
  float rotSpeedMod(int pitchUnits, bool uniformSensitivity) {
    const float divisor = uniformSensitivity ? 66536.0f : 16384.0f;
    return std::max(0.4f, 1.0f - float(std::min(1, int(std::abs(float(pitchUnits)) / divisor + 0.3f))));
  }

  // Returns the pitch as PlayerController.LimitViewRotation leaves it, with the pawn's default ViewPitchMin and ViewPitchMax.
  int limitViewPitch(int pitchUnits) {
    constexpr int kViewPitchMax = 16383;
    constexpr int kViewPitchMin = -16384;

    int pitch = pitchUnits & 65535;
    if (pitch > kViewPitchMax && pitch < 65535 + kViewPitchMin) {
      pitch = pitch < 32768 ? kViewPitchMax : 65535 + kViewPitchMin;
    }
    return pitch < 32768 ? pitch : pitch - 65536;
  }

  enum class Mode {
    // The player's mouse turns the camera.
    Play,
    // The game does not tick, and the camera stays exactly where it is.
    Paused,
    // The game turns the camera itself and ignores the mouse, as a cutscene does.
    Steered,
    // The game moves the camera slowly by itself and ignores the mouse, as a menu's backdrop does.
    Drifting,
  };

  // Holds what the player and the game do at one moment of a run.
  struct Step {
    // Holds the pitch the player steers toward, in degrees.
    double targetPitchDegrees = 0.0;
    Mode mode = Mode::Play;
    double mouseSpeed = 1.0;
    // Makes the mouse move in bursts that start fast and stop slowly.
    bool mouseBursts = false;
  };

  using Script = Step (*)(double seconds);

  struct GameOptions {
    bool uniformSensitivity = false;
    // Holds how many ticks behind its latest mouse read the game draws each frame from.
    uint32_t drawLag = 0;
    // Holds the steep pitch the model is given, in degrees.
    double steepPitchDegrees = 63.0;
  };

  // Holds the counts one tick of the simulated game read, and the camera it left.
  struct Tick {
    int countsX = 0;
    int countsY = 0;
    Mode mode = Mode::Play;
    // Holds how far the game turned the camera's yaw for the tick's counts, in radians.
    double yawTurn = 0.0;

    // These hold the camera the tick left, with its animation.
    int pitchUnits = 0;
    int yawUnits = 0;
    Vector3d position;
  };

  struct GameResult {
    // These are shares of the frames the player turned the camera in, in percent.
    // A frame is warped when the model turns it.
    // It overshoots or falls short when that turn misses the game's own by more than the model's allowance.
    double warped = 0.0;
    double overshot = 0.0;
    double fellShort = 0.0;

    // Holds the share of the paused or drifting frames the mouse moved in that the model turned, in percent.
    double idleTurned = 0.0;
    // Holds the same share of the frames the game steered.
    double steeredTurned = 0.0;
    // Holds the share of all frames the model took to be drawn from the previous read, in percent.
    double onPreviousRead = 0.0;
    // Holds when the model first took a frame to be drawn from the previous read, in seconds.
    // Holds a negative number when it never did.
    double firstPreviousReadSeconds = -1.0;

    // These hold the measures of the read model in use at the end of the run, in radians a count.
    double levelYaw = 0.0;
    double steepYaw = 0.0;
    double pitch = 0.0;
  };

  // A paused or steered frame counts as turned when the model would turn it by more than this, in radians.
  constexpr double kNoticedTurnRadians = 5e-4;

  // Plays the game for a number of ticks, with a player the seed picks.
  std::vector<Tick> playTicks(uint64_t seed, Script script, bool uniformSensitivity, uint32_t tickCount) {
    std::vector<Tick> ticks(tickCount);

    Random random(seed);
    int yaw = 3000;
    int pitch = 0;
    Vector3d position(18913.0, -3713.0, 8420.0);
    double velocity = 0.0;
    int stoppedTicks = 0;
    double burst = 0.0;
    int restingTicks = 0;
    double steering = 0.0;

    for (uint32_t index = 0; index < ticks.size(); index++) {
      Tick& tick = ticks[index];
      const double time = double(index) / kFramesPerSecond;
      const Step step = script(time);
      tick.mode = step.mode;

      if (step.mouseBursts) {
        if (restingTicks > 0) {
          restingTicks--;
        } else if (burst == 0.0) {
          burst = (random.uniform() < 0.5 ? -1.0 : 1.0) * random.uniform(40.0, 90.0);
          tick.countsX = int(std::lround(burst));
        } else {
          burst *= 0.78;
          tick.countsX = int(std::lround(burst));
          if (std::abs(burst) < 0.6) {
            burst = 0.0;
            restingTicks = 4 + int(random.uniform() * 8.0);
          }
        }
      } else {
        // The player turns at a wandering speed, stops now and then, and flicks now and then.
        if (stoppedTicks > 0) {
          stoppedTicks--;
          velocity = 0.0;
        } else {
          velocity = 0.92 * velocity + random.normal() * 7.0 * step.mouseSpeed;
          if (random.uniform() < 0.015) {
            stoppedTicks = 8 + int(random.uniform() * 22.0);
          }
          if (random.uniform() < 0.01) {
            velocity = (random.uniform() < 0.5 ? -1.0 : 1.0) * random.uniform(80.0, 220.0) * step.mouseSpeed;
          }
        }
        tick.countsX = int(std::lround(velocity));

        if (step.mode == Mode::Paused) {
          tick.countsY = int(std::lround(random.normal() * 2.0));
        } else {
          // The player steers toward the target pitch, and a positive count turns the pitch down.
          const double wantedCounts = (double(pitch) - step.targetPitchDegrees * 65536.0 / 360.0) / (kUnitsPerCount * kPitchScale);
          tick.countsY = int(std::clamp(std::round(wantedCounts * 0.15 - random.normal() * 1.5), -60.0, 60.0));
        }
      }

      if (step.mode == Mode::Play) {
        const int yawTurn = int(float(tick.countsX) * float(kUnitsPerCount) * rotSpeedMod(pitch, uniformSensitivity));
        tick.yawTurn = double(yawTurn) * kRadiansPerUnit;
        yaw += yawTurn;
        pitch = limitViewPitch(pitch - int(float(tick.countsY) * float(kUnitsPerCount * kPitchScale)));
        position += Vector3d(6.0, 3.0, 0.1);
      } else if (step.mode == Mode::Steered) {
        steering = 0.9 * steering + random.normal() * 60.0;
        yaw += int(steering + 250.0 * std::sin(time * 5.0));
        position += Vector3d(6.0, 3.0, 0.1);
      } else if (step.mode == Mode::Drifting) {
        yaw += 6;
        position += Vector3d(0.5, 0.2, 0.0);
      }

      // A run bobs the camera, which the game adds on top of the controller's rotation.
      const bool animated = step.mode == Mode::Play || step.mode == Mode::Steered;
      const double phase = 2.0 * kPi * double(index) / kFramesPerSecond;
      tick.pitchUnits = pitch + (animated ? int(std::lround(60.0 * std::sin(phase * 2.5))) : 0);
      tick.yawUnits = yaw + (animated ? int(std::lround(30.0 * std::sin(phase * 1.25))) : 0);
      tick.position = position;
    }

    return ticks;
  }

  // Feeds the game's frames to a model, and scores the turns the model would warp them by against the game's own.
  GameResult warpFrames(const std::vector<Tick>& ticks, const GameOptions& options) {
    // Each frame is scored against the tick after it, which holds the counts its warp would take.
    const uint32_t frameCount = uint32_t(ticks.size()) - 1;

    MouseModel model;
    const WorldAxes axes = worldAxes(true);
    const double steepPitch = options.steepPitchDegrees * kRadiansPerDegree;

    uint32_t turningFrames = 0;
    uint32_t warpedFrames = 0;
    uint32_t overshotFrames = 0;
    uint32_t shortFrames = 0;
    uint32_t idleFrames = 0;
    uint32_t idleTurnedFrames = 0;
    uint32_t steeredFrames = 0;
    uint32_t steeredTurnedFrames = 0;
    uint32_t previousReadFrames = 0;
    GameResult result;

    for (uint32_t frame = 1; frame < frameCount; frame++) {
      // The frame shows the camera of the tick it was drawn from, and arrives with the reads of this tick and the one before.
      const Tick& shown = ticks[frame - options.drawLag];
      const CameraAngles angles = cameraAngles(capturedViewToWorld(shown.pitchUnits, shown.yawUnits, shown.position), true, axes);

      ReadCounts counts;
      counts[kLatestRead] = { true, double(ticks[frame].countsX), double(ticks[frame].countsY) };
      counts[kPreviousRead] = { true, double(ticks[frame - 1].countsX), double(ticks[frame - 1].countsY) };
      model.update(angles, counts, false, steepPitch);

      const TurnPerCount perCount = model.turnPerCount(angles.pitch, steepPitch);
      const bool onPreviousRead = model.readChoice() == kPreviousRead;
      if (onPreviousRead) {
        previousReadFrames++;
        if (result.firstPreviousReadSeconds < 0.0) {
          result.firstPreviousReadSeconds = double(frame) / kFramesPerSecond;
        }
      }

      // The warp takes the counts that arrive after the read the model says the frame was drawn from, up to the next read.
      // The game goes on to turn the camera by the counts that arrived after the read the frame was really drawn from.
      const int nextCounts = ticks[frame + 1].countsX;
      const int unseenCounts = options.drawLag == 0 ? nextCounts : ticks[frame].countsX + nextCounts;
      const int warpCounts = onPreviousRead ? ticks[frame].countsX + nextCounts : nextCounts;
      const double gameTurn = options.drawLag == 0 ? ticks[frame + 1].yawTurn : ticks[frame].yawTurn + ticks[frame + 1].yawTurn;
      const double warpTurn = perCount.heading * double(warpCounts);

      const Mode mode = ticks[frame].mode;
      if (mode == Mode::Paused || mode == Mode::Drifting) {
        if (std::abs(nextCounts) >= 2) {
          idleFrames++;
          if (std::abs(warpTurn) > kNoticedTurnRadians) {
            idleTurnedFrames++;
          }
        }
      } else if (mode == Mode::Steered || ticks[frame + 1].mode == Mode::Steered) {
        if (std::abs(nextCounts) >= 2) {
          steeredFrames++;
          if (std::abs(warpTurn) > kNoticedTurnRadians) {
            steeredTurnedFrames++;
          }
        }
      } else if (std::abs(unseenCounts) >= 2) {
        turningFrames++;
        if (perCount.heading != 0.0) {
          warpedFrames++;
          const double direction = gameTurn >= 0.0 ? 1.0 : -1.0;
          const double allowance = kMissShare * std::abs(gameTurn) + kMissFloorRadians;
          if ((warpTurn - gameTurn) * direction > allowance) {
            overshotFrames++;
          } else if ((gameTurn - warpTurn) * direction > allowance) {
            shortFrames++;
          }
        }
      }
    }

    const auto share = [](uint32_t part, uint32_t whole) {
      return whole == 0 ? 0.0 : 100.0 * double(part) / double(whole);
    };
    result.warped = share(warpedFrames, turningFrames);
    result.overshot = share(overshotFrames, turningFrames);
    result.fellShort = share(shortFrames, turningFrames);
    result.idleTurned = share(idleTurnedFrames, idleFrames);
    result.steeredTurned = share(steeredTurnedFrames, steeredFrames);
    result.onPreviousRead = share(previousReadFrames, frameCount - 1);

    const ReadModel& readModel = model.readModel(model.readChoice());
    result.levelYaw = readModel.yaw[kLevelYaw].perCount;
    result.steepYaw = readModel.yaw[kSteepYaw].perCount;
    result.pitch = readModel.pitch.perCount;
    return result;
  }

  // Plays a minute of the game with one player, and scores a new model on its frames.
  GameResult playGame(uint64_t seed, Script script, const GameOptions& options) {
    constexpr double kSeconds = 60.0;
    const uint32_t frameCount = uint32_t(kSeconds * kFramesPerSecond);
    return warpFrames(playTicks(seed, script, options.uniformSensitivity, frameCount + 1), options);
  }

  // Holds the results of the same run with different players.
  struct GameRuns {
    std::vector<GameResult> results;

    double mean(double GameResult::* pValue) const {
      double sum = 0.0;
      for (const GameResult& result : results) {
        sum += result.*pValue;
      }
      return sum / double(results.size());
    }

    double highest(double GameResult::* pValue) const {
      double value = results[0].*pValue;
      for (const GameResult& result : results) {
        value = std::max(value, result.*pValue);
      }
      return value;
    }
  };

  GameRuns playGames(const std::string& name, Script script, const GameOptions& options = GameOptions(), uint32_t players = 3) {
    GameRuns runs;
    for (uint32_t player = 1; player <= players; player++) {
      runs.results.push_back(playGame(player, script, options));
    }

    std::cout << "    " << name << ": " << std::fixed << std::setprecision(2)
              << runs.mean(&GameResult::warped) << "% of turning frames warped, "
              << runs.mean(&GameResult::overshot) << "% overshot, "
              << runs.mean(&GameResult::fellShort) << "% fell short, "
              << runs.mean(&GameResult::idleTurned) << "% of idle frames turned, "
              << runs.mean(&GameResult::steeredTurned) << "% of steered frames turned, "
              << runs.mean(&GameResult::onPreviousRead) << "% on the previous read" << std::endl;
    return runs;
  }

  Step levelPlay(double seconds) {
    Step step;
    step.targetPitchDegrees = 25.0 * std::sin(seconds * 0.7);
    return step;
  }

  Step crossingTheSteepPitch(double seconds) {
    Step step;
    step.targetPitchDegrees = int(seconds / 1.5) % 2 == 0 ? 45.0 : 78.0;
    return step;
  }

  Step hoveringAtTheSteepPitch(double seconds) {
    Step step;
    step.targetPitchDegrees = 63.0 + 2.5 * std::sin(seconds * 1.3);
    return step;
  }

  // The player aims past the upper pitch limit and then the lower one, which holds the camera against each.
  Step holdingThePitchLimits(double seconds) {
    Step step;
    if (seconds < 8.0 || (seconds >= 30.0 && seconds < 36.0)) {
      step.targetPitchDegrees = 20.0;
    } else {
      step.targetPitchDegrees = seconds < 30.0 ? 95.0 : -95.0;
    }
    return step;
  }

  Step pausingWithASlowMouse(double seconds) {
    Step step;
    step.targetPitchDegrees = 10.0;
    if (seconds >= 20.0 && seconds < 45.0) {
      step.mode = Mode::Paused;
      step.mouseSpeed = 0.12;
    }
    return step;
  }

  Step pausingWithBursts(double seconds) {
    Step step;
    step.targetPitchDegrees = 10.0;
    if (seconds >= 15.0 && seconds < 50.0) {
      step.mode = Mode::Paused;
      step.mouseBursts = true;
    }
    return step;
  }

  Step driftingWithBursts(double seconds) {
    Step step = pausingWithBursts(seconds);
    if (step.mode == Mode::Paused) {
      step.mode = Mode::Drifting;
    }
    return step;
  }

  Step steeredNowAndThen(double seconds) {
    Step step;
    step.targetPitchDegrees = 15.0 * std::sin(seconds * 0.7);
    if (seconds > 6.0 && std::fmod(seconds, 3.0) < 0.6) {
      step.mode = Mode::Steered;
    }
    return step;
  }

  Step watchingACutscene(double seconds) {
    Step step;
    step.targetPitchDegrees = 10.0;
    if (seconds >= 15.0 && seconds < 35.0) {
      step.mode = Mode::Steered;
    }
    return step;
  }

  // These are the angles a count turns the camera by in the simulated game, in radians.
  constexpr double kGameYaw = kUnitsPerCount * kRadiansPerUnit;
  constexpr double kGamePitch = -kGameYaw * kPitchScale;

  void testLevelPlay() {
    std::cout << "  testLevelPlay" << std::endl;

    const GameRuns runs = playGames("level play", levelPlay);
    expectAtLeast(runs.mean(&GameResult::warped), 97.0, "turning frames warped in level play");
    expectAtMost(runs.mean(&GameResult::overshot), 0.2, "frames overshot in level play");
    expectAtMost(runs.mean(&GameResult::fellShort), 0.5, "frames that fell short in level play");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read in level play");

    // The run's bob moves the pitch more than the yaw, so the pitch's measure wanders further from the game's.
    for (const GameResult& result : runs.results) {
      expectNear(result.levelYaw / kGameYaw, 1.0, 0.06, "the yaw measure over the game's yaw");
      expectNear(result.pitch / kGamePitch, 1.0, 0.2, "the pitch measure over the game's pitch");
    }
  }

  // Mirror's Edge turns the camera 0.4 times as far sideways once it is pitched 63 degrees up or down.
  void testCrossingTheSteepPitch() {
    std::cout << "  testCrossingTheSteepPitch" << std::endl;

    const GameRuns stock = playGames("stock sensitivity", crossingTheSteepPitch);
    expectAtLeast(stock.mean(&GameResult::warped), 96.0, "turning frames warped across the steep pitch");
    expectAtMost(stock.mean(&GameResult::overshot), 0.3, "frames overshot across the steep pitch");
    expectAtMost(stock.mean(&GameResult::fellShort), 1.5, "frames that fell short across the steep pitch");
    expectAtMost(stock.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read across the steep pitch");
    for (const GameResult& result : stock.results) {
      expectNear(result.levelYaw / kGameYaw, 1.0, 0.06, "the level yaw measure over the game's yaw");
      expectNear(result.steepYaw / result.levelYaw, 0.4, 0.05, "the steep yaw measure over the level one");
    }

    // With the game's scale patched out, both sides come to the same measure and the frames keep their warp.
    GameOptions uniform;
    uniform.uniformSensitivity = true;
    const GameRuns patched = playGames("uniform sensitivity", crossingTheSteepPitch, uniform);
    expectAtLeast(patched.mean(&GameResult::warped), 96.0, "turning frames warped with uniform sensitivity");
    expectAtMost(patched.mean(&GameResult::overshot), 0.3, "frames overshot with uniform sensitivity");
    for (const GameResult& result : patched.results) {
      expectNear(result.steepYaw / result.levelYaw, 1.0, 0.08, "the steep yaw measure over the level one with uniform sensitivity");
    }

    // One measure for the whole pitch range has to relearn at each crossing, and overshoots on the way up.
    GameOptions oneMeasure;
    oneMeasure.steepPitchDegrees = 0.0;
    const GameRuns single = playGames("stock sensitivity, one measure", crossingTheSteepPitch, oneMeasure);
    expectAtMost(single.mean(&GameResult::warped), stock.mean(&GameResult::warped) - 5.0, "turning frames warped with one measure");
    expectAtLeast(single.mean(&GameResult::overshot), 1.0, "frames overshot with one measure");
  }

  // Near the steep pitch the camera's bob hides which side the game is on, so the warp takes the smaller measure.
  void testHoveringAtTheSteepPitch() {
    std::cout << "  testHoveringAtTheSteepPitch" << std::endl;

    const GameRuns runs = playGames("hovering at the steep pitch", hoveringAtTheSteepPitch);
    expectAtLeast(runs.mean(&GameResult::warped), 90.0, "turning frames warped at the steep pitch");
    expectAtMost(runs.mean(&GameResult::overshot), 0.3, "frames overshot at the steep pitch");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read at the steep pitch");
  }

  // At the game's pitch limits the view direction is vertical, and only the right axis still shows the camera's heading.
  void testHoldingThePitchLimits() {
    std::cout << "  testHoldingThePitchLimits" << std::endl;

    const GameRuns runs = playGames("holding the pitch limits", holdingThePitchLimits);
    expectAtLeast(runs.mean(&GameResult::warped), 96.0, "turning frames warped at the pitch limits");
    expectAtMost(runs.mean(&GameResult::overshot), 0.3, "frames overshot at the pitch limits");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read at the pitch limits");
    for (const GameResult& result : runs.results) {
      expectNear(result.steepYaw / result.levelYaw, 0.4, 0.05, "the steep yaw measure over the level one at the pitch limits");
    }
  }

  // A camera the mouse does not turn must lose the model's trust, and must not sway the choice of read.
  void testCameraNotFollowingTheMouse() {
    std::cout << "  testCameraNotFollowingTheMouse" << std::endl;

    GameRuns runs = playGames("paused with a slow mouse", pausingWithASlowMouse);
    expectAtMost(runs.mean(&GameResult::idleTurned), 3.0, "paused frames turned by a slow mouse");
    expectAtLeast(runs.mean(&GameResult::warped), 95.0, "turning frames warped around a pause");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read around a pause");

    runs = playGames("paused with mouse bursts", pausingWithBursts);
    expectAtMost(runs.mean(&GameResult::idleTurned), 3.0, "paused frames turned by mouse bursts");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read after mouse bursts in a pause");

    runs = playGames("drifting with mouse bursts", driftingWithBursts);
    expectAtMost(runs.mean(&GameResult::idleTurned), 3.0, "drifting frames turned by mouse bursts");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read after mouse bursts over a drifting camera");

    runs = playGames("steered now and then", steeredNowAndThen);
    expectAtMost(runs.mean(&GameResult::steeredTurned), 30.0, "steered frames turned");
    expectAtLeast(runs.mean(&GameResult::warped), 88.0, "turning frames warped between steered moments");
    expectAtMost(runs.mean(&GameResult::overshot), 0.5, "frames overshot between steered moments");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read between steered moments");

    // A steered camera matches one read's counts by chance now and then.
    // It takes many players to meet a cutscene in which those matches add up, so this run has more of them.
    runs = playGames("watching a cutscene", watchingACutscene, GameOptions(), 40);
    expectAtMost(runs.mean(&GameResult::steeredTurned), 5.0, "cutscene frames turned");
    expectAtLeast(runs.mean(&GameResult::warped), 95.0, "turning frames warped around a cutscene");
    expectAtMost(runs.highest(&GameResult::overshot), 0.5, "frames overshot around a cutscene");
    expectAtMost(runs.highest(&GameResult::onPreviousRead), 0.0, "frames on the previous read around a cutscene");
  }

  // A game whose renderer runs a frame behind its mouse read draws each frame from the read before the latest.
  void testGameDrawingFromThePreviousRead() {
    std::cout << "  testGameDrawingFromThePreviousRead" << std::endl;

    GameOptions lagging;
    lagging.drawLag = 1;
    const GameRuns runs = playGames("drawing from the previous read", levelPlay, lagging);
    expectAtLeast(runs.mean(&GameResult::onPreviousRead), 80.0, "frames on the previous read for a game that draws from it");
    expectAtLeast(runs.mean(&GameResult::warped), 85.0, "turning frames warped for a game that draws from the previous read");
    expectAtMost(runs.mean(&GameResult::overshot), 0.5, "frames overshot for a game that draws from the previous read");

    // Until the previous read has its lead, the frames are warped from the latest read and fall short.
    for (const GameResult& result : runs.results) {
      expect(result.firstPreviousReadSeconds >= 0.0, "the previous read was never used for a game that draws from it");
      expectAtMost(result.firstPreviousReadSeconds, 15.0, "seconds until the previous read was used");
    }
  }

  // The tests of the mouse's history time its reports in microseconds.
  constexpr double kHistoryTicksPerSecond = 1e6;

  void testMouseHistoryCounts() {
    std::cout << "  testMouseHistoryCounts" << std::endl;

    MouseHistory history(kHistoryTicksPerSecond);
    int64_t x = 7;
    int64_t y = 7;
    expect(history.countsAt(1000, x, y) && x == 0 && y == 0, "a mouse that never reported has counts");
    expect(history.count() == 0, "a new history holds a report");

    history.add(100, 5, -2);
    history.add(200, 9, -2);
    history.add(300, 12, 1);
    expect(history.count() == 3, "the count of the reports added");

    // A read takes every report that came at or before it.
    const struct {
      int64_t ticks;
      int64_t x;
      int64_t y;
    } reads[] = { { 99, 0, 0 }, { 100, 5, -2 }, { 199, 5, -2 }, { 200, 9, -2 }, { 250, 9, -2 }, { 300, 12, 1 }, { 100000, 12, 1 } };
    for (const auto& read : reads) {
      expect(history.countsAt(read.ticks, x, y) && x == read.x && y == read.y, "the counts at " + std::to_string(read.ticks) + " ticks");
    }

    // A report timed before the one ahead of it is taken to have come with it.
    history.add(250, 13, 1);
    expect(history.countsAt(299, x, y) && x == 9, "a report timed out of order was placed before the one ahead of it");
    expect(history.countsAt(300, x, y) && x == 13, "a report timed out of order was not placed with the one ahead of it");

    std::vector<MouseHistory::Report> reports;
    expect(history.copySince(1, reports) == 4 && reports.size() == 3 && reports[0].x == 9 && reports[2].x == 13, "the reports since the first");

    // The history keeps its newest reports, and no longer answers for a time before them.
    for (uint64_t i = 0; i < MouseHistory::kCapacity; i++) {
      history.add(1000 + int64_t(i), 100 + int64_t(i), 0);
    }
    const int64_t last = int64_t(MouseHistory::kCapacity) - 1;
    double placedX = 0.0;
    double placedY = 0.0;
    expect(history.count() == MouseHistory::kCapacity + 4, "the count of reports ever added");
    expect(!history.countsAt(300, x, y) && !history.positionAt(300, placedX, placedY), "a time the history no longer reaches back to");
    expect(history.countsAt(1000, x, y) && x == 100, "the oldest report the history holds");
    expect(history.countsAt(1000 + last, x, y) && x == 100 + last, "the newest report after the history filled");
    reports.clear();
    expect(history.copySince(0, reports) == history.count() && reports.size() == MouseHistory::kCapacity && reports.front().ticks == 1000,
           "the reports the history still holds");

    history.clear();
    expect(history.count() == 0 && history.countsAt(5000, x, y) && x == 0, "a cleared history holds a report");
  }

  // Stands in for a mouse and the hand that moves it.
  // At each poll the mouse reports the whole counts the hand has passed, and nothing when there are none. Its Y counts mirror its X counts.
  struct TestMouse {
    explicit TestMouse(double pollsPerSecond)
      : pollTicks(kHistoryTicksPerSecond / pollsPerSecond) { }

    MouseHistory history { kHistoryTicksPerSecond };
    double pollTicks;
    // These hold the time of the last poll, in ticks, the hand's position then, in counts, and the counts reported so far.
    double time = 0.0;
    double hand = 0.0;
    int64_t reported = 0;

    // Moves the hand at a speed, in counts a second, for a number of polls.
    void move(double countsPerSecond, uint32_t polls) {
      for (uint32_t poll = 0; poll < polls; poll++) {
        time += pollTicks;
        hand += countsPerSecond * pollTicks / kHistoryTicksPerSecond;
        const int64_t whole = int64_t(std::floor(hand + 1e-9));
        if (whole != reported) {
          reported = whole;
          history.add(std::llround(time), reported, -reported);
        }
      }
    }

    void rest(uint32_t polls) {
      time += pollTicks * double(polls);
    }

    // Returns where the history places the mouse a number of ticks after the last poll.
    double placedAfter(double ticks) const {
      double x = 0.0;
      double y = 0.0;
      expect(history.positionAt(std::llround(time + ticks), x, y), "the history does not reach the time asked for");
      expectNear(y, -x, 1e-9, "the Y counts placed against the X counts");
      return x;
    }
  };

  // Between two reports the hand is still moving, so the mouse is placed past its newest report by the hand's speed.
  void testMousePosition() {
    std::cout << "  testMousePosition" << std::endl;

    // Two counts a millisecond, from a mouse that reports every millisecond.
    TestMouse steady(1000.0);
    steady.move(2000.0, 40);
    expect(steady.reported == 80, "the test mouse did not report the hand's counts");
    expectNear(steady.placedAfter(0.0), 80.0, 1e-6, "the mouse at its newest report");
    expectNear(steady.placedAfter(250.0), 80.5, 1e-6, "the mouse a quarter of the way to its next report");
    expectNear(steady.placedAfter(1000.0), 82.0, 1e-6, "the mouse when its next report is due");

    // A report that is due and does not come means the hand is stopping, and the mouse settles on its newest report.
    expectNear(steady.placedAfter(2000.0), 81.0, 1e-6, "the mouse one interval after a report was due");
    expectNear(steady.placedAfter(3000.0), 80.0, 1e-6, "the mouse two intervals after a report was due");
    expectNear(steady.placedAfter(500000.0), 80.0, 1e-6, "the mouse long after its newest report");

    // Reports after the time asked for are not looked at, so a hand that sped up later does not move where the mouse was.
    double x = 0.0;
    double y = 0.0;
    TestMouse changing(1000.0);
    changing.move(2000.0, 20);
    changing.move(6000.0, 20);
    expect(changing.history.positionAt(20500, x, y), "the history does not reach back 20 ms");
    expectNear(x, 41.0, 1e-6, "the mouse half way between two older reports");
    expect(changing.history.positionAt(500, x, y) && x == 0.0, "the mouse before its first report");

    // A report alone after a rest says nothing of the hand's speed.
    TestMouse alone(1000.0);
    alone.move(2000.0, 1);
    expectNear(alone.placedAfter(400.0), 2.0, 0.0, "the mouse after its first report");
    alone.rest(100);
    alone.move(2000.0, 1);
    expectNear(alone.placedAfter(400.0), 4.0, 0.0, "the mouse after a report that follows a rest");

    // A slow hand sends a count now and then, and the mouse is placed between them all the same.
    TestMouse slow(1000.0);
    slow.move(50.0, 195);
    expect(slow.reported == 9, "the slow test mouse did not report the hand's counts");
    slow.move(50.0, 5);
    expectNear(slow.placedAfter(10000.0), 10.5, 1e-6, "the mouse half way to a slow hand's next count");
    expectNear(slow.placedAfter(20000.0), 11.0, 1e-6, "the mouse when a slow hand's next count is due");

    // The reports that tell the hand's speed do not reach back across a rest.
    TestMouse paused(1000.0);
    paused.move(2000.0, 30);
    paused.rest(20);
    paused.move(3000.0, 3);
    expectNear(paused.placedAfter(500.0), double(paused.reported) + 1.5, 1e-6, "the mouse after a rest and three reports");

    // A hand between whole counts a report is evened out, where the whole reports step unevenly.
    TestMouse uneven(1000.0);
    uneven.move(1900.0, 60);
    double worstPlaced = 0.0;
    double worstWhole = 0.0;
    for (uint32_t poll = 0; poll < 100; poll++) {
      uneven.move(1900.0, 1);
      for (const double ticks : { 0.0, 250.0, 500.0, 750.0, 990.0 }) {
        // The mouse reports the counts the hand has passed, so its reports sit half a count behind the hand on average.
        const double handNow = uneven.hand + 1900.0 * ticks / kHistoryTicksPerSecond - 0.5;
        worstPlaced = std::max(worstPlaced, std::abs(uneven.placedAfter(ticks) - handNow));
        worstWhole = std::max(worstWhole, std::abs(double(uneven.reported) - handNow));
      }
    }
    expectAtMost(worstPlaced, 0.75, "counts between the hand and where the mouse is placed");
    expectAtLeast(worstWhole, 1.5, "counts between the hand and the mouse's whole reports");

    // A mouse can hand its reports over in pairs, where every other report waits most of an interval and comes right before the next.
    // The short gap inside a pair is not a rest of the hand, and the next report is not due until the long gap between pairs is over.
    // The faster hand's pair holds enough counts to tell a speed, and the reports still reach back 4 ms for it.
    for (const int64_t reportCounts : { 6, 30 }) {
      MouseHistory pairs(kHistoryTicksPerSecond);
      for (int64_t poll = 1; poll <= 12; poll++) {
        pairs.add(poll * 1000 + (poll % 2 == 1 ? 800 : 0), poll * reportCounts, 0);
      }
      for (const int64_t sinceNewest : { 900, 1700 }) {
        // The reports sit half a count behind the hand on average.
        const double hand = double(reportCounts) * double(12000 + sinceNewest) / 1000.0;
        expect(pairs.positionAt(12000 + sinceNewest, x, y), "the history does not reach the pairs of reports");
        expectNear(x, hand - 0.5, 0.35 * double(reportCounts),
                   "the mouse " + std::to_string(sinceNewest) + " ticks after a pair of reports of " + std::to_string(reportCounts) + " counts");
      }

      // The next pair is due 1.8 ms after this one. From then the mouse goes back to its newest report over two of the reports' mean
      // intervals, which is 1 ms here.
      const double newest = double(12 * reportCounts);
      double dueX = 0.0;
      expect(pairs.positionAt(12000 + 1800, dueX, y) && pairs.positionAt(12000 + 2800, x, y), "the history does not reach past the pairs");
      expectNear(x - newest, 0.5 * (dueX - newest), 1e-6, "the mouse one interval after a pair of reports was due");
    }

    // A hand that jumps ahead in one report cannot pull the mouse far from that report, which the line only evens out.
    TestMouse jerked(1000.0);
    jerked.move(1000.0, 20);
    jerked.move(56000.0, 1);
    expect(jerked.reported == 76, "the jerked test mouse did not report the hand's counts");
    expectAtMost(std::abs(jerked.placedAfter(0.0) - 76.0), kMaxLineOffsetCounts + 1e-9, "counts between the mouse and its newest report");
  }

  // Holds how unevenly a steady turn steps from frame to frame, as a share of the mean step in percent.
  struct Evenness {
    double wholeReports = 0.0;
    double placed = 0.0;
  };

  // Turns a hand steadily for ten seconds and turns each frame as the warp would, by the mouse's whole reports and placed between them.
  // The frames come 62 times a second, and the GPU reaches the warp about 6 ms after the game's read, a little sooner or later each frame.
  // With batchMs at zero the history holds every report, as it does from the bridge's track, which also gives the counts at the game's read.
  // Otherwise the history is handed the reports in batches that far apart, as the overlay window is, and the counts at the read are its own.
  Evenness turnEvenness(double pollsPerSecond, double countsPerSecond, double batchMs, uint64_t seed) {
    Random random(seed);
    TestMouse mouse(pollsPerSecond);
    const uint32_t polls = uint32_t(10.0 * pollsPerSecond);
    // Each report reaches the game's process a little after its poll.
    std::vector<MouseHistory::Report> reports;
    for (uint32_t poll = 0; poll < polls; poll++) {
      const int64_t before = mouse.reported;
      mouse.move(countsPerSecond, 1);
      if (mouse.reported != before) {
        reports.push_back({ std::llround(mouse.time + random.uniform(20.0, 80.0)), mouse.reported, 0 });
      }
    }

    MouseHistory history(kHistoryTicksPerSecond);
    const bool batched = batchMs > 0.0;
    const double batchTicks = batchMs * kHistoryTicksPerSecond / 1000.0;
    double nextBatch = batchTicks;
    size_t nextReport = 0;
    size_t nextGameReport = 0;
    int64_t gameCounts = 0;

    const double frameTicks = kHistoryTicksPerSecond / kFramesPerSecond;
    const double step = countsPerSecond / kFramesPerSecond;
    double previousWhole = 0.0;
    double previousPlaced = 0.0;
    double sumWhole = 0.0;
    double sumPlaced = 0.0;
    uint32_t frames = 0;
    for (double read = 0.5 * kHistoryTicksPerSecond; read < 9.5 * kHistoryTicksPerSecond; read += frameTicks) {
      const double warp = read + 5800.0 + 300.0 * random.normal();
      const double hand = countsPerSecond * warp / kHistoryTicksPerSecond;

      // The game draws the frame with every report that came by its read.
      while (nextGameReport < reports.size() && double(reports[nextGameReport].ticks) <= read) {
        gameCounts = reports[nextGameReport].x;
        nextGameReport++;
      }

      // The history has what came by the time of the warp, as the runtime's has.
      // A batch holds the counts of every report since the batch before, and comes when it is handed over.
      while (!batched && nextReport < reports.size() && double(reports[nextReport].ticks) <= warp) {
        history.add(reports[nextReport].ticks, reports[nextReport].x, reports[nextReport].y);
        nextReport++;
      }
      for (; batched && nextBatch <= warp; nextBatch += batchTicks) {
        const size_t firstInBatch = nextReport;
        while (nextReport < reports.size() && double(reports[nextReport].ticks) <= nextBatch) {
          nextReport++;
        }
        if (nextReport != firstInBatch) {
          history.add(std::llround(nextBatch), reports[nextReport - 1].x, reports[nextReport - 1].y);
        }
      }

      int64_t wholeX = 0;
      int64_t wholeY = 0;
      double placedX = 0.0;
      double placedY = 0.0;
      history.countsAt(std::llround(warp), wholeX, wholeY);
      history.positionAt(std::llround(warp), placedX, placedY);

      // The turn starts from the counts at the frame's read, which a history fed in batches can only place.
      double wholeReadX = double(gameCounts);
      double placedReadX = double(gameCounts);
      if (batched) {
        int64_t readX = 0;
        int64_t readY = 0;
        double readPlacedY = 0.0;
        history.countsAt(std::llround(read), readX, readY);
        history.positionAt(std::llround(read), placedReadX, readPlacedY);
        wholeReadX = double(readX);
      }

      // The frame shows the game's counts and the turn. What is left of that against the hand is the unevenness,
      // once the frame before is taken away.
      const double wholeError = double(gameCounts) + double(wholeX) - wholeReadX - hand;
      const double placedError = double(gameCounts) + placedX - placedReadX - hand;
      if (frames > 0) {
        sumWhole += (wholeError - previousWhole) * (wholeError - previousWhole);
        sumPlaced += (placedError - previousPlaced) * (placedError - previousPlaced);
      }
      previousWhole = wholeError;
      previousPlaced = placedError;
      frames++;
    }

    Evenness evenness;
    evenness.wholeReports = 100.0 * std::sqrt(sumWhole / double(frames - 1)) / step;
    evenness.placed = 100.0 * std::sqrt(sumPlaced / double(frames - 1)) / step;
    return evenness;
  }

  // The warp reads the mouse at a moment that falls anywhere between two reports.
  // Whole reports then make a steady turn step unevenly, by up to a report's worth, and placing the mouse between them evens it out.
  void testTurnEvenness() {
    std::cout << "  testTurnEvenness" << std::endl;

    // The last three are handed to the history in batches 8 ms apart, as Windows 11 hands the mouse to a window in the background.
    // The read is then placed as well, and the turn steps about as evenly as the game's own frames do.
    const struct {
      double pollsPerSecond;
      double countsPerSecond;
      double batchMs;
      double mostPlaced;
      double leastWhole;
    } turns[] = {
      { 1000.0, 400.0, 0.0, 0.6, 6.0 }, { 1000.0, 1900.0, 0.0, 0.8, 2.5 }, { 1000.0, 6000.0, 0.0, 0.4, 2.0 },
      { 500.0, 400.0, 0.0, 2.0, 7.0 }, { 500.0, 1900.0, 0.0, 1.0, 3.8 }, { 125.0, 1900.0, 0.0, 3.2, 9.0 }, { 8000.0, 1900.0, 0.0, 0.4, 1.0 },
      { 1000.0, 400.0, 8.0, 10.0, 13.0 }, { 1000.0, 1900.0, 8.0, 5.0, 10.0 }, { 8000.0, 6000.0, 8.0, 1.0, 10.0 },
    };
    for (const auto& turn : turns) {
      double wholeReports = 0.0;
      double placed = 0.0;
      for (uint64_t player = 1; player <= 3; player++) {
        const Evenness evenness = turnEvenness(turn.pollsPerSecond, turn.countsPerSecond, turn.batchMs, player);
        wholeReports += evenness.wholeReports / 3.0;
        placed += evenness.placed / 3.0;
      }

      std::ostringstream name;
      name << turn.countsPerSecond << " counts a second from a " << turn.pollsPerSecond << " Hz mouse";
      if (turn.batchMs > 0.0) {
        name << " in " << turn.batchMs << " ms batches";
      }
      std::cout << "    " << name.str() << ": steps uneven by " << std::fixed << std::setprecision(2) << wholeReports
                << "% with whole reports, " << placed << "% placed between them" << std::endl;
      expectAtMost(placed, turn.mostPlaced, "unevenness of " + name.str() + ", placed between its reports");
      expectAtLeast(wholeReports, turn.leastWhole, "unevenness of " + name.str() + ", by its whole reports");
    }
  }

}

int main() {
  try {
    std::cout << std::endl << "Begin Frame Warp helper tests" << std::endl;
    testWorldAxes();
    testRepeatDelay();
    testCameraAngles();
    testTurnedWorldToView();
    testTurnMatrices();
    testAxisMeasure();
    testAxisMeasureAgreement();
    testStillCamera();
    testSteepPitchSides();
    testHeadingSource();
    testNearVertical();
    testFramesLeftOut();
    testReadVotes();
    testFramesWithoutVote();
    testMouseHistoryCounts();
    testMousePosition();
    testTurnEvenness();
    testDocumentedNumbers();
    testLevelPlay();
    testCrossingTheSteepPitch();
    testHoveringAtTheSteepPitch();
    testHoldingThePitchLimits();
    testCameraNotFollowingTheMouse();
    testGameDrawingFromThePreviousRead();
    std::cout << "All Frame Warp helper tests passed" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}
