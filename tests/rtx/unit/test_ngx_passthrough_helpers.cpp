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
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../test_utils.h"
#include "../../../src/dxvk/rtx_render/rtx_ngx_passthrough_helpers.h"

using namespace dxvk;

namespace {

  void expect(bool condition, const std::string& message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  void expectNear(double actual, double expected, double tolerance, const std::string& label) {
    if (std::abs(actual - expected) > tolerance) {
      std::ostringstream message;
      message << label << ": expected " << expected << ", got " << actual;
      throw std::runtime_error(message.str());
    }
  }

  // UE3's GPU skin shader declares 75 bones of three registers each.
  constexpr uint32_t kDeclaredRegisters = 225;
  // Matches the tolerance the velocity capture holds a bone translation to.
  constexpr float kTranslationTolerance = 0.05f;
  const Vector3 kNoShift(0.0f, 0.0f, 0.0f);

  // Returns a declared-size palette of identity rotations with the given bone translations.
  // The registers past those bones hold leftoverValue, as if an earlier draw had uploaded them.
  std::vector<Vector4> makePalette(const std::vector<Vector3>& translations, float leftoverValue = 0.0f) {
    std::vector<Vector4> palette(kDeclaredRegisters, Vector4(leftoverValue));
    for (size_t bone = 0; bone < translations.size(); bone++) {
      palette[bone * 3 + 0] = Vector4(1.0f, 0.0f, 0.0f, translations[bone].x);
      palette[bone * 3 + 1] = Vector4(0.0f, 1.0f, 0.0f, translations[bone].y);
      palette[bone * 3 + 2] = Vector4(0.0f, 0.0f, 1.0f, translations[bone].z);
    }
    return palette;
  }

  // Returns the pose with every bone moved by the same amount.
  std::vector<Vector3> movePose(std::vector<Vector3> pose, const Vector3& motion) {
    for (Vector3& translation : pose) {
      translation = translation + motion;
    }
    return pose;
  }

  // Returns a placement's four columns: a basis yawed by yawRadians and scaled by scale, then the translation.
  std::array<Vector4, 4> makePlacement(float yawRadians, float scale, const Vector3& translation) {
    const float cosine = std::cos(yawRadians) * scale;
    const float sine = std::sin(yawRadians) * scale;
    return { Vector4(cosine, sine, 0.0f, 0.0f),
             Vector4(-sine, cosine, 0.0f, 0.0f),
             Vector4(0.0f, 0.0f, scale, 0.0f),
             Vector4(translation.x, translation.y, translation.z, 1.0f) };
  }

  // Returns a horizontal view direction at the given yaw, scaled to the given length.
  Vector3 viewDirection(double yawDegrees, float length = 1.0f) {
    const double yaw = yawDegrees * 3.14159265358979323846 / 180.0;
    return Vector3(float(std::cos(yaw)) * length, 0.0f, float(std::sin(yaw)) * length);
  }

  // UE3 uploads only the bones a mesh section uses. The run of registers stamped with the draw's serial is that
  // section's palette, and every register past it holds what an earlier draw left.
  void testUploadedBoneRegisters() {
    std::cout << "  testUploadedBoneRegisters" << std::endl;

    constexpr uint32_t kStampCount = 256;
    constexpr uint32_t kPaletteRegister = 30;
    constexpr uint32_t kDrawSerial = 7;

    const auto stampRun = [&](uint32_t firstRegister, uint32_t registerCount, uint32_t serial) {
      std::vector<uint32_t> stamps(kStampCount, 0u);
      for (uint32_t reg = firstRegister; reg < std::min(firstRegister + registerCount, kStampCount); reg++) {
        stamps[reg] = serial;
      }
      return stamps;
    };
    const auto countUploaded = [&](const std::vector<uint32_t>& stamps, uint32_t paletteRegister) {
      return ngxPassthrough::countUploadedBoneRegisters(stamps.data(), uint32_t(stamps.size()), paletteRegister,
                                                        kDeclaredRegisters, kDrawSerial);
    };

    // A 20-bone mesh section uploads 60 registers.
    expect(countUploaded(stampRun(kPaletteRegister, 60, kDrawSerial), kPaletteRegister) == 60, "a 20-bone upload");
    // A run that ends partway through a bone keeps only the whole bones.
    expect(countUploaded(stampRun(kPaletteRegister, 61, kDrawSerial), kPaletteRegister) == 60, "a partial last bone");
    // Registers stamped for the previous draw were not uploaded for this one.
    expect(countUploaded(stampRun(kPaletteRegister, 60, kDrawSerial - 1), kPaletteRegister) == 0, "the previous draw's upload");
    // Registers that were never written count for nothing.
    expect(countUploaded(std::vector<uint32_t>(kStampCount, 0u), kPaletteRegister) == 0, "no upload");
    // An upload that starts past the palette's first register is not this palette's.
    expect(countUploaded(stampRun(kPaletteRegister + 3, 60, kDrawSerial), kPaletteRegister) == 0, "an upload that misses the first bone");
    // An upload that continues past the declared palette stops at its end.
    expect(countUploaded(stampRun(0, kStampCount, kDrawSerial), kPaletteRegister) == kDeclaredRegisters, "an upload past the declared palette");
    // A palette declared past the last stamp stops there, which here leaves two whole bones.
    expect(countUploaded(stampRun(250, 6, kDrawSerial), 250) == 6, "a palette at the end of the stamps");
  }

  // A palette is compared only within the registers its own upload wrote, because the rest holds whatever the
  // previous skinned draw uploaded there.
  void testPaletteChange() {
    std::cout << "  testPaletteChange" << std::endl;

    const std::vector<Vector3> pose = { Vector3(0.0f, 0.0f, 90.0f), Vector3(10.0f, 0.0f, 140.0f),
                                        Vector3(-10.0f, 0.0f, 140.0f), Vector3(0.0f, 5.0f, 160.0f) };
    const uint32_t comparedRegisters = uint32_t(pose.size()) * ngxPassthrough::kRegistersPerBone;
    const std::vector<Vector4> palette = makePalette(pose, 1.0f);

    const auto changedFrom = [&](const std::vector<Vector4>& cachedBones, uint32_t registers, const Vector3& shift) {
      return ngxPassthrough::bonePaletteChanged(palette.data(), cachedBones.data(), registers, shift, kTranslationTolerance);
    };

    // A repeat draw of the section uploads the same palette again.
    expect(!changedFrom(palette, comparedRegisters, kNoShift), "an identical palette");

    // Another character drawn in between leaves different registers past the uploaded bones.
    const std::vector<Vector4> otherLeftovers = makePalette(pose, 7.0f);
    expect(!changedFrom(otherLeftovers, comparedRegisters, kNoShift), "different leftovers past the uploaded bones");
    expect(changedFrom(otherLeftovers, kDeclaredRegisters, kNoShift), "leftovers compared as part of the palette");

    // A rotation row that moved by a fraction of a degree.
    std::vector<Vector4> rotated = palette;
    rotated[3].y += 1e-3f;
    expect(changedFrom(rotated, comparedRegisters, kNoShift), "a rotated bone");

    // A translation that moved by a unit, and one that moved within the tolerance.
    std::vector<Vector3> movedPose = pose;
    movedPose[2].z += 1.0f;
    expect(changedFrom(makePalette(movedPose, 1.0f), comparedRegisters, kNoShift), "a moved bone");
    movedPose = pose;
    movedPose[2].z += 0.01f;
    expect(!changedFrom(makePalette(movedPose, 1.0f), comparedRegisters, kNoShift), "a bone moved within the tolerance");

    // The cached palette is the current one before the scene-wide transform offset moved it.
    // A component-space palette that never took the offset is unchanged as well.
    // Moving by anything else is motion.
    const Vector3 sceneShift(120.0f, -40.0f, 8.0f);
    expect(!changedFrom(makePalette(movePose(pose, kNoShift - sceneShift), 1.0f), comparedRegisters, sceneShift),
           "a palette that took the scene offset");
    expect(!changedFrom(palette, comparedRegisters, sceneShift), "a component-space palette beside a scene offset");
    expect(changedFrom(makePalette(movePose(pose, kNoShift - sceneShift * 2.0f), 1.0f), comparedRegisters, sceneShift),
           "a palette that moved by twice the scene offset");
  }

  // Pairing continues the instance whose pose is nearest. Two guards that a cutscene places at one spot share the
  // mesh and the LocalToWorld, so their palettes are all that tells their histories apart.
  void testPoseDelta() {
    std::cout << "  testPoseDelta" << std::endl;

    const std::vector<Vector3> standing = { Vector3(0.0f, 0.0f, 90.0f), Vector3(20.0f, 0.0f, 140.0f),
                                            Vector3(-20.0f, 0.0f, 140.0f), Vector3(0.0f, 0.0f, 165.0f) };
    const uint32_t comparedRegisters = uint32_t(standing.size()) * ngxPassthrough::kRegistersPerBone;
    const std::vector<Vector4> standingPalette = makePalette(standing);

    const auto poseDelta = [&](const std::vector<Vector4>& bones, const std::vector<Vector4>& cachedBones) {
      return ngxPassthrough::bonePoseDelta(bones.data(), cachedBones.data(), comparedRegisters);
    };

    // The same pose lies at no distance.
    expectNear(poseDelta(standingPalette, standingPalette), 0.0, 1e-6, "an identical pose");

    // One of four bones moved by (3, 4, 0), which is 5 units, so the mean over the bones is 1.25.
    std::vector<Vector3> oneBoneMoved = standing;
    oneBoneMoved[1] = oneBoneMoved[1] + Vector3(3.0f, 4.0f, 0.0f);
    expectNear(poseDelta(makePalette(oneBoneMoved), standingPalette), 1.25, 1e-5, "one moved bone");

    // Fewer compared registers than one bone leave nothing to measure.
    expect(std::isinf(ngxPassthrough::bonePoseDelta(standingPalette.data(), standingPalette.data(), 2)),
           "a comparison without a whole bone");

    // Guard A stands while guard B crouches 60 units away in mesh space, and each moves slightly between frames.
    const std::vector<Vector3> crouching = { Vector3(60.0f, 0.0f, 50.0f), Vector3(75.0f, 10.0f, 80.0f),
                                             Vector3(45.0f, 10.0f, 80.0f), Vector3(60.0f, 5.0f, 105.0f) };
    const std::vector<Vector4> guardAPrevious = standingPalette;
    const std::vector<Vector4> guardACurrent = makePalette(movePose(standing, Vector3(1.5f, 0.0f, 0.0f)));
    const std::vector<Vector4> guardBPrevious = makePalette(crouching);
    const std::vector<Vector4> guardBCurrent = makePalette(movePose(crouching, Vector3(0.0f, -1.5f, 0.0f)));

    expectNear(poseDelta(guardACurrent, guardAPrevious), 1.5, 1e-5, "guard A's own motion");
    expect(poseDelta(guardACurrent, guardAPrevious) < poseDelta(guardACurrent, guardBPrevious),
           "guard A continues guard B's history");
    expect(poseDelta(guardBCurrent, guardBPrevious) < poseDelta(guardBCurrent, guardAPrevious),
           "guard B continues guard A's history");

    // Guard B is drawn after guard A has claimed their shared placement this frame.
    // Its palette differs from the one guard A uploaded, so it is not a repeat draw of guard A.
    expect(ngxPassthrough::bonePaletteChanged(guardBCurrent.data(), guardACurrent.data(), comparedRegisters, kNoShift,
                                              kTranslationTolerance),
           "guard B read as a repeat draw of guard A");
  }

  // A held weapon follows the hand it is attached to, so an idle sway changes its LocalToWorld by tiny amounts.
  // Mirror's Edge re-uploads a static placement exactly, so any change there is motion.
  void testPlacementHeldStill() {
    std::cout << "  testPlacementHeldStill" << std::endl;

    // Matches the tolerance the velocity capture allows a placement while a scene-wide offset is in force.
    constexpr float kOffsetTolerance = 0.05f;
    constexpr float kYaw = 0.4f;
    const Vector3 weaponPosition(19305.1f, -3015.73f, 8578.56f);
    const std::array<Vector4, 4> weapon = makePlacement(kYaw, 1.0f, weaponPosition);

    const auto heldStill = [&](const std::array<Vector4, 4>& current, const Vector3& shift, float tolerance) {
      return ngxPassthrough::placementHeldStill(current.data(), weapon.data(), shift, tolerance);
    };

    expect(heldStill(weapon, kNoShift, 0.0f), "a placement re-uploaded unchanged");

    // The smallest step a float can take at the weapon's coordinates is still motion.
    std::array<Vector4, 4> nudged = weapon;
    nudged[3].x = std::nextafter(nudged[3].x, std::numeric_limits<float>::infinity());
    expect(!heldStill(nudged, kNoShift, 0.0f), "a translation that moved by one float step");

    // A turn of a few thousandths of a degree and a scale change both fall within the same-placement test's tolerance.
    expect(!heldStill(makePlacement(kYaw + 5e-5f, 1.0f, weaponPosition), kNoShift, 0.0f), "a basis that turned slightly");
    expect(!heldStill(makePlacement(kYaw, 1.00005f, weaponPosition), kNoShift, 0.0f), "a basis that scaled slightly");

    // Where LocalToWorld takes a scene-wide offset, a placement that held still moved by that offset, give or take rounding.
    const Vector3 sceneShift(120.0f, -40.0f, 8.0f);
    expect(heldStill(makePlacement(kYaw, 1.0f, weaponPosition + sceneShift + Vector3(0.01f, 0.0f, 0.0f)), sceneShift,
                     kOffsetTolerance),
           "a placement that took the scene offset");
    expect(!heldStill(makePlacement(kYaw, 1.0f, weaponPosition + sceneShift + Vector3(0.0f, 0.2f, 0.0f)), sceneShift,
                      kOffsetTolerance),
           "a placement that moved beside the scene offset");
    expect(!heldStill(makePlacement(kYaw, 1.0f, weaponPosition + sceneShift), kNoShift, kOffsetTolerance),
           "a placement that moved by an offset that is not in force");

    // The offset only shifts translations, so its tolerance leaves the basis held to an exact match.
    expect(!heldStill(makePlacement(kYaw + 5e-5f, 1.0f, weaponPosition + sceneShift), sceneShift, kOffsetTolerance),
           "a basis that turned beside the scene offset");
  }

  // A cutscene cut that turns the camera resets history, while turning within the threshold does not.
  void testViewTurn() {
    std::cout << "  testViewTurn" << std::endl;

    const Vector3 forward = viewDirection(0.0);

    expect(!ngxPassthrough::viewTurnedBeyond(forward, forward, 45.0f), "a camera that did not turn");
    expect(!ngxPassthrough::viewTurnedBeyond(viewDirection(30.0), forward, 45.0f), "a 30 degree turn");
    expect(!ngxPassthrough::viewTurnedBeyond(viewDirection(44.5), forward, 45.0f), "a turn just inside the threshold");
    expect(ngxPassthrough::viewTurnedBeyond(viewDirection(45.5), forward, 45.0f), "a turn just past the threshold");
    expect(ngxPassthrough::viewTurnedBeyond(viewDirection(150.0), forward, 45.0f), "a reverse shot");
    expect(ngxPassthrough::viewTurnedBeyond(viewDirection(180.0), forward, 45.0f), "a 180 degree turn");

    // The view matrix axes need not have unit length.
    expect(ngxPassthrough::viewTurnedBeyond(viewDirection(60.0, 250.0f), viewDirection(0.0, 0.5f), 45.0f),
           "a large turn between scaled directions");
    expect(!ngxPassthrough::viewTurnedBeyond(viewDirection(30.0, 250.0f), viewDirection(0.0, 0.5f), 45.0f),
           "a small turn between scaled directions");

    // 0 or less disables the test, and no turn can exceed a threshold past 180 degrees.
    expect(!ngxPassthrough::viewTurnedBeyond(viewDirection(180.0), forward, 0.0f), "a disabled test");
    expect(!ngxPassthrough::viewTurnedBeyond(viewDirection(180.0), forward, -10.0f), "a negative threshold");
    expect(!ngxPassthrough::viewTurnedBeyond(viewDirection(120.0), forward, 270.0f), "a threshold past 180 degrees");

    // A direction without length has no angle to compare.
    expect(!ngxPassthrough::viewTurnedBeyond(Vector3(0.0f, 0.0f, 0.0f), forward, 45.0f), "a direction without length");
  }

  using Matrix3 = std::array<std::array<float, 3>, 3>;

  Matrix3 multiply(const Matrix3& a, const Matrix3& b) {
    Matrix3 product = {};
    for (size_t row = 0; row < 3; row++) {
      for (size_t column = 0; column < 3; column++) {
        for (size_t k = 0; k < 3; k++) {
          product[row][column] += a[row][k] * b[k][column];
        }
      }
    }
    return product;
  }

  // Returns the first three rows of a UE3 view projection for a world-to-view rotation.
  // Row i holds world axis i's contribution to clip x, y, z and w, and clipZ is the projection's clip z column.
  std::array<Vector4, 3> viewProjectionRows(const Matrix3& view, float scaleX, float scaleY, const Vector3& clipZ) {
    std::array<Vector4, 3> rows;
    for (size_t row = 0; row < 3; row++) {
      rows[row] = Vector4(view[row][0] * scaleX, view[row][1] * scaleY,
                          view[row][0] * clipZ.x + view[row][1] * clipZ.y + view[row][2] * clipZ.z,
                          view[row][2]);
    }
    return rows;
  }

  // A reflection probe mirrors the main view, then gives it an oblique near plane on the mirror, which rewrites clip z.
  void testViewProjectionHandedness() {
    std::cout << "  testViewProjectionHandedness" << std::endl;

    const float yaw = 0.6f;
    const float pitch = -0.35f;
    const Matrix3 yawRotation = { { { std::cos(yaw), std::sin(yaw), 0.0f },
                                    { -std::sin(yaw), std::cos(yaw), 0.0f },
                                    { 0.0f, 0.0f, 1.0f } } };
    const Matrix3 pitchRotation = { { { std::cos(pitch), 0.0f, std::sin(pitch) },
                                      { 0.0f, 1.0f, 0.0f },
                                      { -std::sin(pitch), 0.0f, std::cos(pitch) } } };
    // UE3's view space has x to the right, y up and z forward.
    const Matrix3 axisSwap = { { { 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } } };
    const Matrix3 view = multiply(multiply(yawRotation, pitchRotation), axisSwap);
    // A floor mirror reflects world z.
    const Matrix3 floorMirror = { { { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, -1.0f } } };
    const Matrix3 reflectedView = multiply(floorMirror, view);

    const auto handedness = [](const std::array<Vector4, 3>& rows) {
      return ngxPassthrough::viewProjectionHandedness(rows[0], rows[1], rows[2]);
    };
    const auto clipXyzDeterminant = [](const std::array<Vector4, 3>& rows) {
      return rows[0].x * (rows[1].y * rows[2].z - rows[1].z * rows[2].y) -
             rows[0].y * (rows[1].x * rows[2].z - rows[1].z * rows[2].x) +
             rows[0].z * (rows[1].x * rows[2].y - rows[1].y * rows[2].x);
    };

    constexpr float kScaleX = 1.0f;
    constexpr float kScaleY = 1.7778f;
    const Vector3 standardClipZ(0.0f, 0.0f, 1.0f);
    const Vector3 reversedClipZ(0.0f, 0.0f, -1.0f);
    const Vector3 obliqueClipZ(0.2f, -0.5f, -1.3f);

    expect(handedness(viewProjectionRows(view, kScaleX, kScaleY, standardClipZ)) > 0.0f, "the main view");
    expect(handedness(viewProjectionRows(view, kScaleX, kScaleY, reversedClipZ)) > 0.0f, "a main view with reversed depth");
    expect(handedness(viewProjectionRows(reflectedView, kScaleX, kScaleY, standardClipZ)) < 0.0f, "a mirrored view");

    // The oblique near plane turns the sign of the clip x, y and z determinant, which then reads as a main view.
    const std::array<Vector4, 3> reflection = viewProjectionRows(reflectedView, kScaleX, kScaleY, obliqueClipZ);
    expect(clipXyzDeterminant(reflection) > 0.0f, "an oblique reflection's clip z flipping the x, y and z determinant");
    expect(handedness(reflection) < 0.0f, "an oblique reflection");
  }

  // The floor samples a 1280x720 reflection target over the main view's share of a 3840x2160 scene buffer.
  // A capture that fills that share needs no copy, and one that fills the whole target needs it scaled up.
  void testReflectionCopySize() {
    std::cout << "  testReflectionCopySize" << std::endl;

    const auto copySize = [](uint32_t filled, uint32_t view, uint32_t buffer) {
      return ngxPassthrough::reflectionCopySize(filled, view, buffer);
    };

    // At full resolution the view fills the buffer and the target maps onto itself.
    expect(copySize(1280, 3840, 3840) == 1280 && copySize(720, 2160, 2160) == 720, "full resolution");
    // The game's own capture at Performance fills the view's half of the target.
    expect(copySize(640, 1920, 3840) == 1280 && copySize(360, 1080, 2160) == 720, "the game's capture at Performance");
    // A capture that fills the whole target needs a copy at Performance, Quality and Ultra Performance.
    expect(copySize(1280, 1920, 3840) == 2560 && copySize(720, 1080, 2160) == 1440, "a full capture at Performance");
    expect(copySize(1280, 2560, 3840) == 1920 && copySize(720, 1440, 2160) == 1080, "a full capture at Quality");
    expect(copySize(1280, 1280, 3840) == 3840 && copySize(720, 720, 2160) == 2160, "a full capture at Ultra Performance");
    // Balanced's 2227 pixel view rounds 2207.09 down.
    expect(copySize(1280, 2227, 3840) == 2207, "a full capture at Balanced");
    // A letterboxed view shortens only the height it shares with the buffer.
    expect(copySize(720, 810, 2160) == 1920, "a full capture in a letterboxed view");
    // An empty view or buffer has no share to fill.
    expect(copySize(1280, 0, 3840) == 0 && copySize(1280, 1920, 0) == 0, "an empty view or buffer");
  }

  bool sameRect(const ngxPassthrough::PixelRect& a, const ngxPassthrough::PixelRect& b) {
    return a.left == b.left && a.top == b.top && a.right == b.right && a.bottom == b.bottom;
  }

  ngxPassthrough::PixelRect pixelRect(int32_t left, int32_t top, int32_t right, int32_t bottom) {
    ngxPassthrough::PixelRect rect;
    rect.left = left;
    rect.top = top;
    rect.right = right;
    rect.bottom = bottom;
    return rect;
  }

  // Returns the destination of UE3's ScreenPercentage stretch, as ScaleScreenCoords and then UnScaleScreenCoords compute it.
  ngxPassthrough::PixelRect ue3StretchDestination(float screenPercentage, uint32_t width, uint32_t height) {
    const float scale = screenPercentage / 100.0f;
    const int32_t viewSizeX = std::max(1, int32_t(scale * float(width)));
    const int32_t viewSizeY = std::max(1, int32_t(scale * float(height)));
    const int32_t viewX = (int32_t(width) - viewSizeX) / 2;
    const int32_t viewY = (int32_t(height) - viewSizeY) / 2;

    const int32_t sizeX = int32_t(float(viewSizeX) / scale);
    const int32_t sizeY = int32_t(float(viewSizeY) / scale);
    const int32_t x = int32_t(float(viewX) - float(sizeX - viewSizeX) / 2.0f);
    const int32_t y = int32_t(float(viewY) - float(sizeY - viewSizeY) / 2.0f);
    return pixelRect(x, y, x + sizeX, y + sizeY);
  }

  // Returns the pixels that UE3's DrawDenormalizedQuad covers with a quad on the given rect, read back from its clip-space corners.
  ngxPassthrough::PixelRect ue3QuadPixels(const ngxPassthrough::PixelRect& rect, uint32_t width, uint32_t height) {
    constexpr float kPixelCenterOffset = 0.5f;
    const float minX = -1.0f + 2.0f * (float(rect.left) - kPixelCenterOffset) / float(width);
    const float maxX = -1.0f + 2.0f * (float(rect.right) - kPixelCenterOffset) / float(width);
    const float maxY = 1.0f - 2.0f * (float(rect.top) - kPixelCenterOffset) / float(height);
    const float minY = 1.0f - 2.0f * (float(rect.bottom) - kPixelCenterOffset) / float(height);
    return ngxPassthrough::quadPixelRect(minX, maxX, minY, maxY, width, height);
  }

  // UE3's ScreenPercentage stretch truncates its destination, so most presets leave a few backbuffer pixels uncovered.
  void testStretchShortfall() {
    std::cout << "  testStretchShortfall" << std::endl;

    // A full-target quad reads back exactly at every common resolution, despite float error.
    const uint32_t resolutions[][2] = { { 1280, 720 }, { 1920, 1080 }, { 2560, 1440 }, { 3440, 1440 }, { 3840, 2160 }, { 7680, 4320 } };
    for (const auto& resolution : resolutions) {
      const ngxPassthrough::PixelRect full = pixelRect(0, 0, int32_t(resolution[0]), int32_t(resolution[1]));
      const std::string label = std::to_string(resolution[0]) + "x" + std::to_string(resolution[1]);
      expect(sameRect(ue3QuadPixels(full, resolution[0], resolution[1]), full), "a full quad at " + label);
      expect(!ngxPassthrough::stretchMissesEdges(full, resolution[0], resolution[1]), "a full stretch at " + label);
    }

    // Ultra Performance's 1279x719 view stretches to 3837x2157 at (1, 1).
    const ngxPassthrough::PixelRect ultraPerformance = ue3StretchDestination(100.0f / 3.0f, 3840, 2160);
    expect(sameRect(ultraPerformance, pixelRect(1, 1, 3838, 2158)), "Ultra Performance's stretch destination");
    expect(sameRect(ue3QuadPixels(ultraPerformance, 3840, 2160), ultraPerformance), "Ultra Performance's stretch quad");
    expect(ngxPassthrough::stretchMissesEdges(ultraPerformance, 3840, 2160), "Ultra Performance's stretch");

    // Performance divides evenly, while Balanced and Quality each lose a pixel or two.
    expect(!ngxPassthrough::stretchMissesEdges(ue3StretchDestination(50.0f, 3840, 2160), 3840, 2160), "Performance's stretch");
    expect(ngxPassthrough::stretchMissesEdges(ue3StretchDestination(58.0f, 3840, 2160), 3840, 2160), "Balanced's stretch");
    expect(ngxPassthrough::stretchMissesEdges(ue3StretchDestination(200.0f / 3.0f, 3840, 2160), 3840, 2160), "Quality's stretch");

    // A rect further from the edges than the truncation can explain is something else.
    expect(ngxPassthrough::stretchMissesEdges(pixelRect(8, 0, 3840, 2160), 3840, 2160), "an edge 8 pixels short");
    expect(!ngxPassthrough::stretchMissesEdges(pixelRect(9, 0, 3840, 2160), 3840, 2160), "an edge 9 pixels short");
    expect(!ngxPassthrough::stretchMissesEdges(pixelRect(0, 0, 1920, 1080), 3840, 2160), "a quarter of the target");
  }

  // Returns UE3's ScreenPositionScaleBias for a view rect in a scene buffer, as FSceneRenderer computes it.
  Vector4 ue3ScreenPositionScaleBias(float x, float y, float sizeX, float sizeY, float bufferWidth, float bufferHeight) {
    constexpr float kPixelCenterOffset = 0.5f;
    return Vector4(sizeX / bufferWidth / 2.0f, sizeY / bufferHeight / -2.0f,
                   (sizeY / 2.0f + kPixelCenterOffset + y) / bufferHeight,
                   (sizeX / 2.0f + kPixelCenterOffset + x) / bufferWidth);
  }

  // The scope refreshes the region of scene colour its ScreenPositionScaleBias reads.
  void testScreenPositionRect() {
    std::cout << "  testScreenPositionRect" << std::endl;

    const auto rectFor = [](const Vector4& scaleBias, uint32_t width, uint32_t height) {
      return ngxPassthrough::screenPositionRect(scaleBias, width, height);
    };

    expect(sameRect(rectFor(ue3ScreenPositionScaleBias(0, 0, 3840, 2160, 3840, 2160), 3840, 2160), pixelRect(0, 0, 3840, 2160)),
           "a view that fills the buffer");
    expect(sameRect(rectFor(ue3ScreenPositionScaleBias(0, 0, 1279, 719, 3840, 2160), 3840, 2160), pixelRect(0, 0, 1279, 719)),
           "Ultra Performance's view in the top-left of the buffer");
    expect(sameRect(rectFor(ue3ScreenPositionScaleBias(0, 240, 3440, 1440, 3440, 1920), 3440, 1920), pixelRect(0, 240, 3440, 1680)),
           "an ultrawide view in a taller scene buffer");

    // A view that reaches past the image is clamped to it, and one wholly outside maps onto nothing.
    expect(sameRect(rectFor(ue3ScreenPositionScaleBias(-100, 0, 1000, 500, 800, 600), 800, 600), pixelRect(0, 0, 800, 500)),
           "a view reaching past the image");
    expect(sameRect(rectFor(ue3ScreenPositionScaleBias(900, 0, 100, 100, 800, 600), 800, 600), pixelRect(800, 0, 800, 100)),
           "a view outside the image");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    expect(sameRect(rectFor(Vector4(0.5f, -0.5f, nan, 0.5f), 800, 600), ngxPassthrough::PixelRect()), "a scale-bias that is not finite");
  }

  // Returns the bytes of a hex string such as "B9 F8 CB".
  std::vector<uint8_t> hexBytes(const char* pText) {
    std::vector<uint8_t> bytes;
    std::istringstream stream(pText);
    std::string token;
    while (stream >> token) {
      bytes.push_back(uint8_t(std::stoul(token, nullptr, 16)));
    }
    return bytes;
  }

  // Holds Mirror's Edge's GOG build from 0xF9BF48, where FSceneCaptureProbeReflect::CaptureScene loads GSceneRenderTargets.
  constexpr const char* kGogReflectionProbe =
    "B9 F8 CB FF 01 E8 CE CB D4 FF 8B 0D 1C CC FF 01 8B 16 8B 42 20 89 4C 24 18 8B CE FF D0 85 C0 89 44 24 28 "
    "DB 44 24 28 7D 06 D8 05 20 93 A9 01 8B 4C 24 18 DB 47 34 85 C9 DB 44 24 18 7D 06 D8 05 20 93 A9 01 DE F9 "
    "8B 15 20 CC FF 01 8B 06 89 54 24 18 8B 50 24 8B CE DE C9 D9 5C 24 28 FF D2 85 C0 89 44 24 30 DB 44 24 30 "
    "7D 06 D8 05 20 93 A9 01 8B 44 24 18 DB 47 38 85 C0 DB 44 24 18 7D 06 D8 05 20 93 A9 01 DE F9 8B 0D 1C CC "
    "FF 01 8B 16 8B 42 20 89 4C 24 18 8B CE DE C9 D9 5C 24 30 FF D0 85 C0 89 44 24 1C DB 44 24 1C 7D 06 D8 05 "
    "20 93 A9 01 8B 4C 24 18 DB 47 3C 85 C9 DB 44 24 18 7D 06 D8 05 20 93 A9 01 DE F9 8B 15 20 CC FF 01 8B 06";

  // Holds the same build from 0xF9C568, where FSceneCaptureProbePortal::CaptureScene loads GSceneRenderTargets.
  constexpr const char* kGogPortalProbe =
    "B9 F8 CB FF 01 E8 AE C5 D4 FF 8B 06 8B 50 20 8B 1D 1C CC FF 01 8B CE FF D2 85 C0 89 44 24 18 DB 44 24 18 "
    "7D 06 D8 05 20 93 A9 01 85 DB DB 47 34 89 5C 24 18 DB 44 24 18 7D 06 D8 05 20 93 A9 01 DE F9 8B 06 8B 50 "
    "24 8B 1D 20 CC FF 01 8B CE DE C9 D9 5C 24 18 FF D2 85 C0 89 44 24 28 DB 44 24 28 7D 06 D8 05 20 93 A9 01 "
    "85 DB DB 47 38 89 5C 24 28 DB 44 24 28 7D 06 D8 05 20 93 A9 01 DE F9 8B 06 8B 50 20 8B 1D 1C CC FF 01 8B "
    "CE DE C9 D9 5C 24 28 FF D2 85 C0 89 44 24 10 DB 44 24 10 7D 06 D8 05 20 93 A9 01 85 DB DB 47 3C 89 5C 24 "
    "10 DB 44 24 10 7D 06 D8 05 20 93 A9 01 DE F9 8B 06 8B 50 24 8B 1D 20 CC FF 01 8B CE DE C9 D9 5C 24 1C FF";

  // Only the reflection probe's reads are redirected, and only when they read one buffer size.
  void testReflectionProbeSites() {
    std::cout << "  testReflectionProbeSites" << std::endl;

    expect(ngxPassthrough::reflectionProbePatternBytes().size() == 0xD0, "the pattern's length");

    const std::vector<uint8_t> probe = hexBytes(kGogReflectionProbe);
    const std::vector<uint8_t> filler(37, 0xCC);
    const auto codeWith = [&](const std::vector<std::vector<uint8_t>>& parts) {
      std::vector<uint8_t> code = filler;
      for (const std::vector<uint8_t>& part : parts) {
        code.insert(code.end(), part.begin(), part.end());
        code.insert(code.end(), filler.begin(), filler.end());
      }
      return code;
    };
    const auto countSites = [](const std::vector<uint8_t>& code, ngxPassthrough::ReflectionProbeSites& sites) {
      return ngxPassthrough::findReflectionProbeSites(code.data(), code.size(), sites);
    };

    ngxPassthrough::ReflectionProbeSites sites;
    expect(countSites(codeWith({ probe }), sites) == 1, "the GOG build's probe");
    expect(sites.bufferWidthAddress == 0x01FFCC1C, "GSceneRenderTargets' buffer width");
    const size_t expectedOffsets[4] = { 37 + 0x0C, 37 + 0x8A, 37 + 0x48, 37 + 0xCC };
    for (size_t site = 0; site < 4; site++) {
      expect(sites.operandOffsets[site] == expectedOffsets[site], "operand " + std::to_string(site));
    }

    // A second copy makes the match ambiguous.
    expect(countSites(codeWith({ probe, probe }), sites) == 2, "two probes");

    // The portal probe reads the same buffer size in a different instruction order.
    expect(countSites(codeWith({ hexBytes(kGogPortalProbe) }), sites) == 0, "the portal probe");

    // An operand that reads somewhere else is not the buffer size.
    std::vector<uint8_t> strayOperand = probe;
    strayOperand[0x8A] ^= 0x10;
    expect(countSites(codeWith({ strayOperand }), sites) == 0, "an operand that disagrees");

    // The width has to sit at its offset into the object the mov ecx loads.
    std::vector<uint8_t> otherObject = probe;
    otherObject[1] ^= 0x40;
    expect(countSites(codeWith({ otherObject }), sites) == 0, "a width outside GSceneRenderTargets");

    // A span shorter than the pattern holds nothing.
    expect(ngxPassthrough::findReflectionProbeSites(probe.data(), 0xCF, sites) == 0, "a truncated span");
  }

}

int main() {
  try {
    std::cout << std::endl << "Begin NGX passthrough helper tests" << std::endl;
    testUploadedBoneRegisters();
    testPaletteChange();
    testPoseDelta();
    testPlacementHeldStill();
    testViewTurn();
    testViewProjectionHandedness();
    testReflectionCopySize();
    testStretchShortfall();
    testScreenPositionRect();
    testReflectionProbeSites();
    std::cout << "All NGX passthrough helper tests passed" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << std::endl;
    return -1;
  }

  return 0;
}
