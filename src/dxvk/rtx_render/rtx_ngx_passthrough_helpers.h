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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../../util/util_vector.h"

// Holds the NGX passthrough's decisions that need neither a device nor game state, so the unit tests can cover them.

namespace dxvk {

  namespace ngxPassthrough {

    // UE3 uploads each bone as three rows of a 3x4 matrix, and each row carries one axis of the bone's translation in w.
    constexpr uint32_t kRegistersPerBone = 3;

    // Returns how many registers from the start of a bone palette the draw's own upload wrote.
    // A register counts while its write stamp equals the draw's serial.
    // The count is rounded down to whole bones, and stays within both the declared palette and the stamp array.
    inline uint32_t countUploadedBoneRegisters(const uint32_t* pWriteStamps, uint32_t stampCount,
                                               uint32_t paletteRegister, uint32_t declaredRegisters,
                                               uint32_t drawSerial) {
      uint32_t uploadedRegisters = 0;
      while (uploadedRegisters < declaredRegisters && paletteRegister + uploadedRegisters < stampCount &&
             pWriteStamps[paletteRegister + uploadedRegisters] == drawSerial) {
        uploadedRegisters++;
      }
      return uploadedRegisters - uploadedRegisters % kRegistersPerBone;
    }

    // Returns true when a bone palette differs from a cached one within the compared registers.
    // A translation counts as unchanged when it matches either as it is or shifted by expectedTranslationShift.
    inline bool bonePaletteChanged(const Vector4* pBones, const Vector4* pCachedBones, uint32_t comparedRegisters,
                                   const Vector3& expectedTranslationShift, float translationTolerance) {
      // The rotation rows hold unit-scale values, so they are held to a much tighter tolerance than translations
      constexpr float kRotationTolerance = 1e-5f;

      for (uint32_t reg = 0; reg < comparedRegisters; reg++) {
        const Vector4 delta = pBones[reg] - pCachedBones[reg];
        if (std::abs(delta.x) > kRotationTolerance || std::abs(delta.y) > kRotationTolerance ||
            std::abs(delta.z) > kRotationTolerance) {
          return true;
        }

        const float axisShift = expectedTranslationShift[reg % kRegistersPerBone];
        if (std::abs(delta.w) > translationTolerance && std::abs(delta.w - axisShift) > translationTolerance) {
          return true;
        }
      }
      return false;
    }

    // Returns the mean distance between the bone translations of two palettes within the compared registers.
    // Characters that share a mesh and a placement differ only in this.
    // Returns infinity when the compared registers hold no whole bone.
    inline float bonePoseDelta(const Vector4* pBones, const Vector4* pCachedBones, uint32_t comparedRegisters) {
      const uint32_t comparedBones = comparedRegisters / kRegistersPerBone;
      if (comparedBones == 0) {
        return std::numeric_limits<float>::infinity();
      }

      float distanceSum = 0.0f;
      for (uint32_t bone = 0; bone < comparedBones; bone++) {
        const uint32_t reg = bone * kRegistersPerBone;
        distanceSum += length(Vector3(pBones[reg + 0].w - pCachedBones[reg + 0].w,
                                      pBones[reg + 1].w - pCachedBones[reg + 1].w,
                                      pBones[reg + 2].w - pCachedBones[reg + 2].w));
      }
      return distanceSum / float(comparedBones);
    }

    // Returns true when a placement held still between two sightings, each given as four columns with the translation last.
    // A placement that held still re-uploads its basis exactly.
    // Its translation moves by expectedTranslationShift, give or take translationTolerance.
    inline bool placementHeldStill(const Vector4* pColumns, const Vector4* pPreviousColumns,
                                   const Vector3& expectedTranslationShift, float translationTolerance) {
      for (uint32_t column = 0; column < 3; column++) {
        if (pColumns[column].x != pPreviousColumns[column].x ||
            pColumns[column].y != pPreviousColumns[column].y ||
            pColumns[column].z != pPreviousColumns[column].z) {
          return false;
        }
      }

      const Vector3 residual = (pColumns[3].xyz() - pPreviousColumns[3].xyz()) - expectedTranslationShift;
      return lengthSqr(residual) <= translationTolerance * translationTolerance;
    }

    // Returns true when the view direction turned by more than maxAngleDegrees between two frames.
    // Returns false when maxAngleDegrees is 0 or less, or when either direction has no length.
    inline bool viewTurnedBeyond(const Vector3& forward, const Vector3& previousForward, float maxAngleDegrees) {
      if (maxAngleDegrees <= 0.0f) {
        return false;
      }

      const float lengthProduct = length(forward) * length(previousForward);
      if (lengthProduct <= 1e-6f) {
        return false;
      }

      // No turn exceeds 180 degrees, and past it the cosine would fold back onto a smaller angle
      constexpr float kRadiansPerDegree = 3.14159265358979f / 180.0f;
      const float maxAngleRadians = std::min(maxAngleDegrees, 180.0f) * kRadiansPerDegree;
      return dot(forward, previousForward) < std::cos(maxAngleRadians) * lengthProduct;
    }

    // Returns the determinant of the world-to-clip x, y and w columns of a UE3 view projection, given its first three rows.
    // UE3 uploads the matrix rows, so row i holds world axis i's contribution to clip x, y, z and w.
    // The determinant is negative for a mirrored view, whatever its projection does to clip z.
    inline float viewProjectionHandedness(const Vector4& row0, const Vector4& row1, const Vector4& row2) {
      return row0.x * (row1.y * row2.w - row1.w * row2.y) -
             row0.y * (row1.x * row2.w - row1.w * row2.x) +
             row0.w * (row1.x * row2.y - row1.y * row2.x);
    }

    // Returns one axis of the copy that a planar reflection's material samples in place of the reflection target.
    // The material reads through screen-aligned UVs, which cover the main view's share of the scene buffer.
    // The capture's filled extent has to land on that share, so it is scaled by the buffer's size over the view's.
    // Returns 0 when the view or the buffer is empty.
    inline uint32_t reflectionCopySize(uint32_t filledSize, uint32_t viewSize, uint32_t bufferSize) {
      if (viewSize == 0 || bufferSize == 0) {
        return 0;
      }
      return uint32_t((uint64_t(filledSize) * bufferSize + viewSize / 2) / viewSize);
    }

    // Holds a rect of whole pixels, with right and bottom one past its last pixel.
    struct PixelRect {
      int32_t left = 0;
      int32_t top = 0;
      int32_t right = 0;
      int32_t bottom = 0;
    };

    // UE3's UnScaleScreenCoords truncates the destination of the ScreenPercentage stretch onto the backbuffer.
    // It loses fewer pixels per edge than the inverse of the view's scale, so 8 covers views down to 12.5 percent.
    constexpr int32_t kMaxStretchShortfall = 8;

    // Returns the pixels that a pre-transformed quad covers on a target, from the quad's clip-space bounds.
    // UE3 places each quad edge half a pixel before the pixel edge it covers.
    // The small bias keeps float error on an exact edge from rounding it down a pixel.
    inline PixelRect quadPixelRect(float minX, float maxX, float minY, float maxY, uint32_t width, uint32_t height) {
      const auto pixelEdge = [](float position) { return int32_t(std::floor(position + 0.5f + 0.01f)); };

      PixelRect rect;
      rect.left = pixelEdge((minX + 1.0f) * 0.5f * float(width));
      rect.top = pixelEdge((1.0f - maxY) * 0.5f * float(height));
      rect.right = pixelEdge((maxX + 1.0f) * 0.5f * float(width));
      rect.bottom = pixelEdge((1.0f - minY) * 0.5f * float(height));
      return rect;
    }

    // Returns true when a rect stops up to kMaxStretchShortfall pixels short of a target's edges without covering it.
    // At 33.3% the ScreenPercentage stretch covers 3837x2157 at (1, 1) of a 3840x2160 backbuffer.
    inline bool stretchMissesEdges(const PixelRect& rect, uint32_t width, uint32_t height) {
      const int32_t targetWidth = int32_t(width);
      const int32_t targetHeight = int32_t(height);
      const bool coversTarget = rect.left == 0 && rect.top == 0 && rect.right == targetWidth && rect.bottom == targetHeight;
      return !coversTarget &&
             std::abs(rect.left) <= kMaxStretchShortfall && std::abs(rect.top) <= kMaxStretchShortfall &&
             std::abs(targetWidth - rect.right) <= kMaxStretchShortfall &&
             std::abs(targetHeight - rect.bottom) <= kMaxStretchShortfall;
    }

    // Returns the pixels of an image that a UE3 ScreenPositionScaleBias maps the viewport's clip space onto, clamped to the image.
    // The layout is (scale U, scale V, offset V, offset U), and the offsets include UE3's D3D9 half-pixel centre.
    // Returns an empty rect when the scale-bias is not finite or maps onto nothing.
    inline PixelRect screenPositionRect(const Vector4& scaleBias, uint32_t width, uint32_t height) {
      if (!std::isfinite(scaleBias.x) || !std::isfinite(scaleBias.y) ||
          !std::isfinite(scaleBias.z) || !std::isfinite(scaleBias.w)) {
        return {};
      }

      const double scaleU = std::abs(double(scaleBias.x));
      const double scaleV = std::abs(double(scaleBias.y));
      const int64_t left = std::llround((double(scaleBias.w) - scaleU) * width - 0.5);
      const int64_t top = std::llround((double(scaleBias.z) - scaleV) * height - 0.5);
      const int64_t right = std::llround((double(scaleBias.w) + scaleU) * width - 0.5);
      const int64_t bottom = std::llround((double(scaleBias.z) + scaleV) * height - 0.5);
      if (right <= left || bottom <= top) {
        return {};
      }

      PixelRect rect;
      rect.left = int32_t(std::clamp<int64_t>(left, 0, width));
      rect.top = int32_t(std::clamp<int64_t>(top, 0, height));
      rect.right = int32_t(std::clamp<int64_t>(right, 0, width));
      rect.bottom = int32_t(std::clamp<int64_t>(bottom, 0, height));
      return rect;
    }

    // Matches FSceneCaptureProbeReflect::CaptureScene in Mirror's Edge, from its GSceneRenderTargets.Allocate call.
    // The pattern ends with the last of its four reads of the scene buffer size.
    // The wildcards hold addresses, which differ between builds.
    constexpr const char* kReflectionProbePattern =
      "B9 ?? ?? ?? ?? E8 ?? ?? ?? ?? 8B 0D ?? ?? ?? ?? 8B 16 8B 42 20 89 4C 24 18 8B CE FF D0 85 C0 89 44 24 28 "
      "DB 44 24 28 7D 06 D8 05 ?? ?? ?? ?? 8B 4C 24 18 DB 47 34 85 C9 DB 44 24 18 7D 06 D8 05 ?? ?? ?? ?? DE F9 "
      "8B 15 ?? ?? ?? ?? 8B 06 89 54 24 18 8B 50 24 8B CE DE C9 D9 5C 24 28 FF D2 85 C0 89 44 24 30 DB 44 24 30 "
      "7D 06 D8 05 ?? ?? ?? ?? 8B 44 24 18 DB 47 38 85 C0 DB 44 24 18 7D 06 D8 05 ?? ?? ?? ?? DE F9 8B 0D ?? ?? "
      "?? ?? 8B 16 8B 42 20 89 4C 24 18 8B CE DE C9 D9 5C 24 30 FF D0 85 C0 89 44 24 1C DB 44 24 1C 7D 06 D8 05 "
      "?? ?? ?? ?? 8B 4C 24 18 DB 47 3C 85 C9 DB 44 24 18 7D 06 D8 05 ?? ?? ?? ?? DE F9 8B 15 ?? ?? ?? ??";

    // The operands that read the buffer width start at these offsets into the pattern, followed by those that read its height.
    constexpr size_t kReflectionProbeOperandOffsets[4] = { 0x0C, 0x8A, 0x48, 0xCC };
    constexpr size_t kReflectionProbeWidthOperandCount = 2;
    // The mov ecx at the start of the pattern loads GSceneRenderTargets, which holds the buffer width at this offset.
    constexpr uint32_t kSceneRenderTargetsBufferWidthOffset = 0x24;

    // Returns kReflectionProbePattern's bytes, with -1 for each wildcard.
    inline const std::vector<int16_t>& reflectionProbePatternBytes() {
      static const std::vector<int16_t> bytes = [] {
        const auto nibble = [](char c) {
          return int16_t(c <= '9' ? c - '0' : c - 'A' + 10);
        };

        std::vector<int16_t> parsed;
        for (const char* pText = kReflectionProbePattern; *pText != '\0'; pText++) {
          if (*pText == ' ') {
            continue;
          }
          const int16_t value = pText[0] == '?'
            ? int16_t(-1)
            : int16_t(nibble(pText[0]) * 16 + nibble(pText[1]));
          parsed.push_back(value);
          pText++;
        }
        return parsed;
      }();
      return bytes;
    }

    struct ReflectionProbeSites {
      // Holds the operands' offsets into the scanned code, in the order of kReflectionProbeOperandOffsets.
      size_t operandOffsets[4] = {};
      // Holds the address of the scene buffer width. The height is the next dword.
      uint32_t bufferWidthAddress = 0;
    };

    // Returns how many places in a code span match kReflectionProbePattern with operands that read one buffer size.
    // The width operands have to read GSceneRenderTargets' buffer width.
    // The height operands have to read the dword after it.
    // outSites receives the first such place.
    inline uint32_t findReflectionProbeSites(const uint8_t* pCode, size_t length, ReflectionProbeSites& outSites) {
      const std::vector<int16_t>& pattern = reflectionProbePatternBytes();
      const auto readOperand = [pCode](size_t offset) {
        uint32_t operand = 0;
        std::memcpy(&operand, pCode + offset, sizeof(operand));
        return operand;
      };

      uint32_t matches = 0;
      for (size_t start = 0; length >= pattern.size() && start <= length - pattern.size(); start++) {
        size_t matched = 0;
        while (matched < pattern.size() &&
               (pattern[matched] < 0 || pCode[start + matched] == uint8_t(pattern[matched]))) {
          matched++;
        }
        if (matched != pattern.size()) {
          continue;
        }

        const uint32_t bufferWidthAddress = readOperand(start + 1) + kSceneRenderTargetsBufferWidthOffset;
        bool operandsAgree = true;
        for (size_t site = 0; site < 4; site++) {
          const uint32_t expected = bufferWidthAddress + (site < kReflectionProbeWidthOperandCount ? 0 : 4);
          operandsAgree &= readOperand(start + kReflectionProbeOperandOffsets[site]) == expected;
        }
        if (!operandsAgree) {
          continue;
        }

        if (matches++ == 0) {
          for (size_t site = 0; site < 4; site++) {
            outSites.operandOffsets[site] = start + kReflectionProbeOperandOffsets[site];
          }
          outSites.bufferWidthAddress = bufferWidthAddress;
        }
      }
      return matches;
    }

  }

}
