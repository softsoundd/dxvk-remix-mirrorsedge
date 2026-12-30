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

#include <utility>

#include "../../util/util_vector.h"

namespace dxvk {

  class RtInstance;

  // Stores the grip in view space or the body's weapon in world space when the hands are hidden.
  struct HeldEquipmentAnchor {
    Vector3 position;
    bool viewModel = false;

    // Lower scores favour the grip. The closest match to the body's last position belongs to the body.
    float scoreViewModel(const Vector3& viewPosition, const Vector3& worldPosition) const {
      return viewModel ? lengthSqr(viewPosition - position) : -lengthSqr(worldPosition - position);
    }
  };

  // Pairs copies of one section of a held mesh. See "First person and the player model" in UE3Compatibility.md.
  class HeldEquipmentCandidates {
  public:
    enum class Hands {
      Hidden,
      Intermediate,
      Foreground
    };

    struct Pair {
      RtInstance* pViewModel = nullptr;
      RtInstance* pPlayerModel = nullptr;
      bool foreground = false;
    };

    // Keep only the nearest world copy. Dropped and NPC-held copies can share its topology.
    void addWorld(RtInstance* pInstance, float distanceSq) {
      Candidate candidate = { pInstance, distanceSq };
      m_world.keepBest(candidate);
    }

    // The two skinned copies can arrive in either order, even for the same weapon.
    void addWeapon(RtInstance* pInstance, float score, bool foreground) {
      Candidate candidate = { pInstance, score, foreground };
      m_best.keepBest(candidate);
      m_other.keepBest(candidate);
    }

    Pair resolve(Hands hands) const {
      if (m_best.pInstance == nullptr) {
        return { nullptr, m_world.pInstance };
      }

      // Both copies can share a depth group after a camera cut.
      if (m_other.pInstance != nullptr) {
        return { m_best.pInstance, m_other.pInstance, m_best.foreground };
      }

      // A lone world copy of a previously held weapon may be a pickup.
      if (!m_best.foreground) {
        return {};
      }

      // Free flight and scoped zoom can leave only the body's weapon in Foreground.
      if (hands == Hands::Hidden) {
        return { nullptr, m_best.pInstance, true };
      }

      // The weapon follows the hands into Intermediate while the body can keep its copy in Foreground.
      if (hands == Hands::Intermediate && m_world.pInstance != nullptr) {
        return { m_world.pInstance, m_best.pInstance };
      }
      return { m_best.pInstance, m_world.pInstance, true };
    }

  private:
    struct Candidate {
      RtInstance* pInstance = nullptr;
      float score = 0.f;
      bool foreground = false;

      void keepBest(Candidate& other) {
        if (other.pInstance != nullptr && (pInstance == nullptr || other.score < score)) {
          std::swap(*this, other);
        }
      }
    };

    Candidate m_world;
    Candidate m_best;
    Candidate m_other;
  };

}
