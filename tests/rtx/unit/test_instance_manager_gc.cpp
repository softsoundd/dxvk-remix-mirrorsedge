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
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#include <iostream>
#include <vector>

#include "../../../src/dxvk/rtx_render/rtx_instance_manager.h"

namespace dxvk {
  Logger Logger::s_instance("test_instance_manager_gc.log");

  namespace {
    void require(bool condition, const char* message) {
      if (!condition) {
        throw DxvkError(message);
      }
    }
  }

  struct InstanceManagerTestAccess {
    // Garbage collection can run after draws register model candidates and before the model passes consume them.
    // The lists are compared by pointer value, so a destroyed instance is detected without dereferencing it.
    static void testCollectionKeepsOnlyLiveCandidates() {
      // Registration reads the frame ID from the device, so the test fills the lists directly and needs no device.
      InstanceManager manager(nullptr, nullptr);
      const RtInstance prototype(kInvalidInstanceId, 0);

      RtInstance* pDoomedViewModel = manager.createInstanceCopy(prototype);
      RtInstance* pDoomedPlayer = manager.createInstanceCopy(prototype);
      RtInstance* pLiveViewModel = manager.createInstanceCopy(prototype);
      RtInstance* pLivePlayer = manager.createInstanceCopy(prototype);

      // A live instance at the back of the table is swapped into each freed slot.
      // Erasing the swapped slot instead of the dying instance would remove a survivor.
      RtInstance* pLiveBack = manager.createInstanceCopy(prototype);

      // A two-pass draw registers a player model once per pass.
      manager.m_viewModelCandidates = { pDoomedViewModel, pLiveViewModel, pLiveBack };
      manager.m_playerModelInstances = { pLivePlayer, pDoomedPlayer, pLiveBack, pDoomedPlayer };

      pDoomedViewModel->markForGarbageCollection();
      pDoomedPlayer->markForGarbageCollection();
      manager.garbageCollection();

      require(manager.getActiveCount() == 3, "Collection did not destroy exactly the marked instances.");
      require(manager.m_viewModelCandidates == std::vector<RtInstance*>{ pLiveViewModel, pLiveBack },
              "The view-model candidates must keep their live entries in order and drop the collected instance.");
      require(manager.m_playerModelInstances == std::vector<RtInstance*>{ pLivePlayer, pLiveBack },
              "The player-model instances must keep their live entries in order and drop every registration of the collected instance.");

      manager.clear();
    }

    static void testCameraCutKeepsEquipmentPosition() {
      InstanceManager manager(nullptr, nullptr);
      const RtInstance prototype(kInvalidInstanceId, 0);
      RtInstance* pWeapon = manager.createInstanceCopy(prototype);
      constexpr XXH64_hash_t kSection = 1;
      const Vector3 grip(10.f, -11.f, -7.f);
      manager.m_heldEquipmentInstances[pWeapon] = 1;
      manager.m_heldEquipmentAnchors[kSection] = { grip, true };

      manager.clear(/* cameraCut = */ true);
      require(manager.getActiveCount() == 0 && manager.m_heldEquipmentInstances.empty(),
              "A camera cut must release weapon instances and all references to them.");
      const auto it = manager.m_heldEquipmentAnchors.find(kSection);
      require(it != manager.m_heldEquipmentAnchors.end() && it->second.viewModel && it->second.position == grip,
              "The rebuilt scene needs the first-person grip when both weapons are in Foreground.");

      manager.clear();
      require(manager.m_heldEquipmentAnchors.empty(), "A new scene must not inherit weapon positions from another map.");
    }
  };
}

int main() {
  try {
    dxvk::InstanceManagerTestAccess::testCollectionKeepsOnlyLiveCandidates();
    dxvk::InstanceManagerTestAccess::testCameraCutKeepsEquipmentPosition();
  } catch (const dxvk::DxvkError& error) {
    std::cerr << "TEST FAILED: " << error.message() << std::endl;
    return -1;
  } catch (const std::exception& error) {
    std::cerr << "TEST FAILED: " << error.what() << std::endl;
    return -1;
  }

  std::cout << "Instance manager garbage collection tests passed." << std::endl;
  return 0;
}
