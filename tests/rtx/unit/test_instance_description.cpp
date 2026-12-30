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

#include <array>
#include <cstring>
#include <memory>

#include "../../test_utils.h"
#include "../../../src/dxvk/rtx_render/rtx_held_equipment.h"
#include "../../../src/dxvk/rtx_render/rtx_instance_manager.h"
#include "../../../src/dxvk/shaders/rtx/pass/instance_definitions.h"

namespace dxvk {

  Logger Logger::s_instance("test_instance_description.log");

  namespace {

    void require(bool condition, const char* message) {
      if (!condition) {
        throw DxvkError(message);
      }
    }

    // Player-model instances with billboards have a geometric mask of 0, and rays hit only their billboards.
    void testBillboardsMakeZeroMaskInstanceTraced() {
      RtInstance instance(1, 0);
      instance.getVkInstance() = {};
      instance.setFrameLastUpdated(1);

      require(!instance.isTraced(), "An instance with a zero mask and no submitted billboards is not traced.");

      instance.markTracedThroughBillboards();
      require(instance.isTraced(), "An instance whose billboards were submitted is traced although its mask is 0.");

      instance.setFrameLastUpdated(1);
      require(instance.isTraced(), "Another update on the same frame must keep the billboard record.");

      instance.setFrameLastUpdated(2);
      require(!instance.isTraced(), "The billboard record must not carry over to the next frame.");

      instance.markTracedThroughBillboards();
      instance.setHidden(true);
      require(!instance.isTraced(), "A hidden instance is not traced.");
    }

    void testViewModelDepthGroups() {
      RtInstance upper(1, 0);
      RtInstance lower(2, 1);
      upper.setFrameLastUpdated(1);
      lower.setFrameLastUpdated(1);
      DrawCallState draw;
      draw.cameraType = CameraType::ViewModel;
      require(upper.registerCamera(draw), "The upper body needs camera registration.");
      require(lower.registerCamera(draw), "The lower body needs independent camera registration.");
      require(!upper.wasDrawnInUe3Foreground() && !lower.wasDrawnInUe3Foreground(), "A view-model tag alone must keep world depth.");

      draw.isUe3ForegroundDpg = true;
      require(!upper.registerCamera(draw), "A foreground redraw must not register the same camera twice.");
      upper.setFrameLastUpdated(1);
      draw.isUe3ForegroundDpg = false;
      upper.registerCamera(draw);
      require(upper.wasDrawnInUe3Foreground() && !lower.wasDrawnInUe3Foreground(), "Foreground priority must stick to the redrawn section.");

      upper.setFrameLastUpdated(2);
      require(upper.registerCamera(draw), "The camera must register again in the next frame.");
      require(!upper.wasDrawnInUe3Foreground(), "Returning to intermediate must restore world depth immediately.");
      draw.isUe3ForegroundDpg = true;
      draw.cameraType = CameraType::Main;
      upper.registerCamera(draw);
      require(!upper.wasDrawnInUe3Foreground(), "An external camera must not promote a foreground draw.");

      upper.getVkInstance() = {};
      upper.getVkInstance().mask = OBJECT_MASK_VIEWMODEL;
      require(!upper.isViewModelVirtual(), "An intermediate section must not count as a portal copy.");
      upper.getVkInstance().mask = OBJECT_MASK_VIEWMODEL | OBJECT_MASK_UE3_FOREGROUND;
      require(!upper.isViewModelVirtual(), "A real foreground section must not count as a portal copy.");
      upper.getVkInstance().mask = OBJECT_MASK_VIEWMODEL_VIRTUAL;
      require(upper.isViewModelVirtual(), "The portal-only mask must still identify virtual instances.");
    }

    void testHeldEquipmentGeometry() {
      DrawCallState draw;
      RasterGeometry& original = draw.modifyGeometryData();
      original.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      original.vertexCount = 6;
      require(!draw.canPairHeldEquipment(), "Shared particle quads must stay out of equipment pairing.");
      original.vertexCount = 36;
      auto pReplacement = std::make_shared<RasterGeometry>();
      pReplacement->topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      pReplacement->vertexCount = 6;
      draw.overrideGeometryData(pReplacement);
      require(draw.canPairHeldEquipment() && draw.getOriginalGeometryData().vertexCount == 36 && draw.getGeometryData().vertexCount == 6,
              "A small replacement prim must retain the original weapon's eligibility.");

      draw.isUe3ForegroundDpg = true;
      require(draw.applyUe3ForegroundDpg(true) && !draw.testCategoryFlags(InstanceCategories::ViewModel),
              "A regular foreground draw must keep its external-camera demotion.");
      require(!draw.applyUe3ForegroundDpg(false) && draw.testCategoryFlags(InstanceCategories::ViewModel),
              "Regular foreground geometry must still establish a view-model camera.");
    }

    void testHeldEquipmentCopies() {
      using Hands = HeldEquipmentCandidates::Hands;
      RtInstance weapon(1, 0);
      RtInstance shadow(2, 1);
      RtInstance other(3, 2);

      // A regular view-model reference has already registered its camera.
      HeldEquipmentCandidates world;
      world.addWorld(&other, 90.f);
      world.addWorld(&shadow, 30.f);
      const auto regular = world.resolve(Hands::Foreground);
      require(regular.pViewModel == nullptr && regular.pPlayerModel == &shadow,
              "Only the nearest world copy should join the player model.");

      HeldEquipmentCandidates split;
      split.addWeapon(&weapon, 30.f, true);
      split.addWorld(&shadow, 10.f);
      const auto scoped = split.resolve(Hands::Hidden);
      require(scoped.pViewModel == nullptr && scoped.pPlayerModel == &weapon && scoped.foreground,
              "With the hands hidden, a nearby world copy must not displace the body's foreground weapon.");
      const auto standing = split.resolve(Hands::Foreground);
      require(standing.pViewModel == &weapon && standing.pPlayerModel == &shadow && standing.foreground,
              "Foreground hands must keep the foreground weapon even when the world copy is nearer.");
      const auto climbing = split.resolve(Hands::Intermediate);
      require(climbing.pViewModel == &shadow && climbing.pPlayerModel == &weapon && !climbing.foreground,
              "The weapon changes depth groups with the hands while the body can keep its copy in Foreground.");

      for (const bool reversed : { false, true }) {
        for (const bool foreground : { false, true }) {
          HeldEquipmentCandidates copies;
          copies.addWeapon(reversed ? &shadow : &weapon, reversed ? 30.f : 10.f, foreground);
          copies.addWeapon(reversed ? &weapon : &shadow, reversed ? 10.f : 30.f, foreground);
          copies.addWorld(&other, 5.f);
          const auto returning = copies.resolve(foreground ? Hands::Foreground : Hands::Intermediate);
          require(returning.pViewModel == &weapon && returning.pPlayerModel == &shadow && returning.foreground == foreground,
                  "Both copies must pair in either draw order and depth group, leaving nearby weapons alone.");
        }
      }

      HeldEquipmentCandidates nearby;
      nearby.addWeapon(&other, 50.f, false);
      nearby.addWeapon(&shadow, 30.f, false);
      nearby.addWeapon(&weapon, 10.f, false);
      const auto intermediate = nearby.resolve(Hands::Intermediate);
      require(intermediate.pViewModel == &weapon && intermediate.pPlayerModel == &shadow && !intermediate.foreground,
              "A dropped weapon drawn first in Intermediate must yield to the two closer matches.");

      HeldEquipmentCandidates single;
      single.addWeapon(&weapon, 15.f, true);
      const auto external = single.resolve(Hands::Hidden);
      require(external.pViewModel == nullptr && external.pPlayerModel == &weapon && external.foreground,
              "The body's lone weapon must stay with the player in free flight.");
      const auto unpaired = single.resolve(Hands::Foreground);
      require(unpaired.pViewModel == &weapon && unpaired.pPlayerModel == nullptr && unpaired.foreground,
              "A foreground weapon must remain visible if its shadow copy was culled.");

      HeldEquipmentCandidates dropped;
      dropped.addWeapon(&weapon, 15.f, false);
      const auto pickup = dropped.resolve(Hands::Intermediate);
      require(pickup.pViewModel == nullptr && pickup.pPlayerModel == nullptr,
              "A single world copy of a previous weapon may be a pickup.");
    }

    void testHeldEquipmentAnchors() {
      // The body can put the stock closer to the camera than the actual first-person grip.
      const Vector3 grip(15.f, -9.f, -2.f);
      const Vector3 stock(10.f, -10.f, -6.f);
      const Vector3 eye(500.f, 300.f, 200.f);
      const HeldEquipmentAnchor freeflight = { eye + stock, false };
      require(freeflight.scoreViewModel(grip, eye + grip) < freeflight.scoreViewModel(stock, eye + stock),
              "Returning from free flight must leave the weapon at the last body position on the body.");

      const HeldEquipmentAnchor firstPerson = { grip, true };
      const Vector3 crouchedEye = eye - Vector3(0.f, 0.f, 50.f);
      require(firstPerson.scoreViewModel(grip, crouchedEye + grip) < firstPerson.scoreViewModel(stock, crouchedEye + stock),
              "The first-person weapon must follow the eye when it moves.");
    }

    void testPreservedHeldEquipment() {
      RtInstance weapon(1, 0);
      weapon.getVkInstance() = {};
      weapon.setFrameLastUpdated(1);
      weapon.getVkInstance().mask = OBJECT_MASK_OPAQUE;
      weapon.registerHeldViewModel(true);
      weapon.getVkInstance().mask = 0;
      weapon.setCustomIndexBit(CUSTOM_INDEX_IS_VIEW_MODEL, true);
      weapon.setFrameLastUpdated(1);
      require(weapon.isViewModelReference() && weapon.wasDrawnInUe3Foreground() && weapon.isCameraRegistered(CameraType::ViewModel),
              "The view-model reference must stay hidden for the rest of its frame.");

      weapon.setFrameLastUpdated(2);
      require(!weapon.isViewModel() && !weapon.wasDrawnInUe3Foreground() && !weapon.isCameraRegistered(CameraType::ViewModel) &&
              weapon.getVkInstance().mask == OBJECT_MASK_OPAQUE,
              "An unchanged weapon must be eligible for pairing again in the next frame.");
      weapon.registerHeldPlayerModel();
      require(weapon.getVkInstance().mask == OBJECT_MASK_PLAYER_MODEL, "The body copy must retain its shadow mask.");
      weapon.setFrameLastUpdated(3, /* hasDraw = */ false);
      require(!weapon.getVkInstance().mask, "Retaining an instance without a new pose must not reveal a stale weapon.");
      weapon.setFrameLastUpdated(4);
      require(weapon.getVkInstance().mask == OBJECT_MASK_OPAQUE, "The next draw must recover the original world mask.");
    }

    void testPlayerShadowSurfaceFlag() {
      RtSurface surface = {};
      surface.positionBufferIndex = 0;
      surface.clipPlane = Vector4(0.f);
      std::array<unsigned char, kSurfaceGPUSize> packed = {};

      // Surface.data13.z stores the player flag next to the color stream flag.
      constexpr size_t kTextureFlagsOffset = 13 * 16 + 2 * sizeof(uint32_t);
      for (const bool isPlayer : { true, false }) {
        for (const bool useColor : { true, false }) {
          surface.color0IsTexcoord = useColor;
          size_t offset = 0;
          surface.writeGPUData(packed.data(), offset, SIZE_MAX, 0, MATERIAL_INDEX_INVALID, eyeDataIndexInvalid, isPlayer);
          require(offset == kSurfaceGPUSize, "The player flag must fit in the existing surface layout.");

          uint32_t flags;
          std::memcpy(&flags, packed.data() + kTextureFlagsOffset, sizeof(flags));
          require(((flags >> 31) & 1u) == isPlayer, "Only solid player surfaces may receive the shadow fade.");
          require(((flags >> 30) & 1u) == useColor, "Player shadows must preserve the color stream flag.");
        }
      }
    }

    bool contains(const std::string& text, const char* pPart) {
      return text.find(pPart) != std::string::npos;
    }

    // Each detail level adds members to the level below it, grouped into nested objects.
    void testInstanceJsonDetailLevels() {
      RtInstance instance(42, 0);
      instance.getVkInstance() = {};
      instance.setHidden(true);
      instance.billboardIndices = { 4, 5, 6, 7, 8, 9, 10 };

      const std::string summary = instance.asJson(InstanceDetailLevel::Summary, nullptr, str::kJsonCompact);
      require(summary.rfind("{\"instanceId\":42,\"drawCallId\":0,\"hashInfo\":{\"meshHash\":\"", 0) == 0 && summary.back() == '}',
              "The instance is one object that opens with its identity.");
      require(contains(summary, "\"materialHash\":\"") && contains(summary, "\"flags\":{\"hidden\":true,\"traced\":false}"),
              "The summary holds both original hashes and the hidden and traced flags.");
      require(!contains(summary, "\"replacement\""), "The replacement object is left out without an asset replacer.");
      require(!contains(summary, "\"transform\"") && !contains(summary, "\"cameras\"") && !contains(summary, "\"vulkan\""),
              "The summary holds no members of the higher levels.");
      require(!contains(summary, "distance") && !contains(summary, "\"screen\""), "The instance holds no frame data.");
      require(summary.find('\n') == std::string::npos, "A compact instance stays on one line.");

      const std::string standard = instance.asJson(InstanceDetailLevel::Standard, nullptr, str::kJsonCompact);
      require(contains(standard, "\"ageFrames\":") &&
              contains(standard, "\"transform\":{\"worldPosition\":[0,0,0],\"prevWorldPosition\":[") &&
              contains(standard, ",\"world\":[0,0,0,0,"),
              "The standard level adds the age, the current and previous positions and the transform.");
      require(!contains(standard, "\"prevWorld\":"), "The previous transform's matrix is left to the full level.");
      require(contains(standard, "\"material\":{\"alphaBlend\":") && contains(standard, "\"viewModel\":{\"isViewModel\":false}"),
              "The standard level adds the material and view-model groups.");
      require(contains(standard, "\"cameras\":[]"), "An instance no camera drew this frame has an empty camera list.");
      require(contains(standard, "\"isPlayerModel\":false") && contains(standard, "\"categoryFlags\":"),
              "The standard level adds the remaining flags and the categories.");
      require(contains(standard, "\"geometry\":{\"linkedBlas\":false}"),
              "An instance without a BLAS says so, and leaves out the texture hash and the counts.");
      require(!contains(standard, "\"vulkan\"") && !contains(standard, "\"surface\"") && !contains(standard, "isMarkedForGC"),
              "The standard level holds none of the renderer's bookkeeping.");

      const std::string full = instance.asJson(InstanceDetailLevel::Full, nullptr, str::kJsonCompact);
      require(contains(full, "\"vectorIndex\":0,\"frames\":{\"created\":") && contains(full, "\"vulkan\":{\"mask\":0,"),
              "The full level adds the renderer's bookkeeping in its own groups.");
      require(contains(full, "\"instanceMaterialHash\":\"") && contains(full, "\"geometry\":{\"linkedBlas\":false,\"flags\":") &&
              contains(full, ",\"prevWorld\":["),
              "The full level adds members to the groups of the lower levels.");
      require(contains(full, "\"indicesCount\":7,\"firstIndices\":[4,5,6,7,8]"),
              "A long list gives its size and its first five entries.");
      require(contains(full, "\"isMarkedForGC\":false"), "The full level holds the instance's own flags.");
      require(contains(full, "\"surface\":{\"previousIndex\":"),
              "An instance that is not in the frame's surfaces leaves out its surface index.");
    }

    // printDebugInfo logs the full level across lines.
    void testInstanceJsonIndented() {
      RtInstance instance(42, 0);
      instance.getVkInstance() = {};
      const std::string json = instance.asJson(InstanceDetailLevel::Full, nullptr, 0);

      require(json.rfind("{\n  \"instanceId\": 42,\n  \"drawCallId\": 0,\n", 0) == 0, "Each member is on its own indented line.");
      require(contains(json, "\n  \"transform\": {\n    \"worldPosition\": [0, 0, 0],\n") &&
              contains(json, "\n    \"world\": [\n      0, 0, 0, 0,\n      0, 0, 0, 0,\n"),
              "A nested object indents one level deeper, and a matrix writes one column per line.");
      require(contains(json, "\n    ]\n  },\n") && json.substr(json.size() - 2) == "\n}",
              "Each nested value closes at the indentation of the member that opened it.");
    }

  }

}

int main() {
  try {
    dxvk::testBillboardsMakeZeroMaskInstanceTraced();
    dxvk::testViewModelDepthGroups();
    dxvk::testHeldEquipmentGeometry();
    dxvk::testHeldEquipmentCopies();
    dxvk::testHeldEquipmentAnchors();
    dxvk::testPreservedHeldEquipment();
    dxvk::testPlayerShadowSurfaceFlag();
    dxvk::testInstanceJsonDetailLevels();
    dxvk::testInstanceJsonIndented();
  } catch (const dxvk::DxvkError& error) {
    std::cerr << "TEST FAILED: " << error.message() << std::endl;
    return -1;
  } catch (const std::exception& error) {
    std::cerr << "TEST FAILED with exception: " << error.what() << std::endl;
    return -1;
  }

  std::cout << "All instance description tests passed." << std::endl;
  return 0;
}
