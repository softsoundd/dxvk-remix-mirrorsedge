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

#include <vector>

#include "../../test_utils.h"
#include "../../../src/dxvk/rtx_render/rtx_objectpicking.h"
#include "../../../src/dxvk/rtx_render/rtx_preserved_object_picking.h"

namespace dxvk {

  Logger Logger::s_instance("test_preserved_object_picking.log");

  namespace {

    void require(bool condition, const char* message) {
      if (!condition) {
        throw DxvkError(message);
      }
    }

    void testRefreshesPickingValuesAndTracksMetadata() {
      constexpr ObjectPickingValue kPreviousPickingValue = 17;
      constexpr ObjectPickingValue kCurrentPickingValue = 83;

      RtInstance firstInstance(1, 0);
      RtInstance secondInstance(2, 1);
      firstInstance.surface.objectPickingValue = kPreviousPickingValue;
      secondInstance.surface.objectPickingValue = kPreviousPickingValue;

      const std::vector<PrimInstance> prims {
        PrimInstance(&firstInstance),
        PrimInstance(),
        PrimInstance(&secondInstance),
      };

      std::vector<RtInstance*> preservedInstances;
      uint32_t metadataTrackCount = 0;

      const bool hasInstance = preserveInstancesWithObjectPicking(
        prims,
        kCurrentPickingValue,
        [&](RtInstance& instance) {
          require(
            instance.surface.objectPickingValue == kCurrentPickingValue,
            "The current picking value must be assigned before preserving an instance.");
          preservedInstances.push_back(&instance);
        },
        [&] {
          require(
            preservedInstances.size() == 2,
            "Metadata must be tracked after every preserved instance is processed.");
          metadataTrackCount++;
        });

      require(hasInstance, "The preserved replacement should report live instances.");
      require(
        firstInstance.surface.objectPickingValue == kCurrentPickingValue,
        "The first preserved instance retained a stale picking value.");
      require(
        secondInstance.surface.objectPickingValue == kCurrentPickingValue,
        "The second preserved instance retained a stale picking value.");
      require(
        preservedInstances.size() == 2,
        "Only live mesh instances should be passed to the preserve callback.");
      require(
        metadataTrackCount == 1,
        "Texture metadata should be registered once per preserved draw.");
    }

    void testReadbackKeepsOriginalDrawHashes() {
      constexpr ObjectPickingValue kId = 0;
      constexpr ObjectPickingMap::Hashes kParticle { 11, 12, 13 };
      constexpr ObjectPickingMap::Hashes kWall { 21, kEmptyHash, 23 };
      ObjectPickingMap draws;
      require(draws.track(kId, kParticle), "The first draw must register its hashes.");
      require(draws.track(kId, kParticle), "Replacement meshes can share their original draw's ID.");
      require(!draws.track(kId, kWall), "Different hashes for the same ID must report a conflict.");

      Highlighting highlight;
      highlight.requestHighlighting(kParticle.secondaryTexture, HighlightColor::UI, 1);
      const auto selection = highlight.getRequest(draws, 1);
      require(selection.values == std::vector<ObjectPickingValue> { kId } && selection.color == HighlightColor::UI,
              "The secondary texture must highlight the original draw.");

      // The camera moves while the GPU copies the particle ID. The next frame reuses it for a wall.
      const auto readback = draws.take();
      require(draws.track(kId, kWall), "The next frame must be free to reuse the draw ID.");
      require(highlight.getRequest(draws, 2).values.empty(), "Highlighting must ignore the previous frame's IDs.");
      require(draws.getValuesForTexture(kWall.texture) == std::vector<ObjectPickingValue> { kId },
              "Highlighting must use the current draw even when its ID is zero.");
      draws.clear();

      const auto hashes = readback.getHashes(kId);
      require(hashes.texture == kParticle.texture && hashes.geometry == kParticle.geometry,
              "Delayed readback must return both hashes from the picked frame.");
      require(readback.getHashes(1).texture == kEmptyHash, "An unknown ID must not select a texture.");
    }

    void testHighlightLifetime() {
      Highlighting highlight;
      ObjectPickingMap draws;
      require(!highlight.active(0), "Picking must start idle.");

      highlight.requestHighlighting(Vector2i { 4, 8 }, HighlightColor::World, 10);
      require(highlight.active(11) && highlight.getRequest(draws, 11).pixel.has_value(),
              "A hover submitted after the picking pass must reach the next frame.");
      require(!highlight.active(12) && !highlight.getRequest(draws, 12).pixel,
              "Closing the classifier must retire both the image and the cursor highlight.");

      constexpr XXH64_hash_t texture = 71;
      draws.track(3, { texture, kEmptyHash, kEmptyHash });
      highlight.requestHighlighting(texture, HighlightColor::UI, 14);
      highlight.requestHighlighting(texture, HighlightColor::UI, 15);
      require(highlight.active(16) && !highlight.getRequest(draws, 16).values.empty(),
              "Hovering a thumbnail must refresh its highlight.");
      require(!highlight.active(17) && highlight.getRequest(draws, 17).values.empty(),
              "Leaving the texture grid must retire the thumbnail highlight.");

      const std::vector<ObjectPickingValue> ids { 3, 4 };
      highlight.requestHighlighting(&ids, HighlightColor::FromVariable, 20);
      constexpr uint32_t expiry = 20 + kMaxFramesInFlight * 2;
      require(highlight.active(expiry - 1) && highlight.getRequest(draws, expiry - 1).values == ids,
              "API highlights must retain their full in-flight window.");
      require(!highlight.active(expiry) && highlight.getRequest(draws, expiry).values.empty(),
              "An expired API highlight must release the picking image.");
    }

    void testSkipsMetadataWithoutInstances() {
      const std::vector<PrimInstance> prims {
        PrimInstance(),
        PrimInstance(),
      };

      uint32_t preserveCount = 0;
      uint32_t metadataTrackCount = 0;

      const bool hasInstance = preserveInstancesWithObjectPicking(
        prims,
        83,
        [&](RtInstance&) {
          preserveCount++;
        },
        [&] {
          metadataTrackCount++;
        });

      require(!hasInstance, "An empty replacement should not report live instances.");
      require(preserveCount == 0, "Null prims should not be preserved.");
      require(
        metadataTrackCount == 0,
        "Texture metadata should not be registered when no mesh instance was preserved.");
    }

  }

}

int main() {
  try {
    dxvk::testRefreshesPickingValuesAndTracksMetadata();
    dxvk::testReadbackKeepsOriginalDrawHashes();
    dxvk::testHighlightLifetime();
    dxvk::testSkipsMetadataWithoutInstances();
  } catch (const dxvk::DxvkError& error) {
    std::cerr << "TEST FAILED: " << error.message() << std::endl;
    return -1;
  } catch (const std::exception& error) {
    std::cerr << "TEST FAILED with exception: " << error.what() << std::endl;
    return -1;
  }

  std::cout << "All preserved object-picking tests passed." << std::endl;
  return 0;
}
