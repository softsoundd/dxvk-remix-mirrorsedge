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
#include <cstdint>
#include <cstring>
#include <iostream>

#include "../../test_utils.h"
#include "dxvk_adapter.h"
#include "dxvk_context.h"
#include "dxvk_device.h"
#include "dxvk_instance.h"
#include "rtx_render/rtx_geometry_utils.h"
#include "test_device_guard.h"

namespace dxvk {
  Logger Logger::s_instance("test_index_cache_gpu.log");

  class IndexCopyContext final : public DxvkContext {
  public:
    using DxvkContext::DxvkContext;

    bool hasInitWrite(const Rc<DxvkBuffer>& buffer) {
      return m_initBarriers.isBufferDirty(buffer->getSliceHandle(), DxvkAccess::Read);
    }
  };

  enum class CopyCase {
    Staging,
    MultiUseSource,
    GpuWrittenSource,
    ReusedDestination,
  };

  template<typename Index>
  static void testIndexCopy(const Rc<IndexCopyContext>& ctx, CopyCase test, bool splitSubmission) {
    const auto& pDevice = ctx->getDevice();
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkDeviceSize kSliceOffset = CACHE_LINE_SIZE;
    constexpr uint32_t kIndexOffset = sizeof(uint32_t);
    constexpr VkDeviceSize kOffset = kSliceOffset + kIndexOffset;
    constexpr std::array<Index, 6> kIndices = { 0, 1, 2, 2, 1, 3 };
    constexpr VkDeviceSize kBytes = sizeof(kIndices);
    const bool gpuWritten = test == CopyCase::GpuWrittenSource;

    DxvkBufferCreateInfo info = {};
    info.size = kOffset + kBytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
    info.access = VK_ACCESS_TRANSFER_READ_BIT;
    if (test == CopyCase::MultiUseSource) {
      info.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    } else if (gpuWritten) {
      info.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.access |= VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    const auto source = pDevice->createBuffer(info, kHost, DxvkMemoryStats::Category::RTXBuffer, "Index source");
    std::memset(source->mapPtr(0), 0, info.size);
    if (gpuWritten) {
      // Moving the copy ahead of this write would cache the initial zeros.
      ctx->updateBuffer(source, kOffset, kBytes, kIndices.data());
    } else {
      std::memcpy(source->mapPtr(kOffset), kIndices.data(), kBytes);
    }

    RasterGeometry input;
    input.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    input.indexCount = uint32_t(kIndices.size());
    constexpr VkIndexType kType = sizeof(Index) == sizeof(uint16_t) ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    input.indexBuffer = RasterBuffer(DxvkBufferSlice(source, kSliceOffset, kIndexOffset + kBytes),
                                     kIndexOffset, sizeof(Index), kType);

    // The cache is padded, so the copy does not cover the entire allocation.
    info.size = align(kBytes, CACHE_LINE_SIZE);
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    RaytraceGeometry output;
    output.indexCacheBuffer = pDevice->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                   DxvkMemoryStats::Category::RTXBuffer, "Index cache");
    if (test == CopyCase::ReusedDestination) {
      // The zeros must reach the cache before the indices.
      constexpr std::array<Index, kIndices.size()> kZeros = {};
      ctx->updateBuffer(output.indexCacheBuffer, 0, kBytes, kZeros.data());
    }

    const auto address = output.indexCacheBuffer->getDeviceAddress();
    if (!address || !RtxGeometryUtils::cacheIndexDataOnGPU(ctx, input, output) ||
        address != output.indexCacheBuffer->getDeviceAddress()) {
      throw DxvkError("Failed to initialize the index cache at its original address");
    }
    const bool initWrite = ctx->hasInitWrite(output.indexCacheBuffer);
    if (splitSubmission) {
      ctx->flushCommandList();
    }

    info.size = kBytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
    const auto readback = pDevice->createBuffer(info, kHost, DxvkMemoryStats::Category::RTXBuffer, "Index readback");
    ctx->copyBuffer(readback, 0, output.indexCacheBuffer, 0, kBytes);
    ctx->emitMemoryBarrier(0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    ctx->flushCommandList();
    pDevice->waitForIdle();
    if (std::memcmp(readback->mapPtr(0), kIndices.data(), kBytes)) {
      throw DxvkError("Cached indices differ from the requested source range");
    }
    if (initWrite != (test == CopyCase::Staging)) {
      throw DxvkError("Only the first upload from read-only staging should run in the init command buffer");
    }
  }
}

int main() {
  using namespace dxvk;
  try {
    const Rc<DxvkInstance> pInstance = new DxvkInstance;
    const auto pAdapter = pInstance->enumAdapters(0);
    if (pAdapter == nullptr || !pAdapter->features().vulkan12Features.bufferDeviceAddress ||
        !pAdapter->features().khrAccelerationStructureFeatures.accelerationStructure) {
      std::cout << "Skipping index cache test: no ray tracing adapter with buffer device addresses.\n";
      return 77;
    }

    // createDevice rebuilds the feature chain but keeps the tail after Vulkan 1.2 for RTX IO.
    // The adapter's query chain already has a Vulkan 1.1 entry there.
    auto features = pAdapter->features();
    features.vulkan12Features.pNext = nullptr;

    const auto pDevice = pAdapter->createDevice(pInstance, features);
    DeviceGuard guard(pDevice.ptr());
    const Rc<IndexCopyContext> ctx = new IndexCopyContext(pDevice);
    ctx->beginRecording(pDevice->createCommandList());
    for (const auto test : { CopyCase::Staging, CopyCase::MultiUseSource,
                             CopyCase::GpuWrittenSource, CopyCase::ReusedDestination }) {
      for (bool splitSubmission : { false, true }) {
        testIndexCopy<uint16_t>(ctx, test, splitSubmission);
        testIndexCopy<uint32_t>(ctx, test, splitSubmission);
      }
    }
  } catch (const DxvkError& error) {
    std::cerr << error.message() << std::endl;
    return -1;
  }
  return 0;
}
