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
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "d3d9_rtx.h"
#include "d3d9_include.h"
#include "d3d9_state.h"
#include "d3d9_util.h"
#include "d3d9_buffer.h"
#include "d3d9_device.h"
#include "d3d9_shader.h"
#include "d3d9_surface.h"
#include "d3d9_texture.h"
#include "../dxvk/rtx_render/rtx_context.h"
#include "../dxvk/rtx_render/rtx_hdr_helpers.h"
#include "../dxvk/rtx_render/rtx_ngx_passthrough_helpers.h"

// Overlays tagged in rtx.d3d9.deferredUiPixelShaders, such as Mirror's Edge's sniper scope, are post-process effects.
// The post chain draws them before the scene composite, so the HUD-less copy taken after that composite would hold them,
// and frame generation and Frame Warp would warp them with the scene.
// They are captured where the chain draws them instead,
// and drawn onto the backbuffer after the HUD-less copy and DLSS-NR, below the game's UI.

namespace dxvk {
  namespace {
    // Only render target 0 is captured and replayed.
    constexpr uint32_t kOverlayRenderTargetIndex = 0;

    // A tone-mapping pass at least this large in both dimensions is the frame's display transform.
    // Eye adaptation declares the same constants, but renders 1x1.
    constexpr uint32_t kDisplayTransformMinExtent = 64;

    // Caps the logged overlay decisions per session.
    constexpr size_t kOverlayLoggedDecisionLimit = 256;

    std::string formatShaderHash(XXH64_hash_t hash) {
      return str::format("0x", std::hex, std::uppercase, std::setw(16), std::setfill('0'), hash);
    }

    // Returns the rect clamped to the extent.
    // Returns an empty rect when nothing of it lies inside.
    VkRect2D clampRect(const VkRect2D& rect, const VkExtent2D& extent) {
      const int64_t left = std::clamp<int64_t>(rect.offset.x, 0, extent.width);
      const int64_t top = std::clamp<int64_t>(rect.offset.y, 0, extent.height);
      const int64_t right = std::clamp<int64_t>(int64_t(rect.offset.x) + rect.extent.width, left, extent.width);
      const int64_t bottom = std::clamp<int64_t>(int64_t(rect.offset.y) + rect.extent.height, top, extent.height);
      return { { int32_t(left), int32_t(top) }, { uint32_t(right - left), uint32_t(bottom - top) } };
    }

    VkRect2D intersectRect(const VkRect2D& a, const VkRect2D& b) {
      const int64_t left = std::max<int64_t>(a.offset.x, b.offset.x);
      const int64_t top = std::max<int64_t>(a.offset.y, b.offset.y);
      const int64_t right = std::min<int64_t>(int64_t(a.offset.x) + a.extent.width, int64_t(b.offset.x) + b.extent.width);
      const int64_t bottom = std::min<int64_t>(int64_t(a.offset.y) + a.extent.height, int64_t(b.offset.y) + b.extent.height);
      return {
        { int32_t(left), int32_t(top) },
        { uint32_t(std::max<int64_t>(0, right - left)), uint32_t(std::max<int64_t>(0, bottom - top)) }
      };
    }

    VkRect2D toVkRect(const ngxPassthrough::PixelRect& rect) {
      return {
        { rect.left, rect.top },
        { uint32_t(std::max(0, rect.right - rect.left)), uint32_t(std::max(0, rect.bottom - rect.top)) }
      };
    }

    bool hasUsage(const Rc<DxvkImage>& image, VkImageUsageFlags usage) {
      return image != nullptr && (image->info().usage & usage) == usage;
    }

    // Returns true when the blend keeps what the render target already holds under the draw.
    bool blendKeepsTargetContent(const std::array<DWORD, RenderStateCount>& renderStates) {
      return renderStates[D3DRS_ALPHABLENDENABLE] && renderStates[D3DRS_DESTBLEND] != D3DBLEND_ZERO;
    }
  }

  void D3D9Rtx::noteNgxDisplayTransform(const DrawContext& drawContext) {
    if (m_ngxDisplayTransformDrawnThisFrame || drawContext.PrimitiveCount == 0 || drawContext.PrimitiveCount > 4 ||
        !ngxDepthTestDisabled()) {
      return;
    }

    Ue3ShaderFeatureInfo info;
    if (!tryGetBoundPixelFeatures(info) || !info.hasToneMapConstants) {
      return;
    }

    D3DVIEWPORT9 viewport = d3d9State().viewport;
    GetNgxPassthroughExpandedViewport(&viewport);
    if (viewport.Width < kDisplayTransformMinExtent || viewport.Height < kDisplayTransformMinExtent) {
      return;
    }

    m_ngxDisplayTransformDrawnThisFrame = true;
  }

  void D3D9Rtx::noteNgxSceneComposite(const DrawContext& drawContext) {
    if (m_ngxSceneCompositeViewportValid || m_ngxFrameBackbufferImage == nullptr ||
        drawContext.PrimitiveCount == 0 || drawContext.PrimitiveCount > 4 ||
        d3d9State().renderStates[D3DRS_ALPHABLENDENABLE] || !ngxDepthTestDisabled() ||
        d3d9State().renderTargets[kOverlayRenderTargetIndex] == nullptr) {
      return;
    }

    D3D9CommonTexture* pRenderTarget = d3d9State().renderTargets[kOverlayRenderTargetIndex]->GetCommonTexture();
    if (pRenderTarget == nullptr || pRenderTarget->GetImage().ptr() != m_ngxFrameBackbufferImage.ptr()) {
      return;
    }

    const uint32_t rtSamplerMask = m_parent->GetActiveRTTextures() & m_parent->m_psShaderMasks.samplerMask;
    bool samplesRenderTarget = false;
    for (const uint32_t i : bit::BitMask(rtSamplerMask)) {
      D3D9CommonTexture* pTexture = GetCommonTexture(d3d9State().textures[i]);
      if (pTexture != nullptr && pTexture->GetImage() != nullptr &&
          pTexture->GetImage().ptr() != m_ngxFrameBackbufferImage.ptr()) {
        samplesRenderTarget = true;
        break;
      }
    }

    if (!samplesRenderTarget) {
      return;
    }

    D3DVIEWPORT9 viewport = d3d9State().viewport;
    GetNgxPassthroughExpandedViewport(&viewport);
    m_ngxSceneCompositeViewport = viewport;
    m_ngxSceneCompositeDraw = m_drawCallID;
    m_ngxSceneCompositeViewportValid = true;
  }

  VkRect2D D3D9Rtx::ngxOverlayReplayRect(const VkExtent3D& backBufferExtent) const {
    const VkExtent2D extent = { backBufferExtent.width, backBufferExtent.height };
    const VkRect2D full = { { 0, 0 }, extent };

    // Late Super Resolution stretches the reduced composite over the whole backbuffer.
    const bool lateUpscale = m_ngxColorTargetImage == nullptr &&
                             (m_ngxUpscaleSourceImage != nullptr || m_ngxRuntimeUpscaleRectValid);
    if (lateUpscale || !m_ngxSceneCompositeViewportValid) {
      return full;
    }

    const D3DVIEWPORT9& viewport = m_ngxSceneCompositeViewport;
    const VkRect2D composite = clampRect({ { int32_t(viewport.X), int32_t(viewport.Y) }, { viewport.Width, viewport.Height } }, extent);
    return composite.extent.width != 0 && composite.extent.height != 0 ? composite : full;
  }

  void D3D9Rtx::emitNgxImageBlit(const Rc<DxvkImage>& srcImage, const VkRect2D& srcRect,
                                 const Rc<DxvkImage>& dstImage, const VkRect2D& dstRect) {
    if (srcImage == nullptr || dstImage == nullptr ||
        srcImage->info().sampleCount != VK_SAMPLE_COUNT_1_BIT || dstImage->info().sampleCount != VK_SAMPLE_COUNT_1_BIT ||
        srcRect.extent.width == 0 || srcRect.extent.height == 0 || dstRect.extent.width == 0 || dstRect.extent.height == 0) {
      return;
    }

    VkImageBlit blit = {};
    blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    blit.srcOffsets[0] = { srcRect.offset.x, srcRect.offset.y, 0 };
    blit.srcOffsets[1] = { srcRect.offset.x + int32_t(srcRect.extent.width), srcRect.offset.y + int32_t(srcRect.extent.height), 1 };
    blit.dstOffsets[0] = { dstRect.offset.x, dstRect.offset.y, 0 };
    blit.dstOffsets[1] = { dstRect.offset.x + int32_t(dstRect.extent.width), dstRect.offset.y + int32_t(dstRect.extent.height), 1 };

    const bool sameSize = srcRect.extent.width == dstRect.extent.width && srcRect.extent.height == dstRect.extent.height;
    const VkFilter filter = sameSize ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;

    m_parent->EmitCs([cSrcImage = srcImage, cDstImage = dstImage, blit, filter](DxvkContext* ctx) {
      ScopedGpuProfileZone(ctx, "NGX Overlay Copy");
      const VkComponentMapping identity = {
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY
      };
      ctx->blitImage(cDstImage, identity, cSrcImage, identity, blit, filter);
    });
  }

  void D3D9Rtx::logNgxOverlayDecision(const D3D9CommonShader* pPixelShader, NgxOverlayDecision decision) {
    if (pPixelShader == nullptr || m_ngxOverlayLoggedDecisions.size() >= kOverlayLoggedDecisionLimit) {
      return;
    }

    const XXH64_hash_t psHash = pPixelShader->GetBytecodeHash();
    const XXH64_hash_t key = psHash ^ (0x9E3779B97F4A7C15ull * (uint64_t(decision) + 1));
    if (!m_ngxOverlayLoggedDecisions.insert(key).second) {
      return;
    }

    const std::vector<uint8_t>& bytecode = pPixelShader->GetBytecode();
    const std::string shader = str::format("ps=", formatShaderHash(psHash), " (CRC32 0x", std::hex, std::uppercase,
                                           std::setw(8), std::setfill('0'), hdr::crc32(bytecode.data(), bytecode.size()), ")");

    std::string line;
    switch (decision) {
    case NgxOverlayDecision::Deferred:
      line = str::format("Overlay ", shader, " draws after the HUD-less copy.");
      break;
    case NgxOverlayDecision::Candidate:
      line = str::format("Overlay candidate ", shader, ". Listing it in rtx.d3d9.deferredUiPixelShaders draws it after the HUD-less copy.");
      break;
    case NgxOverlayDecision::BeforeToneMapping:
      line = str::format("Tagged overlay ", shader, " stays in place, because the game draws it before its tone mapping, on linear scene colour.");
      break;
    case NgxOverlayDecision::NothingDownstream:
      line = str::format("Tagged overlay ", shader, " stays in place, because frame generation's HUD-less input, Frame Warp and DLSS-NR are off,"
                         " and the upscaler has already run.");
      break;
    case NgxOverlayDecision::WorldGeometryOrDepthWrite:
      line = str::format("Tagged draw ", shader, " stays in place, because it writes depth or draws world geometry.");
      break;
    case NgxOverlayDecision::Unsupported:
      line = str::format("Tagged draw ", shader, " stays in place, because it is instanced, reads a stream with a zero stride,"
                         " or lacks a vertex shader or declaration to replay.");
      break;
    case NgxOverlayDecision::NoCpuVertexData:
      line = str::format("Tagged overlay ", shader, " stays in place, because its vertex or index data has no CPU copy to replay from.");
      break;
    case NgxOverlayDecision::NoSceneInput:
      line = str::format("Tagged overlay ", shader, " stays in place, because it is opaque and samples no copyable image of its target's size"
                         " that could stand in for it.");
      break;
    case NgxOverlayDecision::OverBudget:
      line = str::format("Tagged overlay ", shader, " stays in place, because it exceeds the overlay replay budget.");
      break;
    }

    Logger::info(str::format("[RTX NGX Passthrough][overlay] ", line));
  }

  bool D3D9Rtx::deferNgxOverlay(const DrawContext& drawContext) {
    if (!m_frameOptions.ngxDeferOverlays || m_ngxOverlaysReplayedThisFrame || m_ngxSceneCompositeViewportValid ||
        drawContext.PrimitiveCount == 0 || !m_parent->UseProgrammablePS() || d3d9State().pixelShader.ptr() == nullptr ||
        d3d9State().renderTargets[kOverlayRenderTargetIndex] == nullptr) {
      return false;
    }

    D3D9CommonTexture* pRenderTarget = d3d9State().renderTargets[kOverlayRenderTargetIndex]->GetCommonTexture();
    if (pRenderTarget == nullptr || pRenderTarget->GetImage() == nullptr) {
      return false;
    }

    // UE3 renders the chain's last effect straight into the backbuffer, which makes that overlay the scene composite.
    // A draw that blends onto the backbuffer instead comes after the composite, where the HUD-less copy is taken anyway.
    const bool targetsBackbuffer = m_ngxFrameBackbufferImage != nullptr &&
                                   pRenderTarget->GetImage().ptr() == m_ngxFrameBackbufferImage.ptr();
    if (targetsBackbuffer && blendKeepsTargetContent(d3d9State().renderStates)) {
      return false;
    }

    const D3D9CommonShader* pPixelShader = d3d9State().pixelShader->GetCommonShader();
    const fast_unordered_set* pTags = m_frameOptions.pDeferredUiPixelShaders;
    const bool tagged = pTags != nullptr && !pTags->empty() && pTags->find(pPixelShader->GetBytecodeHash()) != pTags->end();

    if (!tagged) {
      // UE3 draws a post-process material as one depth-off tile.
      // After the tone mapping, such a tile that declares no engine pass's names is an overlay effect.
      // For a draw into the backbuffer, only a material's own textures tell it apart from the engine's final copy.
      if (m_ngxDisplayTransformDrawnThisFrame && drawContext.PrimitiveCount <= 4 && ngxDepthTestDisabled() &&
          !d3d9State().renderStates[D3DRS_ZWRITEENABLE]) {
        Ue3ShaderFeatureInfo info;
        if (tryGetBoundPixelFeatures(info) && !ngxShaderHasPostProcessNames(info) &&
            (!targetsBackbuffer || info.hasMaterialSampler)) {
          logNgxOverlayDecision(pPixelShader, NgxOverlayDecision::Candidate);
        }
      }
      return false;
    }

    NgxDeferredOverlay overlay;
    Rc<DxvkImage> standInSource;
    VkRect2D standInSourceRect = {};
    NgxOverlayDecision decision;

    if (!m_ngxDisplayTransformDrawnThisFrame) {
      decision = NgxOverlayDecision::BeforeToneMapping;
    } else if (!m_frameOptions.ngxDlfgHudless && !m_frameOptions.ngxFrameWarp && !m_frameOptions.ngxNeuralRendering &&
               m_rtxInjectTriggered) {
      decision = NgxOverlayDecision::NothingDownstream;
    } else {
      decision = captureNgxOverlay(drawContext, overlay, standInSource, standInSourceRect);
    }

    // Dropping a composite without anything in its place would leave the backbuffer without the scene.
    if (decision == NgxOverlayDecision::Deferred && targetsBackbuffer && standInSource == nullptr) {
      decision = NgxOverlayDecision::NoSceneInput;
    }

    logNgxOverlayDecision(pPixelShader, decision);
    if (decision != NgxOverlayDecision::Deferred) {
      return false;
    }

    // An opaque overlay replaces what its target holds, so a copy of the region it samples takes its place.
    // The rest of the post chain then composites the scene without the overlay, however it alternates targets,
    // and an overlay that is the composite leaves the scene in the backbuffer.
    if (standInSource != nullptr) {
      const VkRect2D viewportRect = {
        { int32_t(overlay.viewport.X), int32_t(overlay.viewport.Y) },
        { overlay.viewport.Width, overlay.viewport.Height }
      };
      VkRect2D dstRect = clampRect(viewportRect, overlay.renderTargetExtent);

      if (d3d9State().renderStates[D3DRS_SCISSORTESTENABLE]) {
        const RECT& scissor = overlay.scissorRect;
        const VkRect2D scissorRect = {
          { int32_t(scissor.left), int32_t(scissor.top) },
          { uint32_t(std::max<LONG>(0, scissor.right - scissor.left)), uint32_t(std::max<LONG>(0, scissor.bottom - scissor.top)) }
        };
        dstRect = intersectRect(dstRect, clampRect(scissorRect, overlay.renderTargetExtent));
      }

      // The sampled region covers the viewport, so a smaller destination takes the matching part of it.
      const double scaleX = double(standInSourceRect.extent.width) / double(overlay.viewport.Width);
      const double scaleY = double(standInSourceRect.extent.height) / double(overlay.viewport.Height);
      const VkRect2D srcRect = {
        { standInSourceRect.offset.x + int32_t(std::lround((dstRect.offset.x - viewportRect.offset.x) * scaleX)),
          standInSourceRect.offset.y + int32_t(std::lround((dstRect.offset.y - viewportRect.offset.y) * scaleY)) },
        { uint32_t(std::lround(dstRect.extent.width * scaleX)), uint32_t(std::lround(dstRect.extent.height * scaleY)) }
      };

      emitNgxImageBlit(standInSource, srcRect, pRenderTarget->GetImage(), dstRect);
    }

    // The stand-in composited the scene, so the HUD-less copy and the replay come with the next backbuffer draw or frame end.
    if (targetsBackbuffer) {
      m_ngxSceneCompositeViewport = overlay.viewport;
      m_ngxSceneCompositeDraw = m_drawCallID;
      m_ngxSceneCompositeViewportValid = true;
      m_ngxHudlessSceneCompositeSeen = true;
    }

    if (claimNgxPostChainDumpLine()) {
      Logger::info(str::format("[RTX NGX Passthrough][dump] draw=", m_drawCallID,
                               " is a deferred overlay. It draws after the HUD-less copy",
                               standInSource != nullptr ? ", and a copy of its input stands in for it." : "."));
    }

    m_ngxDeferredOverlayVertexBytes += uint32_t(overlay.vertexData.size());
    m_ngxDeferredOverlays.push_back(std::move(overlay));
    return true;
  }

  D3D9Rtx::NgxOverlayDecision D3D9Rtx::captureNgxOverlay(const DrawContext& drawContext,
                                                          NgxDeferredOverlay& overlay,
                                                          Rc<DxvkImage>& standInSource,
                                                          VkRect2D& standInSourceRect) {
    if (m_ngxDeferredOverlays.size() >= kMaxNgxOverlaysPerFrame) {
      return NgxOverlayDecision::OverBudget;
    }

    if (d3d9State().renderStates[D3DRS_ZWRITEENABLE]) {
      return NgxOverlayDecision::WorldGeometryOrDepthWrite;
    }

    // UE3's FTileRenderer draws post-process materials through the Local vertex factory.
    // Such a tile never depth-tests, unlike even a small world quad.
    refreshNgxUe3VertexFactory();
    const bool overlayTile = drawContext.PrimitiveCount <= 4 && ngxDepthTestDisabled();
    if (isUe3WorldGeometryVertexFactory(m_currentUe3VertexFactory) && !overlayTile) {
      return NgxOverlayDecision::WorldGeometryOrDepthWrite;
    }

    if (!m_parent->UseProgrammableVS() || d3d9State().vertexShader.ptr() == nullptr ||
        d3d9State().vertexDecl == nullptr || m_parent->GetInstanceCount() > 1) {
      return NgxOverlayDecision::Unsupported;
    }

    uint32_t usedStreamMask = 0;
    for (const D3DVERTEXELEMENT9& element : d3d9State().vertexDecl->GetElements()) {
      if (element.Stream == 0xFF) {
        continue;
      }
      if (element.Stream >= caps::MaxStreams) {
        return NgxOverlayDecision::Unsupported;
      }
      usedStreamMask |= 1u << element.Stream;
    }

    if (usedStreamMask == 0 || (m_pNgxUpDraw != nullptr && usedStreamMask != 1u)) {
      return NgxOverlayDecision::Unsupported;
    }

    // Holds where each stream's vertices sit in CPU memory.
    struct StreamSource {
      const uint8_t* pData = nullptr;
      size_t length = 0;
      uint32_t stride = 0;
    };
    std::array<StreamSource, caps::MaxStreams> sources = {};

    // Holds each stream's offset in the interleaved vertex the replay draws with.
    std::array<uint32_t, caps::MaxStreams> streamBase = {};
    uint32_t combinedStride = 0;

    for (const uint32_t s : bit::BitMask(usedStreamMask)) {
      if ((d3d9State().streamFreq[s] & D3DSTREAMSOURCE_INSTANCEDATA) != 0) {
        return NgxOverlayDecision::Unsupported;
      }

      StreamSource& source = sources[s];
      if (m_pNgxUpDraw != nullptr) {
        source = { m_pNgxUpDraw->pVertices, m_pNgxUpDraw->vertexBytes, m_pNgxUpDraw->vertexStride };
      } else {
        const D3D9VBO& vbo = d3d9State().vertexBuffers[s];
        D3D9CommonBuffer* pBuffer = GetCommonBuffer(vbo.vertexBuffer);
        if (pBuffer == nullptr) {
          return NgxOverlayDecision::NoCpuVertexData;
        }

        const DxvkBufferSliceHandle mapped = pBuffer->GetMappedSlice();
        if (mapped.mapPtr == nullptr || vbo.offset >= mapped.length) {
          return NgxOverlayDecision::NoCpuVertexData;
        }

        source = { static_cast<const uint8_t*>(mapped.mapPtr) + vbo.offset, size_t(mapped.length - vbo.offset), vbo.stride };
      }

      if (source.pData == nullptr) {
        return NgxOverlayDecision::NoCpuVertexData;
      }
      if (source.stride == 0) {
        return NgxOverlayDecision::Unsupported;
      }

      streamBase[s] = combinedStride;
      combinedStride += source.stride;
    }

    if (combinedStride > 0xFFFF) {
      return NgxOverlayDecision::Unsupported;
    }

    overlay.primitiveType = drawContext.PrimitiveType;
    overlay.primitiveCount = drawContext.PrimitiveCount;
    overlay.indexed = bool(drawContext.Indexed);
    overlay.vertexStride = combinedStride;

    int64_t firstVertex = 0;
    uint32_t vertexCount = 0;

    if (overlay.indexed) {
      const uint32_t indexCount = GetVertexCount(drawContext.PrimitiveType, drawContext.PrimitiveCount);
      if (indexCount == 0 || indexCount > kMaxNgxOverlayIndices) {
        return NgxOverlayDecision::OverBudget;
      }

      const uint8_t* pIndexData = nullptr;
      size_t indexLength = 0;
      bool indices32 = false;

      if (m_pNgxUpDraw != nullptr) {
        pIndexData = m_pNgxUpDraw->pIndices;
        indexLength = m_pNgxUpDraw->indexBytes;
        indices32 = m_pNgxUpDraw->indices32;
      } else {
        D3D9CommonBuffer* pBuffer = GetCommonBuffer(d3d9State().indices);
        if (pBuffer == nullptr) {
          return NgxOverlayDecision::NoCpuVertexData;
        }

        const DxvkBufferSliceHandle mapped = pBuffer->GetMappedSlice();
        pIndexData = static_cast<const uint8_t*>(mapped.mapPtr);
        indexLength = size_t(mapped.length);
        indices32 = static_cast<D3D9Format>(pBuffer->Desc()->Format) == D3D9Format::INDEX32;
      }

      const uint32_t indexStride = indices32 ? 4u : 2u;
      const size_t indexByteOffset = size_t(indexStride) * drawContext.StartIndex;
      if (pIndexData == nullptr || indexByteOffset + size_t(indexStride) * indexCount > indexLength) {
        return NgxOverlayDecision::NoCpuVertexData;
      }

      // Rebases the indices onto the copied vertex window, which starts at the lowest index used.
      uint32_t minIndex = std::numeric_limits<uint32_t>::max();
      uint32_t maxIndex = 0;
      overlay.indexData.resize(indexCount);
      const auto scanAndRebase = [&](const auto* pIndices) {
        for (uint32_t i = 0; i < indexCount; i++) {
          minIndex = std::min<uint32_t>(minIndex, pIndices[i]);
          maxIndex = std::max<uint32_t>(maxIndex, pIndices[i]);
        }
        for (uint32_t i = 0; i < indexCount; i++) {
          overlay.indexData[i] = uint32_t(pIndices[i]) - minIndex;
        }
      };

      if (indices32) {
        scanAndRebase(reinterpret_cast<const uint32_t*>(pIndexData + indexByteOffset));
      } else {
        scanAndRebase(reinterpret_cast<const uint16_t*>(pIndexData + indexByteOffset));
      }

      vertexCount = maxIndex - minIndex + 1;
      firstVertex = int64_t(drawContext.BaseVertexIndex) + minIndex;
    } else {
      vertexCount = GetVertexCount(drawContext.PrimitiveType, drawContext.PrimitiveCount);
      firstVertex = drawContext.BaseVertexIndex;
    }

    if (vertexCount == 0 || firstVertex < 0) {
      return NgxOverlayDecision::NoCpuVertexData;
    }

    const size_t vertexBytes = size_t(vertexCount) * combinedStride;
    if (vertexBytes > kMaxNgxOverlayVertexBytes ||
        m_ngxDeferredOverlayVertexBytes + vertexBytes > kMaxNgxOverlayFrameVertexBytes) {
      return NgxOverlayDecision::OverBudget;
    }

    for (const uint32_t s : bit::BitMask(usedStreamMask)) {
      const StreamSource& source = sources[s];
      if (size_t(firstVertex) * source.stride + size_t(vertexCount) * source.stride > source.length) {
        return NgxOverlayDecision::NoCpuVertexData;
      }
    }

    overlay.vertexCount = vertexCount;
    overlay.vertexData.resize(vertexBytes);
    for (const uint32_t s : bit::BitMask(usedStreamMask)) {
      const StreamSource& source = sources[s];
      const uint8_t* pSrc = source.pData + size_t(firstVertex) * source.stride;
      uint8_t* pDst = overlay.vertexData.data() + streamBase[s];
      for (uint32_t i = 0; i < vertexCount; i++) {
        std::memcpy(pDst + size_t(i) * combinedStride, pSrc + size_t(i) * source.stride, source.stride);
      }
    }

    // A user-pointer quad on the reduced scene rect opens onto the upscaled target, as the device does for the game's draw.
    // This can expand the bound viewport, so it runs before the viewport is read below.
    if (m_pNgxUpDraw != nullptr) {
      RetargetNgxUpscaledPostQuad(overlay.vertexData.data(), vertexCount, combinedStride);
    }

    if (usedStreamMask == 1u) {
      overlay.replayDecl = d3d9State().vertexDecl.ptr();
    } else {
      std::vector<D3DVERTEXELEMENT9> remappedElements;
      remappedElements.reserve(d3d9State().vertexDecl->GetElements().size() + 1);
      for (const D3DVERTEXELEMENT9& element : d3d9State().vertexDecl->GetElements()) {
        if (element.Stream == 0xFF) {
          continue;
        }
        D3DVERTEXELEMENT9 remapped = element;
        remapped.Stream = 0;
        remapped.Offset = WORD(streamBase[element.Stream] + element.Offset);
        remappedElements.push_back(remapped);
      }
      remappedElements.push_back(D3DDECL_END());

      Com<IDirect3DVertexDeclaration9> remappedDecl;
      if (FAILED(m_parent->CreateVertexDeclaration(remappedElements.data(), &remappedDecl)) || remappedDecl == nullptr) {
        return NgxOverlayDecision::Unsupported;
      }
      overlay.replayDecl = remappedDecl;
    }

    overlay.vertexShader = d3d9State().vertexShader;
    overlay.pixelShader = d3d9State().pixelShader;

    // Only the constant ranges the shaders declare are kept.
    const DxsoShaderMetaInfo& vsMeta = d3d9State().vertexShader->GetCommonShader()->GetMeta();
    const DxsoShaderMetaInfo& psMeta = d3d9State().pixelShader->GetCommonShader()->GetMeta();

    const uint32_t vsFloatCount = std::min<uint32_t>(vsMeta.maxConstIndexF, caps::MaxFloatConstantsVS);
    const uint32_t psFloatCount = std::min<uint32_t>(psMeta.maxConstIndexF, caps::MaxFloatConstantsPS);
    const uint32_t vsIntCount = std::min<uint32_t>(vsMeta.maxConstIndexI, caps::MaxOtherConstants);
    const uint32_t psIntCount = std::min<uint32_t>(psMeta.maxConstIndexI, caps::MaxOtherConstants);
    const uint32_t vsBoolDwords = (std::min<uint32_t>(vsMeta.maxConstIndexB, caps::MaxOtherConstants) + 31u) / 32u;
    const uint32_t psBoolDwords = (std::min<uint32_t>(psMeta.maxConstIndexB, caps::MaxOtherConstants) + 31u) / 32u;

    overlay.vsFloatConsts.assign(d3d9State().vsConsts.fConsts, d3d9State().vsConsts.fConsts + vsFloatCount);
    overlay.psFloatConsts.assign(d3d9State().psConsts.fConsts, d3d9State().psConsts.fConsts + psFloatCount);
    overlay.vsIntConsts.assign(d3d9State().vsConsts.iConsts, d3d9State().vsConsts.iConsts + vsIntCount);
    overlay.psIntConsts.assign(d3d9State().psConsts.iConsts, d3d9State().psConsts.iConsts + psIntCount);
    overlay.vsBoolConsts.assign(d3d9State().vsConsts.bConsts, d3d9State().vsConsts.bConsts + vsBoolDwords);
    overlay.psBoolConsts.assign(d3d9State().psConsts.bConsts, d3d9State().psConsts.bConsts + psBoolDwords);

    // After an in-place upscale the device uploads a full-buffer ScreenPositionScaleBias in place of the game's.
    // The replay runs once that patch is off, so the overlay keeps the patched value.
    if (m_ngxSpsbPatchActive && m_ngxSpsbReplaceFull) {
      PatchNgxScreenPositionScaleBias(DxsoProgramTypes::VertexShader, overlay.vsFloatConsts.data(), uint32_t(overlay.vsFloatConsts.size()));
      PatchNgxScreenPositionScaleBias(DxsoProgramTypes::PixelShader, overlay.psFloatConsts.data(), uint32_t(overlay.psFloatConsts.size()));
    }

    // Every sampler the shaders use is bound on replay, including unbound ones,
    // so the replay never samples whatever the game happens to have bound by then.
    const uint32_t usedSamplerMask = m_parent->m_psShaderMasks.samplerMask | m_parent->m_vsShaderMasks.samplerMask;
    for (const uint32_t idx : bit::BitMask(usedSamplerMask)) {
      if (idx >= SamplerCount) {
        continue;
      }

      NgxDeferredOverlay::TextureBinding binding;
      binding.slot = idx;
      binding.texture = d3d9State().textures[idx];
      binding.samplerStates = d3d9State().samplerStates[idx];

      if (d3d9State().textures[idx] != nullptr && (m_parent->GetActiveRTTextures() & (1u << idx)) != 0) {
        if (D3D9CommonTexture* pTexture = GetCommonTexture(d3d9State().textures[idx])) {
          binding.renderTargetImage = pTexture->GetImage();
        }
      }

      overlay.textures.push_back(std::move(binding));
    }

    for (size_t i = 0; i < kNgxOverlayRenderStates.size(); i++) {
      overlay.renderStates[i] = d3d9State().renderStates[kNgxOverlayRenderStates[i]];
    }

    // These match the viewport and scissor BindViewportAndScissor rasterizes with, including the expansion onto an upscaled target.
    const D3DVIEWPORT9 gameViewport = d3d9State().viewport;
    D3DVIEWPORT9 viewport = gameViewport;
    const bool viewportExpanded = GetNgxPassthroughExpandedViewport(&viewport);

    RECT scissor = d3d9State().scissorRect;
    const LONG slack = LONG(kNgxViewportMatchPixels);
    if (viewportExpanded &&
        scissor.left >= LONG(gameViewport.X) - slack && scissor.top >= LONG(gameViewport.Y) - slack &&
        scissor.right <= LONG(gameViewport.X + gameViewport.Width) + slack &&
        scissor.bottom <= LONG(gameViewport.Y + gameViewport.Height) + slack &&
        scissor.right >= LONG(gameViewport.X + gameViewport.Width) - slack &&
        scissor.bottom >= LONG(gameViewport.Y + gameViewport.Height) - slack) {
      scissor = { LONG(viewport.X), LONG(viewport.Y), LONG(viewport.X + viewport.Width), LONG(viewport.Y + viewport.Height) };
    }

    overlay.viewport = viewport;
    overlay.scissorRect = scissor;

    const Rc<DxvkImage>& renderTargetImage = d3d9State().renderTargets[kOverlayRenderTargetIndex]->GetCommonTexture()->GetImage();
    const VkExtent3D& targetExtent = renderTargetImage->info().extent;
    overlay.renderTargetExtent = { targetExtent.width, targetExtent.height };

    // The scene composite shows the view rect of a scene-sized target, which a full-target viewport covers.
    // Otherwise the scene viewport is that rect, so an overlay on part of the view maps onto that part of the backbuffer.
    overlay.viewRect = { { int32_t(viewport.X), int32_t(viewport.Y) }, { viewport.Width, viewport.Height } };
    if (viewport.Width + 1 >= targetExtent.width && viewport.Height + 1 >= targetExtent.height) {
      overlay.viewRect = { { 0, 0 }, { targetExtent.width, targetExtent.height } };
    } else if (m_ngxSceneColorImage != nullptr && m_ngxSceneViewport.Width != 0 && m_ngxSceneViewport.Height != 0 &&
               m_ngxSceneColorImage->info().extent.width == targetExtent.width &&
               m_ngxSceneColorImage->info().extent.height == targetExtent.height) {
      overlay.viewRect = {
        { int32_t(m_ngxSceneViewport.X), int32_t(m_ngxSceneViewport.Y) },
        { m_ngxSceneViewport.Width, m_ngxSceneViewport.Height }
      };
    }

    if (viewport.Width == 0 || viewport.Height == 0 ||
        overlay.viewRect.extent.width == 0 || overlay.viewRect.extent.height == 0) {
      return NgxOverlayDecision::Unsupported;
    }

    // UE3 samples scene colour through ScreenPositionScaleBias, which maps the viewport onto the region it reads.
    // That region is not the viewport's when the scene buffer is larger than the target, as Mirror's Edge's 16:9 buffer is on ultrawide.
    std::optional<Vector4> screenPositionScaleBias;
    const NgxSpsbCtabReg psScaleBias = lookupNgxSpsbCtabReg(d3d9State().pixelShader->GetCommonShader());
    const NgxSpsbCtabReg vsScaleBias = lookupNgxSpsbCtabReg(d3d9State().vertexShader->GetCommonShader());
    if (psScaleBias.present && psScaleBias.reg < overlay.psFloatConsts.size()) {
      screenPositionScaleBias = overlay.psFloatConsts[psScaleBias.reg];
    } else if (vsScaleBias.present && vsScaleBias.reg < overlay.vsFloatConsts.size()) {
      screenPositionScaleBias = overlay.vsFloatConsts[vsScaleBias.reg];
    }

    // Only scene-sized render targets hold the view, so only those get a sampled region to refresh.
    // Without a scale-bias, a target of the overlay's own size shares its viewport, and a scene buffer holds the view at its origin.
    const VkRect2D viewportRect = { { int32_t(viewport.X), int32_t(viewport.Y) }, { viewport.Width, viewport.Height } };
    const VkExtent3D sceneExtent = m_ngxSceneColorImage != nullptr ? m_ngxSceneColorImage->info().extent : VkExtent3D {};
    for (NgxDeferredOverlay::TextureBinding& binding : overlay.textures) {
      if (binding.renderTargetImage == nullptr) {
        continue;
      }

      const VkExtent3D& extent = binding.renderTargetImage->info().extent;
      const bool targetSized = extent.width == targetExtent.width && extent.height == targetExtent.height;
      const bool sceneSized = extent.width == sceneExtent.width && extent.height == sceneExtent.height;
      if (!targetSized && !sceneSized) {
        continue;
      }

      VkRect2D sampledRect = screenPositionScaleBias.has_value()
        ? toVkRect(ngxPassthrough::screenPositionRect(*screenPositionScaleBias, extent.width, extent.height))
        : VkRect2D {};
      if (sampledRect.extent.width == 0 || sampledRect.extent.height == 0) {
        sampledRect = targetSized
          ? viewportRect
          : VkRect2D { { 0, 0 }, { viewport.Width, viewport.Height } };
        sampledRect = clampRect(sampledRect, { extent.width, extent.height });
      }
      binding.sampledRect = sampledRect;
    }

    // A draw that discards its target's content is opaque, and the post chain needs something in its place.
    // Skipping one that samples its own target leaves that target holding the overlay's input already.
    if (!blendKeepsTargetContent(d3d9State().renderStates)) {
      bool samplesOwnTarget = false;
      const NgxDeferredOverlay::TextureBinding* pSceneInput = nullptr;
      for (const NgxDeferredOverlay::TextureBinding& binding : overlay.textures) {
        const Rc<DxvkImage>& image = binding.renderTargetImage;
        if (image == nullptr) {
          continue;
        }

        if (image == renderTargetImage) {
          samplesOwnTarget = true;
        } else if (pSceneInput == nullptr && binding.sampledRect.extent.width != 0 && binding.sampledRect.extent.height != 0) {
          pSceneInput = &binding;
        }
      }

      if (!samplesOwnTarget) {
        if (pSceneInput == nullptr ||
            !hasUsage(pSceneInput->renderTargetImage, VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
            !hasUsage(renderTargetImage, VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
          return NgxOverlayDecision::NoSceneInput;
        }
        standInSource = pSceneInput->renderTargetImage;
        standInSourceRect = pSceneInput->sampledRect;
      }
    }

    return NgxOverlayDecision::Deferred;
  }

  bool D3D9Rtx::ensureNgxOverlayResponses(const VkExtent3D& extent) {
    if (m_ngxOverlayResponsesFailed) {
      return false;
    }

    if (m_ngxOverlayResponses[0] != nullptr) {
      const D3D9_COMMON_TEXTURE_DESC* pDesc = m_ngxOverlayResponses[0]->GetCommonTexture()->Desc();
      if (pDesc->Width == extent.width && pDesc->Height == extent.height) {
        return true;
      }
    }

    // Ten bits keep the multiplier read from the grey picture as fine as an 8-bit backbuffer shows it.
    for (Com<D3D9Surface, false>& response : m_ngxOverlayResponses) {
      Com<IDirect3DTexture9> texture;
      Com<IDirect3DSurface9> surface;
      if (FAILED(m_parent->CreateTexture(extent.width, extent.height, 1, D3DUSAGE_RENDERTARGET, D3DFMT_A2R10G10B10,
                                         D3DPOOL_DEFAULT, &texture, nullptr)) ||
          FAILED(texture->GetSurfaceLevel(0, &surface))) {
        Logger::warn("[RTX NGX Passthrough][overlay] Frame Warp holds deferred overlays still where they change the picture, "
                     "because the textures for their response to white, grey and black pictures could not be made.");
        m_ngxOverlayResponses = {};
        m_ngxOverlayResponsesFailed = true;
        return false;
      }

      response = static_cast<D3D9Surface*>(surface.ptr());
    }

    return true;
  }

  void D3D9Rtx::replayNgxDeferredOverlays() {
    ScopedCpuProfileZone();

    std::vector<NgxDeferredOverlay> overlays = std::move(m_ngxDeferredOverlays);
    m_ngxDeferredOverlays.clear();
    m_ngxDeferredOverlayVertexBytes = 0;
    m_ngxOverlaysReplayedThisFrame = true;

    if (overlays.empty()) {
      return;
    }

    // While a state block records, the replay's state changes would be recorded instead of applied.
    if (m_parent->ShouldRecord()) {
      ONCE(Logger::warn("[RTX NGX Passthrough][overlay] Deferred overlays were dropped, because a state block was being recorded."));
      return;
    }

    Com<IDirect3DSurface9> backBuffer;
    if (FAILED(m_parent->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &backBuffer)) || backBuffer == nullptr) {
      return;
    }

    D3D9CommonTexture* pBackBufferTexture = static_cast<D3D9Surface*>(backBuffer.ptr())->GetCommonTexture();
    if (pBackBufferTexture == nullptr || pBackBufferTexture->GetImage() == nullptr) {
      return;
    }

    const Rc<DxvkImage> backBufferImage = pBackBufferTexture->GetImage();
    const VkExtent3D& backBufferExtent = backBufferImage->info().extent;
    const VkRect2D replayRect = ngxOverlayReplayRect(backBufferExtent);

    // ---- Save the application state the replay overrides ----

    uint32_t maxVsFloat = 0, maxPsFloat = 0, maxVsInt = 0, maxPsInt = 0, maxVsBool = 0, maxPsBool = 0;
    uint32_t touchedTextureSlots = 0;
    for (const NgxDeferredOverlay& overlay : overlays) {
      maxVsFloat = std::max<uint32_t>(maxVsFloat, uint32_t(overlay.vsFloatConsts.size()));
      maxPsFloat = std::max<uint32_t>(maxPsFloat, uint32_t(overlay.psFloatConsts.size()));
      maxVsInt = std::max<uint32_t>(maxVsInt, uint32_t(overlay.vsIntConsts.size()));
      maxPsInt = std::max<uint32_t>(maxPsInt, uint32_t(overlay.psIntConsts.size()));
      maxVsBool = std::max<uint32_t>(maxVsBool, uint32_t(overlay.vsBoolConsts.size()));
      maxPsBool = std::max<uint32_t>(maxPsBool, uint32_t(overlay.psBoolConsts.size()));
      for (const NgxDeferredOverlay::TextureBinding& binding : overlay.textures) {
        touchedTextureSlots |= 1u << binding.slot;
      }
    }

    Com<IDirect3DVertexDeclaration9> savedDecl(d3d9State().vertexDecl.ptr());
    Com<IDirect3DVertexShader9> savedVertexShader(d3d9State().vertexShader.ptr());
    Com<IDirect3DPixelShader9> savedPixelShader(d3d9State().pixelShader.ptr());
    Com<IDirect3DSurface9> savedRenderTarget(d3d9State().renderTargets[kOverlayRenderTargetIndex].ptr());
    Com<IDirect3DSurface9> savedDepthStencil(d3d9State().depthStencil.ptr());
    Com<IDirect3DVertexBuffer9> savedStream0(d3d9State().vertexBuffers[0].vertexBuffer.ptr());
    const UINT savedStream0Offset = d3d9State().vertexBuffers[0].offset;
    const UINT savedStream0Stride = d3d9State().vertexBuffers[0].stride;
    const UINT savedStream0Freq = d3d9State().streamFreq[0];
    Com<IDirect3DIndexBuffer9> savedIndices(d3d9State().indices.ptr());

    const std::vector<Vector4> savedVsFloat(d3d9State().vsConsts.fConsts, d3d9State().vsConsts.fConsts + maxVsFloat);
    const std::vector<Vector4> savedPsFloat(d3d9State().psConsts.fConsts, d3d9State().psConsts.fConsts + maxPsFloat);
    const std::vector<Vector4i> savedVsInt(d3d9State().vsConsts.iConsts, d3d9State().vsConsts.iConsts + maxVsInt);
    const std::vector<Vector4i> savedPsInt(d3d9State().psConsts.iConsts, d3d9State().psConsts.iConsts + maxPsInt);
    const std::vector<uint32_t> savedVsBool(d3d9State().vsConsts.bConsts, d3d9State().vsConsts.bConsts + maxVsBool);
    const std::vector<uint32_t> savedPsBool(d3d9State().psConsts.bConsts, d3d9State().psConsts.bConsts + maxPsBool);

    struct SavedTextureSlot {
      uint32_t slot;
      Com<IDirect3DBaseTexture9> texture;
      std::array<DWORD, SamplerStateCount> samplerStates;
    };
    std::vector<SavedTextureSlot> savedTextureSlots;
    for (const uint32_t idx : bit::BitMask(touchedTextureSlots)) {
      SavedTextureSlot saved;
      saved.slot = idx;
      saved.texture = d3d9State().textures[idx];
      saved.samplerStates = d3d9State().samplerStates[idx];
      savedTextureSlots.push_back(std::move(saved));
    }

    std::array<DWORD, kNgxOverlayRenderStates.size()> savedRenderStates;
    for (size_t i = 0; i < kNgxOverlayRenderStates.size(); i++) {
      savedRenderStates[i] = d3d9State().renderStates[kNgxOverlayRenderStates[i]];
    }

    const D3DVIEWPORT9 savedViewport = d3d9State().viewport;
    const RECT savedScissor = d3d9State().scissorRect;

    // ---- Replay ----

    m_replayingNgxOverlays = true;

    // Depth and stencil hold nothing an overlay over the finished image could use.
    m_parent->SetDepthStencilSurface(nullptr);
    m_parent->SetStreamSourceFreq(0, 1);

    // Draws the overlays onto a render target of the backbuffer's size, each over what the target holds by then.
    const auto drawOverlays = [&](IDirect3DSurface9* pTarget, const Rc<DxvkImage>& targetImage, const char* targetName) {
      m_parent->SetRenderTarget(0, pTarget);
      const bool targetCopyable = hasUsage(targetImage, VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

      for (const NgxDeferredOverlay& overlay : overlays) {
        const double scaleX = double(replayRect.extent.width) / double(overlay.viewRect.extent.width);
        const double scaleY = double(replayRect.extent.height) / double(overlay.viewRect.extent.height);
        const auto mapX = [&](double x) {
          return double(replayRect.offset.x) + (x - double(overlay.viewRect.offset.x)) * scaleX;
        };
        const auto mapY = [&](double y) {
          return double(replayRect.offset.y) + (y - double(overlay.viewRect.offset.y)) * scaleY;
        };

        // The overlay's view rect maps onto the backbuffer rect the scene composite covered.
        const int64_t viewportLeft = std::clamp<int64_t>(std::llround(mapX(overlay.viewport.X)), 0, backBufferExtent.width - 1);
        const int64_t viewportTop = std::clamp<int64_t>(std::llround(mapY(overlay.viewport.Y)), 0, backBufferExtent.height - 1);
        const int64_t viewportRight = std::clamp<int64_t>(std::llround(mapX(double(overlay.viewport.X) + overlay.viewport.Width)),
                                                          viewportLeft + 1, backBufferExtent.width);
        const int64_t viewportBottom = std::clamp<int64_t>(std::llround(mapY(double(overlay.viewport.Y) + overlay.viewport.Height)),
                                                           viewportTop + 1, backBufferExtent.height);

        D3DVIEWPORT9 viewport = overlay.viewport;
        viewport.X = DWORD(viewportLeft);
        viewport.Y = DWORD(viewportTop);
        viewport.Width = DWORD(viewportRight - viewportLeft);
        viewport.Height = DWORD(viewportBottom - viewportTop);

        // An overlay composites over the target's image, which on the backbuffer holds DLSS-NR's result and the overlays replayed before it.
        // Each scene-sized target it samples gets that image in the region its viewport reads.
        const VkRect2D viewportRect = {
          { int32_t(viewport.X), int32_t(viewport.Y) },
          { viewport.Width, viewport.Height }
        };
        for (const NgxDeferredOverlay::TextureBinding& binding : overlay.textures) {
          const Rc<DxvkImage>& image = binding.renderTargetImage;
          if (!targetCopyable || image == nullptr || image == backBufferImage || image == targetImage ||
              binding.sampledRect.extent.width == 0 || binding.sampledRect.extent.height == 0 ||
              !hasUsage(image, VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
            continue;
          }

          emitNgxImageBlit(targetImage, viewportRect, image, binding.sampledRect);
        }

        m_parent->SetVertexDeclaration(overlay.replayDecl.ptr());
        m_parent->SetVertexShader(overlay.vertexShader.ptr());
        m_parent->SetPixelShader(overlay.pixelShader.ptr());

        if (!overlay.vsFloatConsts.empty()) {
          m_parent->SetVertexShaderConstantF(0, reinterpret_cast<const float*>(overlay.vsFloatConsts.data()), UINT(overlay.vsFloatConsts.size()));
        }
        if (!overlay.psFloatConsts.empty()) {
          m_parent->SetPixelShaderConstantF(0, reinterpret_cast<const float*>(overlay.psFloatConsts.data()), UINT(overlay.psFloatConsts.size()));
        }
        if (!overlay.vsIntConsts.empty()) {
          m_parent->SetVertexShaderConstantI(0, reinterpret_cast<const int*>(overlay.vsIntConsts.data()), UINT(overlay.vsIntConsts.size()));
        }
        if (!overlay.psIntConsts.empty()) {
          m_parent->SetPixelShaderConstantI(0, reinterpret_cast<const int*>(overlay.psIntConsts.data()), UINT(overlay.psIntConsts.size()));
        }
        for (uint32_t i = 0; i < overlay.vsBoolConsts.size(); i++) {
          m_parent->SetVertexBoolBitfield(i, ~0u, overlay.vsBoolConsts[i]);
        }
        for (uint32_t i = 0; i < overlay.psBoolConsts.size(); i++) {
          m_parent->SetPixelBoolBitfield(i, ~0u, overlay.psBoolConsts[i]);
        }

        for (const NgxDeferredOverlay::TextureBinding& binding : overlay.textures) {
          m_parent->SetStateTexture(binding.slot, binding.texture.ptr());
          for (uint32_t type = D3DSAMP_ADDRESSU; type < SamplerStateCount; type++) {
            m_parent->SetStateSamplerState(binding.slot, D3DSAMPLERSTATETYPE(type), binding.samplerStates[type]);
          }
        }

        for (size_t i = 0; i < kNgxOverlayRenderStates.size(); i++) {
          m_parent->SetRenderState(kNgxOverlayRenderStates[i], overlay.renderStates[i]);
        }
        m_parent->SetRenderState(D3DRS_ZENABLE, D3DZB_FALSE);
        m_parent->SetRenderState(D3DRS_ZWRITEENABLE, FALSE);
        m_parent->SetRenderState(D3DRS_STENCILENABLE, FALSE);

        RECT scissor;
        scissor.left = LONG(std::floor(mapX(overlay.scissorRect.left)));
        scissor.top = LONG(std::floor(mapY(overlay.scissorRect.top)));
        scissor.right = LONG(std::ceil(mapX(overlay.scissorRect.right)));
        scissor.bottom = LONG(std::ceil(mapY(overlay.scissorRect.bottom)));

        m_parent->SetViewport(&viewport);
        m_parent->SetScissorRect(&scissor);

        if (claimNgxPostChainDumpLine()) {
          Logger::info(str::format("[RTX NGX Passthrough][dump] overlay replay ps=",
                                   formatShaderHash(overlay.pixelShader->GetCommonShader()->GetBytecodeHash()),
                                   " rt=", targetName, " vp=", viewport.Width, "x", viewport.Height, " at (", viewport.X, ", ", viewport.Y, ")"));
        }

        if (overlay.indexed) {
          m_parent->DrawIndexedPrimitiveUP(overlay.primitiveType, 0, overlay.vertexCount, overlay.primitiveCount,
                                           overlay.indexData.data(), D3DFMT_INDEX32,
                                           overlay.vertexData.data(), overlay.vertexStride);
        } else {
          m_parent->DrawPrimitiveUP(overlay.primitiveType, overlay.primitiveCount,
                                    overlay.vertexData.data(), overlay.vertexStride);
        }
      }
    };

    // Frame Warp reads how the overlays scale the scene from them drawn over white, grey and black pictures.
    // See documentation/FrameWarp.md, "How it works".
    if (m_frameOptions.ngxFrameWarp && ensureNgxOverlayResponses(backBufferExtent)) {
      constexpr uint32_t kGrey = RtxFrameWarp::kOverlayResponseGreyLevel;
      constexpr std::array<D3DCOLOR, 3> kResponseFills = {
        D3DCOLOR_XRGB(255, 255, 255), D3DCOLOR_XRGB(kGrey, kGrey, kGrey), D3DCOLOR_XRGB(0, 0, 0)
      };
      constexpr std::array<const char*, 3> kResponseNames = { "white", "grey", "black" };
      std::array<Rc<DxvkImageView>, 3> responseViews;
      bool filled = true;
      for (size_t i = 0; i < m_ngxOverlayResponses.size() && filled; i++) {
        D3D9CommonTexture* pResponse = m_ngxOverlayResponses[i]->GetCommonTexture();
        filled = SUCCEEDED(m_parent->ColorFill(m_ngxOverlayResponses[i].ptr(), nullptr, kResponseFills[i]));
        if (filled) {
          drawOverlays(m_ngxOverlayResponses[i].ptr(), pResponse->GetImage(), kResponseNames[i]);
          responseViews[i] = pResponse->GetSampleView(false);
        }
      }

      // A response drawn over an unfilled picture would tell Frame Warp the overlays hide the scene.
      if (filled) {
        m_parent->EmitCs([cOverWhite = responseViews[0], cOverGrey = responseViews[1], cOverBlack = responseViews[2]](DxvkContext* ctx) {
          static_cast<RtxContext*>(ctx)->setFrameWarpOverlayResponse(cOverWhite, cOverGrey, cOverBlack);
        });
      }
    }

    drawOverlays(backBuffer.ptr(), backBufferImage, "backbuffer");

    // ---- Restore the application state ----

    if (savedRenderTarget != nullptr) {
      m_parent->SetRenderTarget(0, savedRenderTarget.ptr());
    }
    m_parent->SetDepthStencilSurface(savedDepthStencil.ptr());

    m_parent->SetVertexDeclaration(savedDecl.ptr());
    m_parent->SetVertexShader(savedVertexShader.ptr());
    m_parent->SetPixelShader(savedPixelShader.ptr());

    if (maxVsFloat != 0) {
      m_parent->SetVertexShaderConstantF(0, reinterpret_cast<const float*>(savedVsFloat.data()), maxVsFloat);
    }
    if (maxPsFloat != 0) {
      m_parent->SetPixelShaderConstantF(0, reinterpret_cast<const float*>(savedPsFloat.data()), maxPsFloat);
    }
    if (maxVsInt != 0) {
      m_parent->SetVertexShaderConstantI(0, reinterpret_cast<const int*>(savedVsInt.data()), maxVsInt);
    }
    if (maxPsInt != 0) {
      m_parent->SetPixelShaderConstantI(0, reinterpret_cast<const int*>(savedPsInt.data()), maxPsInt);
    }
    for (uint32_t i = 0; i < maxVsBool; i++) {
      m_parent->SetVertexBoolBitfield(i, ~0u, savedVsBool[i]);
    }
    for (uint32_t i = 0; i < maxPsBool; i++) {
      m_parent->SetPixelBoolBitfield(i, ~0u, savedPsBool[i]);
    }

    for (const SavedTextureSlot& saved : savedTextureSlots) {
      m_parent->SetStateTexture(saved.slot, saved.texture.ptr());
      for (uint32_t type = D3DSAMP_ADDRESSU; type < SamplerStateCount; type++) {
        m_parent->SetStateSamplerState(saved.slot, D3DSAMPLERSTATETYPE(type), saved.samplerStates[type]);
      }
    }

    for (size_t i = 0; i < kNgxOverlayRenderStates.size(); i++) {
      m_parent->SetRenderState(kNgxOverlayRenderStates[i], savedRenderStates[i]);
    }

    // Setting render target 0 resets the viewport and scissor, so these follow it.
    m_parent->SetViewport(&savedViewport);
    m_parent->SetScissorRect(&savedScissor);

    m_parent->SetStreamSource(0, savedStream0.ptr(), savedStream0Offset, savedStream0Stride);
    m_parent->SetIndices(savedIndices.ptr());
    m_parent->SetStreamSourceFreq(0, savedStream0Freq);

    m_replayingNgxOverlays = false;

    // The game's next draw uploads its constants again with the patch its own shaders take.
    m_ngxSpsbLastVsReg = -1;
    m_ngxSpsbLastPsReg = -1;
    m_parent->m_consts[DxsoProgramTypes::VertexShader].dirty = true;
    m_parent->m_consts[DxsoProgramTypes::PixelShader].dirty = true;
    m_parent->m_flags.set(D3D9DeviceFlag::DirtyViewportScissor);
  }
}
