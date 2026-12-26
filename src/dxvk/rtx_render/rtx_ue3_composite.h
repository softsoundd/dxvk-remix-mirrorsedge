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

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "rtx_mipmap.h"
#include "rtx_texture.h"
#include "../dxvk_sampler.h"
#include "../dxvk_shader.h"
#include "../../util/util_fast_cache.h"
#include "../../util/util_vector.h"

namespace dxvk {

  struct DrawCallState;

  // The bake's vertex shader draws two quads of opposite winding, so whichever face the game's
  // cull mode keeps covers the target.
  constexpr uint32_t kUe3CompositeBakeVertexCount = 12;

  // Holds everything a composite bake (rtx.ue3CompositeMaterialTextures) needs that the CS thread cannot
  // read from the draw state bound for it. It is built once per key on the application thread and shared
  // by every draw of that key. See "Composite materials" in UE3Compatibility.md.
  struct Ue3CompositeBakeRequest {
    // Hashes every input the bake reads, so a different key is a different bake.
    XXH64_hash_t key = kEmptyHash;
    // Hashes the material, pixel shader and UV set. A new bake supersedes older layouts of the same lineage.
    XXH64_hash_t lineage = kEmptyHash;
    XXH64_hash_t materialHash = kEmptyHash;
    XXH64_hash_t textureSetShaderHash = kEmptyHash;
    XXH64_hash_t pickTextureHash = kEmptyHash;
    uint32_t width = 0;
    uint32_t height = 0;
    // Spans one repeat of every layer, in the interpolant UV the pixel shader reads.
    Vector2 period = Vector2(1.0f, 1.0f);
    // Is set when a pass renders the emission alone, which is taken out of the Emissive + Diffuse the main pass renders.
    bool emissivePass = false;
    // Is set when the emission is also kept as the emissive texture, rather than only taken out of the albedo
    // (Ue3CompositeDomain::storeEmission).
    bool storeEmission = false;
    // Is set when no texture layer emits, so the emission is the same over the whole bake and one texel of it
    // is rendered and kept.
    bool uniformEmission = false;
    // Is set when the albedo is the material's whole emission, as an unlit material's output is in UE3.
    // An unlit draw that multiplies keeps an alpha blend in its albedo instead.
    bool albedoIsEmission = false;
    // Is set when the main pass's alpha marks the texels the shader did not clip.
    bool coverageFromAlpha = false;
    // Is Ue3CompositeDomain::multiplyScale. A multiplying draw's albedo is encoded as an alpha blend.
    float multiplyScale = 0.0f;
    // Is set when the draw blends by the shader's alpha, which the albedo's alpha keeps as opacity.
    bool opacityAlpha = false;
    // Is set when the material animates. Its bake re-renders in place every frame from the draw's constants,
    // within rtx.d3d9.ue3CompositeLiveBakeTexelsPerFrame.
    bool live = false;

    struct ConstantOverride {
      uint32_t reg = 0;
      Vector4 diffusePass;
      Vector4 emissivePass;
    };
    // Lists the pixel shader float registers set for each pass.
    std::vector<ConstantOverride> constants;
    uint32_t psConstantBufferSlot = 0;
    // Is the byte offset of the float registers in the bound constant buffer.
    uint32_t psFloatConstantsOffset = 0;
    // Lists the resource slots bound to white for the bake, which hold the simple lightmap compile's lightmap.
    std::vector<uint32_t> whiteTextureSlots;
    // Lists the resource slots bound to a flat normal for the bake, which hold a flow layer's samples
    // (rtx.d3d9.ue3FlowLayers). The surface scrolls them over the bake instead.
    std::vector<uint32_t> flatNormalTextureSlots;

    // Describes a layer sampled separately at the hit. The extra pass binds it white.
    // The main pass binds a scalar mask black, but keeps the average of a secondary RGB factor for captures.
    struct Mask {
      uint32_t slot = 0;
      // Holds the game's texture as a unorm view. `isSrgb` says whether the game samples it decoded.
      TextureRef texture;
      bool isSrgb = false;
      bool secondaryUv = false;
      uint8_t channel = 0;
      uint8_t degree = 1;
      // Maps bake UV to the mask's UV as (scale U, scale V, offset U, offset V).
      Vector4 transform = Vector4(1.0f, 1.0f, 0.0f, 0.0f);
      // Holds how many of the bake's repeats a capture bakes the mask in over along each axis.
      // Holds 0 on an axis without such a number of repeats.
      Vector2i captureRepeat = Vector2i(0, 0);
    };
    std::optional<Mask> mask;
    Rc<DxvkShader> vertexShader;
    // Replaces vertexShader for the emission pass when its interpolants differ, as the simple vertex lightmap
    // compile's black lighting does.
    Rc<DxvkShader> emissiveVertexShader;
    // Lists the layers with their tilings, for the log and the dev menu.
    std::string description;

    void applySurfaceUvs(DrawCallState& draw) const;
  };

  class Ue3CompositeBaker {
  public:
    struct Entry {
      RtxMipmap::Resource albedo;
      RtxMipmap::Resource emissive;
      // The white pass supplies the base for secondary detail or the endpoint of a scalar mask.
      // Only quadratic masks need the half pass.
      RtxMipmap::Resource maskedAlbedo;
      RtxMipmap::Resource maskedHalfAlbedo;
      std::optional<Ue3CompositeBakeRequest::Mask> mask;
      // Is set when the albedo holds a multiply as a colour and opacity, which the surface alpha blends.
      bool alphaBlend = false;
      // Is Ue3CompositeBakeRequest::coverageFromAlpha.
      bool coverage = false;
      // Is Ue3CompositeBakeRequest::albedoIsEmission.
      bool albedoIsEmission = false;
      // Is Ue3CompositeBakeRequest::live.
      bool live = false;
      // These hold a live bake's pass targets, which it renders into again every frame.
      Resources::Resource passTarget;
      Resources::Resource emissivePassTarget;
      Rc<DxvkSampler> sampler;
      // Hashes the key and the bake's generation. The surface's material identity carries it, so the
      // preserve path rebinds when a key bakes again.
      XXH64_hash_t identity = kEmptyHash;
      VkDeviceSize bytes = 0;
      uint32_t lastUsedFrame = 0;
      uint32_t bakedFrame = 0;
      // Is set when a newer bake of the same lineage exists. This one is released once no draw uses it.
      bool superseded = false;
      XXH64_hash_t lineage = kEmptyHash;
      XXH64_hash_t materialHash = kEmptyHash;
      XXH64_hash_t pickTextureHash = kEmptyHash;
      uint32_t width = 0;
      uint32_t height = 0;
      Vector2 period = Vector2(1.0f, 1.0f);
      std::string description;
    };

    struct Status {
      XXH64_hash_t materialHash = kEmptyHash;
      XXH64_hash_t pickTextureHash = kEmptyHash;
      uint32_t width = 0;
      uint32_t height = 0;
      Vector2 period = Vector2(1.0f, 1.0f);
      bool hasEmission = false;
      bool live = false;
      VkDeviceSize bytes = 0;
      uint32_t lastUsedFrame = 0;
      std::string description;
    };

    Ue3CompositeBaker() = default;
    ~Ue3CompositeBaker() = default;

    // Settled keys no longer need their draw's state applied, because they are baked, failed to bake,
    // or a replacement only needs their UV repeat. The application thread reads them.
    static bool isSettled(XXH64_hash_t key);

    // Releases every bake at the end of the frame (dev menu).
    static void requestClear() {
      s_clearGeneration.fetch_add(1, std::memory_order_relaxed);
    }

    // The application and CS threads each observe a re-bake request at their own frame boundary.
    static uint32_t getClearGeneration() {
      return s_clearGeneration.load(std::memory_order_relaxed);
    }

    static std::vector<Status> getStatus();
    static VkDeviceSize getTotalBytes();

    // Warns once per material, selection and reason when Game Tiling leaves the mapping unchanged.
    void logGameTiling(const DrawCallState& draw, uint32_t textures);

    const Entry* find(XXH64_hash_t key, uint32_t frame);
    // Returns the newest bake with the same repeat and mask layout while the requested bake waits.
    const Entry* findLatest(const Ue3CompositeBakeRequest& request, uint32_t frame);
    const Entry* store(XXH64_hash_t key, Entry&& entry);
    // Returns whether a key not baked yet has been drawn long enough to bake. A material's layers mint a
    // key for every mip they stream in, and baking each one would bake several times in a second.
    bool hasHeld(XXH64_hash_t key, uint32_t frame);
    void markSettled(XXH64_hash_t key);
    void markUnsettled(XXH64_hash_t key);

    // A key whose draw state cannot be baked from is not retried until the bakes are cleared.
    void markFailed(XXH64_hash_t key);
    bool hasFailed(XXH64_hash_t key) const {
      return m_failedKeys.count(key) != 0;
    }

    // Returns whether a bake may run this frame.
    // A first bake, without which the surface renders its albedo pick, is limited only by pass target memory.
    // A re-bake, whose surface keeps rendering the earlier bake, is also limited by ue3CompositeMaxBakesPerFrame.
    bool takeBakeSlot(uint32_t frame, const Ue3CompositeBakeRequest& request, bool rebake);
    // Returns whether a live bake may re-render this frame.
    // A frame's live bakes re-render within ue3CompositeLiveBakeTexelsPerFrame,
    // the ones re-rendered longest ago first, whatever order they are drawn in.
    bool takeLiveBakeSlot(uint32_t frame, const Ue3CompositeBakeRequest& request, const Entry& entry);
    // Records that a live bake re-rendered in place this frame.
    void markRebaked(XXH64_hash_t key, uint32_t frame);

    // Returns rtx.d3d9.ue3CompositeEmissiveIntensity, read once a frame.
    float emissiveIntensity(uint32_t frame);

    uint64_t nextGeneration() {
      return ++m_generation;
    }

    // Returns a 1x1 storage image for the encode pass's unused output.
    const Resources::Resource& getDummyStorage(Rc<DxvkContext>& ctx);
    // Returns a 1x1 texture of zeros, which a mask is bound to for the passes that leave it out.
    const Rc<DxvkImageView>& getBlackTexture(Rc<DxvkContext>& ctx);
    // Returns a 1x1 float texture of exactly 1/2, for a quadratic mask's middle pass.
    const Rc<DxvkImageView>& getHalfTexture(Rc<DxvkContext>& ctx);
    // Returns a 1x1 texture of (1/2, 1/2, 1, 1/2), the flat normal a flow layer's samples are bound to.
    const Rc<DxvkImageView>& getFlatNormalTexture(Rc<DxvkContext>& ctx);

    void onFrameEnd(Rc<DxvkContext> ctx, uint32_t frame);

  private:
    void release(Rc<DxvkContext>& ctx, XXH64_hash_t key, Entry& entry, const char* reason);
    void publishStatus();
    // Admits the frame's live re-renders from the live bakes drawn last frame, before the first of them runs.
    void planLiveBakes(uint32_t frame);

    fast_unordered_cache<Entry> m_entries;
    fast_unordered_set m_failedKeys;
    fast_unordered_set m_loggedGameTiling;
    // Holds the frame each key still waiting to bake was first drawn.
    fast_unordered_cache<uint32_t> m_firstDrawnFrames;
    VkDeviceSize m_totalBytes = 0;
    uint32_t m_bakeFrame = ~0u;
    uint32_t m_bakesThisFrame = 0;
    VkDeviceSize m_passTargetBytesThisFrame = 0;
    uint32_t m_maxBakesPerFrame = 0;
    uint32_t m_liveBakeFrame = ~0u;
    uint64_t m_liveTexelsThisFrame = 0;
    uint64_t m_liveTexelBudget = 0;
    fast_unordered_set m_plannedLiveBakes;
    uint32_t m_optionsFrame = ~0u;
    float m_emissiveIntensity = 1.0f;
    uint64_t m_generation = 0;
    Resources::Resource m_dummyStorage;
    Rc<DxvkImageView> m_blackTexture;
    Rc<DxvkImageView> m_halfTexture;
    Rc<DxvkImageView> m_flatNormalTexture;

    inline static std::mutex s_mutex;
    inline static fast_unordered_set s_settledKeys;
    inline static std::vector<Status> s_status;
    inline static VkDeviceSize s_totalBytes = 0;
    inline static std::atomic<uint32_t> s_clearGeneration { 0 };
    uint32_t m_clearGeneration = 0;
  };

}
