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

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "d3d9_state.h"
#include "../util/util_fast_cache.h"
#include "../dxso/dxso_material_fades.h"
#include "../dxso/dxso_sampler_inference.h"
#include "../dxso/dxso_ue3_composite.h"
#include "../dxso/dxso_ue3_flow_layers.h"
#include "../dxso/dxso_ue3_material_identity.h"
#include "../dxso/dxso_uv_dataflow.h"

namespace dxvk {

  // Where vertex capture reads a draw's positions from. Both exact sources are independent
  // of view depth; ClipReconstruction inverts the projection, whose error grows with the
  // square of view depth over the near plane and shears distant geometry.
  enum class Ue3CapturePositionSource : uint8_t {
    ClipReconstruction = 0, // unproject the vertex shader's clip-space output (inexact)
    InputAssembler,         // IA object-space positions, for meshes the shader only moves rigidly
    PreProjectionRegister,  // the world position the shader itself computed, read back directly
  };

  enum class Ue3CapturePositionSourceOverride : int {
    Auto = 0,
    ForcePreProjection,
    ForceInputAssembler,
    ForceReconstruction,
  };

  // The bridge client's latest answer to the game patch request, as masks of GamePatchBits.
  struct Ue3GamePatchStatus {
    bool answered = false;
    uint32_t active = 0;
    uint32_t notFound = 0;
  };

  // How a draw's UV set was resolved.
  enum class UvResolutionMode : uint8_t {
    LegacyTss = 0,      // nothing proven: the TSS texcoord index, with the capture fallbacks
    ProvenIa,           // the pixel and vertex shaders prove one IA texcoord set
    CaptureInterpolant, // the origin is proven but the VS math is not: capture the interpolant
  };

  enum class Ue3VertexFactoryType : uint8_t {
    Unknown = 0,
    Local,
    GPUSkin,
    GPUSkinMorph,
    Terrain,
    TerrainMorph,
    Particle,
    ParticleBeamTrail,
    SpeedTree,
    Foliage,
    // FParticleInstancedMeshVertexFactory: hardware-instanced static meshes used by mesh
    // particle emitters, including the PhysX/NxFluid debris ones.
    ParticleInstancedMesh,
    LocalDecal,
    LensFlare,
    PositionOnly,
  };

  enum class Ue3PassType : uint8_t {
    Unknown = 0,
    Material,
    DepthPrepass,
    ShadowDepth,
    Velocity,
    Lighting,
    ModulatedShadowProjection,
    FullscreenPostProcess,
    UiComposite,
    FogOrDistortion,
    VideoCinematic,
    VideoSurface,
    SceneCapture,
  };

  // D3D9 hardware instancing state of the current draw. UE3 places foliage and NxFluid mesh
  // particles with one instanced draw whose per-instance transform lives in a vertex stream
  // (InstanceOffset + InstanceXAxis/YAxis/ZAxis as TEXCOORD1..4), not in a shader constant, so
  // both the placement and the capture-safety decisions have to come from the declaration.
  struct Ue3InstancingInfo {
    uint32_t instanceCount = 1;
    // Streams marked D3DSTREAMSOURCE_INSTANCEDATA: advanced per instance rather than per vertex,
    // so nothing in them may ever be read as a per-vertex attribute.
    uint32_t instanceDataStreamMask = 0;
    // Set when TEXCOORD1..4 form a complete FLOAT3 instance basis on one instance-data stream.
    bool hasInstanceTransform = false;
    uint32_t transformStream = 0;
    uint32_t offsetByteOffset = 0;
    uint32_t axisByteOffsets[3] = {};

    bool isInstanced() const { return instanceCount > 1 || instanceDataStreamMask != 0; }
  };

  // One placement recovered from the instance-data stream. sourceIndex is the instance's position
  // in the game's buffer, which is what names it across frames - not its position in this vector,
  // which culling shifts.
  struct Ue3DecomposedInstance {
    Matrix4 instanceToObject;
    uint32_t sourceIndex = 0;
  };

  // How far index-paired instances moved between frames (rtx.d3d9.ue3LogInstancedDrawStats): the
  // pairing ue3StableDecomposedInstanceIdentity relies on holds only while this stays small.
  struct Ue3InstanceOrderProbe {
    std::vector<Vector3> translations;
    uint32_t lastFrame = 0;
  };

  // Transform-free identity of the current draw's instanced batch, combined with an instance's index
  // to name it across frames; kEmptyHash outside a decomposed draw.
  struct Ue3InstancedBatchRecord {
    XXH64_hash_t id = kEmptyHash;
    Vector3 centroid = Vector3(0.f, 0.f, 0.f);
    uint32_t lastFrame = 0;
    uint32_t claimedFrame = 0;
  };

  struct Ue3ShaderFeatureInfo {
    bool initialized = false;
    bool hasMaterialSampler = false;
    bool hasEngineAuxSampler = false;
    bool hasSceneColorSampler = false;
    bool hasSceneDepthSampler = false;
    bool hasLightAttenuationSampler = false;
    bool hasShadowSampler = false;
    bool hasVelocitySampler = false;
    bool hasExposureOrToneSampler = false;
    bool hasBlurredImageSampler = false;
    bool hasFilterTextureSampler = false;
    bool hasUiSampler = false;
    bool hasDistortionSampler = false;
    bool hasVideoSampler = false;
    bool hasBinkConstants = false;
    bool hasPrevViewProjection = false;
    bool hasVelocityConstants = false;
    bool hasMotionBlurConstants = false;
    bool hasDynamicLightingConstants = false;
    bool hasLightFunctionConstants = false;
    bool hasSphericalHarmonicLightingConstants = false;
    bool hasScreenToShadowMatrix = false;
    bool hasShadowModulateConstants = false;
    bool hasToneMapConstants = false;
    bool hasGammaConstants = false;
    bool hasFogConstants = false;
    bool hasHazeConstants = false;
    bool hasUiCompositeConstants = false;
    // DOFAndBloom / UberPostProcess CTAB tokens (DepthOfFieldCommon / FilterPixelShader).
    bool hasDofPackedParameters = false;
    bool hasDofMinMaxBlurClamp = false;
    bool hasFilterSampleWeights = false;

    bool looksLikeDofAndBloomPostProcess() const {
      return hasBlurredImageSampler ||
             (hasDofPackedParameters && hasDofMinMaxBlurClamp) ||
             (hasFilterTextureSampler && hasFilterSampleWeights);
    }

    // TdToneMapping capture support: sampler indices of the baked colour
    // curve LUT textures and float register indices of the grade constants
    // (-1 / 0xFF when not present in the shader's CTAB).
    uint8_t colorCurvesKSamplerIndex = 0xFF;
    uint8_t colorCurvesMSamplerIndex = 0xFF;
    int16_t toneMapSceneShadowsReg = -1;         // SceneShadowsAndDesaturation
    int16_t toneMapInverseHighLightsReg = -1;    // SceneInverseHighLights
    int16_t toneMapMidTonesReg = -1;             // SceneMidTones
    int16_t toneMapScaledLumaWeightsReg = -1;    // SceneScaledLuminanceWeights
    int16_t toneMapGammaColorScaleReg = -1;      // GammaColorScaleAndInverse
    int16_t toneMapGammaOverlayReg = -1;         // GammaOverlayColor
    // TdToneMapExposure pass
    int16_t exposureSettingsReg = -1;            // ExposureSettings (Manual, dt*SpeedUp, Low, High)
    int16_t maxDeltaDownReg = -1;                // MaxDeltaDown (dt*SpeedDown)

    // The grade and gamma together distinguish TdToneMapping and UberPostProcessBlend
    // from the separate exposure and calibration passes.
    bool appliesToneMapping() const {
      return hasToneMapConstants && hasGammaConstants &&
             toneMapSceneShadowsReg >= 0 && toneMapGammaColorScaleReg >= 0 && toneMapMidTonesReg >= 0;
    }
  };

  // The first draw allowed to update the Main camera establishes the view for this frame.
  struct Ue3MainView {
    D3DVIEWPORT9 viewport = {};
    Rc<DxvkImage> sceneImage;
    bool toneMapped = false;

    void trackPostProcess(const Ue3ShaderFeatureInfo& shader, const D3DVIEWPORT9& passViewport) {
      // At reduced screen percentages TdToneMapping can cover the entire scene buffer.
      if (shader.appliesToneMapping() && passViewport.Width >= viewport.Width && passViewport.Height >= viewport.Height) {
        toneMapped = true;
      }
    }
  };

  inline bool isSceneLinearOverlay(D3D9Format format, const std::optional<Ue3MainView>& mainView) {
    switch (format) {
    case D3D9Format::R16F:
    case D3D9Format::G16R16F:
    case D3D9Format::A16B16G16R16F:
    case D3D9Format::R32F:
    case D3D9Format::G32R32F:
    case D3D9Format::A32B32G32R32F:
      // Mirror's Edge keeps display colours in FP16 when another effect such as TdMotionBlur follows.
      return !mainView.has_value() || !mainView->toneMapped;
    default:
      return false;
    }
  }

  constexpr uint32_t kUe3CurveTexelCount = 16;
  struct Ue3CurveTexels {
    std::array<Vector4, kUe3CurveTexelCount> texels = {};
  };

  struct Ue3VsShaderCtabInfo {
    bool initialized = false;
    bool hasLocalToWorld = false;
    uint32_t localToWorldRegisterIndex = 0;
    uint32_t localToWorldRegisterCount = 0;

    bool hasWorldToLocal = false;
    uint32_t worldToLocalRegisterIndex = 0;
    uint32_t worldToLocalRegisterCount = 0;

    bool hasViewProjectionMatrix = false;
    uint32_t viewProjectionMatrixRegisterIndex = 0;
    uint32_t viewProjectionMatrixRegisterCount = 0;

    bool hasCameraPosition = false;
    uint32_t cameraPositionRegisterIndex = 0;
    uint32_t cameraPositionRegisterCount = 0;

    bool hasBoneMatrices = false;
    uint32_t boneMatricesRegisterIndex = 0;
    uint32_t boneMatricesRegisterCount = 0;

    // vertex-factory style hints inferred from VS CTAB constant names
    // these are used to relax/adjust shader-path UV heuristics where packed UVs
    // and UV offsets are expected (decal/terrain/speedtree paths)
    bool hasDecalTransform = false;
    bool hasDecalLocation = false;
    bool hasDecalOffset = false;
    bool hasTextureCoordinateScaleBias = false;
    bool hasLightMapCoordinateScaleBias = false;
    bool hasShadowCoordinateScaleBias = false;
    bool hasViewToLocal = false;
    bool hasWindMatrices = false;
  };

  // Kept out of Ue3VsShaderCtabInfo, which is copied per draw. Filled for every shader at parse time, so
  // enabling the constant-churn diagnostic mid-session still names the registers of shaders already seen.
  struct Ue3VsConstantSymbol {
    uint32_t registerIndex = 0;
    uint32_t registerCount = 0;
    std::string name;
  };

  // Merged register ranges the stable VS hash skips, resolved once per vertex shader because
  // they are a pure function of its CTAB. Both variants are precomputed so the per-draw path
  // never builds, sorts or merges anything - it just hashes the gaps. Kept in a side map rather
  // than in Ue3VsShaderCtabInfo, which is copied by value on every draw.
  struct Ue3VsHashExclusions {
    // Six come from fixed sources (two reserved camera registers, their CTAB overrides, and the
    // two transform matrices); the rest are one per shading-only CTAB symbol. Overflowing only
    // leaves a register in the hash that would have been excluded, so a generous cap is enough.
    static constexpr uint32_t kMaxRanges = 16;
    struct Range {
      uint32_t begin = 0;
      uint32_t end = 0;
    };
    std::array<Range, kMaxRanges> cameraOnly = {};
    uint32_t cameraOnlyCount = 0;
    // Camera registers plus the shading-only constants, which never reach a position (see "Placement
    // constants and the geometry hash" in UE3Compatibility.md).
    std::array<Range, kMaxRanges> cameraAndShading = {};
    uint32_t cameraAndShadingCount = 0;
    // Camera registers plus the object transform and shading-only constants.
    std::array<Range, kMaxRanges> withPlacement = {};
    uint32_t withPlacementCount = 0;
  };

  struct Ue3CameraConstantsCache {
    XXH64_hash_t hash = 0;
    bool valid = false;
    // Failed extractions are cached too: engine utility shaders whose declared camera
    // registers never decompose would otherwise re-run the full extraction every draw.
    // Extraction is deterministic on the register contents (the key), so a cached
    // failure can never mask a would-be success.
    bool extractionFailed = false;
    bool usedTranspose = false;
    Matrix4 worldToView;
    Matrix4 viewToProjection;
    float reconstructionError = 0.0f;
  };

  // pixel shader texcoord inference cache (for shader-path UV selection)
  struct PsSamplerTexcoordEntry {
    bool initialized = false;
    // exact per-sampler coordinate origin resolution (authoritative for the UV decision)
    std::array<PsSamplerUvOrigin, caps::MaxTexturesPS> samplerUvOrigin;
    // Holds each texture read's own coordinate origin, in program order.
    std::vector<PsSampleSiteUv> sampleSites;
    // statistical inference below is used for diffuse-sampler *scoring* only
    std::array<PsSamplerTexcoordInference, caps::MaxTexturesPS> samplers;
    // Holds the flags getPsSamplerFlagsRuledOutByLanes cleared from `samplers`, which
    // ue3LogAlbedoSelection reports.
    std::array<uint16_t, caps::MaxTexturesPS> samplerExpressionFlagsCleared = {};
    // Sampler registers holding UE3 lightmap machinery (LightMapTextures[] coefficients and
    // the bicubic B-spline weight LUT). Their count is a function of the DirectionalLightmaps
    // setting - 3 coefficients vs 1 - so every draw-time decision that reads the bound texture
    // set has to subtract them or it varies with a setting Remix does not care about.
    uint32_t lightmapSamplerMask = 0;
  };

  // The albedo pick for a (pixel shader, bound texture set, sRGB, vertex factory) key, pinned because
  // scoring reads constants UE3 rewrites per draw. A set bound with more texel area than
  // decisionAreaSum (more mips streamed in) re-scores and supersedes it.
  struct Ue3DiffuseSelectionEntry {
    uint8_t chosenStages[2] = { 0xFF, 0xFF };
    uint8_t cubemapFallbackStage = 0xFF;
    uint64_t decisionAreaSum = 0;
    // Runtime only, not serialised: only entries read from the cache file are worth auditing.
    bool fromDisk = false;
  };

  // Order-independent digests of the texture tag sets albedo scoring reads.
  struct Ue3AlbedoTagDigests {
    uint32_t lightmap = 0;
    uint32_t neverAlbedo = 0;
    uint32_t preferredAlbedo = 0;

    bool operator==(const Ue3AlbedoTagDigests& other) const {
      return lightmap == other.lightmap && neverAlbedo == other.neverAlbedo && preferredAlbedo == other.preferredAlbedo;
    }
    bool operator!=(const Ue3AlbedoTagDigests& other) const {
      return !(*this == other);
    }
  };

  // Persisted to rtx-remix/ue3DiffuseSelection.cache. The pin survives a level reload in memory
  // but not a relaunch, and a decision first made while a material's textures were still
  // streamed down can differ from the settled one, so the file is what makes every session
  // start from the same pick.
  class Ue3DiffuseSelectionCache {
  public:
    // Loads the file on first use. True when the tags changed since the stored picks were scored,
    // which drops them all.
    bool updateTags(const Ue3AlbedoTagDigests& tags);

    const Ue3DiffuseSelectionEntry* find(XXH64_hash_t key) const {
      const auto it = m_selections.find(key);
      return it != m_selections.end() ? &it->second : nullptr;
    }

    void erase(XXH64_hash_t key) {
      m_selections.erase(key);
    }

    void store(XXH64_hash_t key, const Ue3DiffuseSelectionEntry& entry) {
      m_selections[key] = entry;
      m_dirty = true;
    }

    // A stored pick records a decision, not the inputs behind it, and is consulted whenever the
    // bound texel area has not grown past the recorded peak - which after a settled run is
    // essentially always. Changed scoring would therefore be invisible wherever a cache exists,
    // so a bounded sample of loaded picks is re-scored and any disagreement reported once.
    bool takeAudit(const Ue3DiffuseSelectionEntry& entry);
    void reportAudit(XXH64_hash_t key, const uint8_t (&storedStages)[2], const uint8_t (&scoredStages)[2]);

    void saveIfDue(uint64_t frameId);
    void save();

  private:
    void load(const Ue3AlbedoTagDigests& tags);

    fast_unordered_cache<Ue3DiffuseSelectionEntry> m_selections;
    bool m_loaded = false;
    bool m_dirty = false;
    bool m_saveBlocked = false;
    uint32_t m_lastSaveFrame = 0;
    uint32_t m_auditsRemaining = 0;
    bool m_auditWarned = false;
    // The tags the stored picks were scored under.
    Ue3AlbedoTagDigests m_tags;
  };

  // Distinct pixel shaders seen sampling a texture. Scoring reads only scoringCount, the value loaded
  // from disk (see "Albedo selection and the texture spread cache" in UE3Compatibility.md).
  struct Ue3TextureMaterialSpread {
    std::array<XXH64_hash_t, 12> psHashes = {};
    uint8_t count = 0;
    uint8_t scoringCount = 0;
  };

  class Ue3TextureSpreadCache {
  public:
    // Loads the file on first use and records the shader for the next session. Returns the
    // spread to score with, which is the one loaded from disk.
    uint32_t recordShader(XXH64_hash_t textureHash, XXH64_hash_t psHash);

    void saveIfDue(uint64_t frameId);
    void save();

  private:
    void load();

    fast_unordered_cache<Ue3TextureMaterialSpread> m_spreads;
    bool m_loaded = false;
    bool m_dirty = false;
    // Set when the cache file existed but could not be read in full. Saving rewrites the
    // file from the map, so a partial load must never be allowed to publish itself.
    bool m_saveBlocked = false;
    uint32_t m_lastSaveFrame = 0;
  };

  struct Ue3VsTexcoordTraceEntry {
    bool initialized = false;
    Ue3VsUvTraceKind kind = Ue3VsUvTraceKind::Invalid;
    uint8_t iaTexcoordIndex = 0;
    uint8_t inputReg = 0;
    UvComponentAffine affineU;
    UvComponentAffine affineV;
  };

  // Retention tier of the static vertex-capture cache. An entry pins the whole
  // device-local capture buffer that its four views alias, so keys only reach this tier
  // once the admission tier below has proven they repeat across frames.
  struct Ue3VertexCaptureCacheEntry {
    RasterBuffer positionBuffer;
    RasterBuffer normalBuffer;
    RasterBuffer texcoordBuffer;
    RasterBuffer color0Buffer;
    uint32_t vertexCount = 0;
    uint32_t lastFrameTouched = 0;
    VkDeviceSize byteSize = 0;
  };

  // CPU-only sighting record: a key must be seen on enough distinct frames before its capture buffer
  // is retained, so a key that never repeats (a moving or animating draw) costs no device memory.
  struct Ue3VertexCaptureAdmissionEntry {
    uint32_t vertexCount = 0;
    uint32_t sightings = 0;
    uint32_t lastFrameSeen = 0;
  };

  // rtx.d3d9.ue3StaticLocalMeshVertexCaptureCache: vertex captures of static meshes, served again
  // on later frames while the draw's key repeats.
  class Ue3StaticVertexCaptureCache {
  public:
    struct Settings {
      bool enabled = false;
      uint32_t warmupFrames = 0;
      uint32_t budgetMiB = 0;
      uint32_t maxEntries = 0;
      uint32_t retentionFrames = 0;
      uint32_t minReusePercent = 0;
      uint32_t reuseProbeFrames = 0;
      bool logStats = false;
    };

    bool isDormant() const {
      return m_dormant;
    }

    bool tryReuse(XXH64_hash_t key, uint32_t currentFrame, RasterGeometry& geoData);
    void recordCapture(XXH64_hash_t key, uint32_t currentFrame, const Settings& settings, const RasterGeometry& geoData);
    void endFrame(uint32_t currentFrame, const Settings& settings);

  private:
    void prune(uint32_t currentFrame, const Settings& settings);
    void enforceBudget(const Settings& settings);
    void erase(XXH64_hash_t key);
    void clear();
    void evaluateDormancy(const Settings& settings);
    void reportStats(uint32_t currentFrame, const Settings& settings);

    fast_unordered_cache<Ue3VertexCaptureCacheEntry> m_entries;
    // Sum of byteSize over m_entries, so the budget is enforced without walking the map every frame.
    VkDeviceSize m_bytes = 0;

    fast_unordered_cache<Ue3VertexCaptureAdmissionEntry> m_admission;
    uint32_t m_lastSweepFrame = 0;

    // The per-frame pair is folded at end of frame into the dormancy window (always) and the
    // logging interval (when rtx.d3d9.ue3LogStaticVertexCaptureCacheStats is on).
    uint32_t m_frameReuses = 0;
    uint32_t m_frameCaptures = 0;
    uint64_t m_statReuses = 0;
    uint64_t m_statCaptures = 0;
    uint32_t m_statFrames = 0;
    uint32_t m_statFrameStamp = 0;
    uint64_t m_evictions = 0;

    // Some titles recompute a draw's object transform every frame even for geometry that is not
    // moving, which mints a fresh key per draw per frame. Standing the cache down when its measured
    // reuse rate is hopeless keeps the option safe to leave enabled in any UE3 title.
    bool m_dormant = false;
    uint32_t m_probeCountdown = 0;
    uint32_t m_windowFrames = 0;
    uint64_t m_windowReuses = 0;
    uint64_t m_windowCaptures = 0;
  };

  // rtx.d3d9.ue3LogVertexConstantChurn: one entry per mesh (IA identity) rather than per placement, so
  // churn can be attributed to the IA identity, the set of placements, or another constant (see
  // "Diagnosing a cache that never hits" in UE3Compatibility.md).
  struct Ue3ChurnMeshEntry {
    uint32_t lastFrameSeen = 0;
    // Frame the transform multiset below is accumulating for; rotated lazily on first touch of
    // a new frame so meshes that stop being drawn simply age out.
    uint32_t currentSetFrame = 0;
    // Extracted objectToWorld per placement, and the raw LocalToWorld/WorldToLocal register
    // block those were derived from. Tracking both is what separates a game that genuinely moves
    // its transforms from an objectToWorld extraction that is not reproducible: identical raw
    // registers with differing extracted matrices can only be the latter.
    std::vector<XXH64_hash_t> transformsThisFrame;
    std::vector<XXH64_hash_t> rawTransformsThisFrame;
    // Hashes and size of the last *completed* frame's multisets, so two complete sets are
    // compared rather than a complete set against a partially accumulated one.
    uint32_t completedSetFrame = 0;
    XXH64_hash_t completedSetHash = 0;
    XXH64_hash_t completedRawSetHash = 0;
    uint32_t completedSetSize = 0;
    XXH64_hash_t vsBytecodeHash = 0;
    Matrix4 worldToView;
    std::vector<Vector4> floatConsts;
    // Registers the level 3 diff skips: the camera registers because the stable VS hash already
    // omits them, and the object transform because that is level 2's question and including it
    // would make the result depend on which placement was drawn first each frame.
    uint32_t viewProjReg = 0;
    uint32_t viewProjRegCount = 0;
    uint32_t cameraPosReg = 0;
    uint32_t cameraPosRegCount = 0;
    uint32_t localToWorldReg = 0;
    uint32_t localToWorldRegCount = 0;
    uint32_t worldToLocalReg = 0;
    uint32_t worldToLocalRegCount = 0;
  };

  // Aggregates over the report window. Ordered map so the per-register report comes out in
  // register order. The shader hash is carried alongside the count purely so the report can
  // resolve the register's CTAB name without searching for a shader that declares it.
  struct Ue3ChurnRegisterTally {
    uint64_t count = 0;
    XXH64_hash_t vsBytecodeHash = 0;
  };

  // Geometry hash components and bounds of a draw with static IA buffers, keyed on IA identity alone so
  // one entry serves every placement and pose; the VertexShader component is recombined live. A
  // geometry worker publishes into the entry (release on the ready flags) while the app thread owns
  // the map and serves it on later frames (acquire).
  struct Ue3GeometryMemoEntry {
    std::atomic<bool> hashesReady { false };
    std::atomic<bool> aabbReady { false };
    // The VertexShader slot stays empty because it is recomputed per draw.
    std::array<XXH64_hash_t, size_t(HashComponents::Count)> componentHashes = {};
    XXH64_hash_t secondaryTexcoords = kEmptyHash;
    AxisAlignedBoundingBox boundingBox;
    uint32_t lastFrameTouched = 0;
  };

  class Ue3GeometryMemo {
  public:
    struct Lookup {
      // Published hashes to serve the draw from; null when it hashes in full.
      const Ue3GeometryMemoEntry* ready = nullptr;
      // Where a full hash publishes, and during a self-check the entry it must reproduce.
      std::shared_ptr<Ue3GeometryMemoEntry> publishTo;
      std::shared_ptr<const Ue3GeometryMemoEntry> verifyAgainst;
    };

    Lookup lookup(XXH64_hash_t key, uint32_t currentFrame, bool selfCheck);

    void erase(XXH64_hash_t key) {
      m_entries.erase(key);
    }

    void prune(uint32_t currentFrame);

  private:
    fast_unordered_cache<std::shared_ptr<Ue3GeometryMemoEntry>> m_entries;
  };

  // Holds the vertex shader half of the UV resolution behind a surface's texcoords.
  // The interpolant the pixel shader reads is vsScale * IA texcoord + vsOffset when vsAffineFold is set.
  struct Ue3UvFacts {
    bool vsAffineFold = false;
    float vsScaleU = 1.0f;
    float vsScaleV = 1.0f;
    float vsOffsetU = 0.0f;
    float vsOffsetV = 0.0f;
    // Is set when the surface's texcoords are psAffine of the interpolant (semanticIndex, compU, compV), through the vertex
    // shader's affine where vsAffineFold is set. psAffine is (a, b, c, d, tx, ty): u' = a u + b v + tx, v' = c u + d v + ty.
    bool surfaceAffineResolved = false;
    uint8_t semanticIndex = 0;
    uint8_t compU = 0;
    uint8_t compV = 1;
    std::array<float, 6> psAffine = { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f };
  };

  // Tracks the reads of a flow layer (rtx.d3d9.ue3FlowLayers) across draws of one material and pixel shader, measuring how
  // fast each one pans. See "Flow layers" in UE3Compatibility.md.
  struct Ue3FlowMaterialState {
    struct SampleTrack {
      // Describes a constant register component the read's coordinate is offset by, with its factor on one axis.
      struct Contribution {
        uint16_t reg = 0;
        uint8_t component = 0;
        uint8_t axis = 0;
        float factor = 0.0f;
        float lastValue = 0.0f;
      };
      std::vector<Contribution> contributions;
      // Holds a window of frames in which the read moved, with each frame's displacement and duration.
      std::vector<Vector2> windowDisplacement;
      std::vector<double> windowSeconds;
      double stillSeconds = 0.0;
      bool latched = false;
      Vector2 velocity = Vector2(0.0f);
      // Holds the read's tiling when first seen, which a later draw has to repeat.
      std::array<float, 4> linear = { 1.0f, 0.0f, 0.0f, 1.0f };
      bool hasLinear = false;
    };
    std::array<SampleTrack, 2> samples;
    bool initialized = false;
    uint32_t lastObservedFrame = 0;
    std::chrono::steady_clock::time_point lastObservedTime;
    // Is set when the layer cannot be rendered, with refusal saying why, so that is decided and logged once.
    bool refused = false;
    std::string refusal;
    bool loggedAttach = false;
    // Is set when no read has moved for long enough to call the layer static.
    bool still = false;
  };

  // Persists each panned read's measured speed to rtx-remix/ue3FlowLayers.cache, keyed by material, pixel shader and
  // read, so a session, or a capture taken on its first frames, has it from the material's first draw.
  class Ue3FlowSpeedCache {
  public:
    // Loads the file on first use.
    const Vector2* find(XXH64_hash_t key);
    void store(XXH64_hash_t key, const Vector2& velocity);
    void saveIfDue(uint64_t frameId);
    void save();

  private:
    void load();

    fast_unordered_cache<Vector2> m_speeds;
    bool m_loaded = false;
    bool m_dirty = false;
    bool m_saveBlocked = false;
    uint32_t m_lastSaveFrame = 0;
  };

  // Describes one repeat of every layer of a composite material (rtx.ue3CompositeMaterialTextures), as solved
  // for one draw against its live constants and bound textures.
  struct Ue3CompositeDomain {
    // Is measured in the interpolant UV the pixel shader reads.
    Vector2 period = Vector2(1.0f, 1.0f);
    uint32_t width = 0;
    uint32_t height = 0;
    // Is the resolution the finest layer needs, before rtx.d3d9.ue3CompositeMaxResolution caps it.
    uint32_t neededWidth = 0;
    uint32_t neededHeight = 0;
    // Maps mesh UV to bake UV as (scale U, scale V, offset U, offset V).
    Vector4 transform = Vector4(1.0f, 1.0f, 0.0f, 0.0f);
    // Is set for two or more colour layers at different tilings, which no single picked texture can stand in for.
    bool layered = false;
    // Is set when the bake keeps its emission as the surface's emissive texture, which needs rtx.d3d9.ue3CompositeEmission.
    // It is not when an emissive layer reads another UV set or a coordinate the bake cannot place.
    bool storeEmission = false;
    // Is 1 when the draw multiplies the surface beneath by its colour, and 2 when it multiplies by twice its colour.
    // Is 0 when it does not multiply. A multiplying draw bakes as an alpha blend and keeps no emission.
    float multiplyScale = 0.0f;
    // Is set when the draw blends by (SRCALPHA, INVSRCALPHA), so the bake keeps the shader's alpha as the opacity.
    bool opacityAlpha = false;
    // Lists the interpolant lanes of colour layers on another UV set, which the bake samples at their average.
    struct AveragedLanes {
      uint8_t semanticIndex;
      uint8_t compU;
      uint8_t compV;
    };
    std::vector<AveragedLanes> averagedLanes;
    // Holds a bit for each sampler the bake averages.
    uint32_t averagedSamplerMask = 0;
    // Describes the layer read separately at the hit. See "Masks" and "Game tiling" in UE3Compatibility.md.
    struct LiftedMask {
      uint8_t stage = 0;
      uint8_t channel = 0;
      // Is 2 when the colour is quadratic in the mask.
      uint8_t degree = 1;
      // Maps bake UV to the mask's UV as (scale U, scale V, offset U, offset V).
      Vector4 transform = Vector4(1.0f, 1.0f, 0.0f, 0.0f);
      // Holds how many of the bake's repeats a capture bakes the mask in over along each axis, the fewest that hold a
      // whole number of the mask's repeats (solveUe3CompositeMaskCaptureRepeat).
      // Holds 0 on an axis where no such number of repeats exists.
      Vector2i captureRepeat = Vector2i(0, 0);
    };
    std::optional<LiftedMask> mask;

    // An independent mapping uses the second mesh UV set. Its lifted layer, if any, is an RGB factor.
    uint32_t secondaryTexcoordSet = UINT32_MAX;
    Vector4 secondaryTransform = Vector4(0.0f);

    // Returns how many of the bake's repeats the surface's texture coordinates span per unit while it renders the bake.
    // These are the repeats a capture lays a lifted mask out over, so the capture and anything authored over it share the
    // surface's texture coordinates. See "Masks" in UE3Compatibility.md.
    // Returns 1 on both axes when there is no lifted mask a capture can lay out.
    Vector2 surfaceRepeats() const {
      return mask.has_value() && mask->captureRepeat.x > 0 && mask->captureRepeat.y > 0
        ? Vector2(float(mask->captureRepeat.x), float(mask->captureRepeat.y))
        : Vector2(1.0f, 1.0f);
    }
    // Is the span of the interpolant UV that one unit of the surface's texture coordinates covers.
    Vector2 surfacePeriod() const {
      return period * surfaceRepeats();
    }
    // The capture repeats divide both the vertex shader's scale and its offset.
    Vector4 surfaceTransform() const {
      const Vector2 repeats = surfaceRepeats();
      return transform / Vector4(repeats.x, repeats.y, repeats.x, repeats.y);
    }
    // Lists the absolute tilings of the draw's lighting-only layers, such as normal maps, on the surface's UV set.
    std::vector<Vector2> lightingScales;
    // Hashes the bound layer textures and their sampler states.
    XXH64_hash_t texturesHash = kEmptyHash;
    // Lists the layers with their tilings and roles, for the log and the dev menu.
    std::string description;
  };

  // Tracks a composite material across draws (rtx.ue3CompositeMaterialTextures).
  struct Ue3CompositeMaterialState {
    // Holds the distinct values of the material constants its bakes ran with. Streamed-in mips mint new bakes
    // too, but only a constant that keeps changing means an animating input.
    fast_unordered_set constantSets;
    // Holds the lighting-only layer tilings any compile of the material has drawn with. Every compile extends its
    // repeat by them, because the simple lightmap compiles strip the normal map that the directional ones sample.
    std::vector<Vector2> lightingScales;
    // Bound the number of surface extensions a panner on a separate UV set can create.
    std::vector<XXH64_hash_t> secondaryMappings;
    // Is set once an animating input has changed the constants too often to bake each set of values.
    // The material bakes live from then on, re-rendering its bake every frame.
    bool live = false;
    // These hold the frame and key of the draw a live bake last had its state applied for.
    uint32_t liveDrawStateFrame = ~0u;
    XXH64_hash_t liveDrawStateKey = kEmptyHash;
    // These hold the shader and constants of the material's first draw this frame. A later draw through the same
    // shader with other values means the constants vary per draw, as those of instances that differ do.
    uint32_t constantsFrame = ~0u;
    XXH64_hash_t frameShaderHash = kEmptyHash;
    XXH64_hash_t frameConstantsHash = kEmptyHash;
    bool variesPerDraw = false;
    // Is set when the constants vary per draw and take more values than a bake for each allows, which one live bake
    // cannot show either. The material renders its albedo pick from then on.
    bool refused = false;

    // The flow layer reads the current draw's period. A change in mapping under one material hash warns once.
    bool hasDomain = false;
    Vector2 surfacePeriod = Vector2(1.0f, 1.0f);
    Vector4 surfaceTransform = Vector4(1.0f, 1.0f, 0.0f, 0.0f);
    bool domainConflictWarned = false;

    // Untagged materials are checked for the candidate log once.
    bool candidateChecked = false;
    XXH64_hash_t loggedRefusal = kEmptyHash;
  };

  // Per-draw state shared by the UE3 texture hooks of processTextures.
  struct Ue3TextureState {
    const D3D9CommonShader* inferredPs = nullptr;
    XXH64_hash_t inferredPsHash = 0;
    PsSamplerTexcoordEntry* inferredPsEntry = nullptr;
    Ue3VertexFactoryType vfType = Ue3VertexFactoryType::Unknown;
    bool isUe3GpuSkinVF = false;
    bool isUe3TerrainVF = false;
    bool isUe3ParticleVF = false;
    bool isUe3FoliageVF = false;
    bool isUe3SpeedTreeVF = false;
    bool isUe3LocalDecalVF = false;
    bool isUe3MorphVF = false;
    bool likelyGpuSkinnedMesh = false;
    const Ue3VsShaderCtabInfo* ue3VsHints = nullptr;
    bool likelyUe3DecalUvSpace = false;
    bool likelyUe3TerrainUvSpace = false;
    bool likelyUe3BillboardUvSpace = false;
    bool likelyUe3FlexiblePackedUvPath = false;
    bool likelyPackedUvConventions = false;
    bool selectedUe3MovieTexture = false;
  };

}
