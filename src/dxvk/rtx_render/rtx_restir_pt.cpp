/*
* Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx_restir_pt.h"

#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_context.h"
#include "rtx_imgui.h"
#include "rtx_options.h"
#include "rtx_shader_manager.h"
#include "rtx/pass/common_binding_indices.h"
#include "rtx/pass/integrate/integrate_indirect_binding_indices.h"
#include "rtx/pass/restir_pt/restir_pt.h"
#include "rtx/utility/debug_view_indices.h"

#include <rtx_shaders/restir_pt_exchange.h>
#include <rtx_shaders/restir_pt_initial.h>
#include <rtx_shaders/restir_pt_initial_hit.h>
#include <rtx_shaders/restir_pt_initial_hit_cached_wboit.h>
#include <rtx_shaders/restir_pt_initial_hit_pom.h>
#include <rtx_shaders/restir_pt_initial_hit_pom_wboit.h>
#include <rtx_shaders/restir_pt_initial_hit_standard_wboit.h>
#include <rtx_shaders/restir_pt_initial_hit_wboit.h>
#include <rtx_shaders/restir_pt_initial_miss.h>
#include <rtx_shaders/restir_pt_initial_miss_wboit.h>
#include <rtx_shaders/restir_pt_initial_raygen.h>
#include <rtx_shaders/restir_pt_initial_raygen_ser.h>
#include <rtx_shaders/restir_pt_initial_wboit.h>
#include <rtx_shaders/restir_pt_resolve.h>
#include <rtx_shaders/restir_pt_reuse.h>
#include <rtx_shaders/restir_pt_reuse_hit.h>
#include <rtx_shaders/restir_pt_reuse_hit_pom.h>
#include <rtx_shaders/restir_pt_reuse_hit_pom_wboit.h>
#include <rtx_shaders/restir_pt_reuse_hit_standard_wboit.h>
#include <rtx_shaders/restir_pt_reuse_hit_wboit.h>
#include <rtx_shaders/restir_pt_reuse_miss.h>
#include <rtx_shaders/restir_pt_reuse_miss_wboit.h>
#include <rtx_shaders/restir_pt_reuse_raygen.h>
#include <rtx_shaders/restir_pt_reuse_raygen_ser.h>
#include <rtx_shaders/restir_pt_reuse_wboit.h>

namespace dxvk {
  namespace {
    class ReSTIRPTTraceShader : public ManagedShader {
    public:
      BINDLESS_ENABLED()
      PUSH_CONSTANTS(ReSTIRPTArgs)

      BEGIN_PARAMETER()
        COMMON_RAYTRACING_BINDINGS
        SAMPLER(INTEGRATE_INDIRECT_BINDING_LINEAR_WRAP_SAMPLER)
        SAMPLERCUBE(INTEGRATE_INDIRECT_BINDING_SKYPROBE)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_FLAGS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_MEDIUM_MATERIAL_INDEX_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_TEXTURE_COORD_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_TEXTURE_COORD_BOUNDS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_SURFACE_INDEX_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_SUBSURFACE_DATA_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_INTEGRATION_SURFACE_PDF_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_PRIMARY_CONE_RADIUS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SECONDARY_CONE_RADIUS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_PRIMARY_WORLD_POSITION_INPUT)
        RW_STRUCTURED_BUFFER(INTEGRATE_INDIRECT_BINDING_PRIMARY_RTXDI_RESERVOIR)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_PRIMARY_WORLD_POSITION_DENSE_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_RAY_ORIGIN_DIRECTION_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_THROUGHPUT_CONE_RADIUS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_ACTIVE_LOCAL_PIXEL_COORDS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_COMPACTED_PIXEL_INDICES_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_TILE_ACTIVE_COUNTS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_FIRST_HIT_PERCEPTUAL_ROUGHNESS_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_FIRST_SAMPLED_LOBE_DATA_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_PREV_WORLD_POSITION_INPUT)
        SAMPLER3D(INTEGRATE_INDIRECT_BINDING_VOLUME_FILTERED_RADIANCE_Y_INPUT)
        SAMPLER3D(INTEGRATE_INDIRECT_BINDING_VOLUME_FILTERED_RADIANCE_CO_CG_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_PRIMARY_HIT_DISTANCE_INPUT)
        TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SECONDARY_HIT_DISTANCE_INPUT)
        STRUCTURED_BUFFER(INTEGRATE_INDIRECT_BINDING_NEE_CACHE)
        STRUCTURED_BUFFER(INTEGRATE_INDIRECT_BINDING_NEE_CACHE_SAMPLE)
        STRUCTURED_BUFFER(INTEGRATE_INDIRECT_BINDING_PRIMITIVE_ID_PREFIX_SUM)
        RW_STRUCTURED_BUFFER(INTEGRATE_INDIRECT_BINDING_NEE_CACHE_TASK)
        RW_TEXTURE2D(INTEGRATE_INDIRECT_BINDING_NEE_CACHE_THREAD_TASK)
        RW_TEXTURE2D(INTEGRATE_INDIRECT_BINDING_INDIRECT_RADIANCE_HIT_DISTANCE_OUTPUT)
        RW_TEXTURE2D(INTEGRATE_INDIRECT_BINDING_REFLECTION_SEGMENT_OUTPUT)
        RW_TEXTURE2D(INTEGRATE_INDIRECT_BINDING_CLOUD_GLOSSY_RAY_OUTPUT)
        RW_TEXTURE2D(INTEGRATE_INSTRUMENTATION)
        RW_STRUCTURED_BUFFER(RESTIR_PT_CURRENT)
        RW_STRUCTURED_BUFFER(RESTIR_PT_HISTORY)
        TEXTURE2D(RESTIR_PT_DUPLICATION)
        TEXTURE2D(RESTIR_PT_MOTION)
        TEXTURE2D(RESTIR_PT_VIRTUAL_MOTION)
        RW_TEXTURE2D(RESTIR_PT_DISOCCLUSION_MASK)
        TEXTURE2D(RESTIR_PT_SHADING_NORMAL)
        TEXTURE2D(RESTIR_PT_ALBEDO)
        RW_TEXTURE2D(RESTIR_PT_BASE_REFLECTIVITY)
        TEXTURE2D(RESTIR_PT_ROUGHNESS)
        TEXTURE2D(RESTIR_PT_VIEW_DIRECTION)
        TEXTURE2D(RESTIR_PT_POSITION_ERROR)
        TEXTURE2D(RESTIR_PT_MATERIAL_DATA_0)
        TEXTURE2D(RESTIR_PT_MATERIAL_DATA_1)
        TEXTURE2D(RESTIR_PT_SUBSURFACE_PROFILE)
      END_PARAMETER()
    };

    // DXVK takes the descriptor layout for the entire pipeline from raygen.
    class ReSTIRPTVertexShader : public ManagedShader {
      BEGIN_PARAMETER()
      END_PARAMETER()
    };

    class ReSTIRPTExchangeShader : public ManagedShader {
      SHADER_SOURCE(ReSTIRPTExchangeShader, VK_SHADER_STAGE_COMPUTE_BIT, restir_pt_exchange)
      PUSH_CONSTANTS(ReSTIRPTArgs)

      BEGIN_PARAMETER()
        COMMON_RAYTRACING_BINDINGS
        STRUCTURED_BUFFER(RESTIR_PT_CURRENT)
        RW_STRUCTURED_BUFFER(RESTIR_PT_HISTORY)
      END_PARAMETER()
    };

    class ReSTIRPTResolveShader : public ManagedShader {
      SHADER_SOURCE(ReSTIRPTResolveShader, VK_SHADER_STAGE_COMPUTE_BIT, restir_pt_resolve)
      PUSH_CONSTANTS(ReSTIRPTArgs)

      BEGIN_PARAMETER()
        COMMON_RAYTRACING_BINDINGS
        STRUCTURED_BUFFER(RESTIR_PT_CURRENT)
        STRUCTURED_BUFFER(RESTIR_PT_HISTORY)
        RW_TEXTURE2D(RESTIR_PT_DUPLICATION)
        TEXTURE2D(RESTIR_PT_MOTION)
        RW_TEXTURE2D(INTEGRATE_INDIRECT_BINDING_SHARED_FLAGS_INPUT)
        RW_TEXTURE2D(INTEGRATE_INDIRECT_BINDING_INDIRECT_RADIANCE_HIT_DISTANCE_OUTPUT)
        RW_TEXTURE2D(INTEGRATE_INDIRECT_BINDING_REFLECTION_SEGMENT_OUTPUT)
      END_PARAMETER()
    };

    VkDeviceSize reservoirBufferSize(const VkExtent3D& extent) {
      return VkDeviceSize(extent.width) * extent.height * sizeof(PackedPTReservoir);
    }

    bool useTraceRay() {
      return RtxOptions::renderPassIntegrateIndirectRaytraceMode() == RenderPassIntegrateIndirectRaytraceMode::TraceRay;
    }

    enum class HitMode {
      General,
      Displaced,
      StandardWboit,
      CachedWboit,
    };

    // Fresh paths shade most hits. Reordering can cost more than it saves
    // there, while replay benefits from grouping its much sparser work.
    bool useReordering(bool initial, bool enabled) {
      return enabled && (!initial || ReSTIRPT::reorderInitialPaths());
    }

    // Only omit eyes, camera materials and portals when they are absent
    // from the current scene, as in the SHaRC standard-surface variant.
    HitMode getHitMode(const RaytraceArgs& args, bool wboit) {
      if (args.pomMode != DisplacementMode::Off && RtxOptions::Displacement::enableIndirectHit()) {
        return HitMode::Displaced;
      }
      const bool standard = wboit && args.neeCacheArgs.enable &&
        !args.eyeArgs.enableEyes && !args.enableRaytracedRenderTarget &&
        !args.numActiveRayPortals && RtxOptions::rayPortalModelTextureHashes().empty();
      return standard ? HitMode::StandardWboit : HitMode::General;
    }

    Rc<DxvkShader> getHitShader(bool initial, bool wboit, HitMode mode) {
      if (mode == HitMode::CachedWboit) {
        return GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_hit_cached_wboit);
      }
      if (mode == HitMode::StandardWboit) {
        return initial
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_hit_standard_wboit)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_reuse_hit_standard_wboit);
      }
      if (mode == HitMode::Displaced) {
        if (wboit) {
          return initial
            ? GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_hit_pom_wboit)
            : GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_reuse_hit_pom_wboit);
        }
        return initial
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_hit_pom)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_reuse_hit_pom);
      }
      if (wboit) {
        return initial
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_hit_wboit)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_reuse_hit_wboit);
      }
      return initial
        ? GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_hit)
        : GET_SHADER_VARIANT(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, ReSTIRPTVertexShader, restir_pt_reuse_hit);
    }

    DxvkRaytracingPipelineShaders getPipeline(bool initial, bool wboit, bool ser, bool omm, HitMode mode) {
      DxvkRaytracingPipelineShaders shaders;
      if (initial) {
        shaders.addGeneralShader(ser
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, ReSTIRPTTraceShader, restir_pt_initial_raygen_ser)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, ReSTIRPTTraceShader, restir_pt_initial_raygen));
        shaders.addGeneralShader(wboit
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_MISS_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_miss_wboit)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_MISS_BIT_KHR, ReSTIRPTVertexShader, restir_pt_initial_miss));
      } else {
        shaders.addGeneralShader(ser
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, ReSTIRPTTraceShader, restir_pt_reuse_raygen_ser)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, ReSTIRPTTraceShader, restir_pt_reuse_raygen));
        shaders.addGeneralShader(wboit
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_MISS_BIT_KHR, ReSTIRPTVertexShader, restir_pt_reuse_miss_wboit)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_MISS_BIT_KHR, ReSTIRPTVertexShader, restir_pt_reuse_miss));
      }
      shaders.addHitGroup(getHitShader(initial, wboit, mode), nullptr, nullptr);
      if (omm) {
        shaders.pipelineFlags |= VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT;
      }
      shaders.debugName = initial ? "ReSTIR PT Initial" : "ReSTIR PT Reuse";
      return shaders;
    }

    Rc<DxvkShader> getTraceShader(bool initial, bool wboit) {
      if (initial) {
        return wboit
          ? GET_SHADER_VARIANT(VK_SHADER_STAGE_COMPUTE_BIT, ReSTIRPTTraceShader, restir_pt_initial_wboit)
          : GET_SHADER_VARIANT(VK_SHADER_STAGE_COMPUTE_BIT, ReSTIRPTTraceShader, restir_pt_initial);
      }
      return wboit
        ? GET_SHADER_VARIANT(VK_SHADER_STAGE_COMPUTE_BIT, ReSTIRPTTraceShader, restir_pt_reuse_wboit)
        : GET_SHADER_VARIANT(VK_SHADER_STAGE_COMPUTE_BIT, ReSTIRPTTraceShader, restir_pt_reuse);
    }
  }

  bool ReSTIRPT::checkIsSupported(const DxvkDevice* pDevice, const VkExtent3D& extent) {
    // One descriptor must cover the entire reservoir at the internal render resolution.
    return reservoirBufferSize(extent) <= pDevice->properties().core.properties.limits.maxStorageBufferRange;
  }

  void ReSTIRPT::prewarmShaders(DxvkPipelineManager& pipelineManager, bool serSupported, bool ommSupported) {
    const bool all = RtxOptions::Shader::prewarmAllVariants();
    const auto registerHitShaders = [&](bool initial, bool wboit, bool ser, bool omm) {
      pipelineManager.registerRaytracingShaders(getPipeline(initial, wboit, ser, omm, HitMode::General));
      if (wboit) {
        pipelineManager.registerRaytracingShaders(getPipeline(initial, wboit, ser, omm, HitMode::StandardWboit));
        if (initial) {
          pipelineManager.registerRaytracingShaders(getPipeline(initial, wboit, ser, omm, HitMode::CachedWboit));
        }
      }
      if (all || RtxOptions::Displacement::enableIndirectHit()) {
        pipelineManager.registerRaytracingShaders(getPipeline(initial, wboit, ser, omm, HitMode::Displaced));
      }
    };

    for (bool wboit : {false, true}) {
      if (!all && wboit != RtxOptions::wboitEnabled()) {
        continue;
      }
      for (bool initial : {true, false}) {
        if (all) {
          for (int ser = serSupported; ser >= 0; --ser) {
            for (int omm = ommSupported; omm >= 0; --omm) {
              registerHitShaders(initial, wboit, ser, omm);
            }
          }
        } else if (useTraceRay()) {
          registerHitShaders(initial, wboit, useReordering(initial, serSupported),
            ommSupported && RtxOptions::OpacityMicromap::enable());
        }
        if (all || !useTraceRay()) {
          getTraceShader(initial, wboit);
        }
      }
    }
    if (all || useTraceRay()) {
      ReSTIRPTExchangeShader::getShader();
    }
    ReSTIRPTResolveShader::getShader();
  }

  void ReSTIRPT::showImguiSettings() {
    const bool reuse = temporalReuse() || spatialReuse();
    if (!reuse) {
      ImGui::TextDisabled("With both reuse options off, each pixel uses one fresh path.");
    }
    ImGui::BeginDisabled(!reuse);
    RemixGui::DragInt("Initial Paths", &initialSamplesObject(), 1.f, 1, kMaxInitialSamples, "%d", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(getInitialSampleCount() < kMaxInitialSamples);
    RemixGui::Checkbox("Refine Dark Surfaces", &refineDarkSurfacesObject());
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!useTraceRay() || !RtxOptions::isShaderExecutionReorderingInPathtracerIntegrateIndirectEnabled());
    RemixGui::Checkbox("Reorder Initial Paths", &reorderInitialPathsObject());
    ImGui::EndDisabled();
    RemixGui::Checkbox("Temporal Reuse", &temporalReuseObject());
    ImGui::BeginDisabled(!temporalReuse());
    RemixGui::DragInt("Maximum History", &maxHistoryLengthObject(), 1.f, 1, kMaxHistoryLength, "%d", ImGuiSliderFlags_AlwaysClamp);
    RemixGui::Checkbox("Reduce Duplicate Paths", &reduceDuplicationObject());
    ImGui::EndDisabled();
    RemixGui::Checkbox("Paired Spatial Reuse", &spatialReuseObject());
    ImGui::BeginDisabled(!temporalReuse() || !spatialReuse());
    RemixGui::Checkbox("Include Spatial Samples in History", &spatialFeedbackObject());
    RemixGui::DragFloat("Firefly Threshold", &fireflyThresholdObject(), 0.1f, 0.f, kMaxFireflyThreshold, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!reuse || !RtxOptions::isRayReconstructionEnabled());
    ImGui::BeginDisabled(!temporalReuse());
    RemixGui::Checkbox("Signal Disocclusions to Ray Reconstruction", &signalDisocclusionsObject());
    ImGui::EndDisabled();
    RemixGui::DragFloat("RR Fresh Sample Weight", &rrDecorrelationObject(), 0.01f, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
  }

  bool ReSTIRPT::isEnabled() const {
    return RtxOptions::useReSTIRPT();
  }

  void ReSTIRPT::onFrameBegin(Rc<DxvkContext>& ctx, const FrameBeginContext& frame) {
    RtxPass::onFrameBegin(ctx, frame);
    if (frame.resetHistory || frame.isCameraCut || !temporalReuse()) {
      m_historyValid = false;
    }
  }

  void ReSTIRPT::createDownscaledResource(Rc<DxvkContext>& ctx, const VkExtent3D& extent) {
    // An out-of-band resize can reach an active pass before the next frame's support check.
    if (!checkIsSupported(ctx->getDevice().ptr(), extent)) {
      return;
    }

    DxvkBufferCreateInfo info;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
    info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    info.size = reservoirBufferSize(extent);
    m_current = ctx->getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      DxvkMemoryStats::Category::RTXBuffer, "ReSTIR PT current paths");
    m_history = ctx->getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      DxvkMemoryStats::Category::RTXBuffer, "ReSTIR PT history");
    m_duplication = Resources::createImageResource(ctx, "ReSTIR PT duplication", extent, VK_FORMAT_R16_UINT);
    m_historyValid = false;
    Logger::info(str::format("[RTX] ReSTIR PT reservoirs: ", extent.width, "x", extent.height,
      ", ", 2 * info.size, " bytes plus duplication map"));
  }

  void ReSTIRPT::releaseDownscaledResource() {
    m_current = nullptr;
    m_history = nullptr;
    m_duplication.reset();
    m_historyValid = false;
    m_hasDuplication = false;
  }

  uint32_t ReSTIRPT::getInitialSampleCount() {
    return temporalReuse() || spatialReuse() ? std::clamp(initialSamples(), 1, kMaxInitialSamples) : 1;
  }

  bool ReSTIRPT::useInterleavedReuse(bool rayReconstruction) {
    return rayReconstruction && getInitialSampleCount() == 1 && temporalReuse() && spatialReuse() && !spatialFeedback();
  }

  void ReSTIRPT::dispatch(RtxContext& ctx, const Resources::RaytracingOutput& rtOutput) {
    ScopedCpuProfileZone();
    const auto& output = rtOutput.m_downscaled;
    const auto& extent = output.compositeOutputExtent;
    const auto& rayArgs = rtOutput.m_raytraceArgs;
    const auto frame = ctx.getDevice()->getCurrentFrameId();
    const bool wboit = RtxOptions::wboitEnabled();
    const bool temporal = temporalReuse();
    const bool spatial = spatialReuse();
    const bool reusePrevious = temporal && m_historyValid && m_lastFrame == frame - 1 &&
      m_lastMaxBounces == rayArgs.pathMaxBounces &&
      rtOutput.getPreviousPrimaryWorldPositionWorldTriangleNormal().matchesWriteFrameIdx(frame - 1);
    const bool saveSpatial = temporal && spatial && spatialFeedback();
    const uint32_t count = getInitialSampleCount();
    const bool interleave = useInterleavedReuse(rayArgs.enableDLSSRR);
    const uint32_t schedule = interleave ? RESTIR_PT_INTERLEAVE | ((frame & 3u) << RESTIR_PT_PHASE_SHIFT) : 0u;
    const bool buildDuplication = temporal && reduceDuplication();
    const VkExtent3D groups = util::computeBlockCount(extent, VkExtent3D { RESTIR_PT_GROUP_SIZE, RESTIR_PT_GROUP_SIZE, 1 });

    // Each compact workgroup expands to one scheduled tile in a 2x2 block.
    const VkExtent3D spatialGroups = interleave ? util::computeBlockCount(groups, VkExtent3D { 2, 2, 1 }) : groups;

    ReSTIRPTArgs args = {};
    args.historyLength = std::clamp(maxHistoryLength(), 1, kMaxHistoryLength);
    args.reduceDuplication = buildDuplication && m_hasDuplication;
    args.rrDecorrelation = rayArgs.enableDLSSRR ? std::clamp(rrDecorrelation(), 0.f, 1.f) : 0.f;
    if (!temporal && !spatial) {
      // Keep the original sum of all light endpoints when comparing without reuse.
      args.rrDecorrelation = 1.f;
    }
    ctx.setPushConstantBank(DxvkPushConstantBank::RTX);

    // Reuse the scene, material, light and output bindings of indirect integration.
    ctx.bindResourceBuffer(RESTIR_PT_CURRENT, DxvkBufferSlice(m_current));
    ctx.bindResourceBuffer(RESTIR_PT_HISTORY, DxvkBufferSlice(m_history));
    ctx.bindResourceView(RESTIR_PT_DUPLICATION, m_duplication.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_MOTION, output.primaryScreenSpaceMotionVector.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_VIRTUAL_MOTION, output.primaryVirtualMotionVector.view(Resources::AccessType::Read), nullptr);
    ctx.bindResourceView(RESTIR_PT_DISOCCLUSION_MASK, output.primaryDisocclusionThresholdMix.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_SHADING_NORMAL, output.primaryWorldShadingNormal.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_ALBEDO, output.primaryAlbedo.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_BASE_REFLECTIVITY, output.primaryBaseReflectivity.view(Resources::AccessType::Read), nullptr);
    ctx.bindResourceView(RESTIR_PT_ROUGHNESS, output.primaryPerceptualRoughness.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_VIEW_DIRECTION, output.primaryViewDirection.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_POSITION_ERROR, output.primaryPositionError.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_MATERIAL_DATA_0, output.sharedMaterialData0.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_MATERIAL_DATA_1, output.sharedMaterialData1.view, nullptr);
    ctx.bindResourceView(RESTIR_PT_SUBSURFACE_PROFILE, output.sharedSubsurfaceDiffusionProfileData.view, nullptr);

    const bool traceRay = useTraceRay();
    const HitMode hitMode = getHitMode(rayArgs, wboit);
    const auto trace = [&](bool initial, const ReSTIRPTArgs& constants) {
      VkExtent3D launch = extent;
      if (interleave && (constants.reuseFlags & RESTIR_PT_SPATIAL_PASS)) {
        launch.width = spatialGroups.width * RESTIR_PT_GROUP_SIZE;
        launch.height = spatialGroups.height * RESTIR_PT_GROUP_SIZE;
      } else if (constants.reuseFlags & RESTIR_PT_INTERLEAVE) {
        launch = util::computeBlockCount(extent, VkExtent3D { 2, 2, 1 });
        if (constants.reuseFlags & RESTIR_PT_MARK_DISOCCLUSIONS) {
          // The other three quadrants test the remaining receivers for disocclusion.
          launch.width *= 2;
          launch.height *= 2;
        }
      }
      if (traceRay) {
        const bool ser = useReordering(initial, RtxOptions::isShaderExecutionReorderingInPathtracerIntegrateIndirectEnabled());
        // The first draw uses the cached emitter table.
        // Extra draws and replay may need to reconstruct a sampled triangle.
        const bool cached = initial && !constants.extraSamples && hitMode == HitMode::StandardWboit &&
          rayArgs.neeCacheArgs.enableAnalyticalLight && !(rayArgs.enableRtxdi && rayArgs.enableRtxdiSampleStealing);
        ctx.bindRaytracingPipelineShaders(getPipeline(initial, wboit, ser, RtxOptions::getEnableOpacityMicromap(),
          cached ? HitMode::CachedWboit : hitMode));
        ctx.pushConstants(0, sizeof(constants), &constants);
        ctx.traceRays(launch.width, launch.height, 1);
      } else {
        ctx.bindShader(VK_SHADER_STAGE_COMPUTE_BIT, getTraceShader(initial, wboit));
        ctx.pushConstants(0, sizeof(constants), &constants);
        const auto blocks = util::computeBlockCount(launch, VkExtent3D { RESTIR_PT_GROUP_SIZE, RESTIR_PT_GROUP_SIZE, 1 });
        ctx.dispatch(blocks.width, blocks.height, blocks.depth);
      }
    };

    {
      ScopedGpuProfileZone(&ctx, "ReSTIR PT Initial");
      ReSTIRPTArgs sampleArgs = args;
      sampleArgs.reuseFlags = (count > 1 || interleave) ? RESTIR_PT_SEPARATE_LIGHTS : 0u;
      if (count == kMaxInitialSamples && refineDarkSurfaces()) {
        sampleArgs.reuseFlags |= RESTIR_PT_REFINE_DARK;
      }
      // The first draw consumes the direct pass's ray and writes the NEE training task.
      trace(true, sampleArgs);
      if (count > 1) {
        sampleArgs.extraSamples = count - 1;
        trace(true, sampleArgs);
      }
    }

    // Resolve applies the RR mix to shading only. Keep both histories independent of it.
    ReSTIRPTArgs reuseArgs = args;
    if (reusePrevious) {
      ScopedGpuProfileZone(&ctx, "ReSTIR PT Temporal");
      if (rayArgs.enableDLSSRR && signalDisocclusions()) {
        reuseArgs.reuseFlags = RESTIR_PT_MARK_DISOCCLUSIONS;
      }
      // Only replay one receiver per block. The others keep their fresh paths.
      if (interleave && rayArgs.debugView != DEBUG_VIEW_RESTIR_PT_REPLAY_ERROR &&
          rayArgs.debugView != DEBUG_VIEW_RESTIR_PT_REPROJECTION &&
          rayArgs.debugView != DEBUG_VIEW_RESTIR_PT_TEMPORAL_RADIANCE) {
        reuseArgs.reuseFlags |= schedule;
      }
      trace(false, reuseArgs);
    }

    if (spatial) {
      ScopedGpuProfileZone(&ctx, "ReSTIR PT Paired Spatial");
      reuseArgs.reuseFlags = RESTIR_PT_SPATIAL_PASS | schedule;
      reuseArgs.fireflyThreshold = std::clamp(fireflyThreshold(), 0.f, kMaxFireflyThreshold);
      trace(false, reuseArgs);
      if (traceRay) {
        // Inline queries exchange weights in group memory. Trace Ray needs a separate dispatch.
        ctx.bindShader(VK_SHADER_STAGE_COMPUTE_BIT, ReSTIRPTExchangeShader::getShader());
        ctx.pushConstants(0, sizeof(reuseArgs), &reuseArgs);
        ctx.dispatch(spatialGroups.width, spatialGroups.height, spatialGroups.depth);
      }
    }

    {
      ScopedGpuProfileZone(&ctx, "ReSTIR PT Resolve");
      // Spatial reuse writes to m_history after temporal reuse finishes reading it.
      // Count duplicates in the paths saved for next frame, even if shading uses the other buffer.
      ctx.bindResourceBuffer(RESTIR_PT_CURRENT, DxvkBufferSlice(saveSpatial ? m_history : m_current));
      ctx.bindResourceBuffer(RESTIR_PT_HISTORY, DxvkBufferSlice(spatial ? m_history : m_current));
      args.reuseFlags = spatial ? RESTIR_PT_SPATIAL_PASS | schedule : 0u;
      args.reduceDuplication = buildDuplication;
      args.fireflyThreshold = temporal && spatial ? reuseArgs.fireflyThreshold : 0.f;
      const auto resolveGroups = util::computeBlockCount(extent, VkExtent3D { RESTIR_PT_RESOLVE_SIZE, RESTIR_PT_RESOLVE_SIZE, 1 });
      ctx.bindShader(VK_SHADER_STAGE_COMPUTE_BIT, ReSTIRPTResolveShader::getShader());
      ctx.pushConstants(0, sizeof(args), &args);
      ctx.dispatch(resolveGroups.width, resolveGroups.height, resolveGroups.depth);
    }

    // Release the context's cached references so switching modes can free the buffers and guides.
    ctx.bindResourceBuffer(RESTIR_PT_CURRENT, DxvkBufferSlice());
    ctx.bindResourceBuffer(RESTIR_PT_HISTORY, DxvkBufferSlice());
    for (uint32_t slot = RESTIR_PT_DUPLICATION; slot <= RESTIR_PT_DISOCCLUSION_MASK; ++slot) {
      ctx.bindResourceView(slot, nullptr, nullptr);
    }

    if (!saveSpatial) {
      std::swap(m_history, m_current);
    }
    m_lastFrame = frame;
    m_lastMaxBounces = rayArgs.pathMaxBounces;
    m_hasDuplication = buildDuplication;
    m_historyValid = temporal;
  }
}
