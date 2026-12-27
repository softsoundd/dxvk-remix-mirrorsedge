/*
* Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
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

#include "rtx_types.h"
#include "rtx/pass/atmosphere/atmosphere_args.h"
#include "rtx/pass/volume_args.h"
#include "rtx/utility/shader_types.h"
#include "rtx_resources.h"
#include "rtx_camera_manager.h"

namespace dxvk {

  // Size of the froxel radiance cache while volumetrics are off (rtx.volumetrics.consumerCacheQuality).
  enum class FroxelConsumerCacheQuality : int {
    Off = 0,
    Low,
    Medium,
    High,
    Full
  };

  class RtxGlobalVolumetrics : public CommonDeviceObject, public RtxPass {

  public:
    enum QualityLevel : uint32_t {
      Low = 0,
      Medium,
      High,
      Ultra,
      Insane,
      QualityCount
    };

    // We'll be taking the log of transmittance, and so must protect against log(1) == 0, since this will be used in a division.  
    // Care must also be taken to not end up with a number that will break FP16 assumptions internal to volumetrics system. 
    // This number was found empirically.
    static constexpr float MaxTransmittanceValue = 1.f - 1.f / 255.f;

    // Minimum transmittance value to avoid log(0)
    static constexpr float MinTransmittanceValue = 1.f / 255.f;

    enum PresetType : uint32_t {
      Default,
      HeavyFog,
      LightFog,
      Mist,
      Haze,
      Dust,
      Smoke,
      PresetCount
    };

    struct Preset {
      Vector3 transmittanceColor;
      float transmittanceMeasurementDistance;
      Vector3 singleScatteringAlbedo;
      float anisotropy;
      // Physical Atmosphere lighting knobs (presets do not set fogDensityScaleHeight).
      float atmosphereVolumeAmbientScale;
      float fogSunVisibilityGain;
      float multiScatterResidualScale;
      float fogSkyAttenuationPower;
      float groundBounceScale;

      Preset(Vector3 transmittanceColor, float transmittanceDistance,
        Vector3 scatteringAlbedo, float aniso,
        float skyAmbient = 0.75f, float sunGain = 1.2f,
        float msResidual = 0.04f, float skyAttnPow = 0.65f, float groundBounce = 0.15f)
        : transmittanceColor(transmittanceColor),
        transmittanceMeasurementDistance(transmittanceDistance),
        singleScatteringAlbedo(scatteringAlbedo),
        anisotropy(aniso),
        atmosphereVolumeAmbientScale(skyAmbient),
        fogSunVisibilityGain(sunGain),
        multiScatterResidualScale(msResidual),
        fogSkyAttenuationPower(skyAttnPow),
        groundBounceScale(groundBounce) { }
    };

    static void onFroxelResourceOptionsChanged(DxvkDevice* device);

    // Froxel Radiance Cache/Volumetric Lighting ptions
    // Note: The effective froxel grid resolution (based on the resolution scale) and froxelDepthSlices when multiplied together give the number of froxel cells, and this should be greater than the maximum number of
    // "concurrent" threads the GPU can execute at once to saturate execution and ensure maximal occupancy. This can be calculated by looking at how many warps per multiprocessor the GPU can have at once (This can
    // be found in CUDA Tuning guides such as https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and then multiplying it by the number of multiprocessors (SMs) on the GPU in question, and finally turning
    // this into a thread count by mulitplying by how many threads per warp there are (typically 32).
    // Example for a RTX 3090: 82 SMs * 64 warps per SM * 32 threads per warp = 167,936 froxels to saturate the GPU. It is fine to be a bit below this though as most gpus will have fewer SMs than this, and higher resolutions
    // will also use more froxels due to how the grid is allocated with respect to the (downscaled when DLSS is in use) resolution, and we don't want the froxel passes to be too expensive (unless higher quality results are desired).
    RTX_OPTION_ARGS("rtx.volumetrics", float, restirGridGuardBandFactor, 1.1f, "The scale factor for the restir grid guard band, which is an extended part of the viewing frustum for which we should calculate lighting information for, even though they are technically offscreen.  This helps reduce noise in cases where the camera is moving around.",
                    args.minValue = 1.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", uint32_t, restirGridScale, 4,
               "The scale factor to divide the x and y froxel grid resolution by to determine the x and y dimensions of the ReSTIR froxel grid.\n"
               "Note that unlike the rtx.volumetrics.froxelGridResolutionScale option this is not dividing the render resolution, but rather is a scalar on top of the resulting froxel grid resolution after it is divided by the resolution scale.",
               args.minValue = static_cast<uint32_t>(1), args.onChangeCallback = &onFroxelResourceOptionsChanged);
    RTX_OPTION_ARGS("rtx.volumetrics", uint32_t, froxelGridResolutionScale, 8, "The scale factor to divide the x and y render resolution by to determine the x and y dimensions of the froxel grid.",
                    args.minValue = static_cast<uint32_t>(1), args.onChangeCallback = &onFroxelResourceOptionsChanged, args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION_ARGS("rtx.volumetrics", uint16_t, froxelDepthSlices, 64, "The z dimension of the froxel grid. Must be constant after initialization.",
                    args.minValue = static_cast<uint16_t>(1), args.maxValue = std::numeric_limits<uint16_t>::max(), args.onChangeCallback = &onFroxelResourceOptionsChanged, args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION_ARGS("rtx.volumetrics", uint16_t, restirFroxelDepthSlices, 128, "The z dimension of the ReSTIR froxel grid. Must be constant after initialization.",
                    args.minValue = static_cast<uint16_t>(1), args.maxValue = std::numeric_limits<uint16_t>::max(), args.onChangeCallback = &onFroxelResourceOptionsChanged);
    RTX_OPTION_ARGS("rtx.volumetrics", uint8_t, maxAccumulationFrames, 128,
               "The number of frames to accumulate volume lighting samples over, maximum of 254.\n"
               "Large values result in greater image stability at the cost of potentially more temporal lag."
               "Should generally be set to as large a value as is viable as the froxel radiance cache is assumed to be fairly noise-free and stable which temporal accumulation helps with.",
               args.minValue = static_cast<uint8_t>(1), args.maxValue = std::numeric_limits<uint8_t>::max());
    RTX_OPTION_ARGS("rtx.volumetrics", float, froxelDepthSliceDistributionExponent, 2.0f, "The exponent to use on depth values to nonlinearly distribute froxels away from the camera. Higher values bias more froxels closer to the camera with 1 being linear.",
                    args.minValue = 1e-4f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, froxelMaxDistanceMeters, 20.0f, "The maximum distance in world units to allocate the froxel grid out to. Should be less than the distance between the camera's near and far plane, as the froxel grid will clip to the far plane otherwise.  The unit of measurement is meters.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, froxelFireflyFilteringLuminanceThreshold, 1000.0f, "Sets the maximum luminance threshold for the volumetric firefly filtering to clamp to.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", uint32_t, initialRISSampleCount, 32,
               "The number of RIS samples to select from the global pool of lights when constructing a Reservoir sample.\n"
               "Higher values generally increases the quality of the selected light sample, though similar to the general RIS light sample count has diminishing returns.",
               args.minValue = static_cast<uint32_t>(1));
    RTX_OPTION("rtx.volumetrics", bool, enableInitialVisibility, true,
               "Determines whether to trace a visibility ray for Reservoir samples.\n"
               "Results in slightly less noise with the volumetric froxel grid light samples at the cost of a ray per froxel cell each frame and should generally be enabled.");
    RTX_OPTION("rtx.volumetrics", bool, visibilityReuse, true,
               "Determines whether to reuse visibility ray samples spatially across the reservoir.\n"
               "Results in slightly less noise with the volumetric froxel grid light samples at the cost of a ray per froxel cell each frame and should generally be enabled.");
    RTX_OPTION("rtx.volumetrics", bool, enableTemporalResampling, true,
               "Indicates if temporal resampling should be used for volume integration.\n"
               "Temporal resampling allows for reuse of temporal information when picking froxel grid light samples similar to how ReSTIR works, providing higher quality light samples.\n"
               "This should generally be enabled but currently due to the lack of temporal bias correction this option will slightly bias the lighting result.");
    RTX_OPTION("rtx.volumetrics", bool, enableSpatialResampling, true,
               "Indicates if spatial resampling should be used for volume integration.\n"
               "Spatial resampling allows for reuse of spatial information when picking froxel grid light samples similar to how ReSTIR works, providing higher quality light samples.\n");
    RTX_OPTION_ARGS("rtx.volumetrics", uint16_t, temporalReuseMaxSampleCount, 2, "The number of samples to clamp temporal reservoirs to, should usually be around the value: desired_max_history_frames * average_reservoir_samples.",
                    args.minValue = static_cast<uint16_t>(1), args.maxValue = std::numeric_limits<uint16_t>::max());
    RTX_OPTION_ARGS("rtx.volumetrics", uint16_t, spatialReuseMaxSampleCount, 8, "The number of spatial samples to perform, generally higher is better, but the law of diminishing returns applies.",
                    args.minValue = static_cast<uint16_t>(1));
    RTX_OPTION_ARGS("rtx.volumetrics", float, spatialReuseSamplingRadius, 0.8f, "Search radius (in froxels) to search for neighbour candidates in spatial reuse pass.",
                    args.minValue = 0.0f);
    RTX_OPTION_FLAG("rtx.volumetrics", bool, enableReferenceMode, false, RtxOptionFlags::NoSave, "Enables reference mode for volumetrics.  This is very expensive, but allows for rendering engineers to test how close sampling approximations are to the real thing. This will not save.");
    RTX_OPTION("rtx.volumetrics", bool, environmentLightSamplingEnabled, false,
               "Samples the environment in volumetric lighting: the sky, including dome lights.\n"
               "Directions are distributed uniformly as rtx.volumetrics.environmentLightSamplingDistribution selects, by default over the hemisphere above the horizon.\n"
               "Volumetric ReSTIR streams one environment candidate into its initial light sampling, and reference mode adds one environment sample per froxel each frame.\n"
               "This adds sky light to the fog and to particles and other surfaces lit through the froxel radiance cache, which otherwise receive no sky light.");
    RTX_OPTION("rtx.volumetrics", EnvironmentLightSamplingDistribution, environmentLightSamplingDistribution, EnvironmentLightSamplingDistribution::UniformUpperHemisphere,
               "The directions that environment light sampling draws from, when rtx.volumetrics.environmentLightSamplingEnabled is set.\n"
               "0: Uniform Upper Hemisphere, 1: Uniform Sphere.\n"
               "The upper hemisphere skips light from below the horizon, which the ground usually hides from the fog.\n"
               "The sphere also samples that light, but sends half of its samples below the horizon.");
    RTX_OPTION_ARGS("rtx.volumetrics", bool, enable, true,
               "Enabling volumetric lighting provides higher quality ray traced physical volumetrics, disabling falls back to cheaper depth based fog.\n"
               "Note that disabling this option does not disable the froxel radiance cache as a whole as it is still needed for other non-volumetric lighting approximations; "
               "rtx.volumetrics.consumerCacheQuality sets how much of it is kept (shrunk by default, or skipped).",
               args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION_ARGS("rtx.volumetrics", FroxelConsumerCacheQuality, consumerCacheQuality, FroxelConsumerCacheQuality::Medium,
               "Froxel radiance cache resolution while rtx.volumetrics.enable is off. With volumetrics off the cache's only readers are its "
               "surface consumers - opacity-lighting-approximated particles (smoke, dust), the decal/PSR diffuse approximation and the "
               "stochastic alpha blend radiance-volume fallback - which need far less resolution than visible fog does.\n"
               "Off (0): the cache is skipped (no GPU cost, its textures shrink to 1x1x1 placeholders) and those consumers receive no cache light.\n"
               "Low (1): grid 4x coarser in x and y, half the depth slices (~1/32 of the full cache's cells).\n"
               "Medium (2, default): grid 2x coarser in x and y, half the depth slices (~1/8 of the cells).\n"
               "High (3): grid 2x coarser in x and y, all depth slices (~1/4 of the cells).\n"
               "Full (4): the full-size cache volumetrics use.\n"
               "The reduction applies on top of rtx.volumetrics.froxelGridResolutionScale and to both the froxel and the ReSTIR grid; "
               "changing it reallocates the cache and restarts its history. Ignored while volumetrics are on.",
               args.minValue = FroxelConsumerCacheQuality::Off, args.maxValue = FroxelConsumerCacheQuality::Full,
               args.flags = RtxOptionFlags::UserSetting);
    RTX_OPTION("rtx.volumetrics", bool, enableTranslucentShadows, false,
               "Calculate coloured shadows from translucent materials (i.e. glass, water) in volumetric lighting. In engineering terms: include OBJECT_MASK_TRANSLUCENT into volumetric visibility rays.");
    RTX_OPTION_ARGS("rtx.volumetrics", Vector3, transmittanceColor, Vector3(0.999f, 0.999f, 0.999f),
               "NOT fog paint color. Fraction of light remaining after transmittanceMeasurementDistanceMeters (sRGB/gamma).\n"
               "Darker = higher extinction. Visible fog brightness comes from in-scattered lighting, not this swatch alone.\n"
               "sigma_t = -ln(linear(transmittanceColor)) / measurementDistance; sigma_s = sigma_t * singleScatteringAlbedo.\n"
               "With inheritAtmosphereLightingColor, low sun desaturates σ_s and applies a mild warm bias without disabling these knobs at high sun.",
               args.minValue = Vector3(0.0f, 0.0f, 0.0f), args.maxValue = Vector3(1.0f, 1.0f, 1.0f));
    RTX_OPTION_ARGS("rtx.volumetrics", float, transmittanceMeasurementDistanceMeters, 200.0f,
                    "Distance at which transmittanceColor was measured. Lower = denser medium (higher extinction). Units are meters, respects scene scale.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", Vector3, singleScatteringAlbedo, Vector3(0.999f, 0.999f, 0.999f),
               "Ratio of scattering to extinction (sigma_s / sigma_t), linearly encoded. Near 1 = almost all extinction is scatter (bright, lit fog); lower = more pure absorption (less in-scatter for the same density).\n"
               "This is not a fog tint swatch — lit fog color comes from scene/atmosphere lights sampled into the froxel cache.",
               args.minValue = Vector3(0.0f, 0.0f, 0.0f), args.maxValue = Vector3(1.0f, 1.0f, 1.0f));
    RTX_OPTION_ARGS("rtx.volumetrics", float, anisotropy, 0.0f, "The anisotropy of the scattering phase function (-1 being backscattering, 0 being isotropic, 1 being forward scattering).",
                    args.minValue = -1.0f, args.maxValue = 1.0f);
    RTX_OPTION("rtx.volumetrics", bool, enableInPortals, false,
               "Enables using extra frustum-aligned volumes for lighting in portals.\n"
               "Note that enabling this option will require 3x the memory of the typical froxel grid as well as degrade performance in some cases.\n"
               "This option should be enabled always in games using ray portals for proper looking volumetrics through them, but should be disabled on any game not using ray portals.\n"
               "Additionally, this setting must be set at startup and changing it will not take effect at runtime.");
    RTX_OPTION("rtx.volumetrics", bool, enableHeterogeneousFog, false, "Enables a noise-driven heterogeneous fog approximation.");
    RTX_OPTION_ARGS("rtx.volumetrics", float, noiseFieldSubStepSizeMeters, 10.0f, "Maximum substep size in world space for sampling the heterogeneous fog noise volume. Units are meters, respects scene scale.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, noiseFieldTimeScale, 0.5f,
               "A scale factor to apply to the time parameter of the noise field to use for heterogenous fog.\n"
               "Higher values cause the field to modulate faster, whereas lower values cause the field to modulate slower. Setting this scale to 0 will stop temporal noise modulation entierly.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, noiseFieldDensityScale, 1.0f, "A scale factor to apply to the noise field when mapping noise values to heterogeneous fog volume density. Higher values will make the fog more dense on average, whereas lower values will make the fog thinner on average.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, noiseFieldDensityExponent, 2.0f, "A exponent factor to apply to the noise field when mapping noise values to heterogeneous fog volume density. A value of 1 will result in a linear mapping whereas higher exponents will make the noise field more contrastey by reducing the influence of lower noise values.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", uint32_t, noiseFieldOctaves, 2.0f,
               "Visual Parameter: Controls how much detail is in the heterogeneous fog noise volume. Detail will be fundamentally limited by the resolution of the froxel grid.\n"
               "Values must be in the range [1, 8]. Higher values will become significantly costly and have diminishing returns in terms of visual fidelity.",
               args.minValue = static_cast<uint32_t>(1), args.maxValue = static_cast<uint32_t>(8));
    RTX_OPTION_ARGS("rtx.volumetrics", float, noiseFieldInitialFrequencyPerMeter, 8.0f, "Visual Parameter: The initial frequency at which to sample the heterogeneous fog noise volume in terms of noise coordinate units per meter, respecting scene scale.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, noiseFieldLacunarity, 2.0f, "Visual Parameter: A scale factor in the range (0, infinity) to apply to the noise frequency with each noise octave. Values above 1 increase the frequency with each octave and thus \"narrow\" the noise faster, whereas values below 1 reduce the frequency each octave.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, noiseFieldGain, 0.5f, "Visual Parameter: A scale factor in the range (0, infinity) to apply to the noise amplitude with each noise octave. Larger values typically make the noise field more jagged whereas lower values make the noise field smoother.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, depthOffset, 0.5f, "Depth offset to avoid volumetric light leaking.",
                    args.minValue = 0.0f);
    RTX_OPTION("rtx.volumetrics", bool, enableAtmosphere, true,
               "Enables a finite atmosphere shell in the volumetrics system (planet radius + height).\n"
               "When false, the volumetric volume is assumed to reach to infinity in every direction; when true the volumetric volume is limited to a finite atmosphere controlled by atmosphereHeightMeters and atmospherePlanetRadiusMeters.\n"
               "This should be enabled for outdoor settings: without a finite atmosphere, infinite light sources such as distant lights (including the Physical Atmosphere sun injected as an RtDistantLight) will not light fog correctly.\n"
               "Note: this geometric shell is unrelated to rtx.skyMode Physical Atmosphere (Hillaire sky); both are typically needed together outdoors.");
    RTX_OPTION_ARGS("rtx.volumetrics", float, atmospherePlanetRadiusMeters, 10000.f, "Radius of the planet in meters, respects scene scale.",
                    args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, atmosphereHeightMeters, 80.0f, "Height of the atmosphere in meters, respects scene scale.",
                    args.minValue = 0.0f);
    RTX_OPTION("rtx.volumetrics", bool, atmosphereInverted, false,
               "A flag to invert the rendering of the volumetric atmosphere if rtx.volumetrics.enableAtmosphere is enabled.\n"
               "Some games render the world upside down and that cannot be detected automatically, this setting can be used to correct that inversion for the volumetric atmosphere.");
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogDensityScaleHeightMeters, 15.0f,
               "Exponential fog density scale height in meters (σ falls as exp(-h/H) above the planet surface).\n"
               "0 disables height falloff (homogeneous). Typical ground fog: 10–20 m.\n"
               "Works with or without enableAtmosphere; outdoor maps should keep the atmosphere shell on.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, groundBounceScale, 0.15f,
               "Physical Atmosphere only. Scales sun×ground-albedo upward lobe injected into froxel SH (cheap bounce approx, not GI).",
               args.minValue = 0.0f, args.maxValue = 2.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogSkyAttenuationPower, 0.65f,
               "Physical Atmosphere only. Softens how much thick fog dims the sky, so the sky still shows through it.\n"
               "The fog's transmittance is raised to a power that moves from 1 toward this value as the fog's optical depth grows. 1 never softens it.",
               args.minValue = 0.05f, args.maxValue = 2.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogSunFireflyScale, 4.0f,
               "Physical Atmosphere only. Multiplies froxel firefly luminance threshold for distant lights so sun shafts are less clipped.",
               args.minValue = 1.0f, args.maxValue = 32.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, multiScatterResidualScale, 0.04f,
               "Physical Atmosphere only. Small isotropic multi-scatter residual from the sky mean.\n"
               "When sky ambient strength > 0 this is injected into froxel SH on the GPU (CPU residual is skipped to avoid double-counting).\n"
               "Directional sky lighting comes from the sky-view LUT hemisphere; keep this low.",
               args.minValue = 0.0f, args.maxValue = 1.0f);
    RTX_OPTION_FLAG("rtx.volumetrics", bool, debugDisableRadianceScaling, false, RtxOptionFlags::NoSave,
               "Disables the volumetric radiance scaling feature, this effectively sets the per light radiance scaling to 1.f.  Useful when debugging issues when this feature is suspected.\n"
               "Do not ship your mod with this in the rtx.conf.");

    // Note: Options for remapping legacy D3D9 fixed function fog parameters to volumetric lighting parameters and overwriting the global volumetric parameters when fixed function fog is enabled.
    // Useful for cases where dynamic fog parameters are used throughout a game (or very per-level) that cannot be captrued merely in a global set of volumetric parameters. To see remapped results
    // volumetric lighting in general must be enabled otherwise these settings will have no effect.
    RTX_OPTION("rtx.volumetrics", bool, enableFogRemap, false,
               "A flag to enable or disable fixed function fog remapping. Only takes effect when volumetrics are enabled.\n"
               "Typically many old games used fixed function fog for various effects and while sometimes this fog can be replaced with proper volumetrics globally, other times require some amount of dynamic behavior controlled by the game.\n"
               "When enabled this option allows for remapping of fixed function fog parameters from the game to volumetric parameters to accomodate this dynamic need.");
    RTX_OPTION("rtx.volumetrics", bool, enableFogColorRemap, false,
               "A flag to enable or disable remapping fixed function fox's color. Only takes effect when fog remapping in general is enabled.\n"
               "Enables or disables remapping functionality relating to the color parameter of fixed function fog with the exception of the multiscattering scale (as this scale can be set to 0 to disable it).\n"
               "This allows dynamic changes to the game's fog color to be reflected somewhat in the volumetrics system. Overrides the specified volumetric transmittance color.");
    RTX_OPTION("rtx.volumetrics", bool, enableFogMaxDistanceRemap, true,
               "A flag to enable or disable remapping fixed function fox's max distance. Only takes effect when fog remapping in general is enabled.\n"
               "Enables or disables remapping functionality relating to the max distance parameter of fixed function fog.\n"
               "This allows dynamic changes to the game's fog max distance to be reflected somewhat in the volumetrics system. Overrides the specified volumetric transmittance measurement distance.");
    RTX_OPTION_ARGS("rtx.volumetrics", float, waterFogDensityThreshold, 0.065f,
               "The fog density threshold for determining when to use physical volumetrics vs fixed function fog.\n"
               "Values below this threshold will use physical volumetrics, while values above will fall back to fixed function fog.\n"
               "This threshold was created specifically for Portal RTX's underwater fixed function fog.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogRemapMaxDistanceMinMeters, 1.0f,
               "A value controlling the \"max distance\" fixed function fog parameter's minimum remapping bound.\n"
               "Note that fog remapping and fog max distance remapping must be enabled for this setting to have any effect.  In meters.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogRemapMaxDistanceMaxMeters, 40.0f,
               "A value controlling the \"max distance\" fixed function fog parameter's maximum remapping bound.\n"
               "Note that fog remapping and fog max distance remapping must be enabled for this setting to have any effect.  In meters.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogRemapTransmittanceMeasurementDistanceMinMeters, 20.0f,
               "A value representing the transmittance measurement distance's minimum remapping bound.\n"
               "When the fixed function fog's \"max distance\" parameter is at or below its specified minimum the volumetric system's transmittance measurement distance will be set to this value and interpolated upwards.\n"
               "Note that fog remapping and fog max distance remapping must be enabled for this setting to have any effect.  In meters.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogRemapTransmittanceMeasurementDistanceMaxMeters, 100.0f,
               "A value representing the transmittance measurement distance's maximum remapping bound.\n"
               "When the fixed function fog's \"max distance\" parameter is at or above its specified maximum the volumetric system's transmittance measurement distance will be set to this value and interpolated upwards.\n"
               "Note that fog remapping and fog max distance remapping must be enabled for this setting to have any effect.  In meters.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogRemapColorMultiscatteringScale, 0.1f,
               "A value representing the scale of the fixed function fog's color in the multiscattering approximation.\n"
               "This scaling factor is applied to the fixed function fog's color and becomes a multiscattering approximation in the volumetrics system.\n"
               "Sometimes useful but this multiscattering approximation is very basic (just a simple ambient term for now essentially) and may not look very good depending on various conditions.",
               args.minValue = 0.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, atmosphereVolumeAmbientScale, 1.0f,
               "Physical Atmosphere only. Gain on the sky-view LUT hemisphere injected into froxel SH.\n"
               "0 disables sky→froxel lighting, 1 = physical (unbiased hemisphere integral). Typical range 0.5–1.5.",
               args.minValue = 0.0f, args.maxValue = 4.0f);
    RTX_OPTION("rtx.volumetrics", bool, skyAmbientVisibility, true,
               "Physical Atmosphere only. Trace a visibility ray per sky ambient sample so interiors do not inherit\n"
               "outdoor sky radiance. Disabling it leaves the estimate unoccluded, which tints indoor translucent\n"
               "surfaces with sky colour since their diffuse layer reads the froxel cache directly.");
    RTX_OPTION_ARGS("rtx.volumetrics", uint32_t, skyVisibilitySampleCount, 1,
               "Physical Atmosphere only. Sky ambient samples (and therefore visibility rays) per froxel per frame.\n"
               "Each sample is an unbiased 2*pi/N estimate of the visible sky hemisphere and the froxel history averages up to\n"
               "maxAccumulationFrames of them, so one sample per frame converges to the same result as more; every extra sample\n"
               "traces another full-length visibility ray per froxel. Raise only if fast camera motion leaves visible noise in\n"
               "freshly disoccluded fog.",
               args.minValue = 1u, args.maxValue = 8u);
    RTX_OPTION_ARGS("rtx.volumetrics", float, reflectionFogMinSpecularAlbedo, 0.06f,
               "Composite fogs the first indirect bounce of non-PSR pixels along the mirror direction as a stand-in for fog seen in\n"
               "glossy reflections, scaled by the surface's primary specular albedo. That second froxel integration is skipped when the\n"
               "specular albedo is below this value on every channel, since the term is then a fraction of a percent of the pixel\n"
               "(dielectrics at non-grazing angles sit near 0.04). Metals and grazing angles keep it. 0 integrates every pixel.",
               args.minValue = 0.0f, args.maxValue = 1.0f);
    RTX_OPTION_ARGS("rtx.volumetrics", float, fogSunVisibilityGain, 1.2f,
               "Artistic gain on directional froxel in-scatter (sun shafts / anisotropic lobe excess over isotropic sky fill).\n"
               "Does not scale the isotropic sky floor or multiScatteringEstimate — raise for stronger shafts without washing ambient fog.\n"
               "Only applied when rtx.skyMode is Physical Atmosphere; otherwise forced to 1. 1 = physical balance of the SH eval.",
               args.minValue = 0.0f, args.maxValue = 50.0f);
    RTX_OPTION("rtx.volumetrics", bool, inheritAtmosphereLightingColor, true,
               "Physical Atmosphere only. At low sun elevation, desaturate σ_s and apply a mild warm bias so cool media\n"
               "respond realistically to warm sunlight. High sun keeps full artistic albedo/transmittance colour.\n"
               "Disable to keep fog colour fixed regardless of sun elevation.");

    enum class RaytraceMode {
      RayQuery = 0,
      RayQueryRayGen,
      TraceRay,
      Count
    };

    RtxGlobalVolumetrics(DxvkDevice* device);
    ~RtxGlobalVolumetrics() = default;

    VolumeArgs getVolumeArgs(CameraManager const& cameraManager, FogState const& fogState,
                             AtmosphereArgs const& atmosphereArgs, bool enablePortalVolumes) const;

    void dispatch(class RtxContext* ctx, const Resources::RaytracingOutput& rtOutput, uint32_t numActiveFroxelVolumes);

    // Whether the froxel radiance cache passes run this frame.
    bool isFroxelCacheActive() const { return m_froxelCacheMode != FroxelConsumerCacheQuality::Off; }

    const Resources::Resource& getCurrentVolumeReservoirs() const { return m_volumeReservoirs[0]; }
    const Resources::Resource& getPreviousVolumeReservoirs() const { return m_volumeReservoirs[1]; }
    const Resources::Resource& getCurrentVolumeAccumulatedRadianceY() const { return m_volumeAccumulatedRadianceY[m_swapTextures]; }
    const Resources::Resource& getPreviousVolumeAccumulatedRadianceY() const { return m_volumeAccumulatedRadianceY[!m_swapTextures]; }
    const Resources::Resource& getCurrentVolumeAccumulatedRadianceCoCg() const { return m_volumeAccumulatedRadianceCoCg[m_swapTextures]; }
    const Resources::Resource& getPreviousVolumeAccumulatedRadianceCoCg() const { return m_volumeAccumulatedRadianceCoCg[!m_swapTextures]; }
    const Resources::Resource& getCurrentVolumeAccumulatedRadianceAge() const { return m_volumeAccumulatedRadianceAge[m_swapTextures]; }
    const Resources::Resource& getPreviousVolumeAccumulatedRadianceAge() const { return m_volumeAccumulatedRadianceAge[!m_swapTextures]; }

    void showPresetMenu();
    // The quality level buttons while volumetrics are on (disabled when presetLocked), the
    // consumer cache dropdown while they are off; showGridSize adds the live grid extent.
    void showFroxelCacheQuality(bool presetLocked, bool showGridSize);
    void showImguiUserSettings();
    void showImguiSettings();

    void setQualityLevel(const QualityLevel desiredQualityLevel);
    void setPreset(const PresetType desiredPreset);

    virtual void onFrameBegin(Rc<DxvkContext>& ctx, const FrameBeginContext& frameBeginCtx) override;

    virtual void createDownscaledResource(Rc<DxvkContext>& ctx, const VkExtent3D& targetExtent) override;
    virtual void releaseDownscaledResource() override;

  private:
    VkExtent3D m_froxelVolumeExtent;
    VkExtent3D m_restirFroxelVolumeExtent;
    uint32_t m_numFroxelVolumes;

    Resources::Resource m_volumeReservoirs[2];
    Resources::Resource m_volumeAccumulatedRadianceY[2];
    Resources::Resource m_volumeAccumulatedRadianceCoCg[2];
    Resources::Resource m_volumeAccumulatedRadianceAge[2];
    bool m_swapTextures = false;
    bool m_rebuildFroxels = false;
    // Set by setPreset; consumed (and cleared) in getVolumeArgs.
    mutable bool m_forceResetVolumeHistory = false;
    // Cache size for this frame, latched in onFrameBegin: Full while volumetrics are on, otherwise
    // rtx.volumetrics.consumerCacheQuality. m_froxelTexturesMode is the size the textures were last
    // allocated for; m_froxelCacheHistoryStale marks the frame the mode changed (textures reallocated,
    // history dropped like a camera cut).
    FroxelConsumerCacheQuality m_froxelCacheMode = FroxelConsumerCacheQuality::Full;
    FroxelConsumerCacheQuality m_froxelTexturesMode = FroxelConsumerCacheQuality::Full;
    bool m_froxelCacheHistoryStale = false;

    DxvkRaytracingPipelineShaders getPipelineShaders(bool useRayQuery) const;

    virtual bool isEnabled() const override;
  };
}
