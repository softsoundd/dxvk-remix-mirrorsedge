/*
* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

#include <vector>

#include "rtx_raster_particle_draw.h"
#include "rtx_resources.h"
#include "rtx_tagged_particles.h"

namespace dxvk {
  class RtxContext;

  void setupParticleRasterState(RtxContext* ctx, const Resources::Resource& output,
                                VkPrimitiveTopology topology, VkBool32 depthClip,
                                VkBlendFactor source, VkBlendFactor destination);

  class RtxRasterParticles {
  public:
    RTX_OPTION_ARGS("rtx.rasterParticles", bool, enabled, false,
      "Rasterize supported game particles tagged with Particle Texture to reduce the cost of overlapping sprites. "
      "They blend in game draw order. The texture classifier selects the last visible particle drawn at the cursor. "
      "Rasterized particles do not appear in reflections, refractions or indirect lighting. "
      "Scene capture and unsupported draws use the ray tracer.",
      args.flags = RtxOptionFlags::InvalidatesDrawcallTranslation);
    RTX_OPTION("rtx.rasterParticles", bool, renderBeforeUpscaling, true,
      "Draw rasterized particles at render resolution before upscaling to reduce overdraw cost. "
      "Disable to draw at output resolution if the upscaler blurs moving smoke or leaves trails.");

    tagged_particles::Reason queueTaggedDraw(frontend::RasterParticleDraw&& draw);
    static void reportPathTraced(uint64_t texture, tagged_particles::Reason reason);

    bool updateRenderingMode();
    bool drawsBeforeUpscaling() const { return m_beforeUpscaling; }
    bool hasQueuedMaterial(uint64_t hash) const;
    bool hasDraws() const { return !m_draws.empty(); }
    void dispatch(RtxContext& ctx, const Resources::RaytracingOutput& output, bool picking);
    void onFrameEnd();
    void onDestroy();

  private:
    void gatherVertices(RtxContext& ctx);

    struct Draw {
      frontend::RasterParticleDraw input;
      uint32_t firstVertex;
      uint32_t corners;
    };

    std::vector<Draw> m_draws;
    bool m_rasterActive = false;
    bool m_beforeUpscaling = true;
    bool m_verticesReady = false;
    uint32_t m_vertexCount = 0;
    Rc<DxvkBuffer> m_vertices;
    Rc<DxvkBuffer> m_args;
  };
}
