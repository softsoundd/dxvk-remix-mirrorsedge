/*
* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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

#include "rtx_objectpicking.h"

namespace dxvk {
  bool g_allowMappingLegacyHashToObjectPickingValue = true;
}

void dxvk::Highlighting::requestHighlighting(std::variant<XXH64_hash_t, Vector2i, const std::vector<ObjectPickingValue>*> type,
                         HighlightColor color,
                         uint32_t frameId) {
  std::lock_guard lock { m_mutex };
  if (auto objectPickingValues = std::get_if<const std::vector<ObjectPickingValue>*>(&type)) {
    m_type = std::vector<ObjectPickingValue> { (*objectPickingValues)->begin(), (*objectPickingValues)->end() };
  } else if (auto legacyTextureHash = std::get_if<XXH64_hash_t>(&type)) {
    m_type = *legacyTextureHash;
  } else if (auto pixel = std::get_if<Vector2i>(&type)) {
    m_type = *pixel;
  }
  m_lastUpdateFrameId = frameId;
  m_color = color;
}

dxvk::Highlighting::Request dxvk::Highlighting::getRequest(const ObjectPickingMap& draws, uint32_t frameId) const {
  std::lock_guard lock { m_mutex };
  if (!activeLocked(frameId)) {
    return {};
  }

  Request request;
  request.color = m_color;
  if (const auto* pixel = std::get_if<Vector2i>(&m_type)) {
    request.pixel = *pixel;
  } else if (const auto* values = std::get_if<std::vector<ObjectPickingValue>>(&m_type)) {
    request.values = *values;
  } else if (const auto* texture = std::get_if<XXH64_hash_t>(&m_type)) {
    request.values = draws.getValuesForTexture(*texture);
  }
  return request;
}

bool dxvk::Highlighting::active(uint32_t currentFrameId) const {
  std::lock_guard lock { m_mutex };
  return activeLocked(currentFrameId);
}

bool dxvk::Highlighting::activeLocked(uint32_t currentFrameId) const {
  if (std::holds_alternative<std::monostate>(m_type)) {
    return false;
  }
  // The classifier refreshes its hover every frame, sometimes after the picking pass.
  // Only explicit ID lists from the Remix API need the longer in-flight window.
  const bool apiRequest = std::holds_alternative<std::vector<ObjectPickingValue>>(m_type);
  const uint32_t lifetime = apiRequest ? kMaxFramesInFlight * 2 : 2;
  return currentFrameId - m_lastUpdateFrameId < lifetime;
}
