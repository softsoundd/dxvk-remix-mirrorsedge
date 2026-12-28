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

// Keep the flexible types in a separate translation unit to stay below the object file section limit.

#include "components/clamp.h"
#include "components/conditionally_store.h"
#include "components/invert.h"
#include "components/loop.h"
#include "components/max.h"
#include "components/min.h"
#include "components/normalize.h"
#include "components/previous_frame_value.h"
#include "components/remap.h"
#include "components/select.h"
#include "components/smooth.h"
#include "components/velocity.h"
#include "components/vector_length.h"

namespace dxvk {
namespace components {

#define INSTANTIATE_ANY_TYPES(ComponentClass) \
  ComponentClass<RtComponentPropertyType::Float>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float2>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float3>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float4>::registerType(); \
  ComponentClass<RtComponentPropertyType::Bool>::registerType(); \
  ComponentClass<RtComponentPropertyType::Enum>::registerType(); \
  ComponentClass<RtComponentPropertyType::Hash>::registerType(); \
  ComponentClass<RtComponentPropertyType::Prim>::registerType(); \
  ComponentClass<RtComponentPropertyType::String>::registerType();

#define INSTANTIATE_NUMBER_OR_VECTOR_TYPES(ComponentClass) \
  ComponentClass<RtComponentPropertyType::Float>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float2>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float3>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float4>::registerType();

#define INSTANTIATE_VECTOR_TYPES(ComponentClass) \
  ComponentClass<RtComponentPropertyType::Float2>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float3>::registerType(); \
  ComponentClass<RtComponentPropertyType::Float4>::registerType();

void registerSingleTypeComponents() {
  INSTANTIATE_ANY_TYPES(ConditionallyStore)
  INSTANTIATE_ANY_TYPES(PreviousFrameValue)
  INSTANTIATE_ANY_TYPES(Select)

  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Clamp)
  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Invert)
  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Loop)
  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Max)
  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Min)
  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Remap)
  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Smooth)
  INSTANTIATE_NUMBER_OR_VECTOR_TYPES(Velocity)

  INSTANTIATE_VECTOR_TYPES(Normalize)
  INSTANTIATE_VECTOR_TYPES(VectorLength)
}

#undef INSTANTIATE_ANY_TYPES
#undef INSTANTIATE_NUMBER_OR_VECTOR_TYPES
#undef INSTANTIATE_VECTOR_TYPES

}  // namespace components
}  // namespace dxvk

