#pragma once

#include "imgui.h"      // IMGUI_IMPL_API

namespace MTL {
class CommandBuffer;
class Device;
class RenderCommandEncoder;
class RenderPassDescriptor;
} // End namespace MTL

IMGUI_IMPL_API bool ImGui_ImplMetalCPP_Init(MTL::Device *);
IMGUI_IMPL_API void ImGui_ImplMetalCPP_Shutdown();
IMGUI_IMPL_API void ImGui_ImplMetalCPP_NewFrame(MTL::RenderPassDescriptor *);
IMGUI_IMPL_API void ImGui_ImplMetalCPP_RenderDrawData(ImDrawData *, MTL::CommandBuffer *, MTL::RenderCommandEncoder *);