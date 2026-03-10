#include <imgui.h>
#include <backends/imgui_impl_metal.h>

#include <Metal/Metal.hpp>

bool
ImGui_ImplMetalCPP_Init(MTL::Device *device) {
    return ImGui_ImplMetal_Init((__bridge id)device);
}

void
ImGui_ImplMetalCPP_Shutdown() {
    ImGui_ImplMetal_Shutdown();
}

void
ImGui_ImplMetalCPP_NewFrame(MTL::RenderPassDescriptor *render_pass_descriptor) {
    ImGui_ImplMetal_NewFrame((__bridge MTLRenderPassDescriptor *)render_pass_descriptor);
}

void
ImGui_ImplMetalCPP_RenderDrawData(ImDrawData* draw_data,
                                  MTL::CommandBuffer *commandBuffer,
                                  MTL::RenderCommandEncoder *commandEncoder) {
    ImGui_ImplMetal_RenderDrawData(draw_data, (__bridge id)commandBuffer, (__bridge id)commandEncoder);
}