#include <QuartzCore/CAMetalDrawable.hpp>
#include <mujoco/mujoco.h>
#include <mujoco/mjbourbonrender.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLCommandQueue.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/MTLRenderCommandEncoder.hpp>
#include <Metal/MTLRenderPass.hpp>
#include <Metal/shared_ptr.hpp>

#include <QuartzCore/CAMetalLayer.hpp>

extern "C"
void glfwInitMetalLayer(GLFWwindow* window, void* metal_layer);

int main(int argc, const char** argv) {
    if (!glfwInit()) {
        mju_error("Could not initialize GLFW");
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1200, 900, "Demo", NULL, NULL);

    MTL::shared_ptr<MTL::Device> metal_device(
        MTL::CreateSystemDefaultDevice());

    MTL::shared_ptr<MTL::CommandQueue> command_queue(
        MTL::make_owned(metal_device->newCommandQueue()));

    MTL::shared_ptr<CA::MetalLayer> metal_layer = MTL::make_owned(
        CA::MetalLayer::layer());
    metal_layer->setDevice(metal_device.get());
    metal_layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm);

    glfwInitMetalLayer(window, (void *)metal_layer.get());

    while (!glfwWindowShouldClose(window)) {
        MTL::shared_ptr<CA::MetalDrawable> drawable(
            metal_layer->nextDrawable());

        MTL::shared_ptr<MTL::CommandBuffer> command_buffer(
            MTL::make_owned(command_queue->commandBuffer()));

        MTL::shared_ptr<MTL::RenderPassDescriptor> render_pass_descriptor(
            MTL::make_owned(MTL::RenderPassDescriptor::renderPassDescriptor()));

        MTL::RenderPassColorAttachmentDescriptor* color_attachment = render_pass_descriptor->colorAttachments()->object(0);
        color_attachment->setClearColor(MTL::ClearColor::Make(0.0, 1.0, 0.0, 1.0));
        color_attachment->setLoadAction(MTL::LoadActionClear);
        color_attachment->setStoreAction(MTL::StoreActionStore);
        color_attachment->setTexture(drawable->texture());

        MTL::shared_ptr<MTL::RenderCommandEncoder> command_encoder(
            MTL::make_owned(command_buffer->renderCommandEncoder(render_pass_descriptor.get())));
        command_encoder->endEncoding();

        command_buffer->commit();

        drawable->present();

        glfwPollEvents();
    }

    glfwTerminate();

    return 0;
}