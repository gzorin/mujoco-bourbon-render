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

// MuJoCo data structures
mjbrContext* con = nullptr;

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

    con = mjbr_createContext(metal_device.get(), command_queue.get());

    while (!glfwWindowShouldClose(window)) {
        // get framebuffer viewport
        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

        MTL::shared_ptr<CA::MetalDrawable> drawable(
            metal_layer->nextDrawable());

        mjbr_render(drawable->texture(), viewport, nullptr, con);

        drawable->present();

        glfwPollEvents();
    }

    mjbr_destroyContext(con);

    glfwTerminate();

    return 0;
}