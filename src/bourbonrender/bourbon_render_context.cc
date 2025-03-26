#include <mujoco/mjbourbonrender.h>

#include <BourbonCore/CommandBuffer.h>
#include <BourbonCore/CommandQueue.h>
#include <BourbonCore/DeviceImage.h>
#include <BourbonCore/Framebuffer.h>
#include <BourbonCore/RenderCommandEncoder.h>
#include <BourbonCore/RenderPass.h>

#include <memory>

#include "bourbonrender/bourbon_render_context.h"

mjbrContext* mjbr_createContext(
    MTL::Device* device,
    MTL::CommandQueue* command_queue) {
    auto context = std::make_unique<mjbrContext>();

    context->core_context = std::make_unique<bourbon::CoreContext>(
        device, command_queue);

    return context.release();
}

void mjbr_initContext(const mjModel* m, mjbrContext* con, int fontscale) {
}

void mjbr_destroyContext(mjbrContext* con) {
    delete con;
}

void mjbr_render(
    MTL::Texture* texture,
    mjrRect viewport,
    mjvScene* scn,
    const mjbrContext* con) {
    auto command_buffer = bourbon::CommandBuffer::Create(
        *con->core_context->getCommandQueue(),
        *con->core_context);

    auto metal_viewport = MTL::Viewport {
        .originX = (double)viewport.left,
        .originY = (double)viewport.bottom,
        .width = (double)viewport.width,
        .height = (double)viewport.height,
        .znear = 0.0,
        .zfar = 1.0
    };

    auto render_pass = bourbon::RenderPass::Get(
        bourbon::RenderPassColorAttachments::Get({
            bourbon::RenderPassAttachment::Get(
                texture->pixelFormat(), MTL::LoadActionClear, MTL::StoreActionStore,
            *con->core_context)
        }, *con->core_context),
        *con->core_context);

    auto framebuffer = bourbon::Framebuffer::Create(
        render_pass,
        *con->core_context);

    framebuffer->setColorAttachment(0, bourbon::DeviceImage<2>(texture));
    framebuffer->setColorClearValue(0, MTL::ClearColor::Make(0.0, 1.0, 0.0, 1.0));

    auto render_command_encoder = bourbon::RenderCommandEncoder::Create(
        *command_buffer, *framebuffer);

    render_command_encoder->setViewport(metal_viewport);

    render_command_encoder->end();

    command_buffer->submit();
}