#include <mujoco/mjbourbonrender.h>

#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLDrawable.hpp>
#include <Metal/MTLRenderCommandEncoder.hpp>
#include <Metal/MTLRenderPass.hpp>

#include <memory>

#include "bourbonrender/bourbon_render_context.h"

mjbrContext* mjbr_createContext(
    MTL::Device* device,
    MTL::CommandQueue* command_queue) {
    auto context = std::make_unique<mjbrContext>();

    context->device.reset(device);
    context->command_queue.reset(command_queue);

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
    MTL::shared_ptr<MTL::CommandBuffer> command_buffer(
        MTL::make_owned(con->command_queue->commandBuffer()));

    MTL::shared_ptr<MTL::RenderPassDescriptor> render_pass_descriptor(
        MTL::make_owned(MTL::RenderPassDescriptor::renderPassDescriptor()));

    MTL::RenderPassColorAttachmentDescriptor* color_attachment = render_pass_descriptor->colorAttachments()->object(0);
    color_attachment->setClearColor(MTL::ClearColor::Make(0.0, 1.0, 0.0, 1.0));
    color_attachment->setLoadAction(MTL::LoadActionClear);
    color_attachment->setStoreAction(MTL::StoreActionStore);
    color_attachment->setTexture(texture);

    MTL::shared_ptr<MTL::RenderCommandEncoder> command_encoder(
        MTL::make_owned(command_buffer->renderCommandEncoder(render_pass_descriptor.get())));
    command_encoder->endEncoding();

    command_buffer->commit();
}