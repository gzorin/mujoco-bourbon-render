#include <mujoco/mjbourbonrender.h>

#include <BourbonTG/EncodeTasks.h>
#include <BourbonTG/RenderTaskBuilder.h>
#include <BourbonTG/TaskBatches.h>
#include <BourbonTG/TaskGraph.h>
#include <BourbonTG/TaskGraphBuilder.h>

#include <BourbonCore/CommandBuffer.h>
#include <BourbonCore/CommandQueue.h>
#include <BourbonCore/DeviceImage.h>
#include <BourbonCore/Framebuffer.h>
#include <BourbonCore/RenderCommandEncoder.h>
#include <BourbonCore/RenderPass.h>
#include <BourbonCore/Resources.h>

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
    auto texture_resource = bourbon::NewImageResource(
        bourbon::DeviceImage<2> { texture });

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

    auto frame_graph = bourbon::TaskGraph::Create(*con->core_context);
    auto frame_graph_builder = std::make_unique<bourbon::TaskGraphBuilder>(*frame_graph, *con->core_context);

    frame_graph_builder->addTask(
        render_pass,
        [&](bourbon::RenderTaskBuilder &builder) -> bourbon::RenderTaskEncoderFunction {
            builder.attachColorResource(0, texture_resource.get(), { 0.0, 1.0, 0.0, 1.0 });

            return [&](bourbon::RenderCommandEncoder& encoder) -> void {
                encoder.setViewport(metal_viewport);
            };
        });

    auto frame_graph_batches = bourbon::TaskBatches::Create(*frame_graph);
    EncodeTasks(*frame_graph_batches, *command_buffer, *con->core_context);

    command_buffer->submit();
}