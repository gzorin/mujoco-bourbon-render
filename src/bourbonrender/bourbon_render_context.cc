#include <mujoco/mjbourbonrender.h>

#include <BourbonRenderer/Passes/ClearFramebufferPass.h>

#include <BourbonTG/EncodeTasks.h>
#include <BourbonTG/RenderTaskBuilder.h>
#include <BourbonTG/TaskBatches.h>
#include <BourbonTG/TaskGraph.h>
#include <BourbonTG/TaskGraphBuilder.h>

#include <BourbonCore/CommandBuffer.h>
#include <BourbonCore/DeviceImage.h>
#include <BourbonCore/Resources.h>

#include <memory>

#include "bourbonrender/bourbon_render_context.h"

mjbrContext* mjbr_createContext(
    MTL::Device* device,
    MTL::CommandQueue* command_queue) {
    auto context = std::make_unique<mjbrContext>();

    context->core_context = std::make_unique<bourbon::CoreContext>(
        device, command_queue);

    context->sg_context = std::make_unique<bourbon::SGContext>(
        *context->core_context);

    context->renderer_context = std::make_unique<bourbon::RendererContext>(
        *context->core_context, *context->sg_context);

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
    auto frame_graph = bourbon::TaskGraph::Create(*con->core_context);
    auto frame_graph_builder = std::make_unique<bourbon::TaskGraphBuilder>(*frame_graph, *con->core_context);

    auto texture_resource = bourbon::NewImageResource(
        bourbon::DeviceImage<2> { texture });

    auto clear_framebuffer_pass = bourbon::ClearFramebufferPass::Create(
        { viewport.width, viewport.height },
        texture->pixelFormat(),
        { 0.0, 1.0, 0.0, 1.0 },
        *con->renderer_context);

    clear_framebuffer_pass->render(
        texture_resource.get(),
        *frame_graph_builder);

    auto command_buffer = bourbon::CommandBuffer::Create(
        *con->core_context->getCommandQueue(),
        *con->core_context);

    auto frame_graph_batches = bourbon::TaskBatches::Create(*frame_graph);
    EncodeTasks(*frame_graph_batches, *command_buffer, *con->core_context);

    command_buffer->submit();
}