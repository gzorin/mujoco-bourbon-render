#include <mujoco/mjbourbonrender.h>
#include <mujoco/mujoco.h>

#include <BourbonRenderer/Passes/ClearFramebufferPass.h>

#include <BourbonSG/Shapes/Polygons.h>

#include <BourbonTG/EncodeTasks.h>
#include <BourbonTG/RenderTaskBuilder.h>
#include <BourbonTG/TaskBatches.h>
#include <BourbonTG/TaskGraph.h>
#include <BourbonTG/TaskGraphBuilder.h>

#include <BourbonCore/CommandBuffer.h>
#include <BourbonCore/DeviceImage.h>
#include <BourbonCore/Resources.h>

#include <Eigen/Geometry>

#include <iostream>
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

    context->context_heap = std::make_unique<bourbon::TaskHeap>(*context->core_context);

    return context.release();
}

bourbon::RefPtr<bourbon::Polygons>
makePlane(unsigned quad_count, const std::vector<Eigen::Vector3f>& positions,
    bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder, bourbon::SGContext& sg_context) {
    std::vector<unsigned> indices_counts, indices;

    indices_counts.reserve(quad_count);
    indices.reserve(4 * quad_count);

    unsigned index = 0;

    for (unsigned quad_index = 0; quad_index < quad_count; ++quad_index) {
        indices_counts.push_back(4);

        indices.push_back(index++);
        indices.push_back(index++);
        indices.push_back(index++);
        indices.push_back(index++);
    }

    bourbon::Polygons::Convex polygons_params;

    polygons_params.positions      = positions.data();
    polygons_params.count          = quad_count;
    polygons_params.indices_counts = indices_counts.data();
    polygons_params.indices        = indices.data();

    return bourbon::Polygons::Create(
        polygons_params,
        heap, graph_builder, sg_context);
}

void makePlanes(const mjModel* m, mjbrContext* con,
                bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder) {
    mjtNum zfar = m->vis.map.zfar * m->stat.extent;
    mjtNum pad, left, right, sz[2], sz2;
    float grid[2][mjMAXPLANEGRID+1];
    int nn[2];

    unsigned plane_count = 1;

    for (int i = 0; i < m->ngeom; ++i) {
        if (m->geom_type[i] != mjGEOM_PLANE) {
            continue;
        }

        ++plane_count;
    }

    std::cerr << plane_count << " planes" << std::endl;
    con->plane_shapes.reserve(plane_count);

    // Default plane
    unsigned quad_count = m->vis.quality.numquads * m->vis.quality.numquads;

    std::vector<Eigen::Vector3f> positions;
    positions.reserve(4 * quad_count);

    auto d = 2.0f / m->vis.quality.numquads;

    for (int x = 0; x < m->vis.quality.numquads; x++) {
        for (int y = 0; y < m->vis.quality.numquads; y++) {
            positions.push_back({ d * (x + 0) - 1, d * (y + 0) - 1, 0 });
            positions.push_back({ d * (x + 1) - 1, d * (y + 0) - 1, 0 });
            positions.push_back({ d * (x + 1) - 1, d * (y + 1) - 1, 0 });
            positions.push_back({ d * (x + 0) - 1, d * (y + 1) - 1, 0 });
        }
    }

    con->plane_shapes.push_back(
        makePlane(quad_count, positions,
                  heap, graph_builder, *con->sg_context));

    for (int i = 0; i < m->ngeom; ++i) {
        if (m->geom_type[i] != mjGEOM_PLANE) {
            continue;
        }

        // get sizes
        sz[0] = m->geom_size[3*i];
        sz[1] = m->geom_size[3*i+1];

        // loop over (x, y)
        for (int k=0; k < 2; k++) {
            // regular dimension
            if (sz[k] > 0) {
                // limit number of grid lines, leave room for padding
                sz2 = mju_max(m->geom_size[3*i+2], sz[k]/(mjMAXPLANEGRID-2));

                // compute grid size, force even
                nn[k] = (int)mju_floor(sz[k]/mju_max(mjMINVAL, sz2));
                nn[k] = nn[k] - (nn[k]%2);

                // add padding
                pad = sz[k] - nn[k]*sz2;
                nn[k] += 2;

                // make grid
                for (int x=0; x < nn[k]; x++) {
                    // compute left, right (which is bottom, top for y)
                    if (x == 0) {
                        left = -sz[k];
                        right = left + pad;
                    } else {
                        left = -sz[k] + pad + (x-1)*sz2*2;
                        right = left + (x == nn[k]-1 ? pad : sz2*2);
                    }

                    // record
                    grid[k][x] = left;
                    grid[k][x+1] = mjMAX(left, right);  // just in case
                }
            }

            // infinite dimension
            else {
                // get size increment
                mjtNum sX;
                int matid = m->geom_matid[i];
                if (matid >= 0 && m->mat_texrepeat[2*matid+k] > 0) {
                    sX = 2/m->mat_texrepeat[2*matid+k];
                } else {
                    sX = 2.1*zfar/(mjMAXPLANEGRID-2);
                }

                // create grid, larger than skybox
                d = (2.1*zfar + 2*sX)/mjMAXPLANEGRID;
                for (int x=0; x <= mjMAXPLANEGRID; x++) {
                    grid[k][x] = d*x - d*(mjMAXPLANEGRID/2);
                }

                // save number
                nn[k] = mjMAXPLANEGRID;
            }
        }

        unsigned quad_count = nn[0] * nn[1];

        std::vector<Eigen::Vector3f> positions;
        positions.reserve(4 * quad_count);

        for (int x=0; x < nn[0]; x++) {
            for (int y=0; y < nn[1]; y++) {
                positions.push_back({ grid[0][x + 0], grid[1][y + 0], 0 });
                positions.push_back({ grid[0][x + 1], grid[1][y + 0], 0 });
                positions.push_back({ grid[0][x + 1], grid[1][y + 1], 0 });
                positions.push_back({ grid[0][x + 0], grid[1][y + 1], 0 });
            }
        }

        con->plane_shapes.push_back(
            makePlane(quad_count, positions,
                      heap, graph_builder, *con->sg_context));
    }
}

void mjbr_initContext(const mjModel* m, mjbrContext* con, int fontscale) {
    auto init_graph = bourbon::TaskGraph::Create(*con->core_context);
    auto init_graph_builder = std::make_unique<bourbon::TaskGraphBuilder>(*init_graph, *con->core_context);

    makePlanes(m, con,
               *con->context_heap, *init_graph_builder);

    con->context_heap->allocate();

    auto command_buffer = bourbon::CommandBuffer::Create(
        *con->core_context->getCommandQueue(),
        *con->core_context);

    auto init_graph_batches = bourbon::TaskBatches::Create(*init_graph);
    EncodeTasks(*init_graph_batches, *command_buffer, *con->core_context);

    command_buffer->submit();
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