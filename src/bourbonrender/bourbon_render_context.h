#pragma once

#include <BourbonRenderer/BXDFIntegrationPipelines.h>
#include <BourbonRenderer/IndirectDraws.h>
#include <BourbonRenderer/RendererContext.h>
#include <BourbonRenderer/World.h>

#include <BourbonSG/Camera.h>
#include <BourbonSG/Material.h>
#include <BourbonSG/SGContext.h>
#include <BourbonSG/Shape.h>

#include <BourbonCore/CoreContext.h>
#include <BourbonCore/DeviceImage.h>
#include <BourbonCore/RefPtr.h>
#include <BourbonCore/TaskHeap.h>

#include <Metal/MTLCommandQueue.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/shared_ptr.hpp>

#include <memory>
#include <vector>

struct mjbrContext {
    std::unique_ptr<bourbon::CoreContext>        core_context;
    std::unique_ptr<bourbon::SGContext>          sg_context;
    std::unique_ptr<bourbon::RendererContext>    renderer_context;

    std::unique_ptr<bourbon::TaskHeap>           context_heap;

    std::unique_ptr<bourbon::World>                    world;
    std::unique_ptr<bourbon::BXDFIntegrationPipelines> bxdf_integration_pipelines;
    std::unique_ptr<bourbon::IndirectDraws>            indirect_draws;

    bourbon::RefPtr<bourbon::Material>           default_material;

    std::vector<bourbon::ManagedDeviceImage<2>>  textures, material_textures;
    std::vector<bool>                            material_texture_uniforms;
    std::vector<std::array<float, 2>>            material_texture_repeats;

    bourbon::RefPtr<bourbon::Shape>              sphere,
                                                 sphere_top,
                                                 sphere_bottom,
                                                 cylinder,
                                                 box;

    std::vector<bourbon::RefPtr<bourbon::Shape>> plane_shapes;
    std::vector<bourbon::RefPtr<bourbon::Shape>> mesh_shapes;

    float shadow_clip;
    float shadow_scale;
    int   shadow_size;
};