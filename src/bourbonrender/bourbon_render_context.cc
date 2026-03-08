#include <Metal/MTLSampler.hpp>
#include <Metal/MTLTexture.hpp>
#include <mujoco/mjbourbonrender.h>
#include <mujoco/mjmodel.h>
#include <mujoco/mujoco.h>

#include <BourbonRenderer/BXDFIntegrationPipelines.h>
#include <BourbonRenderer/IndirectDraws.h>
#include <BourbonRenderer/Passes/ClearFramebufferPass.h>
#include <BourbonRenderer/Passes/CullIndirectDrawsPass.h>
#include <BourbonRenderer/Passes/DepthAndBXDFPass.h>
#include <BourbonRenderer/Passes/ForwardIntegrationPass.h>
#include <BourbonRenderer/Passes/ForwardVizPass.h>
#include <BourbonRenderer/Passes/ShadowPass.h>
#include <BourbonRenderer/World.h>

#include <BourbonSG/Camera.h>
#include <BourbonSG/IdentityTransformer.h>
#include <BourbonSG/LightSources/DistantLight.h>
#include <BourbonSG/LightSources/PointLight.h>
#include <BourbonSG/LightSources/SpotLight.h>
#include <BourbonSG/MatrixTransformer.h>
#include <BourbonSG/Material.h>
#include <BourbonSG/Material.h>
#include <BourbonSG/Model.h>
#include <BourbonSG/Pattern.h>
#include <BourbonSG/Projections/MatrixProjection.h>
#include <BourbonSG/ShadowSources/CubeShadow.h>
#include <BourbonSG/ShadowSources/DirectionalShadow.h>
#include <BourbonSG/Shapes/Polygons.h>
#include <BourbonSG/Shapes/Quadric.h>
#include <BourbonSG/Shapes/SDF3D.h>
#include <BourbonSG/Shapes/TriangleMesh.h>
#include <BourbonSG/TextureMaps/CubeTextureMap.h>
#include <BourbonSG/TextureMaps/TextureCoordMaps.h>
#include <BourbonSG/TextureMaps/TextureMap2D.h>

#include <BourbonTG/EncodeTasks.h>
#include <BourbonTG/RenderTaskBuilder.h>
#include <BourbonTG/TaskBatches.h>
#include <BourbonTG/TaskGraph.h>
#include <BourbonTG/TaskGraphBuilder.h>

#include <BourbonCore/CommandBuffer.h>
#include <BourbonCore/DeviceImage.h>
#include <BourbonCore/PersistentHeap.h>
#include <BourbonCore/Resources.h>
#include <BourbonCore/TransientHeap.h>

#include <BourbonMath/Matrices.cpp>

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

    context->context_heap = std::make_unique<bourbon::PersistentHeap>(*context->core_context);

    context->world = bourbon::World::Create(*context->renderer_context);
    context->bxdf_integration_pipelines = bourbon::BXDFIntegrationPipelines::Create(*context->renderer_context);
    context->indirect_draws = bourbon::IndirectDraws::Create(*context->renderer_context);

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

    polygons_params.positions      = bourbon::MakeShapeVarSource(positions.data());
    polygons_params.count          = quad_count;
    polygons_params.indices_counts = indices_counts.data();
    polygons_params.indices        = indices.data();

    return bourbon::Polygons::Create(
        polygons_params,
        heap, graph_builder, sg_context);
}

void
computeTangents(const Eigen::Vector3f& n, Eigen::Vector3f& r, Eigen::Vector3f& u) {
    auto sign = n[2] < 0.0f ? -1.0f : 1.0f;
    auto a = -1.0f / (sign + n[2]);
    auto b = n[0] * n[1] * a;

    r[0] = 1.0f + sign * n[0] * n[0] * a;
    r[1] = sign * b;
    r[2] = -sign * n[0];

    u[0] = b;
    u[1] = sign + n[1] * n[1] * a;
    u[2] = -n[1];
}

bourbon::RefPtr<bourbon::TriangleMesh>
makeMesh(const mjModel* m, int meshid,
         bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder, bourbon::SGContext& sg_context) {
    unsigned triangle_count = m->mesh_facenum[meshid];

    int vertadr, numvert, normaladr, numface, texcoordadr;
    float normal[3], *v1, *v2, *v3, *n1, *n2, *n3, *t1, *t2, *t3;
    float r1[3], u1[3];
    float r2[3], u2[3];
    float r3[3], u3[3];

    // get vertex and texcoord address for this mesh
    vertadr = m->mesh_vertadr[meshid];
    normaladr = m->mesh_normaladr[meshid];
    texcoordadr = m->mesh_texcoordadr[meshid];

    unsigned vertex_count = triangle_count * 3;

    std::vector<Eigen::Vector3f> positions, normals;
    positions.reserve(vertex_count);
    normals.reserve(vertex_count);

    std::vector<Eigen::Vector2f> sts;
    if (texcoordadr >= 0) {
        sts.reserve(vertex_count);
    }

    for (int face = m->mesh_faceadr[meshid];
        face < m->mesh_faceadr[meshid] + m->mesh_facenum[meshid];
        face++) {
        // compute vertex addresses
        v1 = m->mesh_vert + 3*(m->mesh_face[3*face]   + vertadr);
        v2 = m->mesh_vert + 3*(m->mesh_face[3*face+1] + vertadr);
        v3 = m->mesh_vert + 3*(m->mesh_face[3*face+2] + vertadr);

        positions.push_back({
            v1[0], v1[1], v1[2]
        });

        positions.push_back({
            v2[0], v2[1], v2[2]
        });

        positions.push_back({
            v3[0], v3[1], v3[2]
        });

        // compute normal addresses
        n1 = m->mesh_normal + 3*(m->mesh_facenormal[3*face]   + normaladr);
        n2 = m->mesh_normal + 3*(m->mesh_facenormal[3*face+1] + normaladr);
        n3 = m->mesh_normal + 3*(m->mesh_facenormal[3*face+2] + normaladr);

        normals.push_back({
            n1[0], n1[1], n1[2]
        });

        normals.push_back({
            n2[0], n2[1], n2[2]
        });

        normals.push_back({
            n3[0], n3[1], n3[2]
        });

        // compute texcoord addresses
        if (texcoordadr >= 0) {
            t1 = m->mesh_texcoord + 2*(m->mesh_facetexcoord[3*face]   + texcoordadr);
            t2 = m->mesh_texcoord + 2*(m->mesh_facetexcoord[3*face+1] + texcoordadr);
            t3 = m->mesh_texcoord + 2*(m->mesh_facetexcoord[3*face+2] + texcoordadr);

            sts.push_back({
                t1[0], t1[1]
            });

            sts.push_back({
                t2[0], t2[1]
            });

            sts.push_back({
                t3[0], t3[1]
            });
        }
    }

    std::vector<Eigen::Vector3f> tangents(vertex_count, { 0, 0, 0 }), bitangents(vertex_count, { 0, 0, 0 });

    auto it_tangents = tangents.begin();
    auto it_bitangents = bitangents.begin();

    for (const auto& normal : normals) {
        computeTangents(normal, *it_tangents++, *it_bitangents++);
    }

    bourbon::TriangleMesh::Params triangle_mesh_params;

    triangle_mesh_params.positions = bourbon::MakeShapeVarSource(positions.data());

    triangle_mesh_params.normals = bourbon::MakeShapeVar(
        bourbon::ShapeVarKind::Vertex,
        normals.data());

    triangle_mesh_params.dPdU = bourbon::MakeShapeVar(
        bourbon::ShapeVarKind::Vertex,
        tangents.data());

    triangle_mesh_params.dPdV = bourbon::MakeShapeVar(
        bourbon::ShapeVarKind::Vertex,
        bitangents.data());

    if (texcoordadr >= 0) {
        triangle_mesh_params.st = bourbon::MakeShapeVar(
            bourbon::ShapeVarKind::Vertex,
            sts.empty() ? nullptr : sts.data());
    }

    triangle_mesh_params.count     = triangle_count;

    return bourbon::TriangleMesh::Create(
        triangle_mesh_params,
        heap, graph_builder, sg_context);
}

void makeTextures(const mjModel* m, mjbrContext* con,
                  bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder) {
    con->textures.resize(m->ntex);

    for (int i = 0; i < m->ntex; ++i) {
        MTL::PixelFormat format = MTL::PixelFormatRGBA8Unorm;

        if (m->tex_type[i] == mjTEXTURE_2D) {
            auto texture = bourbon::NewImage<2, bourbon::DeviceStorage::Managed>(
                format, { m->tex_width[i], m->tex_height[i] }, MTL::TextureUsageShaderRead, *con->core_context);

            con->textures[i] = texture;

            if (m->tex_nchannel[i] == 4) {
                texture.setContents(
                    m->tex_data + m->tex_adr[i],
                    { m->tex_width[i], m->tex_height[i] }, { 4, 4 * m->tex_width[i] },
                    { 0, 0 },
                    0);
            }
            else if (m->tex_nchannel[i] == 3) {
                auto psrc3 = m->tex_data + m->tex_adr[i];

                std::vector<uint8_t> src4(m->tex_width[i] * m->tex_width[i] * 4);
                auto psrc4 = src4.data();

                for (int y = 0; y < m->tex_height[i]; ++y) {
                    for (int x = 0; x < m->tex_width[i]; ++x) {
                        psrc4[0] = psrc3[0];
                        psrc4[1] = psrc3[1];
                        psrc4[2] = psrc3[2];
                        psrc4[3] = 0xFF;

                        psrc3 += 3;
                        psrc4 += 4;
                    }
                }

                texture.setContents(
                    src4.data(),
                    { m->tex_width[i], m->tex_height[i] }, { 4, 4 * m->tex_width[i] },
                    { 0, 0 },
                    0);
            }
        }
        else if (m->tex_type[i] == mjTEXTURE_CUBE || m->tex_type[i] == mjTEXTURE_SKYBOX) {
            auto size = m->tex_width[i];

            auto texture = bourbon::NewCubeImage<bourbon::DeviceStorage::Managed>(
                format, size, MTL::TextureUsageShaderRead, *con->core_context);

            con->textures[i] = texture;

            if (m->tex_nchannel[i] == 4) {
                for (unsigned face = 0; face < 6; ++face) {
                    if (m->tex_width[i] == m->tex_height[i]) {
                        texture.setContents(
                            m->tex_data + m->tex_adr[i],
                            { size, size }, { 4, 4 * size },
                            { 0, 0 },
                            face);
                    }
                    else {
                        for (unsigned face = 0; face < 6; ++face) {
                            texture.setContents(
                                m->tex_data + m->tex_adr[i] + face * 4 * size * size,
                                { size, size }, { 4, 4 * size },
                                { 0, 0 },
                                face);
                        }
                    }
                }
            }
            else if (m->tex_nchannel[i] == 3) {
                std::vector<uint8_t> src4(size * size * 4);

                for (unsigned face = 0; face < 6; ++face) {
                    if ((m->tex_width[i] != m->tex_height[i]) || face == 0) {
                        auto psrc3 = m->tex_data + m->tex_adr[i] + face * 3 * size * size;
                        auto psrc4 = src4.data();

                        for (int y = 0; y < size; ++y) {
                            for (int x = 0; x < size; ++x) {
                                psrc4[0] = psrc3[0];
                                psrc4[1] = psrc3[1];
                                psrc4[2] = psrc3[2];
                                psrc4[3] = 0xFF;

                                psrc3 += 3;
                                psrc4 += 4;
                            }
                        }
                    }

                    texture.setContents(
                        src4.data(),
                        { size, size }, { 4, 4 * size },
                        { 0, 0 },
                        face);
                }
            }
        }
    }
}

void makeMaterials(const mjModel* m, mjbrContext* con,
                   bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder) {
    con->material_textures.resize(m->nmat * mjNTEXROLE);
    con->material_texture_uniforms.resize(m->nmat);
    con->material_texture_repeats.resize(m->nmat);

    for (int i = 0; i < m->nmat; ++i) {
        if (m->mat_texid[i * mjNTEXROLE + mjTEXROLE_RGB] == -1) {
            continue;
        }

        for (int j = 0; j < mjNTEXROLE; ++j) {
            auto texid = m->mat_texid[i * mjNTEXROLE + j];

            if (texid == -1) {
                continue;
            }

            con->material_textures[i * mjNTEXROLE + j] = con->textures[texid];
        }

        con->material_texture_uniforms[i] = m->mat_texuniform[i];
        con->material_texture_repeats[i] = { m->mat_texrepeat[i * 2], m->mat_texrepeat[i * 2 + 1] };
    }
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

void makeMeshes(const mjModel* m, mjbrContext* con,
                bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder) {
    con->mesh_shapes.reserve(m->nmesh);

    for (int i=0; i < m->nmesh; i++) {
        con->mesh_shapes.push_back(
            makeMesh(m, i,
                     heap, graph_builder, *con->sg_context));
    }
}

void makeBuiltin(const mjModel* m, mjbrContext* con,
                 bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder) {
    // Sphere
    con->sphere = bourbon::Quadric::Create(
        bourbon::Quadric::SphereParams {},
        heap, graph_builder, *con->sg_context);

    con->sphere_top = bourbon::Quadric::Create(
        bourbon::Quadric::SphereParams {
            .axis_extent = { 0.0, 1.0 }
        },
        heap, graph_builder, *con->sg_context);

    con->sphere_bottom = bourbon::Quadric::Create(
        bourbon::Quadric::SphereParams {
            .axis_extent = { -1.0, 0.0 }
        },
        heap, graph_builder, *con->sg_context);

    // Cylinder
    con->cylinder = bourbon::Quadric::Create(
        bourbon::Quadric::CylinderParams {},
        heap, graph_builder, *con->sg_context);

    // Box
    std::vector<Eigen::Vector3f> box_positions = {
        { -1.0, -1.0, -1.0 },
        {  1.0, -1.0, -1.0 },
        {  1.0,  1.0, -1.0 },
        { -1.0,  1.0, -1.0 },
        { -1.0, -1.0,  1.0 },
        {  1.0, -1.0,  1.0 },
        {  1.0,  1.0,  1.0 },
        { -1.0,  1.0,  1.0 },
    };

    std::vector<unsigned> box_indices_counts = {
        4, 4, 4, 4, 4, 4, 4, 4
    };

    std::vector<unsigned> box_indices = {
        1, 5, 6, 2,
        0, 3, 7, 4,
        0, 1, 2, 3,
        4, 7, 6, 5,
        3, 2, 6, 7,
        0, 4, 5, 1
    };

    bourbon::Polygons::Convex box_polygons_params;

    box_polygons_params.positions      = bourbon::MakeShapeVarSource(box_positions.data());
    box_polygons_params.count          = 6;
    box_polygons_params.indices_counts = box_indices_counts.data();
    box_polygons_params.indices        = box_indices.data();

    con->box = bourbon::Polygons::Create(
        box_polygons_params,
        heap, graph_builder, *con->sg_context);
}

void mjbr_initContext(const mjModel* m, mjbrContext* con, int fontscale) {
    con->shadow_clip  = m->stat.extent * m->vis.map.shadowclip;
    con->shadow_scale = m->vis.map.shadowscale;
    con->shadow_size  = m->vis.quality.shadowsize;

    auto init_graph = bourbon::TaskGraph::Create(*con->core_context);
    auto init_graph_builder = std::make_unique<bourbon::TaskGraphBuilder>(*init_graph, *con->core_context);

    auto bxdf = con->renderer_context->findBXDF(bourbon::Token::Get("glTFPbrBXDF"));
    auto pattern = con->renderer_context->findPattern(bourbon::Token::Get("glTFPbrPattern"));

    Eigen::Array4f default_color = { 1, 1, 1, 1 };

    con->default_material =
        bourbon::Material::Create(
            bxdf,
            bourbon::Pattern::Create(
                *pattern,
                { { bourbon::Token::Get("baseColor"), &default_color } },
                { },
                bourbon::SemiTransparencyKind::Opaque,
                *con->context_heap, *init_graph_builder, *con->sg_context),
            *con->context_heap, *init_graph_builder, *con->sg_context);

    makeTextures(m, con,
                 *con->context_heap, *init_graph_builder);
    makeMaterials(m, con,
                  *con->context_heap, *init_graph_builder);
    makePlanes(m, con,
               *con->context_heap, *init_graph_builder);
    makeMeshes(m, con,
               *con->context_heap, *init_graph_builder);
    makeBuiltin(m, con,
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

#if 0
void mjr_orthoVec(float* res, const float* v) {
    float other[3] = {-1, 0, 0};

    // try cross with negative X-axis
    mjr_crossVec(res, v, other);

    // success
    if (res[0]*res[0]+res[1]*res[1]+res[2]*res[2] > 0.01) {
      mjr_normalizeVec(res);
      return;
    }

    // otherwise use positive Y-axis
    other[0] = 0;
    other[1] = 1;
    mjr_crossVec(res, v, other);
    mjr_normalizeVec(res);
  }
#endif

inline
Eigen::Vector3f OrthoVec(Eigen::Vector3f v) {
    Eigen::Vector3f other = { -1.0, 0.0, 0.0 };

    Eigen::Vector3f result = v.cross(other);

    if (result[0]*result[0]+result[1]*result[1]+result[2]*result[2] > 0.01) {
        return result.normalized();
    }

    other[0] = 0.0;
    other[1] = 1.0;

    result = v.cross(other);
    return result.normalized();
}

std::unique_ptr<bourbon::Model>
makeModel(const mjvGLCamera* cam, const mjvScene* scn, const mjbrContext* con,
          bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder) {
    auto model = bourbon::Model::Create(*con->sg_context);

    int nlight = scn->nlight;
    Eigen::Array4f ambient = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int i = 0; i < nlight; ++i) {
        auto light = &scn->lights[i];

        ambient[0] += light->ambient[0];
        ambient[1] += light->ambient[1];
        ambient[2] += light->ambient[2];

        Eigen::Vector3f forward = {
            light->dir[0], light->dir[1], light->dir[2]
        };

        Eigen::Vector3f up = OrthoVec(forward);

        Eigen::Matrix4f transform = bourbon::LookInDirection(
            { light->pos[0], light->pos[1], light->pos[2] },
            forward,
            up).inverse();

        bourbon::RefPtr<bourbon::LightSource> light_source;
        bourbon::RefPtr<bourbon::ShadowSource> shadow_source;

        switch (light->type) {
            case mjtLightType::mjLIGHT_SPOT: {
                light_source = bourbon::SpotLight::Create({
                    .intensity = 1.5,
                    .color = { light->diffuse[0], light->diffuse[1], light->diffuse[2] },
                    .attenuation = { light->attenuation[0], light->attenuation[1], light->attenuation[2] },
                    .coneangle = light->cutoff * 2.0f
                },
                heap, graph_builder, *con->sg_context);

                if (light->castshadow) {
                    shadow_source = bourbon::DirectionalShadow::Create(
                        bourbon::DirectionalShadow::SpotParams {
                            .size = (unsigned)con->shadow_size,
                            .intensity = 0.5,
                            .coneangle = light->cutoff * con->shadow_scale * 2.0f,
                            .near = cam->frustum_near, .far = cam->frustum_far,
                            .bias = { 0.0, 0.001 },
                            .offset = { 0.005, 0.05 }
                        },
                    heap, graph_builder, *con->sg_context);
                }
            } break;
            case mjtLightType::mjLIGHT_DIRECTIONAL: {
                light_source = bourbon::DistantLight::Create({
                    .intensity = 1.5,
                    .color = { light->diffuse[0], light->diffuse[1], light->diffuse[2] },
                },
                heap, graph_builder, *con->sg_context);

                if (light->castshadow) {
                    shadow_source = bourbon::DirectionalShadow::Create(
                        bourbon::DirectionalShadow::DistantParams {
                            .size = (unsigned)con->shadow_size,
                            .intensity = 0.5,
                            .width = con->shadow_clip * 2.0f, .height = con->shadow_clip * 2.0f,
                            .near = cam->frustum_near, .far = cam->frustum_far,
                            .bias = { 0.0, 0.001 },
                            .offset = { 0.005, 0.05 }
                        },
                    heap, graph_builder, *con->sg_context);
                }
            } break;
            case mjtLightType::mjLIGHT_POINT: {
                light_source = bourbon::PointLight::Create({
                    .intensity = 1.5,
                    .color = { light->diffuse[0], light->diffuse[1], light->diffuse[2] },
                },
                heap, graph_builder, *con->sg_context);

                if (light->castshadow) {
                    shadow_source = bourbon::CubeShadow::Create(
                        bourbon::CubeShadow::Params {
                            .size = (unsigned)con->shadow_size,
                            .intensity = 0.5,
                            .near = cam->frustum_near, .far = cam->frustum_far,
                            .bias = { 0.0, 0.001 },
                            .offset = { 0.005, 0.05 }
                        },
                    heap, graph_builder, *con->sg_context);
                }
            } break;
            default:
                break;
        }

        if (light_source) {
            auto node = model->createNode();
            model->addRootNode(*node);

            auto transformer = bourbon::MatrixTransformer::Create(Eigen::Affine3f { transform });
            node->setTransformer(transformer);

            auto instance = node->addLightSource(
                light_source,
                heap, graph_builder, *con->sg_context);

            if (shadow_source) {
                auto instance = node->addShadowSource(
                    shadow_source,
                    heap, graph_builder, *con->sg_context);
            }
        }
    }

    int ngeom = scn->ngeom;

    auto bxdf = con->renderer_context->findBXDF(bourbon::Token::Get("glTFPbrBXDF"));
    auto pattern = con->renderer_context->findPattern(bourbon::Token::Get("glTFPbrPattern"));

    for (int i = 0; i < ngeom; ++i) {
        auto geom = &scn->geoms[i];

        //
        Eigen::Affine3f transform = Eigen::Affine3f::Identity();

        if (geom->type != mjGEOM_FLEX && geom->type != mjGEOM_SKIN) {
            transform *= Eigen::Translation3f {
                geom->pos[0], geom->pos[1], geom->pos[2]
            };

            transform *= Eigen::Matrix4f {
                { geom->mat[0], geom->mat[1], geom->mat[2], 0.0f },
                { geom->mat[3], geom->mat[4], geom->mat[5], 0.0f },
                { geom->mat[6], geom->mat[7], geom->mat[8], 0.0f },
                { 0.0f, 0.0f, 0.0f, 1.0 }
            };
        }

        //
        Eigen::Array4f rgba = { geom->rgba[0], geom->rgba[1], geom->rgba[2], geom->rgba[3] };

        float shininess = std::clamp(
            geom->shininess * 128.0f,
            0.0f, 128.0f);
        float roughness = std::clamp(
            std::powf(2.0 / (shininess + 2.0f), 0.25f),
            0.0f, 1.0f);

        float metallic = 0.0;
        float ior = 1.5;

        float s = std::clamp(
            geom->specular, 0.0f, 1.0f);
        Eigen::Array4f specular = { s * 2.0f, s * 2.0f, s * 2.0f, 1.0f };

        Eigen::Array4f emissive = { geom->emission * geom->rgba[0], geom->emission * geom->rgba[1], geom->emission * geom->rgba[2], 0.0 };

        //
        //auto texid = con->mat_texid[mjNTEXROLE * geom->matid + mjTEXROLE_RGB];

        bourbon::RefPtr<bourbon::TextureMap> baseColor_texture;

        if (geom->matid >= 0) {
            if (auto texture = con->material_textures[mjNTEXROLE * geom->matid + mjTEXROLE_RGB]; texture) {
                if (texture.texture()->textureType() == MTL::TextureType2D) {
                    bourbon::RefPtr<bourbon::TextureCoordMap2D> coord_map;

                    if (!geom->texcoord) {
                        std::array<float, 2> scl = con->material_texture_repeats[geom->matid];

                        if (geom->dataid >= 0) {
                            if (geom->size[0] > 0) {
                                scl[0] = scl[0] / mju_max(mjMINVAL, geom->size[0]);
                            }

                            if (geom->size[1] > 0) {
                                scl[1] = scl[1] / mju_max(mjMINVAL, geom->size[1]);
                            }
                        }

                        if (con->material_texture_uniforms[geom->matid]) {
                            if (geom->size[0] > 0) {
                                scl[0] = scl[0] * geom->size[0];
                            }

                            if (geom->size[1] > 0) {
                                scl[1] = scl[1] * geom->size[1];
                            }
                        }

                        Eigen::Matrix4f planes;

                        planes.row(0) = Eigen::Vector4f { 0.5f * scl[0],  0,             0, -0.5f };
                        planes.row(1) = Eigen::Vector4f { 0,             -0.5f * scl[1], 0, -0.5f };
                        planes.row(2) = Eigen::Vector4f::Zero();
                        planes.row(3) = Eigen::Vector4f::Zero();

                        coord_map = bourbon::PlanarCoordMap::Create(
                            {
                                .transform = planes
                            },
                            heap, graph_builder, *con->sg_context);
                    }

                    baseColor_texture = bourbon::TextureMap2D::Create({
                        .source = texture,
                        {
                            .wrap = { MTL::SamplerAddressModeRepeat, MTL::SamplerAddressModeRepeat }
                        },
                        .coord_map = coord_map
                    },
                    heap, graph_builder, *con->sg_context);
                }
                else if (texture.texture()->textureType() == MTL::TextureTypeCube) {
                    bourbon::RefPtr<bourbon::TextureCoordMap3D> coord_map;

                    std::array<float, 3> scl = { 1, 1, 1 };

                    if (con->material_texture_uniforms[geom->matid]) {
                        scl = { geom->size[0], geom->size[1], geom->size[2] };
                    }

                    Eigen::Matrix4f transform;

                    transform.row(0) = Eigen::Vector4f { scl[0], 0.0, 0.0, 0.0 };
                    transform.row(1) = Eigen::Vector4f { 0.0, scl[1], 0.0, 0.0 };
                    transform.row(2) = Eigen::Vector4f { 0.0, 0.0, scl[2], 0.0 };
                    transform.row(3) = Eigen::Vector4f::Zero();

                    coord_map = bourbon::TransformCoordMap3D::Create(
                        {
                            .transform = transform
                        },
                        heap, graph_builder, *con->sg_context);

                    baseColor_texture = bourbon::CubeTextureMap::Create({
                        .source = texture,
                        {
                            .wrap = { MTL::SamplerAddressModeClampToEdge, MTL::SamplerAddressModeClampToEdge }
                        },
                        .coord_map = coord_map
                    },
                    heap, graph_builder, *con->sg_context);
                }
            }
        }

        auto material = bourbon::Material::Create(
            bxdf,
            bourbon::Pattern::Create(
                *pattern,
                { { bourbon::Token::Get("baseColor"), &rgba },
                  { bourbon::Token::Get("roughness"), &roughness },
                  { bourbon::Token::Get("metallic"), &metallic },
                  { bourbon::Token::Get("ior"), &ior },
                  { bourbon::Token::Get("specular"), &specular },
                  { bourbon::Token::Get("emissive"), &emissive } },
                { { bourbon::Token::Get("baseColorMap"), baseColor_texture } },
                bourbon::SemiTransparencyKind::Opaque,
                heap, graph_builder, *con->sg_context),
            heap, graph_builder, *con->sg_context);

        //
        bourbon::SGNode *node = nullptr;
        const float* size = geom->size;

        switch (geom->type) {
            case mjGEOM_PLANE: {
                bourbon::RefPtr<bourbon::Shape> shape;

                if (geom->dataid >= 0) {
                    shape = con->plane_shapes[geom->dataid + 1];
                }
                else {
                    transform *= Eigen::Scaling(size[0], size[1], 1.0f);
                    shape = con->plane_shapes[0];
                }

                node = model->createNode();

                auto instance = node->addShape(
                    shape, material,
                    heap, graph_builder, *con->sg_context);
            } break;
            case mjGEOM_SPHERE:
            case mjGEOM_ELLIPSOID: {
                transform *= Eigen::Scaling(size[0], size[1], size[2]);

                node = model->createNode();

                auto instance = node->addShape(
                    con->sphere, material,
                    heap, graph_builder, *con->sg_context);
            } break;
            case mjGEOM_CAPSULE: {
                auto r = size[0];
                auto h = size[2] * 2;

                node = model->createNode();

                auto capsule_instance = node->addShape(
                    bourbon::SDF3D::Create(
                        bourbon::SDF3D::CapsuleParams {
                            .radius = r,
                            .height = h
                        },
                        heap, graph_builder, *con->sg_context),
                    material,
                    heap, graph_builder, *con->sg_context);
            } break;
            case mjGEOM_CYLINDER: {
                transform *= Eigen::Scaling(size[0], size[1], size[2]);

                node = model->createNode();

                auto instance = node->addShape(
                    con->cylinder, material,
                    heap, graph_builder, *con->sg_context);
            } break;
            case mjGEOM_BOX: {
                transform *= Eigen::Scaling(size[0], size[1], size[2]);

                node = model->createNode();

                auto instance = node->addShape(
                    con->box, material,
                    heap, graph_builder, *con->sg_context);
            } break;
            case mjGEOM_MESH: {
                if (geom->dataid >= 0 && geom->dataid % 2 == 0) {
                    node = model->createNode();

                    auto instance = node->addShape(
                        con->mesh_shapes[geom->dataid / 2], material,
                        heap, graph_builder, *con->sg_context);
                }
                break;
            } break;
            case mjGEOM_FLEX: {
                if (scn->flexfaceused[geom->objid]) {
                    unsigned triangle_count = scn->flexfaceused[geom->objid];

                    unsigned vertex_count = triangle_count * 3;

                    std::vector<Eigen::Vector3f> tangents(vertex_count, { 0, 0, 0 }), bitangents(vertex_count, { 0, 0, 0 });

                    auto p_normals = (const Eigen::Vector3f *)scn->flexnormal + 9*scn->flexfaceadr[geom->objid];

                    auto it_tangents = tangents.begin();
                    auto it_bitangents = bitangents.begin();

                    for (auto it_normals = p_normals, it_normals_end = p_normals + vertex_count; it_normals != it_normals_end; ++it_normals) {
                        computeTangents(*it_normals, *it_tangents++, *it_bitangents++);
                    }

                    bourbon::TriangleMesh::Params triangle_mesh_params;

                    triangle_mesh_params.positions = bourbon::MakeShapeVarSource((Eigen::Vector3f *)scn->flexface + 9*scn->flexfaceadr[geom->objid]);

                    triangle_mesh_params.normals = bourbon::MakeShapeVar(
                        bourbon::ShapeVarKind::Vertex,
                        (Eigen::Vector3f *)scn->flexnormal + 9*scn->flexfaceadr[geom->objid]);

                    triangle_mesh_params.dPdU = bourbon::MakeShapeVar(
                        bourbon::ShapeVarKind::Vertex,
                        tangents.data());

                    triangle_mesh_params.dPdV = bourbon::MakeShapeVar(
                        bourbon::ShapeVarKind::Vertex,
                        bitangents.data());

                    if (geom->texcoord && geom->matid >= 0) {
                        triangle_mesh_params.st = bourbon::MakeShapeVar(
                            bourbon::ShapeVarKind::Vertex,
                            (Eigen::Vector2f *)scn->flextexcoord + 6*scn->flexfaceadr[geom->objid]);
                    }

                    triangle_mesh_params.count     = triangle_count;

                    auto shape = bourbon::TriangleMesh::Create(
                        triangle_mesh_params,
                        heap, graph_builder, *con->sg_context);

                        node = model->createNode();

                    auto instance = node->addShape(
                        shape, material,
                        heap, graph_builder, *con->sg_context);
                }
            } break;
            default:
                break;
        }

        if (node) {
            model->addRootNode(*node);

            auto transformer = bourbon::MatrixTransformer::Create(transform);
            node->setTransformer(transformer);
        }
    }

    return model;
}

constexpr float
radians(float d) {
    return d * M_PI / 180.0f;
}

bourbon::RefPtr<bourbon::Camera>
makeCamera(mjrRect viewport, const mjvGLCamera* cam, const mjbrContext* con,
           bourbon::TaskHeap& heap, bourbon::TaskGraphBuilder& graph_builder) {
    float halfwidth = cam->frustum_width ? cam->frustum_width
        : 0.5f * (float)viewport.width / (float)viewport.height *
                    (cam->frustum_top - cam->frustum_bottom);

    Eigen::Matrix4f world_to_eye, eye_to_clip, ndc_to_window;

    world_to_eye = bourbon::LookInDirection(
        { cam->pos[0], cam->pos[1], cam->pos[2] },
        { cam->forward[0], cam->forward[1], cam->forward[2] },
        { cam->up[0], cam->up[1], cam->up[2] });

    if (cam->orthographic) {
        eye_to_clip = bourbon::Ortho(
            cam->frustum_center - halfwidth,
            cam->frustum_center + halfwidth,
            cam->frustum_bottom,
            cam->frustum_top,
            cam->frustum_near,
            cam->frustum_far).matrix();
    }
    else {
        eye_to_clip = bourbon::Frustum(
            cam->frustum_center - halfwidth,
            cam->frustum_center + halfwidth,
            cam->frustum_bottom,
            cam->frustum_top,
            cam->frustum_near,
            cam->frustum_far).matrix();
    }

    bourbon::RefPtr<bourbon::Projection> projection = bourbon::MatrixProjection::Create(
        bourbon::Transformation<bourbon::Space::Eye, bourbon::Space::Clip> {
            eye_to_clip, eye_to_clip.inverse()
        },
        heap, graph_builder, *con->sg_context);

    auto camera = bourbon::Camera::Create(
        {
            .world_to_eye = {
                world_to_eye, world_to_eye.inverse()
            },
            .extent = { viewport.width, viewport.height },
            .projection = projection
        },
        heap, graph_builder, *con->sg_context);

    return camera;
}

void mjbr_render(
    MTL::Texture* texture,
    mjrRect viewport,
    mjvScene* scn,
    const mjbrContext* con) {
    auto frame_heap = std::make_unique<bourbon::TransientHeap>(*con->core_context);
    auto frame_graph = bourbon::TaskGraph::Create(*con->core_context);
    auto frame_graph_builder = std::make_unique<bourbon::TaskGraphBuilder>(*frame_graph, *con->core_context);

    auto cam = mjv_averageCamera(&scn->camera[0], &scn->camera[1]);

    // Build model:
    auto model = makeModel(
        &cam, scn, con,
        *frame_heap, *frame_graph_builder);

    // Build camera:
    auto camera = makeCamera(viewport, &cam, con, *frame_heap, *frame_graph_builder);

    // Update world:
    con->world->update(*model, *frame_heap, *frame_graph_builder);
    con->bxdf_integration_pipelines->update(*con->world, *frame_heap, *frame_graph_builder);
    con->indirect_draws->update(*con->world, *frame_heap, *frame_graph_builder);

    // Render:
    auto extent = bourbon::DeviceImage<2>::Extent {
        viewport.width, viewport.height
    };

    auto color_buffer = bourbon::NewImageResource(
        bourbon::DeviceImage<2> { texture });

    auto depth_and_bxdf_buffer = bourbon::NewImageResource<2>(
        MTL::PixelFormatDepth32Float_Stencil8, extent,
        MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget | MTL::TextureUsagePixelFormatView,
        *frame_heap);

    auto cull_indirect_draws_pass =
        bourbon::CullIndirectDraws::Create({ con->indirect_draws.get()->draws_size() }, *frame_heap, *con->renderer_context);

    auto clear_framebuffer_pass = bourbon::ClearFramebufferPass::Create(
        extent,
        texture->pixelFormat(),
        { 0.0, 1.0, 0.0, 1.0 },
        *con->renderer_context);

    auto depth_pass = bourbon::DepthAndBXDFPass::Create(
        extent, 1,
        *con->renderer_context);

    auto shadow_pass = bourbon::ShadowPass::Create(
        *frame_heap, *con->renderer_context);

    auto forward_integration_pass = bourbon::ForwardIntegrationPass::Create(
        extent, 1,
        texture->pixelFormat(), MTL::PixelFormatDepth32Float_Stencil8,
        *con->renderer_context);

    auto forward_viz_pass = bourbon::ForwardVizPass::Create(
        extent, texture->pixelFormat(),
        *con->renderer_context);

    auto forward_viz_pass_params = bourbon::ForwardVizPass::Params {
        .surface = bourbon::Token::Get("mask"),
        .texture = bourbon::Token::Get("material"),
    };

    //
    cull_indirect_draws_pass->run(camera.get(), con->world.get(), con->indirect_draws.get(), *frame_heap, *frame_graph_builder);

    clear_framebuffer_pass->render(
        color_buffer.get(),
        *frame_graph_builder);

    depth_pass->render(
        camera.get(), con->world.get(),
        con->indirect_draws.get(), cull_indirect_draws_pass->draws(),
        con->bxdf_integration_pipelines.get(),
        depth_and_bxdf_buffer.get(),
        *frame_graph_builder);

    shadow_pass->render(
        con->world.get(),
        con->indirect_draws.get(),
        depth_and_bxdf_buffer.get(),
        *frame_heap, *frame_graph_builder);

#if 1
    forward_integration_pass->render(
        camera.get(), con->world.get(),
        con->indirect_draws.get(), cull_indirect_draws_pass->draws(),
        nullptr, nullptr,
        depth_and_bxdf_buffer.get(),
        color_buffer.get(),
        shadow_pass->resource(),
        *frame_graph_builder);
#endif

#if 0
    forward_viz_pass->render(
        camera.get(), forward_viz_pass_params,
        con->world.get(),
        depth_and_bxdf_buffer.get(),
        color_buffer.get(),
        *frame_graph_builder);
#endif

    frame_heap->allocate();

    auto command_buffer = bourbon::CommandBuffer::Create(
        *con->core_context->getCommandQueue(),
        *con->core_context);

    command_buffer->useResourceResidencySet(con->world->resource_residency_set());

    auto frame_graph_batches = bourbon::TaskBatches::Create(*frame_graph);
    EncodeTasks(*frame_graph_batches, *command_buffer, *con->core_context);

    command_buffer->submit();
}
