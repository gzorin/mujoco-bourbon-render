add_library(mujocobourbonrender SHARED)

set(MUJOCO_BOURON_RENDER_SRCS
    bourbon_render_context.cc
    bourbon_render_context.h
)

target_sources(mujocobourbonrender
    PRIVATE
        ${MUJOCO_BOURON_RENDER_SRCS}
)

target_include_directories(mujocobourbonrender
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(mujocobourbonrender
    PUBLIC
        mujoco::mujoco
        Bourbon::BourbonCore
        Bourbon::BourbonMetalCPP
)