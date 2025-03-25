add_executable(basicbourbonrender)

target_sources(basicbourbonrender
    PRIVATE
        basicbourbonrender.cc
        glfwutils.mm)

target_include_directories(basicbourbonrender
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(basicbourbonrender
    PRIVATE
        mujocobourbonrender
        glfw
        Bourbon::BourbonMetalCPP)