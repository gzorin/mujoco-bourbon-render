set(imgui_SOURCE_DIR "${PROJECT_SOURCE_DIR}/extsrc/imgui")

add_executable(basicbourbonrender)

target_sources(basicbourbonrender
    PRIVATE
        basicbourbonrender.cc
        glfwutils.mm)

target_include_directories(basicbourbonrender
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src/imgui
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
)

target_link_libraries(basicbourbonrender
    PRIVATE
        mujocobourbonrender
        glfw
        imgui
        Bourbon::BourbonMetalCPP)