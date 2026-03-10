set(imgui_SOURCE_DIR "${PROJECT_SOURCE_DIR}/extsrc/imgui")

add_library(imgui
    OBJECT ${imgui_SOURCE_DIR}/imgui.cpp
           ${imgui_SOURCE_DIR}/imgui_draw.cpp
           ${imgui_SOURCE_DIR}/imgui_tables.cpp
           ${imgui_SOURCE_DIR}/imgui_widgets.cpp
           ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
           ${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm
           imgui_impl_metalcpp.mm)

target_include_directories(imgui
    PRIVATE "${imgui_SOURCE_DIR}")

target_compile_options(imgui
    PRIVATE -ObjC++ -fobjc-arc)

target_link_libraries(
    imgui
    PRIVATE
        glfw
        Bourbon::BourbonMetalCPP)