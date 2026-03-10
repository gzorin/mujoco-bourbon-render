#include <QuartzCore/CAMetalDrawable.hpp>
#include <mujoco/mujoco.h>
#include <mujoco/mjbourbonrender.h>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_metalcpp.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLCommandQueue.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/MTLRenderCommandEncoder.hpp>
#include <Metal/MTLRenderPass.hpp>
#include <Metal/shared_ptr.hpp>

#include <QuartzCore/CAMetalLayer.hpp>

#include <iostream>

extern "C"
void glfwInitMetalLayer(GLFWwindow* window, void* metal_layer);

// MuJoCo data structures
mjModel* m = NULL;                  // MuJoCo model
mjData* d = NULL;                   // MuJoCo data
mjvCamera cam;                      // abstract camera
mjvOption opt;                      // visualization options
mjvScene scn;                       // abstract scene
mjbrContext* con = nullptr;

// mouse interaction
bool button_left = false;
bool button_middle = false;
bool button_right =  false;
double lastx = 0;
double lasty = 0;


// keyboard callback
void keyboard(GLFWwindow* window, int key, int scancode, int act, int mods) {
    // backspace: reset simulation
    if (act==GLFW_PRESS && key==GLFW_KEY_BACKSPACE) {
        mj_resetData(m, d);
        mj_forward(m, d);
    }
}


// mouse button callback
void mouse_button(GLFWwindow* window, int button, int act, int mods) {
    if (ImGui::GetIO().WantCaptureMouse) {
        return;
    }

    // update button state
    button_left = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS);
    button_middle = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE)==GLFW_PRESS);
    button_right = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT)==GLFW_PRESS);

    // update mouse position
    glfwGetCursorPos(window, &lastx, &lasty);
}


// mouse move callback
void mouse_move(GLFWwindow* window, double xpos, double ypos) {
    if (ImGui::GetIO().WantCaptureMouse) {
        return;
    }

    // no buttons down: nothing to do
    if (!button_left && !button_middle && !button_right) {
        return;
    }

    // compute mouse displacement, save
    double dx = xpos - lastx;
    double dy = ypos - lasty;
    lastx = xpos;
    lasty = ypos;

    // get current window size
    int width, height;
    glfwGetWindowSize(window, &width, &height);

    // get shift key state
    bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT)==GLFW_PRESS ||
                        glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT)==GLFW_PRESS);

    // determine action based on mouse button
    mjtMouse action;
    if (button_right) {
        action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
    } else if (button_left) {
        action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
    } else {
        action = mjMOUSE_ZOOM;
    }

    // move camera
    mjv_moveCamera(m, action, dx/height, dy/height, &scn, &cam);
}


// scroll callback
void scroll(GLFWwindow* window, double xoffset, double yoffset) {
    // emulate vertical mouse motion = 5% of window height
    mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05*yoffset, &scn, &cam);
}

int main(int argc, const char** argv) {
    // check command-line arguments
    if (argc!=2) {
        std::printf(" USAGE:  basic modelfile\n");
        return 0;
    }

    // load and compile model
    char error[1000] = "Could not load binary model";
    if (std::strlen(argv[1])>4 && !std::strcmp(argv[1]+std::strlen(argv[1])-4, ".mjb")) {
        m = mj_loadModel(argv[1], 0);
    } else {
        m = mj_loadXML(argv[1], 0, error, 1000);
    }
    if (!m) {
        mju_error("Load model error: %s", error);
    }

    // make data
    d = mj_makeData(m);

    if (!glfwInit()) {
        mju_error("Could not initialize GLFW");
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_COCOA_RETINA_FRAMEBUFFER, GLFW_TRUE);
    GLFWwindow* window = glfwCreateWindow(1200, 900, "Demo", NULL, NULL);

    MTL::shared_ptr<MTL::Device> metal_device(
        MTL::CreateSystemDefaultDevice());

    MTL::shared_ptr<MTL::CommandQueue> command_queue(
        MTL::make_owned(metal_device->newCommandQueue()));

    MTL::shared_ptr<CA::MetalLayer> metal_layer = MTL::make_owned(
        CA::MetalLayer::layer());
    metal_layer->setDevice(metal_device.get());
    metal_layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm);

    glfwInitMetalLayer(window, (void *)metal_layer.get());

    // initialize visualization data structures
    mjv_defaultCamera(&cam);
    mjv_defaultOption(&opt);
    mjv_defaultScene(&scn);

    // create scene and context
    mjv_makeScene(m, &scn, 2000);
    con = mjbr_createContext(metal_device.get(), command_queue.get());
    mjbr_initContext(m, con, 1);

    // install GLFW mouse and keyboard callbacks
    glfwSetKeyCallback(window, keyboard);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetScrollCallback(window, scroll);

    // ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO(); (void)io;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOther(window, true);
    ImGui_ImplMetalCPP_Init(metal_device.get());

    MTL::shared_ptr<MTL::RenderPassDescriptor> ui_pass_descriptor =
        MTL::make_owned<MTL::RenderPassDescriptor>(
            MTL::RenderPassDescriptor::renderPassDescriptor());

    std::vector<std::string_view> actuator_names(m->nu);
    for (int i = 0; i < m->nu; ++i) {
        actuator_names[i] = std::string_view(m->names + m->name_actuatoradr[i]);
    }

    std::vector<float> ctrl(m->nu);

    std::copy(
        d->ctrl, d->ctrl + m->nu,
        ctrl.data());

    while (!glfwWindowShouldClose(window)) {
        // advance interactive simulation for 1/60 sec
        //  Assuming MuJoCo can simulate faster than real-time, which it usually can,
        //  this loop will finish on time for the next frame to be rendered at 60 fps.
        //  Otherwise add a cpu timer and exit this loop when it is time to render.
        mjtNum simstart = d->time;
        while (d->time - simstart < 1.0/60.0) {
            mj_step(m, d);
        }

        MTL::shared_ptr<CA::MetalDrawable> drawable(
            metal_layer->nextDrawable());

        MTL::shared_ptr<MTL::CommandBuffer> command_buffer =
            MTL::make_owned(command_queue->commandBuffer());

        // update UI and render
        auto ui_color_attachment = ui_pass_descriptor->colorAttachments()->object(0);
        ui_color_attachment->setClearColor(MTL::ClearColor::Make(0, 0, 0, 1));
        ui_color_attachment->setTexture(drawable->texture());
        ui_color_attachment->setLoadAction(MTL::LoadActionLoad);
        ui_color_attachment->setStoreAction(MTL::StoreActionStore);

        auto ui_encoder = MTL::make_owned(
            command_buffer->renderCommandEncoder(ui_pass_descriptor.get()));

        ImGui_ImplMetalCPP_NewFrame(ui_pass_descriptor.get());
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::Begin("Actuators");

        for (int i = 0; i < m->nu; ++i) {
            ImGui::SliderFloat(actuator_names[i].data(), &ctrl[i], m->actuator_ctrlrange[2*i], m->actuator_ctrlrange[2*i+1]);
        }

        ImGui::End();

        std::copy(
            ctrl.data(), ctrl.data() + m->nu,
            d->ctrl);

        // get framebuffer viewport
        auto layer_size = metal_layer->drawableSize();
        mjrRect viewport = {0, 0, (int)layer_size.width, (int)layer_size.height};

        // update scene and render
        mjv_updateScene(m, d, &opt, NULL, &cam, mjCAT_ALL, &scn);
        mjbr_render(drawable->texture(), viewport, &scn, con);

        ImGui::Render();
        ImGui_ImplMetalCPP_RenderDrawData(ImGui::GetDrawData(), command_buffer.get(), ui_encoder.get());

        ui_encoder->endEncoding();

        command_buffer->commit();

        // swap Metal buffers
        drawable->present();

        // process pending GUI events, call GLFW callbacks
        glfwPollEvents();
    }

    //free visualization storage
    mjv_freeScene(&scn);
    mjbr_destroyContext(con);

    // free MuJoCo model and data
    mj_deleteData(d);
    mj_deleteModel(m);

    glfwTerminate();

    return 0;
}