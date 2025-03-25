#include <mujoco/mujoco.h>
#include <mujoco/mjbourbonrender.h>

#include <GLFW/glfw3.h>

int main(int argc, const char** argv) {
    if (!glfwInit()) {
        mju_error("Could not initialize GLFW");
    }

    GLFWwindow* window = glfwCreateWindow(1200, 900, "Demo", NULL, NULL);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    while (!glfwWindowShouldClose(window)) {
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glfwTerminate();

    return 0;
}