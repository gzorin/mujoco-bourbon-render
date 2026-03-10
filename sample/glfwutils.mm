#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>

#import <QuartzCore/CAMetalLayer.h>

extern "C"
void glfwInitMetalLayer(GLFWwindow* window, void* metal_layer) {
    NSWindow* cocoa_window = glfwGetCocoaWindow(window);

    cocoa_window.contentView.wantsLayer = YES;
    cocoa_window.contentView.layer = (CALayer*)metal_layer;
    ((CAMetalLayer*)metal_layer).contentsScale = cocoa_window.backingScaleFactor;
}