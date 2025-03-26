#pragma once

#include <Metal/MTLCommandQueue.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/shared_ptr.hpp>

struct mjbrContext {
    MTL::shared_ptr<MTL::Device>       device;
    MTL::shared_ptr<MTL::CommandQueue> command_queue;
};