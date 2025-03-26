#pragma once

#include <BourbonCore/CoreContext.h>

#include <Metal/MTLCommandQueue.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/shared_ptr.hpp>

#include <memory>

struct mjbrContext {
    std::unique_ptr<bourbon::CoreContext> core_context;
};