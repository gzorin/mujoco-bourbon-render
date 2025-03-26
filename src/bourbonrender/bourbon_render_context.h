#pragma once

#include <BourbonRenderer/RendererContext.h>

#include <BourbonSG/SGContext.h>

#include <BourbonCore/CoreContext.h>

#include <Metal/MTLCommandQueue.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/shared_ptr.hpp>

#include <memory>

struct mjbrContext {
    std::unique_ptr<bourbon::CoreContext>     core_context;
    std::unique_ptr<bourbon::SGContext>       sg_context;
    std::unique_ptr<bourbon::RendererContext> renderer_context;
};