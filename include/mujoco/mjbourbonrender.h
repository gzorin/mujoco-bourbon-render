#pragma once

#include <mujoco/mjexport.h>
#include <mujoco/mjmodel.h>
#include <mujoco/mjrender.h>
#include <mujoco/mjvisualize.h>

#if defined(__cplusplus)
extern "C" {
#endif

namespace MTL {
class CommandQueue;
class Device;
class Drawable;
class Texture;
} // End namespace MTL

struct mjbrContext;

MJAPI mjbrContext* mjbr_createContext(MTL::Device* device, MTL::CommandQueue* command_queue);
MJAPI void mjbr_initContext(const mjModel* m, mjbrContext* con, int fontscale);
MJAPI void mjbr_destroyContext(mjbrContext* con);
MJAPI void mjbr_render(MTL::Texture* texture, mjrRect viewport, mjvScene* scn, const mjbrContext* con);

#if defined(__cplusplus)
}
#endif