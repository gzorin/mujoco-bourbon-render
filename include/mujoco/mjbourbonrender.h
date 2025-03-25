#pragma once

#include <mujoco/mjexport.h>
#include <mujoco/mjmodel.h>

#if defined(__cplusplus)
extern "C" {
#endif

struct mjbrContext;

MJAPI mjbrContext* mjbr_createContext();
MJAPI void mjbr_initContext(const mjModel* m, mjbrContext* con, int fontscale);
MJAPI void mjbr_destroyContext(mjbrContext* con);

#if defined(__cplusplus)
}
#endif