/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_job_null.h"
#include "pvr_winsys.h"
#include "util/libsync.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "vk_util.h"

/*
 * Event-barrier handling without per-barrier syncobj churn.
 *
 * Barriers (event set/reset/wait and pipeline barriers expressed as event
 * barriers) used to create a temporary binary syncobj, transfer all
 * dependency fences into it and destroy it again: one CREATE + N
 * TRANSFERs + one DESTROY per barrier.
 *
 * Now, GPU work is chained on two persistent timeline syncobjs owned by the
 * winsys:
 *
 * - the job timeline: every submitted job SIGNALs a fresh point when it
 *   completes. Waiting on a stage's last point waits for all jobs of that
 *   stage submitted so far,
 * - the event timeline: event set/reset null jobs (which remain real GPU
 *   submissions so events keep working with vkGetEventStatus() and host
 *   set/reset) SIGNAL a fresh barrier point, and WAIT on the job timeline
 *   points of the stages they depend on.
 *
 * Barriers that only need to order GPU jobs against GPU jobs don't submit
 * anything at all: pvr_process_event_cmd_barrier() records the latest
 * barrier point (or job points, if no barrier intervened) and the next job
 * submission of the gated stage simply WAITs kernel-side on those points.
 */
#define PVR_DRM_BARRIER_POINT_STEP UINT64_C(1)

static uint64_t pvr_drm_event_timeline_fetch_and_add(struct pvr_winsys *ws,
                                                     uint64_t add)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   return p_atomic_add_return(&drm_ws->event_timeline.next_point, add) - add;
}

static uint64_t pvr_drm_job_timeline_fetch_and_add(struct pvr_winsys *ws,
                                                   uint64_t add)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   return p_atomic_add_return(&drm_ws->job_timeline.next_point, add) - add;
}

VkResult pvr_drm_winsys_null_job_submit(struct pvr_winsys *ws,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count,
                                        struct vk_sync_signal *signal_sync)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   const uint64_t barrier_point =
      pvr_drm_event_timeline_fetch_and_add(ws, PVR_DRM_BARRIER_POINT_STEP) +
      PVR_DRM_BARRIER_POINT_STEP;
   int ret;

   if (wait_count == 1) {
      struct vk_sync *src_sync = waits[0].sync;
      struct vk_sync *dst_sync = signal_sync->sync;

      /* A single binary dependency: transfer it into the event syncobj's
       * binary signal slot directly, like before, but also record the
       * barrier point so job submissions can wait kernel-side.
       */
      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               vk_sync_as_drm_syncobj(dst_sync)->syncobj,
                               signal_sync->signal_value,
                               vk_sync_as_drm_syncobj(src_sync)->syncobj,
                               waits[0].wait_value,
                               0);
      if (ret) {
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to submit transfer syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
      }

      signal_sync->signal_value = barrier_point;

      return VK_SUCCESS;
   }

   /* Wait on all the previous work on the event timeline: transfer each
    * dependency into the event timeline at successive points, then chain
    * the last one into the caller's binary syncobj. No temporary syncobj
    * needed since the event timeline already accumulates points.
    */
   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_sync *src_sync = waits[i].sync;

      if (!src_sync)
         continue;

      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               drm_ws->event_timeline.syncobj,
                               barrier_point,
                               vk_sync_as_drm_syncobj(src_sync)->syncobj,
                               waits[i].wait_value,
                               0);
      if (ret) {
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to submit transfer syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
      }
   }

   ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                            vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj,
                            signal_sync->signal_value,
                            drm_ws->event_timeline.syncobj,
                            barrier_point,
                            0);
   if (ret) {
      return vk_errorf(NULL,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Syncobj transfer failed. Errno: %d - %s.",
                       errno,
                       strerror(errno));
   }

   signal_sync->signal_value = barrier_point;

   return VK_SUCCESS;
}

/* Helpers shared with the job submit paths. */

uint64_t pvr_drm_next_job_point(struct pvr_winsys *ws, uint32_t count)
{
   return pvr_drm_job_timeline_fetch_and_add(ws, count) + count;
}

uint32_t pvr_drm_job_timeline_syncobj(struct pvr_winsys *ws)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   return drm_ws->job_timeline.syncobj;
}

uint64_t pvr_drm_next_barrier_point(struct pvr_winsys *ws)
{
   return pvr_drm_event_timeline_fetch_and_add(ws,
                                               PVR_DRM_BARRIER_POINT_STEP) +
          PVR_DRM_BARRIER_POINT_STEP;
}

uint32_t pvr_drm_event_timeline_syncobj(struct pvr_winsys *ws)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   return drm_ws->event_timeline.syncobj;
}
