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
   uint64_t barrier_point = 0;
   uint32_t valid_waits = 0;
   uint32_t last_idx = 0;
   int ret;
   VkResult result = VK_SUCCESS;

   /* Hold the timeline lock across the whole null job: it allocates
    * event-timeline points and issues the transfers that insert the
    * corresponding chain nodes, and that insertion must stay in allocation
    * order across queues.
    */
   simple_mtx_lock(&drm_ws->timeline_lock);

   for (uint32_t i = 0; i < wait_count; i++) {
      if (!waits[i].sync)
         continue;

      valid_waits++;
      last_idx = i;
   }

   if (valid_waits == 0) {
      /* Nothing pending to wait on: signal the destination syncobj directly.
       *
       * For a binary syncobj, signal its current point; callers leave
       * signal_value at 0 so no unsignalled event-timeline point gets
       * recorded.
       *
       * For a timeline syncobj (e.g. a timeline semaphore signalled from a
       * queue submit with no outstanding stage work), signal the requested
       * timeline point directly.
       */
      uint32_t dst_handle =
         vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj;

      if (signal_sync->sync->flags & VK_SYNC_IS_TIMELINE) {
         ret = drmSyncobjTimelineSignal(drm_ws->base.render_fd,
                                        &dst_handle,
                                        &signal_sync->signal_value,
                                        1);
      } else {
         assert(signal_sync->signal_value == 0);
         ret = drmSyncobjSignal(drm_ws->base.render_fd, &dst_handle, 1);
      }
      if (ret) {
         result = vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to signal syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
         goto err_unlock;
      }

      simple_mtx_unlock(&drm_ws->timeline_lock);
      return VK_SUCCESS;
   }

   if (valid_waits == 1 && !signal_sync->sync) {
      /* Single dependency with no binary destination syncobj: if it already
       * sits on event_timeline, reuse its point directly; otherwise transfer
       * that one dependency onto a fresh event_timeline point.
       */
      struct vk_sync *src_sync = waits[last_idx].sync;
      uint32_t src_handle = vk_sync_as_drm_syncobj(src_sync)->syncobj;

      if (src_handle == drm_ws->event_timeline.syncobj &&
          waits[last_idx].wait_value != 0) {
         signal_sync->signal_value = waits[last_idx].wait_value;
         simple_mtx_unlock(&drm_ws->timeline_lock);
         return VK_SUCCESS;
      }

      barrier_point =
         pvr_drm_event_timeline_fetch_and_add(ws, PVR_DRM_BARRIER_POINT_STEP) +
         PVR_DRM_BARRIER_POINT_STEP;

      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               drm_ws->event_timeline.syncobj,
                               barrier_point,
                               src_handle,
                               waits[last_idx].wait_value,
                               0);
      if (ret) {
         result = vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to submit transfer syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
         goto err_unlock;
      }

      signal_sync->signal_value = barrier_point;
      simple_mtx_unlock(&drm_ws->timeline_lock);
      return VK_SUCCESS;
   }

   if (valid_waits == 1 && signal_sync->signal_value == 0) {
      /* Single dependency into a binary syncobj (e.g. fence/semaphore/event
       * set/reset): transfer directly into dst_sync without touching
       * event_timeline unless the caller also wants a barrier point.
       * Callers that only need the binary syncobj pass signal_value == 0 and
       * ignore the output; callers that want a barrier point pass
       * signal_sync->sync == NULL above.
       */
      struct vk_sync *src_sync = waits[last_idx].sync;
      struct vk_sync *dst_sync = signal_sync->sync;

      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               vk_sync_as_drm_syncobj(dst_sync)->syncobj,
                               0,
                               vk_sync_as_drm_syncobj(src_sync)->syncobj,
                               waits[last_idx].wait_value,
                               0);
      if (ret) {
         result = vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to submit transfer syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
         goto err_unlock;
      }

      simple_mtx_unlock(&drm_ws->timeline_lock);
      return VK_SUCCESS;
   }

   /* Multiple dependencies: allocate distinct increasing points on
    * event_timeline so dma_fence_chain links them in order and waiting on the
    * final point waits for all of them.
    */
   barrier_point =
      pvr_drm_event_timeline_fetch_and_add(ws, valid_waits);

   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_sync *src_sync = waits[i].sync;

      if (!src_sync)
         continue;

      barrier_point++;

      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               drm_ws->event_timeline.syncobj,
                               barrier_point,
                               vk_sync_as_drm_syncobj(src_sync)->syncobj,
                               waits[i].wait_value,
                               0);
      if (ret) {
         result = vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to submit transfer syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
         goto err_unlock;
      }
   }

   if (signal_sync->sync) {
      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               vk_sync_as_drm_syncobj(signal_sync->sync)
                                  ->syncobj,
                               signal_sync->signal_value,
                               drm_ws->event_timeline.syncobj,
                               barrier_point,
                               0);
      if (ret) {
         result = vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Syncobj transfer failed. Errno: %d - %s.",
                          errno,
                          strerror(errno));
         goto err_unlock;
      }
   }

   /* Only overwrite the caller's signal_value for sync-less callers (barrier
    * seeding), which use it to receive the recorded barrier point. Callers
    * signalling a real syncobj own the field and must not see it clobbered.
    */
   if (!signal_sync->sync)
      signal_sync->signal_value = barrier_point;

   simple_mtx_unlock(&drm_ws->timeline_lock);
   return VK_SUCCESS;

err_unlock:
   simple_mtx_unlock(&drm_ws->timeline_lock);
   return result;
}

/* Helpers shared with the job submit paths. */

uint64_t pvr_drm_next_job_point(struct pvr_winsys *ws, uint32_t count)
{
   /* Must be called with the winsys timeline lock held: the returned points
    * are only usable once the submit/transfer ioctl that pushes their chain
    * nodes has run, and the lock keeps that insertion in allocation order.
    */
   return pvr_drm_job_timeline_fetch_and_add(ws, count) + 1;
}

uint32_t pvr_drm_job_timeline_syncobj(struct pvr_winsys *ws)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   return drm_ws->job_timeline.syncobj;
}

uint32_t pvr_drm_event_timeline_syncobj(struct pvr_winsys *ws)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   return drm_ws->event_timeline.syncobj;
}
