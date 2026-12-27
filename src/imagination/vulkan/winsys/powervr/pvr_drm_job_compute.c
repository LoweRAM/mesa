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

#include "util/log.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_device_info.h"
#include "pvr_drm.h"
#include "pvr_drm_job_common.h"
#include "pvr_drm_job_compute.h"
#include "pvr_drm_job_null.h"
#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "pvr_winsys_helper.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "vk_sync.h"
struct pvr_drm_winsys_compute_ctx {
   struct pvr_winsys_compute_ctx base;

   /* Handle to kernel context. */
   uint32_t handle;
};

#define to_pvr_drm_winsys_compute_ctx(ctx) \
   container_of(ctx, struct pvr_drm_winsys_compute_ctx, base)

static void pvr_drm_compute_ctx_static_state_init(
   enum pvr_device_arch arch,
   const struct pvr_winsys_compute_ctx_create_info *create_info,
   uint8_t *stream_ptr_start,
   uint32_t *stream_len_ptr)
{
   if (arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme("Missing support for creating a DRM compute context for %s architecture",
                   pvr_device_arch_to_str(arch));
   }
   const struct pvr_rogue_winsys_compute_ctx_static_state *ws_static_state =
      &create_info->static_state.rogue;

   uint64_t *stream_ptr = (uint64_t *)stream_ptr_start;

   /* Leave space for stream header. */
   stream_ptr++;

   *stream_ptr++ = ws_static_state->cdm_ctx_store_pds0;
   *stream_ptr++ = ws_static_state->cdm_ctx_store_pds1;
   *stream_ptr++ = ws_static_state->cdm_ctx_terminate_pds;
   *stream_ptr++ = ws_static_state->cdm_ctx_terminate_pds1;
   *stream_ptr++ = ws_static_state->cdm_ctx_resume_pds0;
   *stream_ptr++ = ws_static_state->cdm_ctx_store_pds0_b;
   *stream_ptr++ = ws_static_state->cdm_ctx_resume_pds0_b;

   *stream_len_ptr = ((uint8_t *)stream_ptr - stream_ptr_start);

   *((uint64_t *)stream_ptr_start) = *stream_len_ptr;
}

VkResult pvr_drm_winsys_compute_ctx_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_compute_ctx_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_compute_ctx **const ctx_out)
{
   uint8_t static_ctx_state_fw_stream[64];
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   struct drm_pvr_ioctl_create_context_args ctx_args = {
      .type = DRM_PVR_CTX_TYPE_COMPUTE,
      .priority = pvr_drm_from_winsys_priority(create_info->priority),
      .static_context_state = (__u64)static_ctx_state_fw_stream,
      .static_context_state_len = (__u32)sizeof(static_ctx_state_fw_stream),
      .vm_context_handle = drm_ws->vm_context,
   };

   struct pvr_drm_winsys_compute_ctx *drm_ctx;
   VkResult result;

   drm_ctx = vk_alloc(ws->alloc,
                      sizeof(*drm_ctx),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!drm_ctx) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   pvr_drm_compute_ctx_static_state_init(dev_info->ident.arch,
                                         create_info,
                                         static_ctx_state_fw_stream,
                                         &ctx_args.static_context_state_len);

   result = pvr_ioctlf(ws->render_fd,
                       DRM_IOCTL_PVR_CREATE_CONTEXT,
                       &ctx_args,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "Failed to create compute context");
   if (result != VK_SUCCESS)
      goto err_free_ctx;

   drm_ctx->base.ws = ws;
   drm_ctx->handle = ctx_args.handle;

   *ctx_out = &drm_ctx->base;

   return VK_SUCCESS;

err_free_ctx:
   vk_free(ws->alloc, drm_ctx);

err_out:
   return result;
}

void pvr_drm_winsys_compute_ctx_destroy(struct pvr_winsys_compute_ctx *ctx)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ctx->ws);
   struct pvr_drm_winsys_compute_ctx *drm_ctx =
      to_pvr_drm_winsys_compute_ctx(ctx);
   struct drm_pvr_ioctl_destroy_context_args args = {
      .handle = drm_ctx->handle,
   };

   pvr_ioctlf(drm_ws->base.render_fd,
              DRM_IOCTL_PVR_DESTROY_CONTEXT,
              &args,
              VK_ERROR_UNKNOWN,
              "Error destroying compute context");

   vk_free(drm_ws->base.alloc, drm_ctx);
}

static uint32_t pvr_winsys_compute_flags_to_drm(
   const struct pvr_winsys_compute_submit_flags *const ws_flags)
{
   uint32_t flags = 0U;

   if (ws_flags->prevent_all_overlap)
      flags |= DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_PREVENT_ALL_OVERLAP;

   if (ws_flags->use_single_core)
      flags |= DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_SINGLE_CORE;

   return flags;
}

VkResult pvr_drm_winsys_compute_submit(
   const struct pvr_winsys_compute_ctx *ctx,
   struct pvr_winsys_compute_submit_info *submit_info,
   UNUSED const struct pvr_device_info *dev_info)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ctx->ws);
   const struct pvr_drm_winsys_compute_ctx *drm_ctx =
      to_pvr_drm_winsys_compute_ctx(ctx);

   struct drm_pvr_sync_op sync_ops[4];
   struct drm_pvr_job job_args = {
      .type = DRM_PVR_JOB_TYPE_COMPUTE,
      .context_handle = drm_ctx->handle,
      .cmd_stream = (__u64)&submit_info->fw_stream[0],
      .cmd_stream_len = submit_info->fw_stream_len,
      /* bo_handles is unused and zeroed. */
      /* num_bo_handles is unused and zeroed. */
      .flags = pvr_winsys_compute_flags_to_drm(&submit_info->flags),
      .sync_ops = DRM_PVR_OBJ_ARRAY(0, sync_ops),
   };

   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = DRM_PVR_OBJ_ARRAY(1, &job_args),
   };

   /* Allocate the job's signal point while holding the timeline lock, so
    * that the kernel-side chain-node insertion (which happens inside the
    * submit ioctl below) stays in point-allocation order across queues.
    */
   simple_mtx_lock(&drm_ws->timeline_lock);
   /* If the submit below fails the point is simply never recorded or waited
    * on: a hole in the timeline, which the chain tolerates.
    */
   submit_info->signal_point = pvr_drm_next_job_point(ctx->ws, 1);

   if (submit_info->wait_point) {
      /* Chain onto the previous compute job of this stage kernel-side. */
      sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
         .handle = pvr_drm_job_timeline_syncobj(ctx->ws),
         .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                  DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
         .value = submit_info->wait_point,
      };
   }

   if (submit_info->wait) {
      struct vk_sync *sync = submit_info->wait;
      struct vk_drm_syncobj *sobj = vk_sync_as_drm_syncobj(sync);

      sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
         .handle = sobj->syncobj,
         .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                  DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
         .value = 0,
      };
   }

   if (submit_info->barrier_point) {
      sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
         .handle = drm_ws->event_timeline.syncobj,
         .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                  DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
         .value = submit_info->barrier_point,
      };
   }

   /* Every compute job signals the job timeline on completion. */
   sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
      .handle = pvr_drm_job_timeline_syncobj(ctx->ws),
      .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
               DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
      .value = submit_info->signal_point,
   };

   /* Returns VK_ERROR_OUT_OF_DEVICE_MEMORY to match pvrsrv. */
   {
      VkResult result =
         pvr_ioctlf(drm_ws->base.render_fd,
                    DRM_IOCTL_PVR_SUBMIT_JOBS,
                    &args,
                    VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "Failed to submit compute job");

      simple_mtx_unlock(&drm_ws->timeline_lock);
      return result;
   }
}

#define PVR_KICK_MAX_WAITS 8U
#define PVR_KICK_SYNC_OPS (PVR_KICK_MAX_WAITS + 3U)

/*
 * Submits a minimal no-op compute job whose kernel-side sync-ops wait on
 * |waits| and signal |signal_sync| plus the job timeline, replacing the
 * CPU-issued syncobj transfer chains null_job_submit() performs.
 *
 * The command stream is caller-prebuilt (see
 * pvr_arch_kick_stream_init()): a CDM job with a terminate-only control
 * stream runs no tasks but still occupies the compute queue, so its
 * finished fence orders after every job it waits on.
 *
 * Called with |chain_wait_point| to chain onto the previous kick of the
 * same queue, keeping same-queue kicks ordered. Cross-queue ordering is
 * deliberately NOT chained: kicks wait only their caller-supplied
 * dependencies, mirroring how real jobs chain per queue.
 */
VkResult pvr_drm_winsys_kick_submit(
   const struct pvr_winsys_compute_ctx *ctx,
   const uint8_t *fw_stream,
   uint32_t fw_stream_len,
   uint64_t chain_wait_point,
   const struct vk_sync_wait *waits,
   uint32_t wait_count,
   struct vk_sync_signal *signal_sync,
   uint64_t *signal_point_out,
   uint64_t *event_point_out)
{
   const struct pvr_drm_winsys_compute_ctx *drm_ctx =
      to_pvr_drm_winsys_compute_ctx(ctx);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ctx->ws);

   struct drm_pvr_sync_op sync_ops[PVR_KICK_SYNC_OPS];
   struct drm_pvr_job job_args = {
      .type = DRM_PVR_JOB_TYPE_COMPUTE,
      .context_handle = drm_ctx->handle,
      .cmd_stream = (__u64)fw_stream,
      .cmd_stream_len = fw_stream_len,
      .flags = 0U,
      .sync_ops = DRM_PVR_OBJ_ARRAY(0, sync_ops),
   };

   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = DRM_PVR_OBJ_ARRAY(1, &job_args),
   };

   uint32_t job_timeline = pvr_drm_job_timeline_syncobj(ctx->ws);
   uint64_t signal_point;
   VkResult result;

   /* Zero-wait fast path: with no dependencies and no chain point, signal
    * the destination syncobj from the CPU exactly as null_job_submit does
    * — host-visible event set must not pay a GPU dispatch.
    * signal_point_out is left untouched: no timeline point is consumed
    * and the caller's kick chain must not be rewound.
    */
   bool any_wait = chain_wait_point != 0U;
   for (uint32_t i = 0U; i < wait_count && !any_wait; i++)
      any_wait = waits[i].sync != NULL;

   /* Barrier kicks always carry waits (the barrier fn early-returns on an
    * empty source set before reaching here); if that ever changes, fail
    * loudly instead of silently dropping the barrier.
    */
   if (!any_wait && event_point_out) {
      assert(!"barrier kick with no waits");
      return vk_errorf(NULL,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Barrier kick with no waits");
   }

   if (!any_wait) {
      if (signal_sync && signal_sync->sync) {
         uint32_t dst_handle =
            vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj;
         int ret;

         simple_mtx_lock(&drm_ws->timeline_lock);
         if (signal_sync->sync->flags & VK_SYNC_IS_TIMELINE) {
            ret = drmSyncobjTimelineSignal(drm_ws->base.render_fd,
                                           &dst_handle,
                                           &signal_sync->signal_value,
                                           1);
         } else {
            assert(signal_sync->signal_value == 0U);
            ret = drmSyncobjSignal(drm_ws->base.render_fd, &dst_handle, 1);
         }
         simple_mtx_unlock(&drm_ws->timeline_lock);

         if (ret) {
            return vk_errorf(NULL,
                             VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Failed to CPU-signal syncobj. Errno: %d - %s.",
                             errno,
                             strerror(errno));
         }
      }

      return VK_SUCCESS;
   }

   /* Sync-op budget: chain(1) + waits + job-timeline signal(1) + dst
    * signal(0/1) + event signal(0/1). A dst signal and an event signal
    * never co-occur (barrier kicks pass no dst syncobj; signal/event
    * kicks pass no event point), so the worst case is
    * 1 + PVR_KICK_MAX_WAITS + 1 + 1 = PVR_KICK_SYNC_OPS.
    */
   assert(!(signal_sync && signal_sync->sync && event_point_out));
   if (wait_count > PVR_KICK_MAX_WAITS)
      return vk_errorf(NULL,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Too many waits (%u) for a kick job (max %u)",
                       wait_count,
                       PVR_KICK_MAX_WAITS);

   /* Allocate the signal point and submit under the timeline lock, so
    * kernel-side chain-node insertion stays in point-allocation order
    * across queues (same invariant as every other job submit).
    */
   simple_mtx_lock(&drm_ws->timeline_lock);

   signal_point = pvr_drm_next_job_point(ctx->ws, 1);
   if (event_point_out)
      *event_point_out = 0U;

   if (chain_wait_point) {
      /* Order after the previous kick of this queue. */
      sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
         .handle = job_timeline,
         .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                  DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
         .value = chain_wait_point,
      };
   }

   for (uint32_t i = 0U; i < wait_count; i++) {
      if (!waits[i].sync)
         continue;

      if (waits[i].sync->flags & VK_SYNC_IS_TIMELINE) {
         sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
            .handle = vk_sync_as_drm_syncobj(waits[i].sync)->syncobj,
            .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                     DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
            .value = waits[i].wait_value,
         };
      } else {
         assert(waits[i].wait_value == 0U);
         sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
            .handle = vk_sync_as_drm_syncobj(waits[i].sync)->syncobj,
            .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                     DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
            .value = 0U,
         };
      }
   }

   /* The kick signals the job timeline so later kicks chain onto it. */
   sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
      .handle = job_timeline,
      .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
               DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
      .value = signal_point,
   };

   if (signal_sync && signal_sync->sync) {
      struct vk_drm_syncobj *dst = vk_sync_as_drm_syncobj(signal_sync->sync);

      if (signal_sync->sync->flags & VK_SYNC_IS_TIMELINE) {
         sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
            .handle = dst->syncobj,
            .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
                     DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
            .value = signal_sync->signal_value,
         };
      } else {
         assert(signal_sync->signal_value == 0U);
         sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
            .handle = dst->syncobj,
            .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
                     DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
            .value = 0U,
         };
      }
   }

   if (event_point_out) {
      /* Barrier seeding: signal a fresh point on the event timeline so
       * the gated stages' jobs can wait it kernel-side. The chain node
       * is inserted inside this submit ioctl, under the same lock that
       * allocated the point — same invariant as the job timeline.
       */
      /* Same convention as pvr_drm_next_job_point() and the null-job
       * barrier seeding: point 0 is the timeline's "no fence" state, so
       * the first allocated point is 1.
       */
      uint64_t ep = p_atomic_add_return(&drm_ws->event_timeline.next_point,
                                        1U);

      sync_ops[job_args.sync_ops.count++] = (struct drm_pvr_sync_op){
         .handle = drm_ws->event_timeline.syncobj,
         .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
                  DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
         .value = ep,
      };
      *event_point_out = ep;
   }

   result = pvr_ioctlf(drm_ws->base.render_fd,
                       DRM_IOCTL_PVR_SUBMIT_JOBS,
                       &args,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to submit kick job");

   if (result != VK_SUCCESS) {
      /* A failed submit leaves its allocated point un-signalled, and the
       * NEXT kick's chain WAIT op would target that hole and fail in turn,
       * cascading into every later signal-bearing submit. CPU-signal the
       * hole so the timeline chain stays walkable; the failed submit's
       * intended signal still has to be delivered by the caller's fallback.
       */
      uint64_t hole = signal_point;
      uint32_t handle = job_timeline;
      int hole_ret =
         drmSyncobjTimelineSignal(drm_ws->base.render_fd, &handle, &hole, 1);

      if (hole_ret) {
         mesa_logw("Failed to CPU-signal a failed kick's timeline point "
                   "(%lu): later kicks may see a timeline hole",
                   (unsigned long)hole);
      }

      if (event_point_out && *event_point_out) {
         handle = drm_ws->event_timeline.syncobj;
         hole = *event_point_out;
         hole_ret = drmSyncobjTimelineSignal(drm_ws->base.render_fd,
                                             &handle,
                                             &hole,
                                             1);
         if (hole_ret) {
            mesa_logw("Failed to CPU-signal a failed kick's event-timeline "
                      "point (%lu): barrier waits may see a hole",
                      (unsigned long)hole);
         }
         *event_point_out = 0U;
      }
   } else if (signal_point_out) {
      *signal_point_out = signal_point;
   }

   simple_mtx_unlock(&drm_ws->timeline_lock);

   return result;
}
