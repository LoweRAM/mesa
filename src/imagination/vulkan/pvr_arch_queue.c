/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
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

/**
 * This file implements VkQueue, VkFence, and VkSemaphore
 */

#include "pvr_queue.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_job_compute.h"
#include "pvr_job_context.h"
#include "pvr_job_render.h"
#include "pvr_job_transfer.h"
#include "pvr_limits.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"

#include "util/macros.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_fence.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"
#include "vk_util.h"

static inline enum pvr_winsys_ctx_priority
pvr_winsys_from_vk_queue_priority(const VkQueueGlobalPriority priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      return PVR_WINSYS_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
      return PVR_WINSYS_CTX_PRIORITY_MEDIUM;
   default:
      UNREACHABLE("Invalid queue global priority.");
   }
}

/* In kick mode the stage's merged dependency is a job-timeline point, not a
 * binary syncobj: the job-submit paths fold it into their timeline wait via
 * MAX2, and the binary wait slot stays empty.
 */
static inline struct vk_sync *
pvr_queue_stage_wait_sync(const struct pvr_queue *queue, enum pvr_job_type type)
{
   if (pvr_queue_use_kick(queue) && queue->next_job_wait_point[type])
      return NULL;
   return queue->next_job_wait_sync[type];
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit);

/* Allocates a 4-byte BO holding a single CDMCTRL_STREAM_TERMINATE dword:
 * the control stream a kick job's CDM_CTRL_STREAM_BASE points at. The job
 * runs no tasks, making it a GPU-ordered fence carrier.
 */
static VkResult pvr_queue_kick_setup(struct pvr_device *device,
                                     struct pvr_queue *queue)
{
   VkResult result;

   if (!device->ws->has_job_timelines ||
       !device->ws->ops->kick_submit)
      return VK_SUCCESS;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         4U, /* one CDMCTRL_STREAM_TERMINATE dword */
                         8U,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &queue->kick_ctrl_stream_bo);
   if (result != VK_SUCCESS)
      return result;

   /* CPU_MAPPED leaves the BO mapped at alloc time. */
   uint32_t *ctrl_stream = queue->kick_ctrl_stream_bo->bo->map;

   pvr_csb_pack (ctrl_stream, CDMCTRL_STREAM_TERMINATE, terminate) {}

   /* The kick stream is built lazily on first kick: the device's border
    * colour table is created after queues during device init.
    */
   queue->kick_stream_ready = false;

   return VK_SUCCESS;
}

static void pvr_queue_kick_teardown(struct pvr_device *device,
                                    struct pvr_queue *queue)
{
   if (queue->kick_ctrl_stream_bo) {
      pvr_bo_free(device, queue->kick_ctrl_stream_bo);
      queue->kick_ctrl_stream_bo = NULL;
   }
}

/* Whether signal/merge/event materialization should go through kick jobs
 * (1 ioctl, kernel-side sync-ops) instead of the CPU-issued syncobj
 * transfer chains of null_job_submit(). PVR_NO_KICK=1 forces the legacy
 * path for A/B and debugging.
 */
bool pvr_queue_use_kick(const struct pvr_queue *queue)
{
   /* Benign-race-free one-time env read. */
   static atomic_int force_no_kick = -1;

   int v = atomic_load_explicit(&force_no_kick, memory_order_relaxed);
   if (v < 0) {
      v = getenv("PVR_NO_KICK") ? 1 : 0;
      atomic_store_explicit(&force_no_kick, v, memory_order_relaxed);
   }

   return !v && queue->device->ws->has_job_timelines &&
          queue->device->ws->ops->kick_submit != NULL;
}

static VkResult pvr_queue_init(struct pvr_device *device,
                               struct pvr_queue *queue,
                               const VkDeviceQueueCreateInfo *pCreateInfo,
                               uint32_t index_in_family)
{
   struct pvr_transfer_ctx *transfer_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_render_ctx *gfx_ctx;
   VkResult result;

   const VkDeviceQueueGlobalPriorityCreateInfo *gp =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);

   const VkQueueGlobalPriority global_priority =
      gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   if (global_priority == VK_QUEUE_GLOBAL_PRIORITY_REALTIME ||
       global_priority == VK_QUEUE_GLOBAL_PRIORITY_HIGH) {
      return VK_ERROR_NOT_PERMITTED;
   }

   *queue = (struct pvr_queue){ 0 };

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_arch_transfer_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &transfer_ctx);
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_transfer_ctx_destroy;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &query_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;

   result = pvr_arch_render_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &gfx_ctx);
   if (result != VK_SUCCESS)
      goto err_query_ctx_destroy;

   queue->device = device;
   queue->gfx_ctx = gfx_ctx;
   queue->compute_ctx = compute_ctx;
   queue->query_ctx = query_ctx;
   queue->transfer_ctx = transfer_ctx;

   queue->vk.driver_submit = pvr_driver_queue_submit;

   result = pvr_queue_kick_setup(device, queue);
   if (result != VK_SUCCESS)
      goto err_gfx_ctx_destroy;

   return VK_SUCCESS;

err_gfx_ctx_destroy:
   pvr_arch_render_ctx_destroy(gfx_ctx);

err_query_ctx_destroy:
   pvr_arch_compute_ctx_destroy(query_ctx);

err_compute_ctx_destroy:
   pvr_arch_compute_ctx_destroy(compute_ctx);

err_transfer_ctx_destroy:
   pvr_arch_transfer_ctx_destroy(transfer_ctx);

err_vk_queue_finish:
   vk_queue_finish(&queue->vk);

   return result;
}

VkResult pvr_arch_queues_create(struct pvr_device *device,
                                const VkDeviceCreateInfo *pCreateInfo)
{
   VkResult result;

   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for creating queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return VK_SUCCESS;
   }

   /* Check requested queue families and queues. Only a single queue
    * family and queue is supported; fail device creation gracefully
    * instead of asserting when an application asks for more.
    */
   if (pCreateInfo->queueCreateInfoCount != 1 ||
       pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex != 0 ||
       pCreateInfo->pQueueCreateInfos[0].queueCount > PVR_MAX_QUEUES) {
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   const VkDeviceQueueCreateInfo *queue_create =
      &pCreateInfo->pQueueCreateInfos[0];

   device->queues = vk_alloc(&device->vk.alloc,
                             queue_create->queueCount * sizeof(*device->queues),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->queue_count = 0;

   for (uint32_t i = 0; i < queue_create->queueCount; i++) {
      result = pvr_queue_init(device, &device->queues[i], queue_create, i);
      if (result != VK_SUCCESS)
         goto err_queues_finish;

      device->queue_count++;
   }

   return VK_SUCCESS;

err_queues_finish:
   pvr_arch_queues_destroy(device);
   return result;
}

static void pvr_queue_finish(struct pvr_queue *queue)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(queue->next_job_wait_sync); i++) {
      if (queue->next_job_wait_sync[i] &&
          queue->next_job_wait_sync[i] != queue->device->ws->job_wait_sync)
         vk_sync_destroy(&queue->device->vk, queue->next_job_wait_sync[i]);
   }

   pvr_queue_kick_teardown(queue->device, queue);

   pvr_arch_render_ctx_destroy(queue->gfx_ctx);
   pvr_arch_compute_ctx_destroy(queue->query_ctx);
   pvr_arch_compute_ctx_destroy(queue->compute_ctx);
   pvr_arch_transfer_ctx_destroy(queue->transfer_ctx);

   vk_queue_finish(&queue->vk);
}

static void pvr_consume_job_wait_sync(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      enum pvr_job_type job_type)
{
   if (queue->next_job_wait_sync[job_type]) {
      /* The persistent job-timeline wrapper is owned by the winsys, not
       * by the pending wait slot.
       */
      if (queue->next_job_wait_sync[job_type] !=
          queue->device->ws->job_wait_sync)
         vk_sync_destroy(&device->vk, queue->next_job_wait_sync[job_type]);
      queue->next_job_wait_sync[job_type] = NULL;
      queue->next_job_wait_point[job_type] = 0;
   }
}

void pvr_arch_queues_destroy(struct pvr_device *device)
{
   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for destroying queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return;
   }

   for (uint32_t q_idx = 0; q_idx < device->queue_count; q_idx++)
      pvr_queue_finish(&device->queues[q_idx]);

   vk_free(&device->vk.alloc, device->queues);
}

static VkResult
pvr_process_graphics_cmd_for_view(struct pvr_device *device,
                                  struct pvr_queue *queue,
                                  struct pvr_cmd_buffer *cmd_buffer,
                                  struct pvr_sub_cmd_gfx *sub_cmd,
                                  uint32_t view_index)
{
   pvr_dev_addr_t original_ctrl_stream_addr = { 0 };
   struct pvr_render_job *job = &sub_cmd->job;
   VkResult result;

   job->ds.addr = PVR_DEV_ADDR_OFFSET(job->ds.addr, job->ds.layer_size *
      (view_index + job->ds.base_array_layer));
   job->view_state.view_index = view_index;

   /* FIXME: DoShadowLoadOrStore() */

   /* Perform two render submits when using multiple framebuffer layers. The
    * first submit contains just geometry, while the second only terminates
    * (and triggers the fragment render if originally specified). This is needed
    * because the render target cache gets cleared on terminating submits, which
    * could result in missing primitives.
    */
   if (pvr_sub_cmd_gfx_requires_split_submit(sub_cmd)) {
      /* If fragment work shouldn't be run there's no need for a split,
       * and if geometry_terminate is false this kick can't have a fragment
       * stage without another terminating geometry kick.
       */
      assert(job->geometry_terminate && job->run_frag);

      /* First submit must not touch fragment work. */
      job->geometry_terminate = false;
      job->run_frag = false;

      result =
         pvr_arch_render_job_submit(queue->gfx_ctx,
                                    &sub_cmd->job,
                                    pvr_queue_stage_wait_sync(queue, PVR_JOB_TYPE_GEOM),
                                    NULL,
                                    queue);

      job->geometry_terminate = true;
      job->run_frag = true;

      if (result != VK_SUCCESS)
         return result;

      pvr_consume_job_wait_sync(device, queue, PVR_JOB_TYPE_GEOM);

      original_ctrl_stream_addr = job->ctrl_stream_addr;

      /* Second submit contains only a trivial control stream to terminate the
       * geometry work.
       */
      assert(sub_cmd->terminate_ctrl_stream);
      job->ctrl_stream_addr = sub_cmd->terminate_ctrl_stream->vma->dev_addr;
   } else if (sub_cmd->view_index_wanted) {
      original_ctrl_stream_addr = job->ctrl_stream_addr;
      job->ctrl_stream_addr.addr =
         sub_cmd->multiview_ctrl_stream->vma->dev_addr.addr +
         (view_index * PVR_DW_TO_BYTES(sub_cmd->multiview_ctrl_stream_stride));
   }

   result =
      pvr_arch_render_job_submit(queue->gfx_ctx,
                                 &sub_cmd->job,
                                 pvr_queue_stage_wait_sync(queue, PVR_JOB_TYPE_GEOM),
                                 job->run_frag
                                    ? pvr_queue_stage_wait_sync(queue, PVR_JOB_TYPE_FRAG)
                                    : NULL,
                                 queue);

   if (original_ctrl_stream_addr.addr > 0)
      job->ctrl_stream_addr = original_ctrl_stream_addr;

   if (result != VK_SUCCESS)
      return result;

   pvr_consume_job_wait_sync(device, queue, PVR_JOB_TYPE_GEOM);
   if (job->run_frag)
      pvr_consume_job_wait_sync(device, queue, PVR_JOB_TYPE_FRAG);

   /* FIXME: DoShadowLoadOrStore() */

   return VK_SUCCESS;
}

static VkResult pvr_process_graphics_cmd(struct pvr_device *device,
                                         struct pvr_queue *queue,
                                         struct pvr_cmd_buffer *cmd_buffer,
                                         struct pvr_sub_cmd_gfx *sub_cmd)
{
   const pvr_dev_addr_t ds_addr = sub_cmd->job.ds.addr;

   u_foreach_bit (view_idx, sub_cmd->view_mask) {
      VkResult result;

      result = pvr_process_graphics_cmd_for_view(device,
                                                 queue,
                                                 cmd_buffer,
                                                 sub_cmd,
                                                 view_idx);
      sub_cmd->job.ds.addr = ds_addr;

      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_compute_cmd(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        struct pvr_sub_cmd_compute *sub_cmd)
{
   VkResult result;

   result = pvr_arch_compute_job_submit(
      queue->compute_ctx,
      sub_cmd,
      pvr_queue_stage_wait_sync(queue, PVR_JOB_TYPE_COMPUTE),
      queue,
      PVR_JOB_TYPE_COMPUTE);
   if (result != VK_SUCCESS)
      return result;

   pvr_consume_job_wait_sync(device, queue, PVR_JOB_TYPE_COMPUTE);

   return VK_SUCCESS;
}

static VkResult pvr_process_transfer_cmds(struct pvr_device *device,
                                          struct pvr_queue *queue,
                                          struct pvr_sub_cmd_transfer *sub_cmd)
{
   VkResult result;

   result = pvr_arch_transfer_job_submit(
      queue->transfer_ctx,
      sub_cmd,
      pvr_queue_stage_wait_sync(queue, PVR_JOB_TYPE_TRANSFER),
      queue);
   if (result != VK_SUCCESS)
      return result;

   pvr_consume_job_wait_sync(device, queue, PVR_JOB_TYPE_TRANSFER);

   return VK_SUCCESS;
}

static VkResult pvr_process_query_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_compute *sub_cmd)
{
   VkResult result;

   /* TODO: Currently we add barrier event sub commands to handle the sync
    * necessary for the different query types. Would we get any speed
    * up in processing the queue by doing that sync here without using event sub
    * commands?
    */

   result = pvr_arch_compute_job_submit(
      queue->query_ctx,
      sub_cmd,
      pvr_queue_stage_wait_sync(queue, PVR_JOB_TYPE_QUERY),
      queue,
      PVR_JOB_TYPE_QUERY);
   if (result != VK_SUCCESS)
      return result;

   pvr_consume_job_wait_sync(device, queue, PVR_JOB_TYPE_QUERY);

   return VK_SUCCESS;
}

static VkResult
pvr_process_event_cmd_barrier(struct pvr_device *device,
                              struct pvr_queue *queue,
                              struct pvr_sub_cmd_event_barrier *sub_cmd)
{
   const uint32_t src_mask = sub_cmd->wait_for_stage_mask;
   const uint32_t dst_mask = sub_cmd->wait_at_stage_mask;
      /* The persistent timeline wrappers are per-winsys (DRM syncobj handles
    * are fd-scoped): always use the logical device's winsys, whose fd the
    * submit ioctls below run on - not the physical device's instance.
    */
   struct pvr_winsys *ws = device->ws;
   /* Worst case: one wait per src stage plus each stage's pending wait sync
    * and the job-timeline/event-timeline merge entries; the barrier path can
    * also append a wait per dst stage (QUERY allowed), so leave headroom.
    */
   struct vk_sync_wait wait_syncs[PVR_JOB_TYPE_MAX * 2 + 1];
   uint32_t src_wait_count = 0;
   uint64_t max_job_point = 0;
   uint64_t max_barrier_point = 0;
   VkResult result;

   assert(!(src_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));
   assert(!(dst_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));

   /* Collect source-stage work that must finish before dst_mask stages run:
    * the highest job-timeline point among src stages, any pending barrier
    * point on a src stage, and any unconsumed queue-wait sync on a src stage.
    */
   u_foreach_bit (stage, src_mask) {
      if (queue->last_job_signal_point[stage] > max_job_point)
         max_job_point = queue->last_job_signal_point[stage];

      if (queue->next_job_barrier_point[stage] > max_barrier_point)
         max_barrier_point = queue->next_job_barrier_point[stage];

      if (queue->next_job_wait_sync[stage]) {
         /* Carry the stage's pending point: with the kick path this is a
          * job-timeline wait at a specific point, not a binary syncobj.
          */
         wait_syncs[src_wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[stage],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = queue->next_job_wait_point[stage],
         };
      }
   }

   if (max_job_point) {
      wait_syncs[src_wait_count++] = (struct vk_sync_wait){
         .sync = ws->job_wait_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = max_job_point,
      };
   }

   /* Nothing in flight on any source stage, so no barrier is needed. */
   if (src_wait_count == 0 && max_barrier_point == 0)
      return VK_SUCCESS;

   /* Kick path: ONE kick waits the union of the source dependencies and
    * the highest pending barrier point (chain semantics make a wait on
    * the max point cover every lower point on the event timeline), and
    * signals a single fresh event-timeline point shared by ALL
    * destination stages — a stage's barrier marker only needs to order
    * after the same source set, so the stages can share it. That is one
    * ioctl per barrier instead of N dst null jobs with M transfers each.
    */
   /* Barrier whose source stages have no work in flight (no job deps,
    * no pending waits) but dst stages carry pending barrier points: the
    * new marker just re-stamps the highest existing point — the legacy
    * path reused it with zero ioctls, so keep that fast path.
    */
   if (src_wait_count == 0 && max_barrier_point == 0 && dst_mask) {
      uint64_t reuse_point = 0;

      u_foreach_bit (stage, dst_mask)
         reuse_point = MAX2(reuse_point, queue->next_job_barrier_point[stage]);

      if (reuse_point) {
         u_foreach_bit (stage, dst_mask)
            queue->next_job_barrier_point[stage] = reuse_point;

         return VK_SUCCESS;
      }
   }

   if (pvr_queue_use_kick(queue)) {
      uint64_t prev_barrier_max = max_barrier_point;
      uint64_t event_point = 0;
      bool appended_prev = false;

      u_foreach_bit (stage, dst_mask) {
         prev_barrier_max =
            MAX2(prev_barrier_max, queue->next_job_barrier_point[stage]);
      }

      if (prev_barrier_max) {
         wait_syncs[src_wait_count++] = (struct vk_sync_wait){
            .sync = ws->event_wait_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = prev_barrier_max,
         };
         appended_prev = true;
      }

      result = pvr_arch_kick_submit(queue,
                                    wait_syncs,
                                    src_wait_count,
                                    NULL, /* no dst syncobj */
                                    NULL, /* don't advance the chain */
                                    &event_point);
      if (result == VK_SUCCESS) {
         u_foreach_bit (stage, dst_mask)
            queue->next_job_barrier_point[stage] = event_point;

         return VK_SUCCESS;
      }

      /* Fall back to the legacy per-dst transfer path below; unwind the
       * extra entry so the fallback sees exactly the source waits.
       */
      if (appended_prev)
         src_wait_count--;
   }

   u_foreach_bit (stage, dst_mask) {
      uint32_t wait_count = src_wait_count;
      uint64_t barrier_point =
         MAX2(max_barrier_point, queue->next_job_barrier_point[stage]);
      struct vk_sync_signal signal = {
         .sync = NULL,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      };

      if (barrier_point) {
         wait_syncs[wait_count++] = (struct vk_sync_wait){
            .sync = ws->event_wait_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = barrier_point,
         };
      }

      result = device->ws->ops->null_job_submit(device->ws,
                                                wait_syncs,
                                                wait_count,
                                                &signal);
      if (result != VK_SUCCESS)
         return result;

      queue->next_job_barrier_point[stage] = signal.signal_value;
   }

   return VK_SUCCESS;
}

static VkResult
pvr_process_event_cmd_set_or_reset(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   struct pvr_sub_cmd_event_set_reset *sub_cmd,
                                   const enum pvr_event_state new_event_state)
{
   /* Not PVR_JOB_TYPE_MAX since that also includes
    * PVR_JOB_TYPE_QUERY so no stage in the src mask.
    */
      /* The persistent timeline wrappers are per-winsys (DRM syncobj handles
    * are fd-scoped): always use the logical device's winsys, whose fd the
    * submit ioctls below run on - not the physical device's instance.
    */
   struct pvr_winsys *ws = device->ws;
   struct vk_sync_wait waits[PVR_NUM_SYNC_PIPELINE_STAGES + 2];
   struct vk_sync_signal signal;
   struct vk_sync *signal_sync;
   uint64_t max_job_point = 0;
   uint64_t max_barrier_point = 0;

   uint32_t wait_count = 0;
   VkResult result;

   assert(!(sub_cmd->wait_for_stage_mask & ~PVR_PIPELINE_STAGE_ALL_BITS));

   u_foreach_bit (stage, sub_cmd->wait_for_stage_mask) {
      /* Wait on everything that orders work in this stage: its latest job,
       * any pending barrier on it, and any unconsumed queue-wait sync.
       */
      if (queue->last_job_signal_point[stage] > max_job_point)
         max_job_point = queue->last_job_signal_point[stage];

      if (queue->next_job_barrier_point[stage] > max_barrier_point)
         max_barrier_point = queue->next_job_barrier_point[stage];

      if (queue->next_job_wait_sync[stage]) {
         /* Carry the stage's pending point (see the barrier collector). */
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[stage],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = queue->next_job_wait_point[stage],
         };
      }
   }

   if (max_job_point) {
      waits[wait_count++] = (struct vk_sync_wait){
         .sync = ws->job_wait_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = max_job_point,
      };
   }

   if (max_barrier_point) {
      waits[wait_count++] = (struct vk_sync_wait){
         .sync = ws->event_wait_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = max_barrier_point,
      };
   }

   result = vk_sync_create(&device->vk,
                           &device->ws->syncobj_type,
                           0U,
                           0UL,
                           &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   signal = (struct vk_sync_signal){
      .sync = signal_sync,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   if (pvr_queue_use_kick(queue)) {
      result = pvr_arch_kick_submit(queue, waits, wait_count, &signal, NULL, NULL);
      if (result != VK_SUCCESS) {
         /* Fall back to the transfer path on kick failure. */
         result = device->ws->ops->null_job_submit(device->ws,
                                                   waits,
                                                   wait_count,
                                                   &signal);
      }
   } else {
      result = device->ws->ops->null_job_submit(device->ws,
                                                waits,
                                                wait_count,
                                                &signal);
   }
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, signal_sync);
      return result;
   }

   if (sub_cmd->event->sync)
      vk_sync_destroy(&device->vk, sub_cmd->event->sync);

   sub_cmd->event->sync = signal_sync;
   sub_cmd->event->state = new_event_state;

   return VK_SUCCESS;
}

static inline VkResult
pvr_process_event_cmd_set(struct pvr_device *device,
                          struct pvr_queue *queue,
                          struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_SET_BY_DEVICE);
}

static inline VkResult
pvr_process_event_cmd_reset(struct pvr_device *device,
                            struct pvr_queue *queue,
                            struct pvr_sub_cmd_event_set_reset *sub_cmd)
{
   return pvr_process_event_cmd_set_or_reset(device,
                                             queue,
                                             sub_cmd,
                                             PVR_EVENT_STATE_RESET_BY_DEVICE);
}

/**
 * \brief Process an event sub command of wait type.
 *
 * This sets up barrier syncobjs to create a dependency from the event syncobjs
 * onto the next job submissions.
 *
 * The barriers are setup by taking into consideration each event's dst stage
 * mask so this is in line with vkCmdWaitEvents2().
 *
 * \param[in] device                       Device to create the syncobjs on.
 * \param[in] sub_cmd                      Sub command to process.
 * \param[in,out] barriers                 Current barriers as input. Barriers
 *                                         for the next jobs as output.
 * \parma[in,out] per_cmd_buffer_syncobjs  Completion syncobjs for the command
 *                                         buffer being processed.
 */
static VkResult
pvr_process_event_cmd_wait(struct pvr_device *device,
                           struct pvr_queue *queue,
                           struct pvr_sub_cmd_event_wait *sub_cmd)
{
      /* The persistent timeline wrappers are per-winsys (DRM syncobj handles
    * are fd-scoped): always use the logical device's winsys, whose fd the
    * submit ioctls below run on - not the physical device's instance.
    */
   struct pvr_winsys *ws = device->ws;
   uint32_t dst_mask = 0;
   VkResult result;

   STACK_ARRAY(struct vk_sync_wait, waits, sub_cmd->count + 1);
   if (!waits)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < sub_cmd->count; i++)
      dst_mask |= sub_cmd->wait_at_stage_masks[i];

   u_foreach_bit (stage, dst_mask) {
      struct vk_sync_signal signal = {
         .sync = NULL,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      };
      uint32_t wait_count = 0;

      for (uint32_t i = 0; i < sub_cmd->count; i++) {
         if ((sub_cmd->wait_at_stage_masks[i] & BITFIELD_BIT(stage)) &&
             sub_cmd->events[i]->sync) {
            waits[wait_count++] = (struct vk_sync_wait){
               .sync = sub_cmd->events[i]->sync,
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = 0,
            };
         }
      }

      if (!wait_count)
         continue;

      if (queue->next_job_barrier_point[stage]) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = ws->event_wait_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = queue->next_job_barrier_point[stage],
         };
      }

      assert(wait_count <= (sub_cmd->count + 1));

      result = device->ws->ops->null_job_submit(device->ws,
                                                waits,
                                                wait_count,
                                                &signal);
      if (result != VK_SUCCESS)
         goto err_free_waits;

      /* The event wait must gate the next job of this stage: remember the
       * barrier point the null job recorded on the event timeline; the next
       * job submission of the stage WAITs on it kernel-side.
       */
      if (signal.signal_value)
         queue->next_job_barrier_point[stage] = signal.signal_value;
   }

   STACK_ARRAY_FINISH(waits);

   return VK_SUCCESS;

err_free_waits:
   STACK_ARRAY_FINISH(waits);

   return result;
}

static VkResult pvr_process_event_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_event *sub_cmd)
{
   switch (sub_cmd->type) {
   case PVR_EVENT_TYPE_SET:
      return pvr_process_event_cmd_set(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_RESET:
      return pvr_process_event_cmd_reset(device, queue, &sub_cmd->set_reset);
   case PVR_EVENT_TYPE_WAIT:
      return pvr_process_event_cmd_wait(device, queue, &sub_cmd->wait);
   case PVR_EVENT_TYPE_BARRIER:
      return pvr_process_event_cmd_barrier(device, queue, &sub_cmd->barrier);
   default:
      UNREACHABLE("Invalid event sub-command type.");
   };
}

struct pvr_suspended_data {
   struct pvr_rt_dataset **rts;
   bool frag_uses_atomic_ops;
   bool disable_compute_overlap;
   bool get_vis_results;
   const struct pvr_query_pool *query_pool;
};

static VkResult pvr_process_cmd_buffer(struct pvr_device *device,
                                       struct pvr_queue *queue,
                                       struct pvr_cmd_buffer *cmd_buffer,
                                       struct pvr_suspended_data *suspended_data)
{
   VkResult result;

   list_for_each_entry_safe (struct pvr_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      switch (sub_cmd->type) {
      case PVR_SUB_CMD_TYPE_GRAPHICS: {
         /* If the fragment job utilizes queries, for data integrity
          * it needs to wait for the query to be processed.
          */
         if (sub_cmd->gfx.has_query) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_QUERY_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->gfx.wait_on_previous_transfer) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->is_resume) {
            sub_cmd->gfx.job.view_state.rt_datasets = suspended_data->rts;
            sub_cmd->gfx.job.frag_uses_atomic_ops |=
               suspended_data->frag_uses_atomic_ops;
            sub_cmd->gfx.job.disable_compute_overlap |=
               suspended_data->disable_compute_overlap;
            sub_cmd->gfx.job.get_vis_results |= suspended_data->get_vis_results;
            if (!sub_cmd->gfx.query_pool) {
               sub_cmd->gfx.query_pool = suspended_data->query_pool;
            } else if (suspended_data->query_pool &&
                       sub_cmd->gfx.query_pool != suspended_data->query_pool) {
               pvr_finishme(
                  "Emit a barrier between suspending and resuming jobs with different query pools");
            }
         }

         if (sub_cmd->is_suspend) {
            suspended_data->rts = sub_cmd->gfx.job.view_state.rt_datasets;
            suspended_data->frag_uses_atomic_ops =
               sub_cmd->gfx.job.frag_uses_atomic_ops;
            suspended_data->disable_compute_overlap =
               sub_cmd->gfx.job.disable_compute_overlap;
            suspended_data->get_vis_results = sub_cmd->gfx.job.get_vis_results;
            suspended_data->query_pool = sub_cmd->gfx.query_pool;
         } else {
            suspended_data->rts = NULL;
            suspended_data->frag_uses_atomic_ops = false;
            suspended_data->disable_compute_overlap = false;
            suspended_data->get_vis_results = false;
            suspended_data->query_pool = NULL;
         }

         assert(sub_cmd->gfx.job.view_state.rt_datasets);
         result =
            pvr_process_graphics_cmd(device, queue, cmd_buffer, &sub_cmd->gfx);
         break;
      }

      case PVR_SUB_CMD_TYPE_COMPUTE:
         result = pvr_process_compute_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_TRANSFER: {
         const bool serialize_with_frag = sub_cmd->transfer.serialize_with_frag;

         if (serialize_with_frag) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
            };

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
            if (result != VK_SUCCESS)
               break;
         }

         result = pvr_process_transfer_cmds(device, queue, &sub_cmd->transfer);

         if (serialize_with_frag) {
            struct pvr_sub_cmd_event_barrier barrier = {
               .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
               .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT,
            };

            if (result != VK_SUCCESS)
               break;

            result = pvr_process_event_cmd_barrier(device, queue, &barrier);
         }

         break;
      }

      case PVR_SUB_CMD_TYPE_QUERY:
         result = pvr_process_query_cmd(device, queue, &sub_cmd->compute);
         break;

      case PVR_SUB_CMD_TYPE_EVENT:
         result = pvr_process_event_cmd(device, queue, &sub_cmd->event);
         break;

      default:
         mesa_loge("Unsupported sub-command type %d", sub_cmd->type);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      if (result != VK_SUCCESS)
         return result;

      p_atomic_inc(&device->global_cmd_buffer_submit_count);
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_queue_signals(struct pvr_queue *queue,
                                          struct vk_sync_signal *signals,
                                          uint32_t signal_count)
{
   struct vk_sync_wait signal_waits[PVR_JOB_TYPE_MAX + 2];
   struct pvr_device *device = queue->device;
      /* The persistent timeline wrappers are per-winsys (DRM syncobj handles
    * are fd-scoped): always use the logical device's winsys, whose fd the
    * submit ioctls below run on - not the physical device's instance.
    */
   struct pvr_winsys *ws = device->ws;
   VkResult result;

   for (uint32_t signal_idx = 0; signal_idx < signal_count; signal_idx++) {
      struct vk_sync_signal *signal = &signals[signal_idx];
      /* Per spec, a queue-submit semaphore signal happens after ALL
       * commands of the submit, regardless of the advertised stage mask
       * (legacy masks like TOP_OF_PIPE map to nothing useful here). Track
       * the latest signal point of every stage rather than filtering by
       * stage, which missed data produced by stages absent from the mask
       * (e.g. indirect paths) and let later queues read still-running
       * jobs' results.
       */
      uint64_t max_job_point = 0;
      uint64_t max_barrier_point = 0;
      uint32_t wait_count = 0;

      for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
         if (queue->last_job_signal_point[i] > max_job_point)
            max_job_point = queue->last_job_signal_point[i];

         if (queue->next_job_barrier_point[i] > max_barrier_point)
            max_barrier_point = queue->next_job_barrier_point[i];

         if (queue->next_job_wait_sync[i]) {
            /* Carry the stage's pending point: in kick mode this is a
             * job-timeline wait at the merge point, not a binary syncobj.
             */
            signal_waits[wait_count++] = (struct vk_sync_wait){
               .sync = queue->next_job_wait_sync[i],
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = queue->next_job_wait_point[i],
            };
         }
      }

      if (max_job_point) {
         signal_waits[wait_count++] = (struct vk_sync_wait){
            .sync = ws->job_wait_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = max_job_point,
         };
      }

      if (max_barrier_point) {
         signal_waits[wait_count++] = (struct vk_sync_wait){
            .sync = ws->event_wait_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = max_barrier_point,
         };
      }

      if (pvr_queue_use_kick(queue)) {
         /* Signal kicks WAIT ON last_kick_point (the wrapper chains every
          * kick) but do not ADVANCE it — same for barrier kicks: each
          * such kick already waits the full stage set (max job point,
          * barrier points, pending merges), so it orders correctly
          * against all commands. Mutual ordering of separate signals is
          * unconstrained per Vulkan, and not advancing the chain avoids
          * coupling a semaphore signal's completion to an unrelated
          * merge kick of the same queue.
          */
         result = pvr_arch_kick_submit(queue,
                                       signal_waits,
                                       wait_count,
                                       signal,
                                       NULL, /* no chain tracking */
                                       NULL);
         if (result != VK_SUCCESS) {
            /* Fall back to the transfer path on kick failure (wait
             * overflow, ioctl error): null_job_submit has no wait bound.
             */
            result = device->ws->ops->null_job_submit(device->ws,
                                                      signal_waits,
                                                      wait_count,
                                                      signal);
            if (result != VK_SUCCESS)
               return result;
         }
      } else {
         result = device->ws->ops->null_job_submit(device->ws,
                                                   signal_waits,
                                                   wait_count,
                                                   signal);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_process_queue_waits(struct pvr_queue *queue,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count)
{
   struct pvr_device *device = queue->device;
   struct vk_sync_signal signal;
   VkResult result;

   /* Extra slot to merge an unconsumed wait sync from an earlier submission. */
   /* Extra slots: the kick arm may append a leftover owned entry and
    * the previous merge chain point on top of the caller's waits. */
   STACK_ARRAY(struct vk_sync_wait, stage_waits, wait_count + 2);
   if (!stage_waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      uint32_t stage_wait_count = 0;

      for (uint32_t wait_idx = 0; wait_idx < wait_count; wait_idx++) {
         const enum pvr_pipeline_stage_bits wait_stage_dst =
            pvr_stage_mask_dst(waits[wait_idx].stage_mask);

         /* An empty destination stage set (e.g. a legacy BOTTOM_OF_PIPE
          * semaphore wait) blocks nothing per stage, but all commands in
          * the submit must still wait for the semaphore, so treat it as
          * all stages.
          */
         if (!((wait_stage_dst ? wait_stage_dst
                               : (enum pvr_pipeline_stage_bits)PVR_PIPELINE_STAGE_ALL_BITS) &
               BITFIELD_BIT(i))) {
            continue;
         }

         stage_waits[stage_wait_count++] = (struct vk_sync_wait){
            .sync = waits[wait_idx].sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = waits[wait_idx].wait_value,
         };
      }

      if (!stage_wait_count)
         continue;

      /* Merge the stage's waits into ONE pending dependency the next job
       * of this stage waits on kernel-side. Any pending barrier point in
       * next_job_barrier_point[i] is preserved alongside it so earlier
       * cross-stage barriers are never lost.
       *
       * Kick path: one kick job waits the stage's waits and the previous
       * merge point (chained), signalling job_timeline@merge_point. No new
       * syncobj, no transfers.
       * Legacy path: transfer-merge into a fresh binary syncobj.
       */
      uint64_t prev_point = queue->next_job_wait_point[i];

      struct vk_sync *leftover = NULL;
      const bool use_kick = pvr_queue_use_kick(queue);

      if (use_kick) {
         uint64_t merge_point = 0;
         uint32_t kick_waits = 0;

         if (queue->next_job_wait_sync[i] &&
             queue->next_job_wait_sync[i] != queue->device->ws->job_wait_sync) {
            /* A leftover owned binary syncobj (from a legacy-fallback
             * merge on a previous submit) must be consumed: fold it into
             * the kick's waits and destroy it once the new merge point
             * replaces it. The shared job_wait_sync wrapper needs no
             * consumption (its point rides in prev_point below).
             */
            leftover = queue->next_job_wait_sync[i];
            stage_waits[stage_wait_count++] = (struct vk_sync_wait){
               .sync = leftover,
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = queue->next_job_wait_point[i],
            };
            kick_waits++;
         }

         if (prev_point) {
            /* Chain onto the previous merge kick of this stage. */
            stage_waits[stage_wait_count++] = (struct vk_sync_wait){
               .sync = queue->device->ws->job_wait_sync,
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = prev_point,
            };
            kick_waits++;
         }

         result = pvr_arch_kick_submit(queue,
                                       stage_waits,
                                       stage_wait_count,
                                       NULL, /* no dst syncobj */
                                       &merge_point,
                                       NULL);
         if (result == VK_SUCCESS) {
            if (leftover)
               vk_sync_destroy(&device->vk, leftover);
            /* The stage's next job waits job_timeline@merge_point. */
            queue->next_job_wait_sync[i] = device->ws->job_wait_sync;
            queue->next_job_wait_point[i] = merge_point;
            continue;
         }

         /* Kick failed (wait overflow, ioctl error): run the legacy
          * binary merge below, which handles arbitrarily many waits.
          * Drop the entries the kick arm appended above.
          */
         stage_wait_count -= kick_waits;
         leftover = NULL;
      }

      {
         struct vk_sync *signal_sync;

         if (queue->next_job_wait_sync[i]) {
            stage_waits[stage_wait_count++] = (struct vk_sync_wait){
               .sync = queue->next_job_wait_sync[i],
               .stage_mask = ~(VkPipelineStageFlags2)0,
               .wait_value = queue->next_job_wait_point[i],
            };
         }

         result = vk_sync_create(&device->vk,
                                 &device->ws->syncobj_type,
                                 0U,
                                 0UL,
                                 &signal_sync);
         if (result != VK_SUCCESS)
            goto err_free_waits;

         signal = (struct vk_sync_signal){
            .sync = signal_sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .signal_value = 0,
         };

         result = device->ws->ops->null_job_submit(device->ws,
                                                   stage_waits,
                                                   stage_wait_count,
                                                   &signal);
         if (result != VK_SUCCESS) {
            vk_sync_destroy(&device->vk, signal_sync);
            goto err_free_waits;
         }

         if (queue->next_job_wait_sync[i] &&
             queue->next_job_wait_sync[i] != queue->device->ws->job_wait_sync)
            vk_sync_destroy(&device->vk, queue->next_job_wait_sync[i]);

         queue->next_job_wait_sync[i] = signal_sync;
         queue->next_job_wait_point[i] = 0;
      }
   }

   STACK_ARRAY_FINISH(stage_waits);

   return VK_SUCCESS;

err_free_waits:
   STACK_ARRAY_FINISH(stage_waits);

   return result;
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit)
{
   struct pvr_queue *driver_queue = container_of(queue, struct pvr_queue, vk);
   struct pvr_device *device = driver_queue->device;
   VkResult result;


   if (submit->wait_count) {
      result = pvr_process_queue_waits(driver_queue,
                                       submit->waits,
                                       submit->wait_count);
      if (result != VK_SUCCESS)
         return result;
   }

   struct pvr_suspended_data suspended_data = {0};

   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      result = pvr_process_cmd_buffer(
         device,
         driver_queue,
         container_of(submit->command_buffers[i], struct pvr_cmd_buffer, vk),
         &suspended_data);
      if (result != VK_SUCCESS)
         return result;
   }

   assert(suspended_data.rts == NULL && "suspended graphics job never resumed");

   result = pvr_process_queue_signals(driver_queue,
                                      submit->signals,
                                      submit->signal_count);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(QueueBindSparse)(VkQueue _queue,
                                       uint32_t bindInfoCount,
                                       const VkBindSparseInfo *pBindInfo,
                                       VkFence fence)
{
   return VK_SUCCESS;
}
