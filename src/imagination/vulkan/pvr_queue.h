/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_QUEUE_H
#define PVR_QUEUE_H

#include "pvr_macros.h"
#include "vk_queue.h"

#include "pvr_common.h"

struct vk_sync;

struct pvr_device;
struct pvr_bo;
struct pvr_render_ctx;
struct pvr_compute_ctx;
struct pvr_transfer_ctx;

/* Per-stage synchronization state is retained across submissions instead of
 * blocking the CPU in vk_sync_wait_many() on every submit: the points and
 * wait syncs below carry dependencies from one vkQueueSubmit() to the next.
 * vkQueueWaitIdle() submits a signal after all current per-stage jobs and
 * waits for that signal; vkWaitForFences() waits on the fence submit signal.
 * Neither needs a CPU-side drain.
 */
struct pvr_queue {
   struct vk_queue vk;

   struct pvr_device *device;

   struct pvr_render_ctx *gfx_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_transfer_ctx *transfer_ctx;

   /* Timeline point the most recent job of each stage signals on the job
    * timeline syncobj when it completes. Zero if no job of that stage has
    * been submitted yet. Waiting on this point (kernel-side via a WAIT
    * sync-op, CPU-side via a timeline wait) waits for all jobs of the stage
    * submitted so far.
    */
   uint64_t last_job_signal_point[PVR_JOB_TYPE_MAX];

   /* Binary syncobj the next job of each stage must wait on, as accumulated
    * from semaphore waits on submissions. Consumed and destroyed once a job
    * of that stage submits, or at queue teardown if no job ever ran on it.
    */
   struct vk_sync *next_job_wait_sync[PVR_JOB_TYPE_MAX];

   /* Event-barrier timeline point the next job of each stage must wait on.
    * Zero if no pending barrier. Set by event barrier/wait sub-commands,
    * consumed by the next job submission of the stage.
    */
   uint64_t next_job_barrier_point[PVR_JOB_TYPE_MAX];

   /* Kick-job support (see pvr_arch_kick_submit): the merge dependency of
    * each stage may be expressed either as a binary syncobj in
    * next_job_wait_sync (with next_job_wait_point == 0, legacy transfer
    * path) or as a job-timeline point in next_job_wait_point (with
    * next_job_wait_sync == ws->job_wait_sync, kick path). Consumers must
    * carry BOTH fields: the sync and the point it waits at.
    */
   uint64_t next_job_wait_point[PVR_JOB_TYPE_MAX];

   /* Minimal CDM stream for kick jobs of this queue (built lazily on the
    * first kick, from this queue's compute context), plus the job-timeline
    * point the queue's last chain-advancing kick signalled (per-queue kick
    * chaining).
    */
   /* Max kick stream, all conditional fields enabled: HDR(8) + border(8)
    * + ctrl base(8) + ctx state(8) + PDS1(4) + item(4) + cluster(4)
    * + tpu tag(4) + execute_count(4) = 52 bytes; 64 leaves slack.
    */
   uint8_t kick_fw_stream[64];
   uint32_t kick_fw_stream_len;
   bool kick_stream_ready;
   uint64_t last_kick_point;

   /* BO holding the terminate-only control stream the kick job's
    * CDM_CTRL_STREAM_BASE points at (one dword). NULL when kicks are
    * unavailable.
    */
   struct pvr_bo *kick_ctrl_stream_bo;
};

VK_DEFINE_HANDLE_CASTS(pvr_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

/* Whether signal/merge/event materialization uses kick jobs (see
 * pvr_arch_kick_submit). Shared by the queue layer and the kick wrapper.
 */
bool pvr_queue_use_kick(const struct pvr_queue *queue);

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(queues_create)(struct pvr_device *device,
                                     const VkDeviceCreateInfo *pCreateInfo);
#   define pvr_arch_queues_create PVR_PER_ARCH(queues_create)

void PVR_PER_ARCH(queues_destroy)(struct pvr_device *device);
#   define pvr_arch_queues_destroy PVR_PER_ARCH(queues_destroy)

#endif /* PVR_PER_ARCH */

#endif /* PVR_QUEUE_H */
