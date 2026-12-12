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
struct pvr_render_ctx;
struct pvr_compute_ctx;
struct pvr_transfer_ctx;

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

   /* Binary sync the most recent job of each stage signals on completion,
    * on backends without kernel-side timeline syncobj support where
    * last_job_signal_point[] stays zero. Consumed by later barriers, events
    * and queue signals; replaced and destroyed on each job submission, or
    * at queue teardown if no job ever ran on it.
    */
   struct vk_sync *last_job_signal_sync[PVR_JOB_TYPE_MAX];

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
};

VK_DEFINE_HANDLE_CASTS(pvr_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

void pvr_update_job_signal_sync(struct pvr_device *device,
                                struct pvr_queue *queue,
                                enum pvr_job_type job_type,
                                struct vk_sync *signal_sync);

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(queues_create)(struct pvr_device *device,
                                     const VkDeviceCreateInfo *pCreateInfo);
#   define pvr_arch_queues_create PVR_PER_ARCH(queues_create)

void PVR_PER_ARCH(queues_destroy)(struct pvr_device *device);
#   define pvr_arch_queues_destroy PVR_PER_ARCH(queues_destroy)

#endif /* PVR_PER_ARCH */

#endif /* PVR_QUEUE_H */
