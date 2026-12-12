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

#ifndef PVR_DRM_JOB_NULL_H
#define PVR_DRM_JOB_NULL_H

#include <stdint.h>
#include <vulkan/vulkan.h>

struct pvr_winsys;
struct vk_sync_signal;
struct vk_sync_wait;

VkResult pvr_drm_winsys_null_job_submit(struct pvr_winsys *ws,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count,
                                        struct vk_sync_signal *signal_sync);

/* Allocate the next job timeline point for @count signal ops and return the
 * first point of the allocated range.
 */
uint64_t pvr_drm_next_job_point(struct pvr_winsys *ws, uint32_t count);

/* Handle of the persistent timeline syncobj jobs signal their progress on. */
uint32_t pvr_drm_job_timeline_syncobj(struct pvr_winsys *ws);

/* Allocate the next event-barrier timeline point. */
uint64_t pvr_drm_next_barrier_point(struct pvr_winsys *ws);

/* Handle of the persistent timeline syncobj event barriers are recorded on. */
uint32_t pvr_drm_event_timeline_syncobj(struct pvr_winsys *ws);

#endif /* PVR_DRM_JOB_NULL_H */
