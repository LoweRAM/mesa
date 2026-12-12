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

#ifndef PVR_SRV_JOB_NULL_H
#define PVR_SRV_JOB_NULL_H

#include <stdint.h>
#include <vulkan/vulkan.h>

struct pvr_winsys;
struct vk_sync_wait;
struct vk_sync_signal;

VkResult pvr_srv_winsys_null_job_submit(struct pvr_winsys *ws,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count,
                                        struct vk_sync_signal *signal_sync);

/* Services has no kernel-side timeline syncobj support: job dependencies are
 * ordered CPU-side through sync payloads, so there is no job timeline handle
 * and no points to allocate (0 = "no timeline point").
 */
static inline uint32_t pvr_srv_job_timeline_syncobj(struct pvr_winsys *ws)
{
   return 0;
}

static inline uint64_t pvr_srv_next_job_point(struct pvr_winsys *ws,
                                              uint32_t count)
{
   return 0;
}

#endif /* PVR_SRV_JOB_NULL_H */
