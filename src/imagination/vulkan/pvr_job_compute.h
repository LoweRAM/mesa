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

#ifndef PVR_JOB_COMPUTE_H
#define PVR_JOB_COMPUTE_H

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_common.h"

struct pvr_compute_ctx;
struct pvr_sub_cmd_compute;
struct vk_sync;

struct pvr_queue;

VkResult PVR_PER_ARCH(compute_job_submit)(struct pvr_compute_ctx *ctx,
                                          struct pvr_sub_cmd_compute *sub_cmd,
                                          struct vk_sync *wait,
                                          struct pvr_queue *queue,
                                          enum pvr_job_type job_type);

#define pvr_arch_compute_job_submit PVR_PER_ARCH(compute_job_submit)

void pvr_arch_kick_stream_init(struct pvr_compute_ctx *ctx,
                              uint64_t ctrl_stream_addr,
                              uint8_t *stream,
                              uint32_t *stream_len);

VkResult pvr_arch_kick_submit(struct pvr_queue *queue,
                              const struct vk_sync_wait *waits,
                              uint32_t wait_count,
                              struct vk_sync_signal *signal_sync,
                              uint64_t *signal_point_out,
                              uint64_t *event_point_out);

#endif /* PVR_JOB_COMPUTE_H */
