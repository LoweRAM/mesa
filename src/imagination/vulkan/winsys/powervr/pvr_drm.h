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

#ifndef PVR_DRM_H
#define PVR_DRM_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_winsys.h"
#include "util/macros.h"
#include "util/rwlock.h"
#include "util/simple_mtx.h"
#include "util/sparse_array.h"

struct pvr_drm_winsys_heap {
   struct pvr_winsys_heap base;
};

struct pvr_drm_winsys_timeline {
   /* Persistent timeline syncobj used for kernel-side job dependencies.
    *
    * Timeline syncobjs let every stage chain its jobs on the kernel side
    * with WAIT/SIGNAL sync-ops pointing at monotonically increasing
    * points, instead of creating, transferring and destroying a fresh
    * binary syncobj per job (three ioctls per job on the submit path).
    */
   uint32_t syncobj;

   /* CPU-side counter: next point to signal on the timeline. */
   uint64_t next_point;
};

struct pvr_drm_winsys {
   struct pvr_winsys base;

   /* Persistent timeline syncobj handles for job-chaining sync ops. */
   struct pvr_drm_winsys_timeline job_timeline;
   struct pvr_drm_winsys_timeline event_timeline;

   /* Serializes timeline point allocation with the submit/transfer ioctl
    * that pushes the corresponding chain node into the kernel. Without
    * this, two queues submitting concurrently can allocate points P and
    * P+1 but have the ioctls land in the opposite order; the kernel then
    * inserts the chain nodes out of order, which switches fence context
    * and breaks the "wait at point N covers all earlier points"
    * cumulativity the queue layer relies on.
    */
   simple_mtx_t timeline_lock;

   /* Packed bvnc */
   uint64_t bvnc;

   /* Packed drm version */
   uint32_t drm_version;

   /* Protects imported BOs creation/freeing, which includes the bo_map member
    * below.
    */
   struct u_rwlock dmabuf_bo_lock;

   /* This array holds all our 'struct pvr_drm_winsys_bo' allocations. We use
    * this so we can add a refcount to our BOs and check if a particular BO was
    * already allocated in this device using its GEM handle. This is necessary
    * to properly manage BO imports, because the kernel doesn't refcount the
    * underlying BO memory.
    *
    * Specifically, when self-importing (i.e. importing a BO into the same
    * device that created it), the kernel will give us the same BO handle for
    * both BOs and we must only free it once when both references are
    * freed. Otherwise, if we are not self-importing, we get two different BO
    * handles, and we want to free each one individually.
    *
    * The refcount is also useful for being able to maintain BOs across
    * VK object lifetimes, such as pipelines suballocating out of BOs
    * allocated on the device.
    */
   struct util_sparse_array bo_map;

   /* Required heaps */
   struct pvr_drm_winsys_heap general_heap;
   struct pvr_drm_winsys_heap pds_heap;
   struct pvr_drm_winsys_heap usc_heap;
   struct pvr_drm_winsys_heap vis_test_heap;
   struct pvr_drm_winsys_heap transfer_frag_heap;

   /* Optional heaps */
   bool rgn_hdr_heap_present;
   struct pvr_drm_winsys_heap rgn_hdr_heap;

   /* vma's for carveout memory regions */
   struct pvr_winsys_vma *pds_vma;
   struct pvr_winsys_vma *usc_vma;
   struct pvr_winsys_vma *general_vma;

   uint32_t vm_context;
};

/*******************************************
    helper macros
 *******************************************/

#define to_pvr_drm_winsys(ws) container_of((ws), struct pvr_drm_winsys, base)
#define to_pvr_drm_winsys_heap(heap) \
   container_of((heap), struct pvr_drm_winsys_heap, base)

#endif /* PVR_DRM_H */
