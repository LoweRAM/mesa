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

#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_job_null.h"
#include "pvr_winsys.h"
#include "util/libsync.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "vk_util.h"

static VkResult
pvr_drm_winsys_null_job_get_tmp_syncobj(struct pvr_drm_winsys *drm_ws,
                                        uint32_t *syncobj_out)
{
   struct pvr_winsys *ws = &drm_ws->base;
   int ret;

   simple_mtx_lock(&drm_ws->tmp_syncobj.lock);

   if (drm_ws->tmp_syncobj.valid) {
      uint32_t handle = drm_ws->tmp_syncobj.handle;
      uint64_t point = 0;

      /* Only reuse the cached syncobj when its fence has signaled: resetting
       * a syncobj whose fence is still in flight blocks the CPU on the
       * syncobj's wait queue (observed as 100ms+ stalls, up to 1.9s, in
       * kwin's main thread during window drags). A signaled binary syncobj
       * resets instantly.
       */
      ret = drmSyncobjQuery(ws->render_fd, &handle, &point, 1);
      simple_mtx_unlock(&drm_ws->tmp_syncobj.lock);

      if (ret == 0 && point != 0) {
         simple_mtx_lock(&drm_ws->tmp_syncobj.lock);
         drm_ws->tmp_syncobj.valid = false;
         *syncobj_out = drm_ws->tmp_syncobj.handle;
         simple_mtx_unlock(&drm_ws->tmp_syncobj.lock);
         return VK_SUCCESS;
      }

      /* Not signaled yet (or query failed): leave the cached syncobj in place
       * (it becomes reusable once its fence signals) and create a fresh one
       * for this submission.
       */
      ret = drmSyncobjCreate(ws->render_fd, 0, syncobj_out);
      if (ret) {
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to create temporary syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
      }

      return VK_SUCCESS;
   }

   ret = drmSyncobjCreate(ws->render_fd, 0, syncobj_out);
   simple_mtx_unlock(&drm_ws->tmp_syncobj.lock);
   if (ret) {
      return vk_errorf(NULL,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to create temporary syncobj. Errno: %d - %s.",
                       errno,
                       strerror(errno));
   }

   return VK_SUCCESS;
}

static void
pvr_drm_winsys_null_job_put_tmp_syncobj(struct pvr_drm_winsys *drm_ws,
                                        uint32_t syncobj)
{
   simple_mtx_lock(&drm_ws->tmp_syncobj.lock);

   if (!drm_ws->tmp_syncobj.valid) {
      drm_ws->tmp_syncobj.valid = true;
      drm_ws->tmp_syncobj.handle = syncobj;
      simple_mtx_unlock(&drm_ws->tmp_syncobj.lock);
      return;
   }

   /* A syncobj is already cached; drop this one. */
   simple_mtx_unlock(&drm_ws->tmp_syncobj.lock);
   drmSyncobjDestroy(drm_ws->base.render_fd, syncobj);
}

VkResult pvr_drm_winsys_null_job_submit(struct pvr_winsys *ws,
                                        struct vk_sync_wait *waits,
                                        uint32_t wait_count,
                                        struct vk_sync_signal *signal_sync)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   uint32_t tmp_syncobj;
   VkResult result;
   int ret;

   if (wait_count == 1) {
      struct vk_sync *src_sync = waits[0].sync;
      struct vk_sync *dst_sync = signal_sync->sync;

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

      return VK_SUCCESS;
   }

   if (wait_count == 0) {
      /* Nothing to wait on: signal the destination directly instead of
       * round-tripping through a temporary syncobj.
       */
      ret = drmSyncobjSignal(drm_ws->base.render_fd,
                             &vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj,
                             1);
      if (ret) {
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Failed to signal syncobj. Errno: %d - %s.",
                          errno,
                          strerror(errno));
      }

      return VK_SUCCESS;
   }

   result = pvr_drm_winsys_null_job_get_tmp_syncobj(drm_ws, &tmp_syncobj);
   if (result != VK_SUCCESS)
      return result;

   /* The cached syncobj may be signaled from a previous use; the transfers
    * below write absolute timeline points 1..wait_count, so reset it to make
    * those points unsignaled again.
    */
   ret = drmSyncobjReset(drm_ws->base.render_fd, &tmp_syncobj, 1);
   if (ret) {
      result = vk_errorf(NULL,
                         VK_ERROR_OUT_OF_DEVICE_MEMORY,
                         "Failed to reset temporary syncobj. Errno: %d - %s.",
                         errno,
                         strerror(errno));
      pvr_drm_winsys_null_job_put_tmp_syncobj(drm_ws, tmp_syncobj);
      return result;
   }

   for (uint32_t i = 0; i < wait_count; i++) {
      struct vk_sync *src_sync = waits[i].sync;

      if (!src_sync)
         continue;

      ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                               tmp_syncobj,
                               i + 1,
                               vk_sync_as_drm_syncobj(src_sync)->syncobj,
                               waits[i].wait_value,
                               0);
      if (ret) {
         result =
            vk_errorf(NULL,
                      VK_ERROR_OUT_OF_DEVICE_MEMORY,
                      "Failed to create temporary syncobj. Errno: %d - %s.",
                      errno,
                      strerror(errno));
         pvr_drm_winsys_null_job_put_tmp_syncobj(drm_ws, tmp_syncobj);
         return result;
      }
   }

   ret = drmSyncobjTransfer(drm_ws->base.render_fd,
                            vk_sync_as_drm_syncobj(signal_sync->sync)->syncobj,
                            signal_sync->signal_value,
                            tmp_syncobj,
                            wait_count,
                            0);
   if (ret) {
      result = vk_errorf(NULL,
                         VK_ERROR_OUT_OF_DEVICE_MEMORY,
                         "Syncobj transfer failed. Errno: %d - %s.",
                         errno,
                         strerror(errno));
   } else {
      result = VK_SUCCESS;
   }

   pvr_drm_winsys_null_job_put_tmp_syncobj(drm_ws, tmp_syncobj);
   return result;
}
