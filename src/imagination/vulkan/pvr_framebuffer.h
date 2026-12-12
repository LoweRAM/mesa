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

#ifndef PVR_FRAMEBUFFER_H
#define PVR_FRAMEBUFFER_H

#include <pthread.h>

#include "util/list.h"

#include "vk_object.h"

#include "pvr_limits.h"
#include "pvr_macros.h"

struct pvr_render_target {
   struct pvr_rt_dataset *rt_dataset[PVR_MAX_MULTIVIEW];

   pthread_mutex_t mutex;

   uint32_t valid_mask;
};

struct pvr_device;
struct pvr_renderpass_hwsetup_render;

/* Key for looking up a shared dynamic rendering render state in the device
 * level cache (see struct pvr_device::rstate_cache). Two dynamic rendering
 * instances with equal keys set up an identical render state (render targets,
 * free lists, HWRT datasets, PPP state bo and scratch buffer), so the render
 * state of one can be reused for the other.
 *
 * The on-chip pixel storage shape (output_regs_count/tile_buffers_count) is
 * order dependent, so it's part of the key even though it's derived from the
 * attachment formats.
 */
struct pvr_rstate_key {
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t sample_count;
   uint32_t view_mask;
   uint32_t output_regs_count;
   uint32_t tile_buffers_count;

   /* Sorted multiset of all attachment formats, including depth/stencil and
    * resolve target formats.
    */
   uint32_t attachment_count;
   VkFormat attachment_formats[PVR_MAX_RENDERING_ATTACHMENTS];
};

struct pvr_render_state {
   /* Member of struct pvr_device::render_states, the LRU ordered list of the
    * entries of the dynamic rendering render state cache.
    */
   struct list_head link;

   /* Number of holders of this render state. The cache itself always holds
    * one reference; command buffers hold one per bound graphics sub command.
    * Only mutated while struct pvr_device::rs_mtx is held.
    */
   uint32_t ref_count;

   /* Cache key; only meaningful for dynamic rendering render states. */
   struct pvr_rstate_key key;

   uint32_t width;
   uint32_t height;
   uint32_t layers;

   uint32_t width_alignment;
   uint32_t height_alignment;

   /* Derived and other state. */
   struct pvr_suballoc_bo *ppp_state_bo;
   /* PPP state size in dwords. */
   size_t ppp_state_size;

   uint32_t render_targets_count;
   struct pvr_render_target *render_targets;

   uint64_t scratch_buffer_size;
   struct pvr_spm_scratch_buffer *scratch_buffer;

   uint32_t render_count;
   struct pvr_spm_eot_state *spm_eot_state_per_render;
   struct pvr_spm_bgobj_state *spm_bgobj_state_per_render;
};

struct pvr_framebuffer {
   struct vk_object_base base;

   uint32_t attachment_count;
   struct pvr_image_view **attachments;
   struct pvr_render_state *rstate;
};

struct pvr_device;
struct pvr_renderpass_hwsetup_render;

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(render_state_setup)(
   struct pvr_device *device,
   const VkAllocationCallbacks *pAllocator,
   struct pvr_render_state *rstate,
   uint32_t render_count,
   const struct pvr_renderpass_hwsetup_render *renders);

#   define pvr_arch_render_state_setup PVR_PER_ARCH(render_state_setup)

VkResult PVR_PER_ARCH(ppp_state_create)(struct pvr_device *device,
                                        uint32_t width,
                                        uint32_t height,
                                        struct pvr_suballoc_bo **const bo_out,
                                        size_t *const size_out);
#define pvr_arch_ppp_state_create PVR_PER_ARCH(ppp_state_create)

#endif

void pvr_render_state_cleanup(struct pvr_device *device,
                              const VkAllocationCallbacks *pAllocator,
                              const struct pvr_render_state *rstate);

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_framebuffer,
                               base,
                               VkFramebuffer,
                               VK_OBJECT_TYPE_FRAMEBUFFER)

#endif /* PVR_FRAMEBUFFER_H */
