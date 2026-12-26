/*
 * vk_matmul.c: matmul f32 qua Vulkan compute; hợp đồng ở vk_matmul.h. Vulkan khai báo tay ở
 * vk_abi.h, SPIR-V nhúng ở shaders/matmul_spv.h (nguồn shaders/matmul.comp).
 */
#include <stdint.h>
#include <string.h>

#include "g1/matmul.h"
#include "gpu/shaders/matmul_spv.h"
#include "gpu/vk_abi.h"
#include "gpu/vk_matmul.h"

/* Căn offset của ba đoạn buffer: 256 là trần của minStorageBufferOffsetAlignment theo spec. */
#define VKM_ALIGN 256u
/* Buffer lớn dần theo bội này để không cấp lại vì lệch vài byte. */
#define VKM_GROW ((uint64_t)1 << 20)
#define VKM_TIMEOUT_NS ((uint64_t)60 * 1000000000u)
#define VKM_MAX_DEVICES 16u
#define VKM_MAX_FAMILIES 16u
/* Cạnh khối C và đoạn K của một workgroup (matmul.comp), ô chép của vkm_pack, giới hạn chỉ số
 * 32 bit của shader. */
#define VKM_TILE 16u
#define VKM_KBLOCK 32u
#define VKM_PACK 8
#define VKM_INDEX_LIMIT ((uint64_t)1 << 31)

typedef struct vkm_push {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t k_begin;
    uint32_t k_end;
    uint32_t row_begin;
    uint32_t row_end;
    uint32_t accumulate;
} vkm_push;

typedef struct vkm_ctx {
    mll_VkInstance instance;
    mll_VkPhysicalDevice physical;
    mll_VkDevice device;
    mll_VkQueue queue;
    mll_VkCommandBuffer cmd;
    uint64_t set_layout;
    uint64_t pipe_layout;
    uint64_t shader;
    uint64_t pipeline;
    uint64_t desc_pool;
    uint64_t desc_set;
    uint64_t cmd_pool;
    uint64_t fence;
    uint64_t buffer;
    uint64_t memory;
    unsigned char *mapped;
    uint64_t capacity;
    uint32_t queue_family;
    uint32_t max_storage_range;
    uint32_t max_groups_x;
    uint32_t max_groups_y;
    int32_t broken;
    mll_VkPhysicalDeviceMemoryProperties memory_props;
} vkm_ctx;

static mll_status vkm_fail(mll_vk_error *err, int32_t stage, int32_t result) {
    err->stage = stage;
    err->vk_result = result;
    return MLL_E_INTERNAL;
}

static void vkm_release_buffer(vkm_ctx *c) {
    if (c->buffer != 0u) {
        vkDestroyBuffer(c->device, c->buffer, NULL);
        c->buffer = 0u;
    }
    if (c->memory != 0u) {
        vkFreeMemory(c->device, c->memory, NULL); /* bỏ luôn ánh xạ */
        c->memory = 0u;
    }
    c->mapped = NULL;
    c->capacity = 0u;
}

/* Hủy mọi thứ init đã tạo, theo thứ tự ngược; handle 0 bị bỏ qua. */
static void vkm_destroy(vkm_ctx *c) {
    if (c->device != NULL) {
        vkm_release_buffer(c);
        if (c->fence != 0u) {
            vkDestroyFence(c->device, c->fence, NULL);
        }
        if (c->cmd_pool != 0u) {
            vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
        }
        if (c->desc_pool != 0u) {
            vkDestroyDescriptorPool(c->device, c->desc_pool, NULL);
        }
        if (c->pipeline != 0u) {
            vkDestroyPipeline(c->device, c->pipeline, NULL);
        }
        if (c->shader != 0u) {
            vkDestroyShaderModule(c->device, c->shader, NULL);
        }
        if (c->pipe_layout != 0u) {
            vkDestroyPipelineLayout(c->device, c->pipe_layout, NULL);
        }
        if (c->set_layout != 0u) {
            vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        }
        vkDestroyDevice(c->device, NULL);
    }
    if (c->instance != NULL) {
        vkDestroyInstance(c->instance, NULL);
    }
    memset(c, 0, sizeof *c);
}

/* Thứ tự ưu tiên của một thiết bị; 0 là không dùng (thiết bị CPU hay loại khác). */
static int vkm_type_rank(int32_t type) {
    switch (type) {
    case MLL_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return 3;
    case MLL_VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return 2;
    case MLL_VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return 1;
    default:
        return 0;
    }
}

static int vkm_compute_family(mll_VkPhysicalDevice physical, uint32_t *family) {
    mll_VkQueueFamilyProperties families[VKM_MAX_FAMILIES];
    uint32_t count = VKM_MAX_FAMILIES;

    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families);
    for (uint32_t i = 0; i < count && i < VKM_MAX_FAMILIES; i++) {
        if ((families[i].queueFlags & MLL_VK_QUEUE_COMPUTE_BIT) != 0u && families[i].queueCount > 0u) {
            *family = i;
            return 1;
        }
    }
    return 0;
}

/* Giới hạn mà matmul.comp và vkm_run cần: workgroup 4x4, 4 KiB shared, 32 byte push. */
static int vkm_limits_ok(const mll_VkPhysicalDeviceLimits *l) {
    return l->maxComputeWorkGroupInvocations >= 16u && l->maxComputeWorkGroupSize[0] >= 4u &&
           l->maxComputeWorkGroupSize[1] >= 4u && l->maxComputeSharedMemorySize >= 4096u &&
           l->maxPushConstantsSize >= sizeof(vkm_push) && l->maxComputeWorkGroupCount[0] > 0u &&
           l->maxComputeWorkGroupCount[1] > 0u;
}

static mll_status vkm_pick_device(vkm_ctx *c, mll_vk_info *info, mll_vk_error *err) {
    mll_VkPhysicalDevice devices[VKM_MAX_DEVICES];
    mll_VkPhysicalDeviceProperties props;
    uint32_t count = VKM_MAX_DEVICES;
    int best = 0;
    int32_t r = vkEnumeratePhysicalDevices(c->instance, &count, devices);

    if (r != MLL_VK_SUCCESS && r != MLL_VK_INCOMPLETE) {
        return vkm_fail(err, MLL_VK_STAGE_ENUMERATE, r);
    }
    for (uint32_t i = 0; i < count && i < VKM_MAX_DEVICES; i++) {
        uint32_t family = 0;
        int rank;

        vkGetPhysicalDeviceProperties(devices[i], &props);
        rank = vkm_type_rank(props.deviceType);
        if (rank <= best || !vkm_limits_ok(&props.limits) ||
            !vkm_compute_family(devices[i], &family)) {
            continue;
        }
        best = rank;
        c->physical = devices[i];
        c->queue_family = family;
        c->max_storage_range = props.limits.maxStorageBufferRange;
        c->max_groups_x = props.limits.maxComputeWorkGroupCount[0];
        c->max_groups_y = props.limits.maxComputeWorkGroupCount[1];
        info->api_version = props.apiVersion;
        info->driver_version = props.driverVersion;
        info->vendor_id = props.vendorID;
        info->device_id = props.deviceID;
        memcpy(info->device_name, props.deviceName, sizeof info->device_name);
        info->device_name[sizeof info->device_name - 1u] = '\0';
    }
    if (best == 0) {
        return vkm_fail(err, MLL_VK_STAGE_NO_GPU, MLL_VK_SUCCESS);
    }
    vkGetPhysicalDeviceMemoryProperties(c->physical, &c->memory_props);
    return MLL_OK;
}

static mll_status vkm_create_pipeline(vkm_ctx *c, mll_vk_error *err) {
    mll_VkShaderModuleCreateInfo module = {0};
    mll_VkDescriptorSetLayoutBinding bindings[3] = {{0}};
    mll_VkDescriptorSetLayoutCreateInfo set_info = {0};
    mll_VkPushConstantRange push = {0};
    mll_VkPipelineLayoutCreateInfo layout_info = {0};
    mll_VkComputePipelineCreateInfo pipe = {0};
    int32_t r;

    /* Khi vkCreate* hỏng, handle đầu ra không xác định: mỗi nhánh lỗi đặt lại 0 để vkm_destroy bỏ qua. */
    module.sType = MLL_VK_ST_SHADER_MODULE_CREATE_INFO;
    module.codeSize = sizeof mll_matmul_spv;
    module.pCode = mll_matmul_spv;
    r = vkCreateShaderModule(c->device, &module, NULL, &c->shader);
    if (r != MLL_VK_SUCCESS) {
        c->shader = 0;
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    for (uint32_t i = 0; i < 3u; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = MLL_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = MLL_VK_SHADER_STAGE_COMPUTE_BIT;
    }
    set_info.sType = MLL_VK_ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_info.bindingCount = 3;
    set_info.pBindings = bindings;
    r = vkCreateDescriptorSetLayout(c->device, &set_info, NULL, &c->set_layout);
    if (r != MLL_VK_SUCCESS) {
        c->set_layout = 0;
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    push.stageFlags = MLL_VK_SHADER_STAGE_COMPUTE_BIT;
    push.size = (uint32_t)sizeof(vkm_push);
    layout_info.sType = MLL_VK_ST_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &c->set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    r = vkCreatePipelineLayout(c->device, &layout_info, NULL, &c->pipe_layout);
    if (r != MLL_VK_SUCCESS) {
        c->pipe_layout = 0;
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    pipe.sType = MLL_VK_ST_COMPUTE_PIPELINE_CREATE_INFO;
    pipe.stage.sType = MLL_VK_ST_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipe.stage.stage = MLL_VK_SHADER_STAGE_COMPUTE_BIT;
    pipe.stage.module = c->shader;
    pipe.stage.pName = "main";
    pipe.layout = c->pipe_layout;
    pipe.basePipelineIndex = -1;
    r = vkCreateComputePipelines(c->device, 0u, 1, &pipe, NULL, &c->pipeline);
    if (r != MLL_VK_SUCCESS) {
        c->pipeline = 0;
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    return MLL_OK;
}

static mll_status vkm_create_objects(vkm_ctx *c, mll_vk_error *err) {
    mll_VkDescriptorPoolSize pool_size = {0};
    mll_VkDescriptorPoolCreateInfo pool_info = {0};
    mll_VkDescriptorSetAllocateInfo set_alloc = {0};
    mll_VkCommandPoolCreateInfo cmd_pool = {0};
    mll_VkCommandBufferAllocateInfo cmd_alloc = {0};
    mll_VkFenceCreateInfo fence = {0};
    int32_t r;

    pool_size.type = MLL_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 3;
    pool_info.sType = MLL_VK_ST_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    r = vkCreateDescriptorPool(c->device, &pool_info, NULL, &c->desc_pool);
    if (r != MLL_VK_SUCCESS) {
        c->desc_pool = 0;
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    set_alloc.sType = MLL_VK_ST_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_alloc.descriptorPool = c->desc_pool;
    set_alloc.descriptorSetCount = 1;
    set_alloc.pSetLayouts = &c->set_layout;
    r = vkAllocateDescriptorSets(c->device, &set_alloc, &c->desc_set);
    if (r != MLL_VK_SUCCESS) {
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    cmd_pool.sType = MLL_VK_ST_COMMAND_POOL_CREATE_INFO;
    cmd_pool.flags = MLL_VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cmd_pool.queueFamilyIndex = c->queue_family;
    r = vkCreateCommandPool(c->device, &cmd_pool, NULL, &c->cmd_pool);
    if (r != MLL_VK_SUCCESS) {
        c->cmd_pool = 0;
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    cmd_alloc.sType = MLL_VK_ST_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_alloc.commandPool = c->cmd_pool;
    cmd_alloc.level = MLL_VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc.commandBufferCount = 1;
    r = vkAllocateCommandBuffers(c->device, &cmd_alloc, &c->cmd);
    if (r != MLL_VK_SUCCESS) {
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    fence.sType = MLL_VK_ST_FENCE_CREATE_INFO;
    r = vkCreateFence(c->device, &fence, NULL, &c->fence);
    if (r != MLL_VK_SUCCESS) {
        c->fence = 0;
        return vkm_fail(err, MLL_VK_STAGE_PIPELINE, r);
    }
    return MLL_OK;
}

static mll_status vkm_init(vkm_ctx *c, mll_vk_info *info, mll_vk_error *err) {
    mll_VkApplicationInfo app = {0};
    mll_VkInstanceCreateInfo instance = {0};
    mll_VkDeviceQueueCreateInfo queue = {0};
    mll_VkDeviceCreateInfo device = {0};
    float priority = 1.0f;
    mll_status st;
    int32_t r;

    app.sType = MLL_VK_ST_APPLICATION_INFO;
    app.pApplicationName = "mll";
    app.apiVersion = MLL_VK_API_VERSION_1_0;
    instance.sType = MLL_VK_ST_INSTANCE_CREATE_INFO;
    instance.pApplicationInfo = &app;
    r = vkCreateInstance(&instance, NULL, &c->instance);
    if (r != MLL_VK_SUCCESS) {
        c->instance = NULL;
        return vkm_fail(err, MLL_VK_STAGE_INSTANCE, r);
    }
    st = vkm_pick_device(c, info, err);
    if (st != MLL_OK) {
        return st;
    }
    queue.sType = MLL_VK_ST_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = c->queue_family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    device.sType = MLL_VK_ST_DEVICE_CREATE_INFO;
    device.queueCreateInfoCount = 1;
    device.pQueueCreateInfos = &queue;
    r = vkCreateDevice(c->physical, &device, NULL, &c->device);
    if (r != MLL_VK_SUCCESS) {
        c->device = NULL;
        return vkm_fail(err, MLL_VK_STAGE_DEVICE, r);
    }
    vkGetDeviceQueue(c->device, c->queue_family, 0, &c->queue);
    st = vkm_create_pipeline(c, err);
    if (st != MLL_OK) {
        return st;
    }
    return vkm_create_objects(c, err);
}

MLL_API size_t mll_vk_ctx_size(void) {
    return sizeof(vkm_ctx);
}

MLL_API mll_status mll_vk_ctx_init(void *ctx, size_t ctx_bytes, mll_vk_info *info,
                                   mll_vk_error *err) {
    vkm_ctx *c = (vkm_ctx *)ctx;
    mll_status st;

    if (ctx == NULL || info == NULL || err == NULL || ctx_bytes < sizeof(vkm_ctx) ||
        (uintptr_t)ctx % _Alignof(vkm_ctx) != 0u) {
        return MLL_E_ARG;
    }
    memset(c, 0, sizeof *c);
    memset(info, 0, sizeof *info);
    memset(err, 0, sizeof *err);
    st = vkm_init(c, info, err);
    if (st != MLL_OK) {
        vkm_destroy(c);
    }
    return st;
}

/* Loại bộ nhớ host-visible, coherent trong `bits`; ưu tiên cached (đọc kết quả nhanh) rồi
 * device-local. Trả 0 nếu không có. */
static int vkm_memory_type(const vkm_ctx *c, uint32_t bits, uint32_t *index) {
    const uint32_t need =
        MLL_VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | MLL_VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    int best = -1;

    for (uint32_t i = 0; i < c->memory_props.memoryTypeCount && i < 32u; i++) {
        uint32_t flags = c->memory_props.memoryTypes[i].propertyFlags;
        int score;

        if ((bits & (1u << i)) == 0u || (flags & need) != need) {
            continue;
        }
        score = ((flags & MLL_VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u ? 2 : 0) +
                ((flags & MLL_VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u ? 1 : 0);
        if (score > best) {
            best = score;
            *index = i;
        }
    }
    return best >= 0;
}

/* Buffer host-visible ít nhất `need` byte, ánh xạ sẵn; lớn dần, giữ cho lời gọi sau. */
static mll_status vkm_reserve(vkm_ctx *c, uint64_t need, mll_vk_error *err) {
    mll_VkBufferCreateInfo buffer = {0};
    mll_VkMemoryRequirements reqs = {0};
    mll_VkMemoryAllocateInfo alloc = {0};
    void *mapped = NULL;
    uint64_t size;
    int32_t r;

    if (need <= c->capacity) {
        return MLL_OK;
    }
    size = (need + VKM_GROW - 1u) / VKM_GROW * VKM_GROW;
    vkm_release_buffer(c);
    err->bytes = size;
    buffer.sType = MLL_VK_ST_BUFFER_CREATE_INFO;
    buffer.size = size;
    buffer.usage = MLL_VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    buffer.sharingMode = MLL_VK_SHARING_MODE_EXCLUSIVE;
    r = vkCreateBuffer(c->device, &buffer, NULL, &c->buffer);
    if (r != MLL_VK_SUCCESS) {
        c->buffer = 0u;
        return vkm_fail(err, MLL_VK_STAGE_MEMORY, r);
    }
    vkGetBufferMemoryRequirements(c->device, c->buffer, &reqs);
    alloc.sType = MLL_VK_ST_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = reqs.size;
    if (!vkm_memory_type(c, reqs.memoryTypeBits, &alloc.memoryTypeIndex)) {
        vkm_release_buffer(c);
        return vkm_fail(err, MLL_VK_STAGE_MEMORY, MLL_VK_SUCCESS);
    }
    r = vkAllocateMemory(c->device, &alloc, NULL, &c->memory);
    if (r != MLL_VK_SUCCESS) {
        c->memory = 0u;
        vkm_release_buffer(c);
        return vkm_fail(err, MLL_VK_STAGE_MEMORY, r);
    }
    r = vkBindBufferMemory(c->device, c->buffer, c->memory, 0);
    if (r == MLL_VK_SUCCESS) {
        r = vkMapMemory(c->device, c->memory, 0, size, 0, &mapped);
    }
    if (r != MLL_VK_SUCCESS) {
        vkm_release_buffer(c);
        return vkm_fail(err, MLL_VK_STAGE_MEMORY, r);
    }
    c->mapped = (unsigned char *)mapped;
    c->capacity = size;
    err->bytes = 0;
    return MLL_OK;
}

static void vkm_bind_ranges(vkm_ctx *c, const uint64_t offset[3], const uint64_t range[3]) {
    mll_VkDescriptorBufferInfo infos[3];
    mll_VkWriteDescriptorSet writes[3] = {{0}};

    for (uint32_t i = 0; i < 3u; i++) {
        infos[i].buffer = c->buffer;
        infos[i].offset = offset[i];
        infos[i].range = range[i];
        writes[i].sType = MLL_VK_ST_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = c->desc_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = MLL_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(c->device, 3, writes, 0, NULL);
}

static void vkm_barrier(mll_VkCommandBuffer cmd, uint32_t dst_stage, uint32_t dst_access) {
    mll_VkMemoryBarrier barrier = {0};

    barrier.sType = MLL_VK_ST_MEMORY_BARRIER;
    barrier.srcAccessMask = MLL_VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, MLL_VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage, 0, 1, &barrier, 0,
                         NULL, 0, NULL);
}

/* Ghi, submit và chờ một phần của phép nhân. */
static mll_status vkm_run(vkm_ctx *c, const vkm_push *push, mll_vk_error *err) {
    mll_VkCommandBufferBeginInfo begin = {0};
    mll_VkSubmitInfo submit = {0};
    uint32_t groups_x = (push->n + VKM_TILE - 1u) / VKM_TILE;
    uint32_t groups_y = (push->row_end - push->row_begin + VKM_TILE - 1u) / VKM_TILE;
    int32_t r;

    begin.sType = MLL_VK_ST_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = MLL_VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkResetCommandBuffer(c->cmd, 0);
    if (r == MLL_VK_SUCCESS) {
        r = vkBeginCommandBuffer(c->cmd, &begin);
    }
    if (r != MLL_VK_SUCCESS) {
        return vkm_fail(err, MLL_VK_STAGE_SUBMIT, r);
    }
    /* Lần cộng tiếp đọc C do lần submit trước ghi. */
    vkm_barrier(c->cmd, MLL_VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                MLL_VK_ACCESS_SHADER_READ_BIT | MLL_VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(c->cmd, MLL_VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeline);
    vkCmdBindDescriptorSets(c->cmd, MLL_VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe_layout, 0, 1,
                            &c->desc_set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->pipe_layout, MLL_VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       (uint32_t)sizeof *push, push);
    vkCmdDispatch(c->cmd, groups_x, groups_y, 1);
    vkm_barrier(c->cmd, MLL_VK_PIPELINE_STAGE_HOST_BIT, MLL_VK_ACCESS_HOST_READ_BIT);
    r = vkEndCommandBuffer(c->cmd);
    if (r != MLL_VK_SUCCESS) {
        return vkm_fail(err, MLL_VK_STAGE_SUBMIT, r);
    }
    r = vkResetFences(c->device, 1, &c->fence);
    if (r != MLL_VK_SUCCESS) {
        return vkm_fail(err, MLL_VK_STAGE_SUBMIT, r);
    }
    submit.sType = MLL_VK_ST_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &c->cmd;
    r = vkQueueSubmit(c->queue, 1, &submit, c->fence);
    if (r != MLL_VK_SUCCESS) {
        c->broken = 1;
        return vkm_fail(err, MLL_VK_STAGE_SUBMIT, r);
    }
    r = vkWaitForFences(c->device, 1, &c->fence, 1, VKM_TIMEOUT_NS);
    if (r != MLL_VK_SUCCESS) {
        /* Command buffer có thể còn chạy: không dùng lại ctx. */
        c->broken = 1;
        return vkm_fail(err, MLL_VK_STAGE_WAIT, r);
    }
    return MLL_OK;
}

/*
 * Chia phép nhân thành các lần submit không quá max_work phép nhân-cộng: đoạn K trước, nếu một đoạn
 * VKM_KBLOCK trên mọi hàng vẫn lớn thì chia tiếp theo hàng. Bội của đoạn K và khối C để khớp shader.
 */
static mll_status vkm_run_split(vkm_ctx *c, uint32_t m, uint32_t n, uint32_t k, uint64_t max_work,
                                mll_vk_error *err) {
    uint64_t mn = (uint64_t)m * n;
    uint64_t k_chunk = max_work / mn / VKM_KBLOCK * VKM_KBLOCK;
    uint64_t row_chunk = m;
    uint64_t row_limit = (uint64_t)c->max_groups_y * VKM_TILE;
    vkm_push push = {0};

    if (k_chunk < VKM_KBLOCK) {
        k_chunk = VKM_KBLOCK;
        row_chunk = max_work / ((uint64_t)n * VKM_KBLOCK) / VKM_TILE * VKM_TILE;
        if (row_chunk < VKM_TILE) {
            row_chunk = VKM_TILE;
        }
    }
    if (row_chunk > row_limit) {
        row_chunk = row_limit;
    }
    push.m = m;
    push.n = n;
    push.k = k;
    for (uint64_t row = 0; row < m; row += row_chunk) {
        push.row_begin = (uint32_t)row;
        push.row_end = (uint32_t)(row + row_chunk < m ? row + row_chunk : m);
        for (uint64_t k0 = 0; k0 < k; k0 += k_chunk) {
            mll_status st;

            push.k_begin = (uint32_t)k0;
            push.k_end = (uint32_t)(k0 + k_chunk < k ? k0 + k_chunk : k);
            push.accumulate = k0 > 0u ? 1u : 0u;
            st = vkm_run(c, &push, err);
            if (st != MLL_OK) {
                return st;
            }
        }
    }
    return MLL_OK;
}

/*
 * Đóng gói view rows x cols (stride s_row, s_col) thành hàng-chính rows x width, đệm 0 từ cột cols
 * tới width. View hàng-chính (s_col = 1) chép bằng memcpy từng hàng; view chuyển vị chép theo ô
 * VKM_PACK để đọc stride lớn đỡ trượt cache.
 */
static void vkm_pack(float *dst, const float *src, int64_t rows, int64_t cols, int64_t width,
                     int64_t s_row, int64_t s_col) {
    for (int64_t r0 = 0; r0 < rows; r0 += VKM_PACK) {
        int64_t r1 = r0 + VKM_PACK < rows ? r0 + VKM_PACK : rows;

        if (s_col == 1) {
            for (int64_t r = r0; r < r1; r++) {
                memcpy(dst + r * width, src + r * s_row, (size_t)cols * sizeof(float));
            }
        } else {
            for (int64_t c0 = 0; c0 < cols; c0 += VKM_PACK) {
                int64_t c1 = c0 + VKM_PACK < cols ? c0 + VKM_PACK : cols;

                for (int64_t r = r0; r < r1; r++) {
                    for (int64_t i = c0; i < c1; i++) {
                        dst[r * width + i] = src[r * s_row + i * s_col];
                    }
                }
            }
        }
        for (int64_t r = r0; r < r1; r++) {
            memset(dst + r * width + cols, 0, (size_t)(width - cols) * sizeof(float));
        }
    }
}

/* Chép C hàng-chính liền khối về view của out: ghi đúng các phần tử của view, không chạm phần đệm. */
static void vkm_scatter(float *dst, const float *src, int64_t rows, int64_t cols, int64_t s_row,
                        int64_t s_col) {
    for (int64_t r = 0; r < rows; r++) {
        const float *from = src + r * cols;
        float *to = dst + r * s_row;

        if (s_col == 1) {
            memcpy(to, from, (size_t)cols * sizeof(float));
            continue;
        }
        for (int64_t i = 0; i < cols; i++) {
            to[i * s_col] = from[i];
        }
    }
}

static uint64_t vkm_align_up(uint64_t bytes) {
    return (bytes + VKM_ALIGN - 1u) / VKM_ALIGN * VKM_ALIGN;
}

/* Tích hai chiều dưới giới hạn chỉ số của shader và byte của nó vừa một storage range. */
static int vkm_fits(const vkm_ctx *c, int64_t rows, int64_t cols) {
    uint64_t r = (uint64_t)rows;
    uint64_t n = (uint64_t)cols;

    return r < VKM_INDEX_LIMIT && n < VKM_INDEX_LIMIT && r * n < VKM_INDEX_LIMIT &&
           r * n * sizeof(float) <= c->max_storage_range;
}

MLL_API mll_status mll_vk_matmul(void *ctx, const mll_tensor *out, const mll_tensor *a,
                                 const mll_tensor *b, uint64_t max_work, mll_vk_error *err) {
    vkm_ctx *c = (vkm_ctx *)ctx;
    mll_tensor o;
    mll_tensor x;
    mll_tensor y;
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    int64_t kp;
    int64_t np;
    uint64_t offset[3];
    uint64_t range[3];
    mll_status st;

    if (c == NULL || err == NULL || out == NULL || a == NULL || b == NULL) {
        return MLL_E_ARG;
    }
    memset(err, 0, sizeof *err);
    /* Bản chụp: từ đây kiểm và chạy trên cùng một bộ descriptor. */
    o = *out;
    x = *a;
    y = *b;
    st = mll_matmul_check_2d_f32_internal(&o, &x, &y, &m, &n, &k);
    if (st != MLL_OK) {
        return st;
    }
    if (c->device == NULL || c->broken != 0) {
        return vkm_fail(err, MLL_VK_STAGE_BROKEN, MLL_VK_SUCCESS);
    }
    /* Shader đọc A, B theo vec4: hàng của hai bản đóng gói đệm lên bội 4. */
    kp = (k + 3) / 4 * 4;
    np = (n + 3) / 4 * 4;
    if (!vkm_fits(c, m, kp) || !vkm_fits(c, k, np) || !vkm_fits(c, m, n) ||
        ((uint64_t)n + VKM_TILE - 1u) / VKM_TILE > c->max_groups_x) {
        return MLL_E_UNSUPPORTED;
    }
    range[0] = (uint64_t)m * (uint64_t)kp * sizeof(float);
    range[1] = (uint64_t)k * (uint64_t)np * sizeof(float);
    range[2] = (uint64_t)m * (uint64_t)n * sizeof(float);
    offset[0] = 0;
    offset[1] = vkm_align_up(range[0]);
    offset[2] = offset[1] + vkm_align_up(range[1]);
    st = vkm_reserve(c, offset[2] + range[2], err);
    if (st != MLL_OK) {
        return st;
    }
    vkm_pack((float *)(void *)(c->mapped + offset[0]), (const float *)x.data, m, k, kp,
             x.stride[0], x.stride[1]);
    vkm_pack((float *)(void *)(c->mapped + offset[1]), (const float *)y.data, k, n, np,
             y.stride[0], y.stride[1]);
    vkm_bind_ranges(c, offset, range);
    st = vkm_run_split(c, (uint32_t)m, (uint32_t)n, (uint32_t)k, max_work, err);
    if (st != MLL_OK) {
        return st;
    }
    vkm_scatter((float *)o.data, (const float *)(const void *)(c->mapped + offset[2]), m, n,
                o.stride[0], o.stride[1]);
    return MLL_OK;
}
