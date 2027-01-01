/*
 * vk_abi.h: phần Vulkan 1.0 (cùng các extension hỏi float controls và giới hạn bộ nhớ) mà vk_matmul.c dùng,
 * khai báo tay như cblas ở ref/matmul.c, nên build không cần Vulkan SDK hay header. Tên kiểu và hằng có tiền tố mll_/MLL_ để chương trình kiểm có
 * thể include cả vulkan.h thật và so sizeof, offsetof, giá trị hằng.
 *
 * Handle dispatchable là con trỏ; handle non-dispatchable khai uint64_t (trên x86_64 và aarch64
 * cùng cỡ, cùng cách truyền với con trỏ của header thật).
 */
#ifndef MLL_VK_ABI_H
#define MLL_VK_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct mll_vk_instance_s *mll_VkInstance;
typedef struct mll_vk_physical_s *mll_VkPhysicalDevice;
typedef struct mll_vk_device_s *mll_VkDevice;
typedef struct mll_vk_queue_s *mll_VkQueue;
typedef struct mll_vk_cmd_s *mll_VkCommandBuffer;

enum {
    MLL_VK_SUCCESS = 0,
    MLL_VK_TIMEOUT = 2,
    MLL_VK_INCOMPLETE = 5,
    MLL_VK_ERROR_OUT_OF_HOST_MEMORY = -1,
    MLL_VK_ERROR_OUT_OF_DEVICE_MEMORY = -2,
    MLL_VK_ERROR_EXTENSION_NOT_PRESENT = -7,

    MLL_VK_ST_APPLICATION_INFO = 0,
    MLL_VK_ST_INSTANCE_CREATE_INFO = 1,
    MLL_VK_ST_DEVICE_QUEUE_CREATE_INFO = 2,
    MLL_VK_ST_DEVICE_CREATE_INFO = 3,
    MLL_VK_ST_SUBMIT_INFO = 4,
    MLL_VK_ST_MEMORY_ALLOCATE_INFO = 5,
    MLL_VK_ST_FENCE_CREATE_INFO = 8,
    MLL_VK_ST_BUFFER_CREATE_INFO = 12,
    MLL_VK_ST_SHADER_MODULE_CREATE_INFO = 16,
    MLL_VK_ST_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    MLL_VK_ST_COMPUTE_PIPELINE_CREATE_INFO = 29,
    MLL_VK_ST_PIPELINE_LAYOUT_CREATE_INFO = 30,
    MLL_VK_ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    MLL_VK_ST_DESCRIPTOR_POOL_CREATE_INFO = 33,
    MLL_VK_ST_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    MLL_VK_ST_WRITE_DESCRIPTOR_SET = 35,
    MLL_VK_ST_COMMAND_POOL_CREATE_INFO = 39,
    MLL_VK_ST_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    MLL_VK_ST_COMMAND_BUFFER_BEGIN_INFO = 42,
    MLL_VK_ST_MEMORY_BARRIER = 46,
    MLL_VK_ST_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    MLL_VK_ST_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES = 1000168000,
    MLL_VK_ST_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES = 1000197000,
    MLL_VK_ST_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES = 1000413001,

    MLL_VK_API_VERSION_1_0 = 1 << 22,
    MLL_VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    MLL_VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    MLL_VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    MLL_VK_QUEUE_COMPUTE_BIT = 0x2,
    MLL_VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1,
    MLL_VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2,
    MLL_VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4,
    MLL_VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x8,
    MLL_VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20,
    MLL_VK_SHARING_MODE_EXCLUSIVE = 0,
    MLL_VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
    MLL_VK_SHADER_STAGE_COMPUTE_BIT = 0x20,
    MLL_VK_PIPELINE_BIND_POINT_COMPUTE = 1,
    MLL_VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x2,
    MLL_VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0,
    MLL_VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x1,
    MLL_VK_ACCESS_SHADER_READ_BIT = 0x20,
    MLL_VK_ACCESS_SHADER_WRITE_BIT = 0x40,
    MLL_VK_ACCESS_HOST_READ_BIT = 0x2000,
    MLL_VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800,
    MLL_VK_PIPELINE_STAGE_HOST_BIT = 0x4000
};

typedef struct mll_VkApplicationInfo {
    int32_t sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} mll_VkApplicationInfo;

typedef struct mll_VkInstanceCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    const mll_VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} mll_VkInstanceCreateInfo;

typedef struct mll_VkDeviceQueueCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} mll_VkDeviceQueueCreateInfo;

typedef struct mll_VkDeviceCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t queueCreateInfoCount;
    const mll_VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} mll_VkDeviceCreateInfo;

typedef struct mll_VkPhysicalDeviceLimits {
    uint32_t maxImageDimension1D;
    uint32_t maxImageDimension2D;
    uint32_t maxImageDimension3D;
    uint32_t maxImageDimensionCube;
    uint32_t maxImageArrayLayers;
    uint32_t maxTexelBufferElements;
    uint32_t maxUniformBufferRange;
    uint32_t maxStorageBufferRange;
    uint32_t maxPushConstantsSize;
    uint32_t maxMemoryAllocationCount;
    uint32_t maxSamplerAllocationCount;
    uint64_t bufferImageGranularity;
    uint64_t sparseAddressSpaceSize;
    uint32_t maxBoundDescriptorSets;
    uint32_t maxPerStageDescriptorSamplers;
    uint32_t maxPerStageDescriptorUniformBuffers;
    uint32_t maxPerStageDescriptorStorageBuffers;
    uint32_t maxPerStageDescriptorSampledImages;
    uint32_t maxPerStageDescriptorStorageImages;
    uint32_t maxPerStageDescriptorInputAttachments;
    uint32_t maxPerStageResources;
    uint32_t maxDescriptorSetSamplers;
    uint32_t maxDescriptorSetUniformBuffers;
    uint32_t maxDescriptorSetUniformBuffersDynamic;
    uint32_t maxDescriptorSetStorageBuffers;
    uint32_t maxDescriptorSetStorageBuffersDynamic;
    uint32_t maxDescriptorSetSampledImages;
    uint32_t maxDescriptorSetStorageImages;
    uint32_t maxDescriptorSetInputAttachments;
    uint32_t maxVertexInputAttributes;
    uint32_t maxVertexInputBindings;
    uint32_t maxVertexInputAttributeOffset;
    uint32_t maxVertexInputBindingStride;
    uint32_t maxVertexOutputComponents;
    uint32_t maxTessellationGenerationLevel;
    uint32_t maxTessellationPatchSize;
    uint32_t maxTessellationControlPerVertexInputComponents;
    uint32_t maxTessellationControlPerVertexOutputComponents;
    uint32_t maxTessellationControlPerPatchOutputComponents;
    uint32_t maxTessellationControlTotalOutputComponents;
    uint32_t maxTessellationEvaluationInputComponents;
    uint32_t maxTessellationEvaluationOutputComponents;
    uint32_t maxGeometryShaderInvocations;
    uint32_t maxGeometryInputComponents;
    uint32_t maxGeometryOutputComponents;
    uint32_t maxGeometryOutputVertices;
    uint32_t maxGeometryTotalOutputComponents;
    uint32_t maxFragmentInputComponents;
    uint32_t maxFragmentOutputAttachments;
    uint32_t maxFragmentDualSrcAttachments;
    uint32_t maxFragmentCombinedOutputResources;
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint32_t subPixelPrecisionBits;
    uint32_t subTexelPrecisionBits;
    uint32_t mipmapPrecisionBits;
    uint32_t maxDrawIndexedIndexValue;
    uint32_t maxDrawIndirectCount;
    float maxSamplerLodBias;
    float maxSamplerAnisotropy;
    uint32_t maxViewports;
    uint32_t maxViewportDimensions[2];
    float viewportBoundsRange[2];
    uint32_t viewportSubPixelBits;
    size_t minMemoryMapAlignment;
    uint64_t minTexelBufferOffsetAlignment;
    uint64_t minUniformBufferOffsetAlignment;
    uint64_t minStorageBufferOffsetAlignment;
    int32_t minTexelOffset;
    uint32_t maxTexelOffset;
    int32_t minTexelGatherOffset;
    uint32_t maxTexelGatherOffset;
    float minInterpolationOffset;
    float maxInterpolationOffset;
    uint32_t subPixelInterpolationOffsetBits;
    uint32_t maxFramebufferWidth;
    uint32_t maxFramebufferHeight;
    uint32_t maxFramebufferLayers;
    uint32_t framebufferColorSampleCounts;
    uint32_t framebufferDepthSampleCounts;
    uint32_t framebufferStencilSampleCounts;
    uint32_t framebufferNoAttachmentsSampleCounts;
    uint32_t maxColorAttachments;
    uint32_t sampledImageColorSampleCounts;
    uint32_t sampledImageIntegerSampleCounts;
    uint32_t sampledImageDepthSampleCounts;
    uint32_t sampledImageStencilSampleCounts;
    uint32_t storageImageSampleCounts;
    uint32_t maxSampleMaskWords;
    uint32_t timestampComputeAndGraphics;
    float timestampPeriod;
    uint32_t maxClipDistances;
    uint32_t maxCullDistances;
    uint32_t maxCombinedClipAndCullDistances;
    uint32_t discreteQueuePriorities;
    float pointSizeRange[2];
    float lineWidthRange[2];
    float pointSizeGranularity;
    float lineWidthGranularity;
    uint32_t strictLines;
    uint32_t standardSampleLocations;
    uint64_t optimalBufferCopyOffsetAlignment;
    uint64_t optimalBufferCopyRowPitchAlignment;
    uint64_t nonCoherentAtomSize;
} mll_VkPhysicalDeviceLimits;

typedef struct mll_VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    int32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    mll_VkPhysicalDeviceLimits limits;
    uint32_t sparseProperties[5];
} mll_VkPhysicalDeviceProperties;

typedef struct mll_VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
} mll_VkExtensionProperties;

typedef struct mll_VkPhysicalDeviceProperties2 {
    int32_t sType;
    void *pNext;
    mll_VkPhysicalDeviceProperties properties;
} mll_VkPhysicalDeviceProperties2;

typedef struct mll_VkPhysicalDeviceFloatControlsProperties {
    int32_t sType;
    void *pNext;
    int32_t denormBehaviorIndependence;
    int32_t roundingModeIndependence;
    uint32_t shaderSignedZeroInfNanPreserveFloat16;
    uint32_t shaderSignedZeroInfNanPreserveFloat32;
    uint32_t shaderSignedZeroInfNanPreserveFloat64;
    uint32_t shaderDenormPreserveFloat16;
    uint32_t shaderDenormPreserveFloat32;
    uint32_t shaderDenormPreserveFloat64;
    uint32_t shaderDenormFlushToZeroFloat16;
    uint32_t shaderDenormFlushToZeroFloat32;
    uint32_t shaderDenormFlushToZeroFloat64;
    uint32_t shaderRoundingModeRTEFloat16;
    uint32_t shaderRoundingModeRTEFloat32;
    uint32_t shaderRoundingModeRTEFloat64;
    uint32_t shaderRoundingModeRTZFloat16;
    uint32_t shaderRoundingModeRTZFloat32;
    uint32_t shaderRoundingModeRTZFloat64;
} mll_VkPhysicalDeviceFloatControlsProperties;

/* VK_KHR_maintenance3: trần của một lần cấp phát. */
typedef struct mll_VkPhysicalDeviceMaintenance3Properties {
    int32_t sType;
    void *pNext;
    uint32_t maxPerSetDescriptors;
    uint64_t maxMemoryAllocationSize;
} mll_VkPhysicalDeviceMaintenance3Properties;

/* VK_KHR_maintenance4: trần kích thước của một VkBuffer. */
typedef struct mll_VkPhysicalDeviceMaintenance4Properties {
    int32_t sType;
    void *pNext;
    uint64_t maxBufferSize;
} mll_VkPhysicalDeviceMaintenance4Properties;

/* Con trỏ hàm chung mà vkGetInstanceProcAddr trả; ép sang đúng chữ ký trước khi gọi. */
typedef void (*mll_PFN_vkVoidFunction)(void);
typedef void (*mll_PFN_vkGetPhysicalDeviceProperties2KHR)(mll_VkPhysicalDevice physical,
                                                          mll_VkPhysicalDeviceProperties2 *props);

typedef struct mll_VkQueueFamilyProperties {
    uint32_t queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} mll_VkQueueFamilyProperties;

typedef struct mll_VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    struct {
        uint32_t propertyFlags;
        uint32_t heapIndex;
    } memoryTypes[32];
    uint32_t memoryHeapCount;
    struct {
        uint64_t size;
        uint32_t flags;
    } memoryHeaps[16];
} mll_VkPhysicalDeviceMemoryProperties;

typedef struct mll_VkBufferCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    uint64_t size;
    uint32_t usage;
    int32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} mll_VkBufferCreateInfo;

typedef struct mll_VkMemoryRequirements {
    uint64_t size;
    uint64_t alignment;
    uint32_t memoryTypeBits;
} mll_VkMemoryRequirements;

typedef struct mll_VkMemoryAllocateInfo {
    int32_t sType;
    const void *pNext;
    uint64_t allocationSize;
    uint32_t memoryTypeIndex;
} mll_VkMemoryAllocateInfo;

typedef struct mll_VkShaderModuleCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    size_t codeSize;
    const uint32_t *pCode;
} mll_VkShaderModuleCreateInfo;

typedef struct mll_VkDescriptorSetLayoutBinding {
    uint32_t binding;
    int32_t descriptorType;
    uint32_t descriptorCount;
    uint32_t stageFlags;
    const uint64_t *pImmutableSamplers;
} mll_VkDescriptorSetLayoutBinding;

typedef struct mll_VkDescriptorSetLayoutCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t bindingCount;
    const mll_VkDescriptorSetLayoutBinding *pBindings;
} mll_VkDescriptorSetLayoutCreateInfo;

typedef struct mll_VkPushConstantRange {
    uint32_t stageFlags;
    uint32_t offset;
    uint32_t size;
} mll_VkPushConstantRange;

typedef struct mll_VkPipelineLayoutCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t setLayoutCount;
    const uint64_t *pSetLayouts;
    uint32_t pushConstantRangeCount;
    const mll_VkPushConstantRange *pPushConstantRanges;
} mll_VkPipelineLayoutCreateInfo;

typedef struct mll_VkPipelineShaderStageCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    int32_t stage;
    uint64_t module;
    const char *pName;
    const void *pSpecializationInfo;
} mll_VkPipelineShaderStageCreateInfo;

typedef struct mll_VkComputePipelineCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    mll_VkPipelineShaderStageCreateInfo stage;
    uint64_t layout;
    uint64_t basePipelineHandle;
    int32_t basePipelineIndex;
} mll_VkComputePipelineCreateInfo;

typedef struct mll_VkDescriptorPoolSize {
    int32_t type;
    uint32_t descriptorCount;
} mll_VkDescriptorPoolSize;

typedef struct mll_VkDescriptorPoolCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const mll_VkDescriptorPoolSize *pPoolSizes;
} mll_VkDescriptorPoolCreateInfo;

typedef struct mll_VkDescriptorSetAllocateInfo {
    int32_t sType;
    const void *pNext;
    uint64_t descriptorPool;
    uint32_t descriptorSetCount;
    const uint64_t *pSetLayouts;
} mll_VkDescriptorSetAllocateInfo;

typedef struct mll_VkDescriptorBufferInfo {
    uint64_t buffer;
    uint64_t offset;
    uint64_t range;
} mll_VkDescriptorBufferInfo;

typedef struct mll_VkWriteDescriptorSet {
    int32_t sType;
    const void *pNext;
    uint64_t dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    int32_t descriptorType;
    const void *pImageInfo;
    const mll_VkDescriptorBufferInfo *pBufferInfo;
    const uint64_t *pTexelBufferView;
} mll_VkWriteDescriptorSet;

typedef struct mll_VkCommandPoolCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    uint32_t queueFamilyIndex;
} mll_VkCommandPoolCreateInfo;

typedef struct mll_VkCommandBufferAllocateInfo {
    int32_t sType;
    const void *pNext;
    uint64_t commandPool;
    int32_t level;
    uint32_t commandBufferCount;
} mll_VkCommandBufferAllocateInfo;

typedef struct mll_VkCommandBufferBeginInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
    const void *pInheritanceInfo;
} mll_VkCommandBufferBeginInfo;

typedef struct mll_VkMemoryBarrier {
    int32_t sType;
    const void *pNext;
    uint32_t srcAccessMask;
    uint32_t dstAccessMask;
} mll_VkMemoryBarrier;

typedef struct mll_VkFenceCreateInfo {
    int32_t sType;
    const void *pNext;
    uint32_t flags;
} mll_VkFenceCreateInfo;

typedef struct mll_VkSubmitInfo {
    int32_t sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const uint64_t *pWaitSemaphores;
    const uint32_t *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const mll_VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const uint64_t *pSignalSemaphores;
} mll_VkSubmitInfo;

#ifndef MLL_VK_ABI_NO_PROTOTYPES
/* Tham số cấp phát (VkAllocationCallbacks) luôn là NULL nên khai const void *. */
int32_t vkCreateInstance(const mll_VkInstanceCreateInfo *info, const void *alloc,
                         mll_VkInstance *instance);
void vkDestroyInstance(mll_VkInstance instance, const void *alloc);
int32_t vkEnumeratePhysicalDevices(mll_VkInstance instance, uint32_t *count,
                                   mll_VkPhysicalDevice *devices);
void vkGetPhysicalDeviceProperties(mll_VkPhysicalDevice physical,
                                   mll_VkPhysicalDeviceProperties *props);
int32_t vkEnumerateDeviceExtensionProperties(mll_VkPhysicalDevice physical, const char *layer,
                                             uint32_t *count,
                                             mll_VkExtensionProperties *properties);
mll_PFN_vkVoidFunction vkGetInstanceProcAddr(mll_VkInstance instance, const char *name);
void vkGetPhysicalDeviceQueueFamilyProperties(mll_VkPhysicalDevice physical, uint32_t *count,
                                              mll_VkQueueFamilyProperties *families);
void vkGetPhysicalDeviceMemoryProperties(mll_VkPhysicalDevice physical,
                                         mll_VkPhysicalDeviceMemoryProperties *props);
int32_t vkCreateDevice(mll_VkPhysicalDevice physical, const mll_VkDeviceCreateInfo *info,
                       const void *alloc, mll_VkDevice *device);
void vkDestroyDevice(mll_VkDevice device, const void *alloc);
void vkGetDeviceQueue(mll_VkDevice device, uint32_t family, uint32_t index, mll_VkQueue *queue);
int32_t vkCreateBuffer(mll_VkDevice device, const mll_VkBufferCreateInfo *info, const void *alloc,
                       uint64_t *buffer);
void vkDestroyBuffer(mll_VkDevice device, uint64_t buffer, const void *alloc);
void vkGetBufferMemoryRequirements(mll_VkDevice device, uint64_t buffer,
                                   mll_VkMemoryRequirements *reqs);
int32_t vkAllocateMemory(mll_VkDevice device, const mll_VkMemoryAllocateInfo *info,
                         const void *alloc, uint64_t *memory);
void vkFreeMemory(mll_VkDevice device, uint64_t memory, const void *alloc);
int32_t vkBindBufferMemory(mll_VkDevice device, uint64_t buffer, uint64_t memory, uint64_t offset);
int32_t vkMapMemory(mll_VkDevice device, uint64_t memory, uint64_t offset, uint64_t size,
                    uint32_t flags, void **data);
int32_t vkCreateShaderModule(mll_VkDevice device, const mll_VkShaderModuleCreateInfo *info,
                             const void *alloc, uint64_t *module);
void vkDestroyShaderModule(mll_VkDevice device, uint64_t module, const void *alloc);
int32_t vkCreateDescriptorSetLayout(mll_VkDevice device,
                                    const mll_VkDescriptorSetLayoutCreateInfo *info,
                                    const void *alloc, uint64_t *layout);
void vkDestroyDescriptorSetLayout(mll_VkDevice device, uint64_t layout, const void *alloc);
int32_t vkCreatePipelineLayout(mll_VkDevice device, const mll_VkPipelineLayoutCreateInfo *info,
                               const void *alloc, uint64_t *layout);
void vkDestroyPipelineLayout(mll_VkDevice device, uint64_t layout, const void *alloc);
int32_t vkCreateComputePipelines(mll_VkDevice device, uint64_t cache, uint32_t count,
                                 const mll_VkComputePipelineCreateInfo *infos, const void *alloc,
                                 uint64_t *pipelines);
void vkDestroyPipeline(mll_VkDevice device, uint64_t pipeline, const void *alloc);
int32_t vkCreateDescriptorPool(mll_VkDevice device, const mll_VkDescriptorPoolCreateInfo *info,
                               const void *alloc, uint64_t *pool);
void vkDestroyDescriptorPool(mll_VkDevice device, uint64_t pool, const void *alloc);
int32_t vkAllocateDescriptorSets(mll_VkDevice device, const mll_VkDescriptorSetAllocateInfo *info,
                                 uint64_t *sets);
void vkUpdateDescriptorSets(mll_VkDevice device, uint32_t write_count,
                            const mll_VkWriteDescriptorSet *writes, uint32_t copy_count,
                            const void *copies);
int32_t vkCreateCommandPool(mll_VkDevice device, const mll_VkCommandPoolCreateInfo *info,
                            const void *alloc, uint64_t *pool);
void vkDestroyCommandPool(mll_VkDevice device, uint64_t pool, const void *alloc);
int32_t vkAllocateCommandBuffers(mll_VkDevice device, const mll_VkCommandBufferAllocateInfo *info,
                                 mll_VkCommandBuffer *buffers);
int32_t vkResetCommandBuffer(mll_VkCommandBuffer cmd, uint32_t flags);
int32_t vkBeginCommandBuffer(mll_VkCommandBuffer cmd, const mll_VkCommandBufferBeginInfo *info);
int32_t vkEndCommandBuffer(mll_VkCommandBuffer cmd);
void vkCmdBindPipeline(mll_VkCommandBuffer cmd, int32_t bind_point, uint64_t pipeline);
void vkCmdBindDescriptorSets(mll_VkCommandBuffer cmd, int32_t bind_point, uint64_t layout,
                             uint32_t first_set, uint32_t set_count, const uint64_t *sets,
                             uint32_t dynamic_count, const uint32_t *dynamic_offsets);
void vkCmdPushConstants(mll_VkCommandBuffer cmd, uint64_t layout, uint32_t stages, uint32_t offset,
                        uint32_t size, const void *values);
void vkCmdDispatch(mll_VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z);
void vkCmdPipelineBarrier(mll_VkCommandBuffer cmd, uint32_t src_stages, uint32_t dst_stages,
                          uint32_t dependency_flags, uint32_t memory_count,
                          const mll_VkMemoryBarrier *memory, uint32_t buffer_count,
                          const void *buffers, uint32_t image_count, const void *images);
int32_t vkCreateFence(mll_VkDevice device, const mll_VkFenceCreateInfo *info, const void *alloc,
                      uint64_t *fence);
void vkDestroyFence(mll_VkDevice device, uint64_t fence, const void *alloc);
int32_t vkResetFences(mll_VkDevice device, uint32_t count, const uint64_t *fences);
int32_t vkQueueSubmit(mll_VkQueue queue, uint32_t count, const mll_VkSubmitInfo *submits,
                      uint64_t fence);
int32_t vkWaitForFences(mll_VkDevice device, uint32_t count, const uint64_t *fences,
                        uint32_t wait_all, uint64_t timeout_ns);
#endif /* MLL_VK_ABI_NO_PROTOTYPES */

#endif /* MLL_VK_ABI_H */
