/* The slice of the Vulkan 1.2 API that vulkan_hal.c uses, declared here so building needs no
 * SDK (the loader is opened at run time). Layouts as in vulkan_core.h; bool-only feature
 * structs are arrays indexed by field position. */
#ifndef ZINC_VK_DEFS_H
#define ZINC_VK_DEFS_H
#include <stddef.h>
#include <stdint.h>

typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T *VkDevice;
typedef struct VkQueue_T *VkQueue;
typedef struct VkCommandBuffer_T *VkCommandBuffer;
typedef uint64_t VkBuffer, VkDeviceMemory, VkShaderModule, VkPipeline, VkPipelineLayout, VkCommandPool, VkSemaphore, VkQueryPool;
typedef uint32_t VkBool32;
typedef int VkResult;
typedef void (*PFN_vkVoid)(void);
#define HDR int sType; const void *pNext

typedef struct { uint32_t a0[8], maxPushConstantsSize, maxMemoryAllocationCount, a1; uint64_t a2[2];
    uint32_t a3[38], maxComputeSharedMemorySize, maxComputeWorkGroupCount[3], maxComputeWorkGroupInvocations,
        maxComputeWorkGroupSize[3], a4[13]; uint64_t a5[4]; uint32_t a6[22]; float timestampPeriod;
    uint32_t a7[12]; uint64_t a8[3]; } VkPhysicalDeviceLimits;
typedef struct { uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType; char deviceName[256];
    uint8_t uuid[16]; VkPhysicalDeviceLimits limits; VkBool32 sparse[5]; } VkPhysicalDeviceProperties;
typedef struct { HDR; VkPhysicalDeviceProperties properties; } VkPhysicalDeviceProperties2;
typedef struct { HDR; uint32_t subgroupSize, supportedStages, supportedOperations; VkBool32 quadAll; } VkPhysicalDeviceSubgroupProperties;
typedef struct { HDR; uint32_t minSubgroupSize, maxSubgroupSize, maxComputeWorkgroupSubgroups, requiredSubgroupSizeStages; } VkPhysicalDeviceSubgroupSizeControlProperties;
typedef struct { HDR; int driverID; char driverName[256], driverInfo[256]; uint8_t conformance[4]; } VkPhysicalDeviceDriverProperties;
typedef struct { HDR; uint64_t minImportedHostPointerAlignment; } VkPhysicalDeviceExternalMemoryHostPropertiesEXT;

typedef struct { HDR; VkBool32 f[55]; } VkPhysicalDeviceFeatures2;
enum { F_shaderInt64 = 40, F_shaderInt16 = 41 };
typedef struct { HDR; VkBool32 f[12]; } VkPhysicalDeviceVulkan11Features;
enum { F11_storageBuffer16BitAccess = 0 };
typedef struct { HDR; VkBool32 f[47]; } VkPhysicalDeviceVulkan12Features;
enum { F12_storageBuffer8BitAccess = 2, F12_shaderFloat16 = 7, F12_shaderInt8 = 8, F12_hostQueryReset = 36, F12_timelineSemaphore = 37, F12_bufferDeviceAddress = 38,
    F12_vulkanMemoryModel = 41, F12_vulkanMemoryModelDeviceScope = 42 };
typedef struct { HDR; VkBool32 f[15]; } VkPhysicalDeviceVulkan13Features;
enum { F13_subgroupSizeControl = 7, F13_computeFullSubgroups = 8, F13_shaderIntegerDotProduct = 13 };
typedef struct { HDR; VkBool32 f[2]; } VkPhysicalDeviceCooperativeMatrixFeaturesKHR;
typedef struct { HDR; uint32_t MSize, NSize, KSize, AType, BType, CType, ResultType; VkBool32 saturatingAccumulation; uint32_t scope; } VkCooperativeMatrixPropertiesKHR;
enum { COMPONENT_FLOAT16 = 0, COMPONENT_FLOAT32 = 1, COMPONENT_SINT8 = 3, COMPONENT_SINT32 = 5, SCOPE_SUBGROUP = 3 };

typedef struct { uint32_t propertyFlags, heapIndex; } VkMemoryType;
typedef struct { uint64_t size; uint32_t flags; } VkMemoryHeap;
typedef struct { uint32_t memoryTypeCount; VkMemoryType memoryTypes[32]; uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16]; } VkPhysicalDeviceMemoryProperties;
typedef struct { HDR; VkPhysicalDeviceMemoryProperties memoryProperties; } VkPhysicalDeviceMemoryProperties2;
typedef struct { HDR; uint64_t heapBudget[16], heapUsage[16]; } VkPhysicalDeviceMemoryBudgetPropertiesEXT;
typedef struct { uint32_t queueFlags, queueCount, timestampValidBits, granularity[3]; } VkQueueFamilyProperties;
typedef struct { char extensionName[256]; uint32_t specVersion; } VkExtensionProperties;

typedef struct { HDR; const char *pApplicationName; uint32_t applicationVersion; const char *pEngineName; uint32_t engineVersion, apiVersion; } VkApplicationInfo;
typedef struct { HDR; uint32_t flags; const VkApplicationInfo *pApplicationInfo; uint32_t enabledLayerCount; const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames; } VkInstanceCreateInfo;
typedef struct { HDR; uint32_t flags, queueFamilyIndex, queueCount; const float *pQueuePriorities; } VkDeviceQueueCreateInfo;
typedef struct { HDR; uint32_t flags, queueCreateInfoCount; const VkDeviceQueueCreateInfo *pQueueCreateInfos; uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames; uint32_t enabledExtensionCount; const char *const *ppEnabledExtensionNames; const void *pEnabledFeatures; } VkDeviceCreateInfo;

typedef struct { HDR; uint32_t flags; uint64_t size; uint32_t usage, sharingMode, queueFamilyIndexCount; const uint32_t *pQueueFamilyIndices; } VkBufferCreateInfo;
typedef struct { uint64_t size, alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;
typedef struct { HDR; uint64_t allocationSize; uint32_t memoryTypeIndex; } VkMemoryAllocateInfo;
typedef struct { HDR; uint32_t flags, deviceMask; } VkMemoryAllocateFlagsInfo;
typedef struct { HDR; VkBuffer buffer; } VkBufferDeviceAddressInfo;
typedef struct { HDR; uint32_t handleType; void *pHostPointer; } VkImportMemoryHostPointerInfoEXT;
typedef struct { HDR; uint32_t memoryTypeBits; } VkMemoryHostPointerPropertiesEXT;
typedef struct { HDR; uint32_t handleTypes; } VkExternalMemoryBufferCreateInfo;

typedef struct { HDR; uint32_t flags; size_t codeSize; const uint32_t *pCode; } VkShaderModuleCreateInfo;
typedef struct { uint32_t stageFlags, offset, size; } VkPushConstantRange;
typedef struct { HDR; uint32_t flags, setLayoutCount; const uint64_t *pSetLayouts; uint32_t pushConstantRangeCount; const VkPushConstantRange *pPushConstantRanges; } VkPipelineLayoutCreateInfo;
typedef struct { uint32_t constantID, offset; size_t size; } VkSpecializationMapEntry;
typedef struct { uint32_t mapEntryCount; const VkSpecializationMapEntry *pMapEntries; size_t dataSize; const void *pData; } VkSpecializationInfo;
typedef struct { HDR; uint32_t flags, stage; VkShaderModule module; const char *pName; const VkSpecializationInfo *pSpecializationInfo; } VkPipelineShaderStageCreateInfo;
typedef struct { HDR; uint32_t requiredSubgroupSize; } VkPipelineShaderStageRequiredSubgroupSizeCreateInfo;
typedef struct { HDR; uint32_t flags; VkPipelineShaderStageCreateInfo stage; VkPipelineLayout layout; VkPipeline basePipelineHandle; int32_t basePipelineIndex; } VkComputePipelineCreateInfo;

typedef struct { HDR; uint32_t flags, queueFamilyIndex; } VkCommandPoolCreateInfo;
typedef struct { HDR; VkCommandPool commandPool; uint32_t level, commandBufferCount; } VkCommandBufferAllocateInfo;
typedef struct { HDR; uint32_t flags; const void *pInheritanceInfo; } VkCommandBufferBeginInfo;
typedef struct { HDR; uint32_t srcAccessMask, dstAccessMask; } VkMemoryBarrier;
typedef struct { uint64_t srcOffset, dstOffset, size; } VkBufferCopy;
typedef struct { HDR; uint32_t waitSemaphoreCount; const VkSemaphore *pWaitSemaphores; const uint32_t *pWaitDstStageMask; uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers; uint32_t signalSemaphoreCount; const VkSemaphore *pSignalSemaphores; } VkSubmitInfo;
typedef struct { HDR; uint32_t waitSemaphoreValueCount; const uint64_t *pWaitSemaphoreValues; uint32_t signalSemaphoreValueCount; const uint64_t *pSignalSemaphoreValues; } VkTimelineSemaphoreSubmitInfo;
typedef struct { HDR; uint32_t semaphoreType; uint64_t initialValue; } VkSemaphoreTypeCreateInfo;
typedef struct { HDR; uint32_t flags; } VkSemaphoreCreateInfo;
typedef struct { HDR; uint32_t flags, semaphoreCount; const VkSemaphore *pSemaphores; const uint64_t *pValues; } VkSemaphoreWaitInfo;
typedef struct { HDR; uint32_t flags, queryType, queryCount, pipelineStatistics; } VkQueryPoolCreateInfo;
/* VK_KHR_pipeline_executable_properties (only when ZINC_VK_ISA=<dir> asks for it) */
typedef struct { HDR; VkBool32 pipelineExecutableInfo; } VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR;
typedef struct { HDR; VkPipeline pipeline; } VkPipelineInfoKHR;
typedef struct { HDR; uint32_t stages; char name[256], description[256]; uint32_t subgroupSize; } VkPipelineExecutablePropertiesKHR;
typedef struct { HDR; VkPipeline pipeline; uint32_t executableIndex; } VkPipelineExecutableInfoKHR;
typedef struct { HDR; char name[256], description[256]; int32_t format; union { VkBool32 b32; int64_t i64; uint64_t u64; double f64; } value; } VkPipelineExecutableStatisticKHR;
typedef struct { HDR; char name[256], description[256]; VkBool32 isText; size_t dataSize; void *pData; } VkPipelineExecutableInternalRepresentationKHR;

enum { /* sType */
    ST_APPLICATION_INFO = 0, ST_INSTANCE_CREATE_INFO = 1, ST_DEVICE_QUEUE_CREATE_INFO = 2, ST_DEVICE_CREATE_INFO = 3, ST_SUBMIT_INFO = 4,
    ST_MEMORY_ALLOCATE_INFO = 5, ST_SEMAPHORE_CREATE_INFO = 9, ST_QUERY_POOL_CREATE_INFO = 11, ST_BUFFER_CREATE_INFO = 12,
    ST_SHADER_MODULE_CREATE_INFO = 16, ST_PIPELINE_SHADER_STAGE_CREATE_INFO = 18, ST_COMPUTE_PIPELINE_CREATE_INFO = 29,
    ST_PIPELINE_LAYOUT_CREATE_INFO = 30, ST_COMMAND_POOL_CREATE_INFO = 39, ST_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    ST_COMMAND_BUFFER_BEGIN_INFO = 42, ST_MEMORY_BARRIER = 46, ST_VULKAN_1_1_FEATURES = 49, ST_VULKAN_1_2_FEATURES = 51,
    ST_VULKAN_1_3_FEATURES = 53, ST_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000, ST_FEATURES_2 = 1000059000,
    ST_PROPERTIES_2 = 1000059001, ST_MEMORY_PROPERTIES_2 = 1000059006, ST_EXTERNAL_MEMORY_BUFFER_CREATE_INFO = 1000072000,
    ST_SUBGROUP_PROPERTIES = 1000094000, ST_IMPORT_MEMORY_HOST_POINTER_INFO = 1000178000,
    ST_MEMORY_HOST_POINTER_PROPERTIES = 1000178001, ST_EXTERNAL_MEMORY_HOST_PROPERTIES = 1000178002,
    ST_DRIVER_PROPERTIES = 1000196000, ST_SEMAPHORE_TYPE_CREATE_INFO = 1000207002, ST_TIMELINE_SEMAPHORE_SUBMIT_INFO = 1000207003,
    ST_SEMAPHORE_WAIT_INFO = 1000207004, ST_SUBGROUP_SIZE_CONTROL_PROPERTIES = 1000225000,
    ST_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001, ST_MEMORY_BUDGET_PROPERTIES = 1000237000,
    ST_BUFFER_DEVICE_ADDRESS_INFO = 1000244001, ST_COOPERATIVE_MATRIX_FEATURES = 1000506000, ST_COOPERATIVE_MATRIX_PROPERTIES = 1000506001,
    ST_PEXEC_FEATURES = 1000269000, ST_PIPELINE_INFO = 1000269001, ST_PEXEC_PROPERTIES = 1000269002, ST_PEXEC_INFO = 1000269003,
    ST_PEXEC_STATISTIC = 1000269004, ST_PEXEC_INTERNAL_REPRESENTATION = 1000269005,
};

enum {
    MEM_DEVICE_LOCAL = 1, MEM_HOST_VISIBLE = 2, MEM_HOST_COHERENT = 4, MEM_HOST_CACHED = 8, HEAP_DEVICE_LOCAL = 1,
    QUEUE_GRAPHICS = 1, QUEUE_COMPUTE = 2, QUEUE_TRANSFER = 4, USAGE_TRANSFER_SRC = 1, USAGE_TRANSFER_DST = 2, USAGE_STORAGE = 0x20,
    USAGE_DEVICE_ADDRESS = 0x20000, ALLOC_DEVICE_ADDRESS = 2, HOST_ALLOCATION_HANDLE = 0x80,
    STAGE_COMPUTE_SHADER = 0x800, STAGE_TRANSFER = 0x1000, STAGE_BOTTOM = 0x2000, STAGE_HOST = 0x4000, STAGE_ALL = 0x10000,
    ACCESS_SHADER_READ = 0x20, ACCESS_SHADER_WRITE = 0x40, ACCESS_TRANSFER_READ = 0x800, ACCESS_TRANSFER_WRITE = 0x1000,
    ACCESS_HOST_READ = 0x2000, ACCESS_HOST_WRITE = 0x4000, SHADER_STAGE_COMPUTE = 0x20, BIND_COMPUTE = 1,
    POOL_RESET_COMMAND_BUFFER = 2, CB_ONE_TIME = 1, SEMAPHORE_TIMELINE = 1, QUERY_TIMESTAMP = 2, QUERY_RESULT_64 = 1,
    QUERY_RESULT_WAIT = 2, DEVICE_DISCRETE = 2, DEVICE_INTEGRATED = 1, VK_TIMEOUT = 2,
    PIPE_CREATE_CAPTURE_STATISTICS = 0x40, PIPE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS = 0x80,
};
#define VK_API(maj, min) (((uint32_t)(maj) << 22) | ((uint32_t)(min) << 12))
#undef HDR
#endif
