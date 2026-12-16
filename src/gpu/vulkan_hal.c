/* Vulkan backend (AMD, Intel, any Vulkan 1.2 GPU): the loader is opened at run time, so
 * building needs no SDK. Device pointers are buffer device addresses; a kernel's CUDA
 * parameters are its push constants (layout read from the SPIR-V). A stream records into a
 * command buffer with a barrier before each command (CUDA's in-order streams) and submits
 * every 64 commands or at a sync; its timeline semaphore counts submissions. One translation
 * unit: vulkan_buf.c (buffers, streams, events), vulkan_xfer.c (host <-> device) and
 * vulkan_kern.c (kernels) are included below. */
#if !defined(__APPLE__)
#include "vulkan_os.h"
#include "vk_defs.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef VkCommandBuffer CB;
typedef VkPhysicalDevice PD;
typedef const void *A; /* allocation callbacks (always NULL) */
#define FNS(X)                                                                                                         \
    X(void, vkGetPhysicalDeviceProperties2, (PD, VkPhysicalDeviceProperties2 *))                                       \
    X(void, vkGetPhysicalDeviceFeatures2, (PD, VkPhysicalDeviceFeatures2 *))                                           \
    X(void, vkGetPhysicalDeviceMemoryProperties2, (PD, VkPhysicalDeviceMemoryProperties2 *))                           \
    X(void, vkGetPhysicalDeviceQueueFamilyProperties, (PD, uint32_t *, VkQueueFamilyProperties *))                     \
    X(VkResult, vkEnumerateDeviceExtensionProperties, (PD, const char *, uint32_t *, VkExtensionProperties *))         \
    X(VkResult, vkEnumeratePhysicalDevices, (VkInstance, uint32_t *, PD *))                                            \
    X(VkResult, vkCreateDevice, (PD, const VkDeviceCreateInfo *, A, VkDevice *))                                       \
    X(void, vkDestroyInstance, (VkInstance, A))                                                                        \
    X(VkResult, vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, (PD, uint32_t *, VkCooperativeMatrixPropertiesKHR *)) \
    X(PFN_vkVoid, vkGetDeviceProcAddr, (VkDevice, const char *))
#define DFNS(X)                                                                                                        \
    X(void, vkGetDeviceQueue, (VkDevice, uint32_t, uint32_t, VkQueue *))                                               \
    X(VkResult, vkDeviceWaitIdle, (VkDevice))                                                                          \
    X(void, vkDestroyDevice, (VkDevice, A))                                                                            \
    X(VkResult, vkCreateBuffer, (VkDevice, const VkBufferCreateInfo *, A, VkBuffer *))                                 \
    X(void, vkDestroyBuffer, (VkDevice, VkBuffer, A))                                                                  \
    X(void, vkGetBufferMemoryRequirements, (VkDevice, VkBuffer, VkMemoryRequirements *))                               \
    X(VkResult, vkAllocateMemory, (VkDevice, const VkMemoryAllocateInfo *, A, VkDeviceMemory *))                       \
    X(void, vkFreeMemory, (VkDevice, VkDeviceMemory, A))                                                               \
    X(VkResult, vkBindBufferMemory, (VkDevice, VkBuffer, VkDeviceMemory, uint64_t))                                    \
    X(VkResult, vkMapMemory, (VkDevice, VkDeviceMemory, uint64_t, uint64_t, uint32_t, void **))                        \
    X(uint64_t, vkGetBufferDeviceAddress, (VkDevice, const VkBufferDeviceAddressInfo *))                               \
    X(VkResult, vkCreateShaderModule, (VkDevice, const VkShaderModuleCreateInfo *, A, VkShaderModule *))               \
    X(VkResult, vkCreatePipelineLayout, (VkDevice, const VkPipelineLayoutCreateInfo *, A, VkPipelineLayout *))         \
    X(VkResult, vkCreateComputePipelines, (VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo *, A, VkPipeline *)) \
    X(VkResult, vkCreateCommandPool, (VkDevice, const VkCommandPoolCreateInfo *, A, VkCommandPool *))                  \
    X(void, vkDestroyCommandPool, (VkDevice, VkCommandPool, A))                                                        \
    X(VkResult, vkAllocateCommandBuffers, (VkDevice, const VkCommandBufferAllocateInfo *, CB *))                       \
    X(VkResult, vkBeginCommandBuffer, (CB, const VkCommandBufferBeginInfo *))                                          \
    X(VkResult, vkEndCommandBuffer, (CB))                                                                              \
    X(VkResult, vkResetCommandBuffer, (CB, uint32_t))                                                                  \
    X(void, vkCmdBindPipeline, (CB, uint32_t, VkPipeline))                                                             \
    X(void, vkCmdPushConstants, (CB, VkPipelineLayout, uint32_t, uint32_t, uint32_t, const void *))                    \
    X(void, vkCmdDispatch, (CB, uint32_t, uint32_t, uint32_t))                                                         \
    X(void, vkCmdPipelineBarrier, (CB, uint32_t, uint32_t, uint32_t, uint32_t, const VkMemoryBarrier *, uint32_t, A, uint32_t, A)) \
    X(void, vkCmdCopyBuffer, (CB, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *))                                 \
    X(VkResult, vkQueueSubmit, (VkQueue, uint32_t, const VkSubmitInfo *, uint64_t))                                    \
    X(VkResult, vkCreateSemaphore, (VkDevice, const VkSemaphoreCreateInfo *, A, VkSemaphore *))                        \
    X(VkResult, vkGetSemaphoreCounterValue, (VkDevice, VkSemaphore, uint64_t *))                                       \
    X(VkResult, vkCreateQueryPool, (VkDevice, const VkQueryPoolCreateInfo *, A, VkQueryPool *))                        \
    X(void, vkCmdResetQueryPool, (CB, VkQueryPool, uint32_t, uint32_t))                                                \
    X(void, vkCmdWriteTimestamp, (CB, uint32_t, VkQueryPool, uint32_t))                                                \
    X(VkResult, vkGetQueryPoolResults, (VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void *, uint64_t, uint32_t)) \
    X(void, vkDestroyQueryPool, (VkDevice, VkQueryPool, A)) \
    X(VkResult, vkGetMemoryHostPointerPropertiesEXT, (VkDevice, uint32_t, const void *, VkMemoryHostPointerPropertiesEXT *))
#define DECL(r, f, args) static r(*f) args;
FNS(DECL)
DFNS(DECL)
static PFN_vkVoid (*getInstanceProcAddr)(VkInstance, const char *);
static VkResult (*createInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);

static Mutex mu = MUTEX_INIT;
static VkInstance inst;
static VkPhysicalDevice pds[16], pd;
static int npd, cur = -1;
static VkDevice dev;
static VkQueue queue, xfer_queue;
static uint32_t qfam, xfer_fam, ts_bits, xfer_ts_bits;
static VkPhysicalDeviceProperties2 props;
static int driver_id; /* VkDriverId: 1 is AMD's proprietary driver (Windows) */
static VkPhysicalDeviceMemoryProperties2 memp;
static uint32_t sg_min, sg_max, sg_size, sg_stages;
static bool has_dot, has_sgctl, has_budget, has_coop, has_coop_f16, has_hostmem, has_bf16, sg32;
static bool isa_on; /* ZINC_VK_ISA asked and the driver offers pipeline executable properties */
static uint32_t coop_k; /* int8 cooperative matrices 16 x 16 x coop_k (16 or 32), when has_coop */
static uint64_t host_align;
static char driver[256];
static int eager = 4; /* ZINC_VK_EAGER: commands before an early submit (0: none) */

static double wait_limit_s(void) { // default 30, as cuda_hal.c
    const char *v = getenv("ZINC_GPU_TIMEOUT_S");
    double l = v ? atof(v) : 30.0;
    return l <= 0 ? 1e18 : l;
}

/* ---- device choice: discrete GPUs first, then integrated; ZINC_VK_DEVICE=index or name ---- */
static bool has_ext(VkPhysicalDevice p, const char *name) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(p, NULL, &n, NULL);
    VkExtensionProperties *e = calloc(n ? n : 1, sizeof *e);
    vkEnumerateDeviceExtensionProperties(p, NULL, &n, e);
    bool ok = false;
    for (uint32_t i = 0; i < n && !ok; i++) ok = !strcmp(e[i].extensionName, name);
    free(e);
    return ok;
}

static void dev_props(VkPhysicalDevice p, VkPhysicalDeviceProperties2 *o) {
    memset(o, 0, sizeof *o);
    o->sType = ST_PROPERTIES_2;
    vkGetPhysicalDeviceProperties2(p, o);
}

static bool open_instance(void) {
    if (inst) return true;
    if (getenv("ZINC_GPU") && !strcmp(getenv("ZINC_GPU"), "cpu")) return false;
    void *lib = lib_open();
    if (!lib) return false;
    getInstanceProcAddr = (PFN_vkVoid(*)(VkInstance, const char *))lib_sym(lib, "vkGetInstanceProcAddr");
    if (!getInstanceProcAddr) return false;
    createInstance = (VkResult(*)(const VkInstanceCreateInfo *, const void *, VkInstance *))getInstanceProcAddr(NULL, "vkCreateInstance");
    VkApplicationInfo app = { ST_APPLICATION_INFO, NULL, "zn", 1, "ZInC", 1, VK_API(1, 3) };
    const char *layer = "VK_LAYER_KHRONOS_validation";
    bool val = getenv("ZINC_VK_VALIDATE") != NULL;
    VkInstanceCreateInfo ci = { ST_INSTANCE_CREATE_INFO, NULL, 0, &app, val ? 1u : 0u, &layer, 0, NULL };
    if (!createInstance || createInstance(&ci, NULL, &inst) != 0) return inst = NULL, false;
#define LOAD(r, f, args) f = (r(*) args)getInstanceProcAddr(inst, #f);
    FNS(LOAD)
    uint32_t n = 16;
    VkPhysicalDevice all[16];
    if (!vkEnumeratePhysicalDevices || vkEnumeratePhysicalDevices(inst, &n, all) < 0) return false;
    for (int pass = 0; pass < 3; pass++) /* discrete, integrated, the rest */
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties2 p;
            dev_props(all[i], &p);
            uint32_t t = p.properties.deviceType;
            int k = t == DEVICE_DISCRETE ? 0 : t == DEVICE_INTEGRATED ? 1 : 2;
            if (k == pass && p.properties.apiVersion >= VK_API(1, 2)) pds[npd++] = all[i];
        }
    const char *want = getenv("ZINC_VK_DEVICE");
    if (want && *want) { /* move the named device to the front */
        int hit = -1;
        char *end;
        long idx = strtol(want, &end, 10);
        if (!*end && idx >= 0 && idx < npd) hit = (int)idx;
        for (int i = 0; i < npd && hit < 0; i++) {
            VkPhysicalDeviceProperties2 p;
            dev_props(pds[i], &p);
            if (has_name(p.properties.deviceName, want)) hit = i;
        }
        if (hit > 0) {
            VkPhysicalDevice h = pds[hit];
            memmove(pds + 1, pds, (size_t)hit * sizeof *pds);
            pds[0] = h;
        }
    }
    return npd > 0;
}

int zinc_vk_device_count(void) {
    lock(&mu);
    int n = open_instance() ? npd : 0;
    unlock(&mu);
    return n;
}

/* Per-device facts for one enumerated device (zn doctor + auto-pick): the
 * largest device-local heap and its budget, the type class (0 discrete,
 * 1 integrated, 2 other), API version. No logical device is created. */
typedef struct {
    char name[128];
    uint64_t vram_total, vram_free;
    int cc_major, cc_minor, rank;
    bool usable;
} VkDevInfo;

bool zinc_vk_device_info(int ordinal, VkDevInfo *o) {
    lock(&mu);
    bool ok = false;
    if (open_instance() && o && ordinal >= 0 && ordinal < npd) {
        memset(o, 0, sizeof *o);
        VkPhysicalDeviceProperties2 p;
        dev_props(pds[ordinal], &p);
        snprintf(o->name, sizeof o->name, "%s", p.properties.deviceName);
        o->cc_major = (int)(p.properties.apiVersion >> 22);
        o->cc_minor = (int)(p.properties.apiVersion >> 12 & 0x3ff);
        uint32_t t = p.properties.deviceType;
        o->rank = t == DEVICE_DISCRETE ? 0 : t == DEVICE_INTEGRATED ? 1 : 2;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b = { ST_MEMORY_BUDGET_PROPERTIES, NULL, {0}, {0} };
        bool budget = has_ext(pds[ordinal], "VK_EXT_memory_budget");
        VkPhysicalDeviceMemoryProperties2 m = { ST_MEMORY_PROPERTIES_2, budget ? &b : NULL, {0} };
        vkGetPhysicalDeviceMemoryProperties2(pds[ordinal], &m);
        for (uint32_t i = 0; i < m.memoryProperties.memoryHeapCount; i++) {
            if (!(m.memoryProperties.memoryHeaps[i].flags & HEAP_DEVICE_LOCAL)) continue;
            uint64_t sz = m.memoryProperties.memoryHeaps[i].size;
            if (sz <= o->vram_total) continue;
            o->vram_total = sz;
            o->vram_free = budget && b.heapBudget[i] > b.heapUsage[i] ? b.heapBudget[i] - b.heapUsage[i] : sz;
        }
        o->usable = p.properties.apiVersion >= VK_API(1, 2);
        ok = true;
    }
    unlock(&mu);
    return ok;
}

static uint32_t pick_type(uint32_t bits, uint32_t want, uint32_t prefer) {
    VkPhysicalDeviceMemoryProperties *m = &memp.memoryProperties;
    for (int pass = 0; pass < 2; pass++)
        for (uint32_t i = 0; i < m->memoryTypeCount; i++) {
            uint32_t f = m->memoryTypes[i].propertyFlags;
            if ((bits >> i & 1) && (f & want) == want && (pass || (f & prefer) == prefer)) return i;
        }
    return UINT32_MAX;
}

/* probe subgroup-scope cooperative matrices: int8 16x16xK (32 preferred) and fp16->fp32 16x16x16 */
static uint32_t coop_probe(bool *f16_ok) {
    uint32_t n = 0, k = 0;
    *f16_ok = false;
    if (!vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR || vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &n, NULL) != 0) return 0;
    VkCooperativeMatrixPropertiesKHR *c = calloc(n ? n : 1, sizeof *c);
    for (uint32_t i = 0; i < n; i++) c[i].sType = ST_COOPERATIVE_MATRIX_PROPERTIES;
    if (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &n, c) == 0)
        for (uint32_t i = 0; i < n; i++) {
            if (c[i].saturatingAccumulation || c[i].scope != SCOPE_SUBGROUP) continue;
            if (c[i].MSize == 16 && c[i].NSize == 16 && (c[i].KSize == 16 || c[i].KSize == 32) && c[i].AType == COMPONENT_SINT8 &&
                c[i].BType == COMPONENT_SINT8 && c[i].CType == COMPONENT_SINT32 && c[i].ResultType == COMPONENT_SINT32 && c[i].KSize > k)
                k = c[i].KSize;
            if (c[i].MSize == 16 && c[i].NSize == 16 && c[i].KSize == 16 && c[i].AType == COMPONENT_FLOAT16 &&
                c[i].BType == COMPONENT_FLOAT16 && c[i].CType == COMPONENT_FLOAT32 && c[i].ResultType == COMPONENT_FLOAT32)
                *f16_ok = true;
        }
    free(c);
    return k;
}

static bool make_device(void) {
    VkPhysicalDeviceVulkan11Features f11 = { ST_VULKAN_1_1_FEATURES, NULL, {0} };
    VkPhysicalDeviceVulkan12Features f12 = { ST_VULKAN_1_2_FEATURES, &f11, {0} };
    VkPhysicalDeviceVulkan13Features f13 = { ST_VULKAN_1_3_FEATURES, &f12, {0} };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fc = { ST_COOPERATIVE_MATRIX_FEATURES, NULL, {0} };
    VkPhysicalDeviceFeatures2 f = { ST_FEATURES_2, NULL, {0} };
    bool v13 = props.properties.apiVersion >= VK_API(1, 3), coop_ext = has_ext(pd, "VK_KHR_cooperative_matrix");
    f.pNext = v13 ? (void *)&f13 : (void *)&f12;
    if (coop_ext) fc.pNext = f.pNext, f.pNext = &fc;
    vkGetPhysicalDeviceFeatures2(pd, &f);
    if (!f12.f[F12_bufferDeviceAddress] || !f12.f[F12_timelineSemaphore] || !f12.f[F12_storageBuffer8BitAccess] ||
        !f11.f[F11_storageBuffer16BitAccess] || !f12.f[F12_shaderInt8] || !f.f[F_shaderInt64] || !f12.f[F12_shaderFloat16]) {
        fprintf(stderr, "zn: Vulkan device %s lacks a needed feature (device addresses, timeline semaphores, 8/16-bit storage, int8/int64/fp16)\n", props.properties.deviceName);
        return false;
    }
    has_dot = v13 && f13.f[F13_shaderIntegerDotProduct] && !getenv("ZINC_VK_NO_DOT");
    has_sgctl = v13 && f13.f[F13_subgroupSizeControl];
    sg32 = has_sgctl && sg_min <= 32 && sg_max >= 32 && (sg_stages & SHADER_STAGE_COMPUTE);
    /* the coop kernels take a subgroup as 32 lanes and use the Vulkan memory model */
    bool f16_ok = false;
    coop_k = coop_ext && fc.f[0] && f12.f[F12_vulkanMemoryModel] && (sg32 || sg_size == 32) && !getenv("ZINC_VK_NO_COOP") ? coop_probe(&f16_ok) : 0;
    has_coop = coop_k != 0;
    has_coop_f16 = f16_ok;
    has_bf16 = has_ext(pd, "VK_KHR_shader_bfloat16");
    /* enable only what the kernels use */
    VkPhysicalDeviceFeatures2 e = { ST_FEATURES_2, NULL, {0} };
    VkPhysicalDeviceVulkan11Features e11 = { ST_VULKAN_1_1_FEATURES, NULL, {0} };
    VkPhysicalDeviceVulkan12Features e12 = { ST_VULKAN_1_2_FEATURES, &e11, {0} };
    VkPhysicalDeviceVulkan13Features e13 = { ST_VULKAN_1_3_FEATURES, &e12, {0} };
    e.pNext = v13 ? (void *)&e13 : (void *)&e12;
    e.f[F_shaderInt64] = 1, e.f[F_shaderInt16] = f.f[F_shaderInt16];
    e11.f[F11_storageBuffer16BitAccess] = 1;
    e12.f[F12_storageBuffer8BitAccess] = 1, e12.f[F12_shaderFloat16] = 1, e12.f[F12_shaderInt8] = 1;
    e12.f[F12_timelineSemaphore] = 1, e12.f[F12_bufferDeviceAddress] = 1, e12.f[F12_hostQueryReset] = f12.f[F12_hostQueryReset];
    e13.f[F13_subgroupSizeControl] = has_sgctl, e13.f[F13_computeFullSubgroups] = v13 && f13.f[F13_computeFullSubgroups];
    e13.f[F13_shaderIntegerDotProduct] = has_dot;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ec = { ST_COOPERATIVE_MATRIX_FEATURES, e.pNext, { 1, 0 } };
    if (has_coop || has_coop_f16) {
        e.pNext = &ec;
        e12.f[F12_vulkanMemoryModel] = 1, e12.f[F12_vulkanMemoryModelDeviceScope] = f12.f[F12_vulkanMemoryModelDeviceScope];
    }
    /* ZINC_VK_ISA=<dir> (diagnostic): ask the driver for pipeline executable properties;
       skipped cleanly when it does not offer them (isa_dump in vulkan_kern.c). */
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR ep = { ST_PEXEC_FEATURES, NULL, 1 };
    const char *iv = getenv("ZINC_VK_ISA");
    if (iv && *iv && strcmp(iv, "0") && has_ext(pd, "VK_KHR_pipeline_executable_properties")) isa_on = true;
    if (isa_on) ep.pNext = e.pNext, e.pNext = (void *)&ep;
    const char *exts[5];
    uint32_t ne = 0;
    if (isa_on) exts[ne++] = "VK_KHR_pipeline_executable_properties";
    if ((has_budget = has_ext(pd, "VK_EXT_memory_budget"))) exts[ne++] = "VK_EXT_memory_budget";
    if (has_coop || has_coop_f16) exts[ne++] = "VK_KHR_cooperative_matrix";
    if ((has_hostmem = has_ext(pd, "VK_EXT_external_memory_host") && !getenv("ZINC_VK_NO_IMPORT"))) {
        exts[ne++] = "VK_EXT_external_memory_host";
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = { ST_EXTERNAL_MEMORY_HOST_PROPERTIES, NULL, 0 };
        VkPhysicalDeviceProperties2 p2 = { ST_PROPERTIES_2, &hp, {0} };
        vkGetPhysicalDeviceProperties2(pd, &p2);
        host_align = hp.minImportedHostPointerAlignment ? hp.minImportedHostPointerAlignment : 4096;
    }
    /* queue: a compute family, the universal one first (lowest latency) */
    uint32_t nq = 16;
    VkQueueFamilyProperties qf[16];
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    qfam = UINT32_MAX;
    for (int pass = 0; pass < 2 && qfam == UINT32_MAX; pass++)
        for (uint32_t i = 0; i < nq; i++)
            if ((qf[i].queueFlags & QUEUE_COMPUTE) && (pass || (qf[i].queueFlags & QUEUE_GRAPHICS))) {
                qfam = i;
                break;
            }
    if (qfam == UINT32_MAX) return false;
    ts_bits = qf[qfam].timestampValidBits;
    xfer_fam = UINT32_MAX;
    xfer_queue = NULL;
    xfer_ts_bits = 0;
    if (!getenv("ZINC_VK_NO_XFERQ")) {
        for (uint32_t i = 0; i < nq; i++)
            if ((qf[i].queueFlags & QUEUE_TRANSFER) && !(qf[i].queueFlags & (QUEUE_GRAPHICS | QUEUE_COMPUTE))) {
                xfer_fam = i;
                xfer_ts_bits = qf[i].timestampValidBits;
                break;
            }
    }
    float prio = 1.f;
    VkDeviceQueueCreateInfo qi[2] = {
        { ST_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfam, 1, &prio },
        { ST_DEVICE_QUEUE_CREATE_INFO, NULL, 0, xfer_fam != UINT32_MAX ? xfer_fam : 0, 1, &prio },
    };
    uint32_t nqi = xfer_fam != UINT32_MAX ? 2u : 1u;
    VkDeviceCreateInfo di = { ST_DEVICE_CREATE_INFO, &e, 0, nqi, qi, 0, NULL, ne, exts, NULL };
    if (vkCreateDevice(pd, &di, NULL, &dev) != 0) return dev = NULL, false;
#define DLOAD(r, fn, args) fn = (r(*) args)vkGetDeviceProcAddr(dev, #fn);
    DFNS(DLOAD)
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    if (xfer_fam != UINT32_MAX) vkGetDeviceQueue(dev, xfer_fam, 0, &xfer_queue);
    return true;
}

#include "vulkan_buf.c"
#include "vulkan_xfer.c"
#include "vulkan_kern.c"

/* ---- device ---- */
/* tear down Vulkan device and instance before libc unloads driver DSOs so background compiler threads join cleanly */
static void vk_atexit(void) {
    if (!dev) return;
    lock(&mu);
    if (dev) {
        idle_locked();
        if (vkDeviceWaitIdle) vkDeviceWaitIdle(dev);
        if (vkDestroyDevice) vkDestroyDevice(dev, NULL);
        dev = NULL;
    }
    if (inst && vkDestroyInstance) {
        vkDestroyInstance(inst, NULL);
        inst = NULL;
    }
    unlock(&mu);
}

bool zinc_vk_init(int ordinal) {
    static bool exit_hooked;
    lock(&mu);
    bool ok = dev && ordinal == cur;
    if (!dev && open_instance() && ordinal >= 0 && ordinal < npd) {
        pd = pds[ordinal];
        dev_props(pd, &props);
        VkPhysicalDeviceSubgroupSizeControlProperties sc = { ST_SUBGROUP_SIZE_CONTROL_PROPERTIES, NULL, 0, 0, 0, 0 };
        VkPhysicalDeviceSubgroupProperties sp = { ST_SUBGROUP_PROPERTIES, &sc, 0, 0, 0, 0 };
        VkPhysicalDeviceDriverProperties dp = { ST_DRIVER_PROPERTIES, &sp, 0, {0}, {0}, {0} };
        props.pNext = &dp;
        vkGetPhysicalDeviceProperties2(pd, &props);
        driver_id = dp.driverID;
        props.pNext = NULL;
        snprintf(driver, sizeof driver, "%s %s", dp.driverName, dp.driverInfo);
        sg_size = sp.subgroupSize, sg_min = sc.minSubgroupSize ? sc.minSubgroupSize : sg_size, sg_max = sc.maxSubgroupSize ? sc.maxSubgroupSize : sg_size;
        sg_stages = sc.requiredSubgroupSizeStages;
        memp.sType = ST_MEMORY_PROPERTIES_2;
        vkGetPhysicalDeviceMemoryProperties2(pd, &memp);
        if (make_device()) {
            if (!sg32 && sg_size < 32) {
                fprintf(stderr, "zn: Vulkan device %s: subgroups of %u, the kernels need 32 or more\n", props.properties.deviceName, sg_size);
            } else {
                cur = ordinal;
                if (getenv("ZINC_VK_EAGER")) eager = atoi(getenv("ZINC_VK_EAGER"));
                if (eager <= 0) eager = 1 << 30;
                def = stream_new();
                ok = def != NULL;
                if (ok && !exit_hooked) {
                    exit_hooked = true;
                    atexit(vk_atexit);
                }
            }
        }
    }
    unlock(&mu);
    return ok;
}

bool zinc_vk_set_device(int ordinal) { return dev && ordinal == cur; }
void zinc_vk_shutdown(void) {} /* the device lives as long as the process */

typedef struct {
    char name[128];
    uint64_t vram_total, vram_free;
    int cc_major, cc_minor, sm_count, warp_size;
    bool has_int8_dot, has_fp16_mma;
    uint32_t mem_clock_khz, mem_bus_bits; /* 0: unknown */
} DevInfo;

bool zinc_vk_mem_info(uint64_t *free_, uint64_t *total) {
    if (!dev) return false;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b = { ST_MEMORY_BUDGET_PROPERTIES, NULL, {0}, {0} };
    VkPhysicalDeviceMemoryProperties2 m = { ST_MEMORY_PROPERTIES_2, has_budget ? &b : NULL, {0} };
    vkGetPhysicalDeviceMemoryProperties2(pd, &m);
    uint64_t t = 0, f = 0;
    for (uint32_t i = 0; i < m.memoryProperties.memoryHeapCount; i++) {
        if (!(m.memoryProperties.memoryHeaps[i].flags & HEAP_DEVICE_LOCAL)) continue;
        uint64_t sz = m.memoryProperties.memoryHeaps[i].size;
        if (sz <= t) continue; /* the largest device-local heap (not a small BAR window) */
        t = sz;
        f = has_budget ? (b.heapBudget[i] > b.heapUsage[i] ? b.heapBudget[i] - b.heapUsage[i] : 0) : (sz > used_bytes ? sz - used_bytes : 0);
    }
    *total = t, *free_ = f;
    return true;
}

bool zinc_vk_dev_info(DevInfo *o) {
    if (!dev) return false;
    memset(o, 0, sizeof *o);
    snprintf(o->name, sizeof o->name, "%s", props.properties.deviceName);
    zinc_vk_mem_info(&o->vram_free, &o->vram_total);
    o->cc_major = (int)(props.properties.apiVersion >> 22), o->cc_minor = (int)(props.properties.apiVersion >> 12 & 0x3ff);
    o->warp_size = (int)(sg32 ? 32 : sg_size), o->has_int8_dot = has_dot, o->has_fp16_mma = has_coop;
    return true;
}

/* one line for zn doctor */
void zinc_vk_describe(char *out, size_t n) {
    if (!dev) {
        snprintf(out, n, "no Vulkan device");
        return;
    }
    const VkPhysicalDeviceLimits *l = &props.properties.limits;
    char cm[32] = "no";
    if (has_coop) snprintf(cm, sizeof cm, "int8 16x16x%u", coop_k);
    snprintf(out, n, "%s, Vulkan %u.%u, driver %s; subgroups %u-%u%s, int8 dot %s, cooperative matrix %s, fp16 yes, bf16 %s, shared %u KB, push %u B",
             props.properties.deviceName, props.properties.apiVersion >> 22, props.properties.apiVersion >> 12 & 0x3ff, driver,
             sg_min, sg_max, sg32 ? " (32 required)" : "", has_dot ? "yes" : "no", cm, has_bf16 ? "yes" : "no",
             l->maxComputeSharedMemorySize >> 10, l->maxPushConstantsSize);
}
#endif
