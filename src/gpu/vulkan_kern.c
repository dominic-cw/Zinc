/* Part of vulkan_hal.c (included there): kernels. */
/* ---- kernels: SPIR-V per kernel; parameters are the push-constant block's members ---- */
typedef struct { const char *name; const uint8_t *spv; size_t len; } Entry;
typedef struct { const Entry *e; size_t n; } Module;
enum { MAXP = 24, MAXPIPE = 64 };
typedef struct { uint32_t key[4]; VkPipeline p; } Pipe;
typedef struct {
    VkShaderModule sm;
    VkPipelineLayout layout;
    int n;
    uint32_t off[MAXP], push;
    uint8_t size[MAXP];
    Pipe pipes[MAXPIPE];
    int npipes;
    bool coop, traced; /* uses cooperative matrices; first launch logged */
    char name[64];
} Func;

void *zinc_vk_load(const Entry *e, size_t n) {
    if (!dev) return NULL;
    Module *m = malloc(sizeof *m);
    m->e = e, m->n = n;
    return m;
}
void zinc_vk_unload_module(void *m) { free(m); }

/* the push-constant struct: each member's offset and byte size (pointers are 8) */
static bool reflect(const uint32_t *w, size_t nw, Func *f) {
    enum { MAXID = 1 << 16 };
    if (nw < 5 || w[0] != 0x07230203 || w[3] > MAXID) return false;
    uint32_t bound = w[3];
    uint8_t *sz = calloc(bound, 1);
    uint32_t *ptr_to = calloc(bound, 4), pc_struct = 0, *offs = calloc(MAXP, 4);
    bool *is_struct = calloc(bound, 1);
    uint32_t members[MAXP] = { 0 }, nm = 0, pc_ptr = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) break;
        const uint32_t *a = w + i + 1;
        if (op == 21 || op == 22) sz[a[0]] = (uint8_t)(a[1] / 8);               /* OpTypeInt/Float */
        else if (op == 32) sz[a[0]] = 8, ptr_to[a[0]] = a[2] | (a[1] == 9 ? 0x80000000u : 0); /* OpTypePointer */
        else if (op == 30) is_struct[a[0]] = true;                                /* OpTypeStruct */
        else if (op == 59 && a[2] == 9) pc_ptr = a[0];                            /* OpVariable PushConstant */
        else if (op == 17 && a[0] == 6022) f->coop = true;                        /* OpCapability CooperativeMatrixKHR */
        i += len;
    }
    if (pc_ptr) pc_struct = ptr_to[pc_ptr] & 0x7fffffff;
    for (size_t i = 5; i < nw && pc_struct;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        if (op == 30 && a[0] == pc_struct) {
            nm = len - 2;
            for (uint32_t k = 0; k < nm && k < MAXP; k++) members[k] = a[1 + k];
        }
        if (op == 72 && a[0] == pc_struct && a[2] == 35 && a[1] < MAXP) offs[a[1]] = a[3]; /* OpMemberDecorate Offset */
        i += len;
    }
    bool ok = nm <= MAXP;
    f->n = (int)(nm < MAXP ? nm : MAXP), f->push = 0;
    for (int k = 0; k < f->n; k++) {
        f->size[k] = sz[members[k]], f->off[k] = offs[k];
        ok = ok && (f->size[k] == 4 || f->size[k] == 8) && !is_struct[members[k]];
        if (offs[k] + f->size[k] > f->push) f->push = offs[k] + f->size[k];
    }
    free(sz), free(ptr_to), free(offs), free(is_struct);
    return ok;
}

static const Entry *lookup(const Module *m, const char *name) {
    char dot[80];
    snprintf(dot, sizeof dot, "%s.dot", name);
    for (int pass = has_dot ? 0 : 1; pass < 2; pass++)
        for (size_t i = 0; i < m->n; i++)
            if (!strcmp(m->e[i].name, pass ? name : dot)) return &m->e[i];
    return NULL;
}

/* one Func an entry (never freed): a caller asking each launch reuses its pipelines */
enum { MAXFC = 1024 };
static struct { const Entry *e; void *f; } fcache[MAXFC];
static int nfc;

static void *make_func(const Entry *e, const char *name);

void *zinc_vk_get_func(void *mp, const char *name) {
    Module *m = mp;
    const Entry *e = m ? lookup(m, name) : NULL;
    if (!e) return NULL;
    static int fc_off = -1;
    if (fc_off < 0) fc_off = getenv("ZINC_VK_FCACHE") && !strcmp(getenv("ZINC_VK_FCACHE"), "0");
    if (fc_off) return make_func(e, name);
    lock(&mu);
    for (int i = 0; i < nfc; i++)
        if (fcache[i].e == e) {
            void *f = fcache[i].f;
            unlock(&mu);
            return f;
        }
    unlock(&mu);
    void *f = make_func(e, name);
    if (!f) return NULL;
    lock(&mu);
    if (nfc < MAXFC) fcache[nfc++] = (typeof(fcache[0])){ e, f };
    unlock(&mu);
    return f;
}

static void *make_func(const Entry *e, const char *name) {
    uint32_t *w = malloc(e->len + 4);
    memcpy(w, e->spv, e->len);
    Func *f = calloc(1, sizeof *f);
    snprintf(f->name, sizeof f->name, "%s", name);
    bool ok = reflect(w, e->len / 4, f) && f->push <= props.properties.limits.maxPushConstantsSize;
    if (f->coop && !has_coop) return free(w), free(f), NULL; /* (no cooperative matrices here) */
    if (!ok) fprintf(stderr, "zn: Vulkan kernel %s: parameters unreadable or over %u bytes\n", name, props.properties.limits.maxPushConstantsSize);
    VkShaderModuleCreateInfo si = { ST_SHADER_MODULE_CREATE_INFO, NULL, 0, e->len, w };
    VkPushConstantRange pr = { SHADER_STAGE_COMPUTE, 0, (f->push + 3) & ~3u };
    VkPipelineLayoutCreateInfo li = { ST_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL, pr.size ? 1u : 0u, &pr };
    lock(&mu);
    ok = ok && vkCreateShaderModule(dev, &si, NULL, &f->sm) == 0 && vkCreatePipelineLayout(dev, &li, NULL, &f->layout) == 0;
    unlock(&mu);
    free(w);
    if (!ok) return free(f), NULL;
    return f;
}

int zinc_vk_param_sizes(void *fp, unsigned char *sizes) {
    Func *f = fp;
    if (!f) return -1;
    memcpy(sizes, f->size, (size_t)f->n);
    return f->n;
}

/* the pipeline for a block shape and shared size (specialization constants 0-3; 4: coop_k).
   The smem key is rounded up to a power of two words (at least 64, capped at the device limit):
   the shader's shared array is sized by that constant, so a larger array is safe, and a slowly
   growing smem (dflash attention) reuses one pipeline instead of creating one per round. */
static uint32_t smemWords(uint32_t smem) {
    uint32_t cap = props.properties.limits.maxComputeSharedMemorySize / 4;
    uint32_t w = (smem + 3) / 4;
    if (w < 64) w = 64;
    uint32_t p = 64;
    while (p < w) p <<= 1;
    return p < cap ? p : cap;
}
/* ZINC_VK_ISA=dir (diagnostic): each pipeline's driver statistics to stderr (registers,
   scratch, LDS, occupancy as the driver reports them) and its ISA text to dir/<kernel>.txt */
typedef struct { uint32_t sType; const void *pNext; VkPipeline pipeline; } PInfo;
typedef struct { uint32_t sType; void *pNext; uint32_t stages; char name[256], desc[256]; uint32_t sg; } PExecProps;
typedef struct { uint32_t sType; const void *pNext; VkPipeline pipeline; uint32_t index; } PExecInfo;
typedef struct { uint32_t sType; void *pNext; char name[256], desc[256]; int32_t format; union { VkBool32 b; int64_t i; uint64_t u; double f; } v; } PStat;
typedef struct { uint32_t sType; void *pNext; char name[256], desc[256]; VkBool32 text; size_t size; void *data; } PRep;
static void isa_dump(const char *kname, VkPipeline p, uint32_t bx, uint32_t smem) {
    VkResult (*gp)(VkDevice, const PInfo *, uint32_t *, PExecProps *) = (void *)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR");
    VkResult (*gs)(VkDevice, const PExecInfo *, uint32_t *, PStat *) = (void *)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR");
    VkResult (*gr)(VkDevice, const PExecInfo *, uint32_t *, PRep *) = (void *)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableInternalRepresentationsKHR");
    if (!gp || !gs) return;
    PInfo pi = { 1000269001u, NULL, p };
    uint32_t ne = 0;
    if (gp(dev, &pi, &ne, NULL) != 0 || ne == 0) return;
    PExecInfo ei = { 1000269003u, NULL, p, 0 };
    PStat st[64];
    uint32_t ns = 64;
    for (uint32_t i = 0; i < ns; i++) st[i] = (PStat){ 1000269004u, NULL, {0}, {0}, 0, {0} };
    if (gs(dev, &ei, &ns, st) < 0) return;
    fprintf(stderr, "zn vk isa: %s block %u smem %u:", kname, bx, smem);
    for (uint32_t i = 0; i < ns; i++) {
        if (st[i].format == 0) fprintf(stderr, " %s=%u", st[i].name, st[i].v.b);
        else if (st[i].format == 1) fprintf(stderr, " %s=%lld", st[i].name, (long long)st[i].v.i);
        else if (st[i].format == 2) fprintf(stderr, " %s=%llu", st[i].name, (unsigned long long)st[i].v.u);
        else fprintf(stderr, " %s=%.3g", st[i].name, st[i].v.f);
    }
    fprintf(stderr, "\n");
    const char *dir = getenv("ZINC_VK_ISA");
    uint32_t nr = 0;
    if (!gr || !dir || !*dir || gr(dev, &ei, &nr, NULL) != 0 || nr == 0) return;
    if (nr > 8) nr = 8;
    PRep r[8];
    for (uint32_t i = 0; i < nr; i++) r[i] = (PRep){ 1000269005u, NULL, {0}, {0}, 0, 0, NULL };
    if (gr(dev, &ei, &nr, r) < 0) return;
    for (uint32_t i = 0; i < nr; i++) r[i].data = calloc(1, r[i].size + 1);
    if (gr(dev, &ei, &nr, r) >= 0) {
        char path[512];
        snprintf(path, sizeof path, "%s/%s.%u.txt", dir, kname, bx);
        FILE *o = fopen(path, "w");
        if (o) {
            for (uint32_t i = 0; i < nr; i++) if (r[i].text) fprintf(o, "==== %s: %s\n%s\n", r[i].name, r[i].desc, (char *)r[i].data);
            fclose(o);
        }
    }
    for (uint32_t i = 0; i < nr; i++) free(r[i].data);
}
static int pipe_creations; /* test-only: pipelines created with a rounded smem key */
uint32_t zinc_vk_pipe_creations(void) { return (uint32_t)pipe_creations; }
static VkPipeline pipeline(Func *f, uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem) {
    uint32_t key[4] = { bx, by, bz, smemWords(smem) };
    for (int i = 0; i < f->npipes; i++)
        if (!memcmp(f->pipes[i].key, key, sizeof key)) return f->pipes[i].p;
    uint32_t data[5] = { key[0], key[1], key[2], key[3], coop_k ? coop_k : 32 };
    VkSpecializationMapEntry me[5];
    for (uint32_t i = 0; i < 5; i++) me[i] = (VkSpecializationMapEntry){ i, 4 * i, 4 };
    VkSpecializationInfo spi = { 5, me, sizeof data, data };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = { ST_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, NULL, 32 };
    VkComputePipelineCreateInfo ci = { ST_COMPUTE_PIPELINE_CREATE_INFO, NULL, isa_on ? 0xC0u : 0u, /* capture statistics, internal representations */
                                       { ST_PIPELINE_SHADER_STAGE_CREATE_INFO, sg32 ? &rs : NULL, 0, SHADER_STAGE_COMPUTE, f->sm, "main", &spi },
                                       f->layout, 0, -1 };
    VkPipeline p = 0;
    if (vkCreateComputePipelines(dev, (uint64_t)0, 1, &ci, NULL, &p) != 0) {
        fprintf(stderr, "zn: Vulkan kernel %s did not build for block %ux%ux%u\n", f->name, bx, by, bz);
        return 0;
    }
    pipe_creations++;
    if (isa_on) isa_dump(f->name, p, bx, smemWords(smem) * 4);
    if (f->npipes == MAXPIPE) { /* keep up to 64 slots; past that, reuse the new one uncached (no destroy: a submitted command buffer may still use it) */
        static bool warned;
        if (!warned) { warned = true; fprintf(stderr, "zn: Vulkan kernel %s: over %d pipeline shapes, extra pipelines uncached\n", f->name, MAXPIPE); }
        return p;
    }
    memcpy(f->pipes[f->npipes].key, key, sizeof key);
    f->pipes[f->npipes++].p = p;
    return p;
}

/* ZINC_VK_TRACE=file: each kernel's name at its first launch, appended (test coverage) */
static void trace(Func *f) {
    const char *t = getenv("ZINC_VK_TRACE");
    FILE *o = t && *t ? fopen(t, "a") : NULL;
    if (o) fprintf(o, "%s\n", f->name), fclose(o);
    f->traced = true;
}

/* ZINC_VK_PROF=1 (diagnostic): a timestamp before and after each dispatch; at exit the GPU
   time a kernel name took, summed, most first. */
enum { PROF_MAX = 1 << 17 };
static VkQueryPool prof_qp;
static const char **prof_name;
static uint32_t prof_n;
static int prof_on = -1;
typedef struct { const char *name; double ns; uint64_t n; } ProfRow;
static int prof_cmp(const void *a, const void *b) {
    double x = ((const ProfRow *)a)->ns, y = ((const ProfRow *)b)->ns;
    return x < y ? 1 : x > y ? -1 : 0;
}
static void prof_print(void) {
    if (!prof_n) return;
    lock(&mu);
    idle_locked();
    unlock(&mu);
    uint64_t *t = calloc((size_t)prof_n * 2, sizeof *t);
    ProfRow *rows = calloc(512, sizeof *rows);
    int nr = 0;
    double per = props.properties.limits.timestampPeriod, total = 0;
    if (!t || !rows || vkGetQueryPoolResults(dev, prof_qp, 0, prof_n * 2, (size_t)prof_n * 16, t, 8, QUERY_RESULT_64 | QUERY_RESULT_WAIT) != 0) {
        fprintf(stderr, "zn vk prof: no results\n");
        return;
    }
    for (uint32_t i = 0; i < prof_n; i++) {
        double ns = (double)(int64_t)(t[2 * i + 1] - t[2 * i]) * per;
        int r = 0;
        while (r < nr && rows[r].name != prof_name[i]) r++;
        if (r == nr && nr < 512) rows[nr++].name = prof_name[i];
        if (r < nr) rows[r].ns += ns, rows[r].n++;
        total += ns;
    }
    qsort(rows, (size_t)nr, sizeof *rows, prof_cmp);
    fprintf(stderr, "zn vk prof: %u dispatches, %.1f ms of GPU time in them\n", prof_n, total * 1e-6);
    for (int r = 0; r < nr && r < 40; r++)
        fprintf(stderr, "zn vk prof: %-24s %9.1f ms %5.1f%% %8llu calls %8.1f us avg\n", rows[r].name, rows[r].ns * 1e-6, 100 * rows[r].ns / total,
            (unsigned long long)rows[r].n, rows[r].ns * 1e-3 / (double)rows[r].n);
}
/* ZINC_VK_PROF=2: matrix kernels apart by shape (rows x cols), interned names */
static bool prof_shapes;
static char prof_shp[256][64];
static int prof_nshp;
static const char *prof_shape(const char *name, const uint8_t *rows, const uint8_t *cols) {
    uint32_t r, c;
    memcpy(&r, rows, 4), memcpy(&c, cols, 4);
    char b[64];
    snprintf(b, sizeof b, "%s %ux%u", name, r, c);
    for (int i = 0; i < prof_nshp; i++)
        if (!strcmp(prof_shp[i], b)) return prof_shp[i];
    if (prof_nshp == 256) return name;
    memcpy(prof_shp[prof_nshp], b, sizeof b);
    return prof_shp[prof_nshp++];
}
static long prof_skip;
static bool prof_early; /* (with a skip: printed once the window fills, at a sync) */
/* after a host wait: everything recorded is done, a full window's results can be read */
static void prof_late(void) {
    if (!prof_early || prof_on != 1 || prof_n < PROF_MAX) return;
    prof_early = false;
    prof_print();
    prof_n = 0; /* (atexit prints nothing more) */
}
static void prof_mark(VkCommandBuffer cb, const char *name, bool end) {
    if (prof_on < 0) {
        prof_on = 0;
        if (getenv("ZINC_VK_PROF") && ts_bits) {
            prof_shapes = !strcmp(getenv("ZINC_VK_PROF"), "2");
            VkQueryPoolCreateInfo qi = { ST_QUERY_POOL_CREATE_INFO, NULL, 0, QUERY_TIMESTAMP, PROF_MAX * 2, 0 };
            prof_name = calloc(PROF_MAX, sizeof *prof_name);
            if (getenv("ZINC_VK_PROF_SKIP")) prof_skip = atol(getenv("ZINC_VK_PROF_SKIP")), prof_early = true;
            if (prof_name && vkCreateQueryPool(dev, &qi, NULL, &prof_qp) == 0) prof_on = 1, atexit(prof_print); else fprintf(stderr, "zn vk prof: no query pool\n");
        }
    }
    if (prof_on != 1 || prof_n >= PROF_MAX) return;
    if (prof_skip > 0) { /* ZINC_VK_PROF_SKIP=N: the window starts N dispatches in */
        if (end) prof_skip--;
        return;
    }
    if (!end) {
        vkCmdResetQueryPool(cb, prof_qp, prof_n * 2, 2);
        vkCmdWriteTimestamp(cb, STAGE_BOTTOM, prof_qp, prof_n * 2);
    } else {
        vkCmdWriteTimestamp(cb, STAGE_BOTTOM, prof_qp, prof_n * 2 + 1);
        prof_name[prof_n++] = name;
    }
}

bool zinc_vk_launch(void *fp, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem, void *sp, void **params) {
    Func *f = fp;
    if (!dev || !f) return false;
    if (!gx || !gy || !gz) return true;
    const VkPhysicalDeviceLimits *l = &props.properties.limits;
    if (bx * by * bz > l->maxComputeWorkGroupInvocations || smem > l->maxComputeSharedMemorySize || gy > l->maxComputeWorkGroupCount[1] ||
        gz > l->maxComputeWorkGroupCount[2] || gx > l->maxComputeWorkGroupCount[0]) {
        fprintf(stderr, "zn: Vulkan launch of %s over the device's limits\n", f->name);
        return false;
    }
    uint8_t push[256];
    for (int i = 0; i < f->n; i++) memcpy(push + f->off[i], params[i], f->size[i]);
    lock(&mu);
    Stream *s = st(sp);
    VkPipeline p = pipeline(f, bx, by, bz, smem);
    VkCommandBuffer cb = p ? cmd_launch(s) : NULL;
    if (cb) {
        if (!f->traced) trace(f);
        vkCmdBindPipeline(cb, BIND_COMPUTE, p);
        if (f->push) vkCmdPushConstants(cb, f->layout, SHADER_STAGE_COMPUTE, 0, (f->push + 3) & ~3u, push);
        const char *pn = f->name;
        if (prof_on == 1 && prof_shapes && (!strncmp(f->name, "mm", 2) || !strncmp(f->name, "mvn", 3)) && f->n >= 6) pn = prof_shape(f->name, push + f->off[4], push + f->off[5]);
        prof_mark(cb, pn, false);
        vkCmdDispatch(cb, gx, gy, gz);
        prof_mark(cb, pn, true);
        after(s);
    }
    unlock(&mu);
    return cb != NULL;
}
