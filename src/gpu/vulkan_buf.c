/* Part of vulkan_hal.c (included there): buffers, streams and events. */
/* ---- buffers: sorted by device address; a pointer resolves to the buffer holding it ---- */
typedef struct { uint64_t addr, size; VkBuffer buf; VkDeviceMemory mem; void *map; } Buf;
static Buf *bufs;
static size_t nbufs, capbufs;
static uint64_t used_bytes;

static Buf *find(uint64_t p) {
    size_t lo = 0, hi = nbufs;
    while (lo < hi) {
        size_t m = (lo + hi) / 2;
        if (bufs[m].addr <= p) lo = m + 1; else hi = m;
    }
    return lo && p < bufs[lo - 1].addr + bufs[lo - 1].size ? &bufs[lo - 1] : NULL;
}

static Buf *find_by_map(const void *p, size_t n) {
    uintptr_t a = (uintptr_t)p;
    for (size_t i = 0; i < nbufs; i++) {
        if (!bufs[i].map) continue;
        uintptr_t base = (uintptr_t)bufs[i].map;
        if (a >= base && a + n <= base + bufs[i].size) return &bufs[i];
    }
    return NULL;
}

/* where a buffer lives: VRAM, RAM the GPU reads, or VRAM the CPU can address too */
enum { AT_DEV = 0, AT_HOST = 1, AT_BAR = 2 };

static bool make_buf(uint64_t bytes, int at, Buf *o) {
    bool host = at != AT_DEV;
    memset(o, 0, sizeof *o);
    bytes = (bytes + 255) & ~(uint64_t)255;
    uint32_t fams[2] = { qfam, xfer_fam };
    VkBufferCreateInfo bi = { ST_BUFFER_CREATE_INFO, NULL, 0, bytes, USAGE_STORAGE | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST | USAGE_DEVICE_ADDRESS,
                              xfer_fam != UINT32_MAX ? 1u : 0u, xfer_fam != UINT32_MAX ? 2u : 0u, xfer_fam != UINT32_MAX ? fams : NULL };
    if (vkCreateBuffer(dev, &bi, NULL, &o->buf) != 0) return false;
    VkMemoryRequirements rq;
    vkGetBufferMemoryRequirements(dev, o->buf, &rq);
    uint32_t t = at == AT_HOST ? pick_type(rq.memoryTypeBits, MEM_HOST_VISIBLE | MEM_HOST_COHERENT, MEM_HOST_CACHED)
               : at == AT_BAR ? pick_type(rq.memoryTypeBits, MEM_DEVICE_LOCAL | MEM_HOST_VISIBLE | MEM_HOST_COHERENT, 0)
                              : pick_type(rq.memoryTypeBits, MEM_DEVICE_LOCAL, 0);
    VkMemoryAllocateFlagsInfo fl = { ST_MEMORY_ALLOCATE_FLAGS_INFO, NULL, ALLOC_DEVICE_ADDRESS, 0 };
    VkMemoryAllocateInfo ai = { ST_MEMORY_ALLOCATE_INFO, &fl, rq.size, t };
    if (t == UINT32_MAX || vkAllocateMemory(dev, &ai, NULL, &o->mem) != 0) {
        vkDestroyBuffer(dev, o->buf, NULL);
        return false;
    }
    vkBindBufferMemory(dev, o->buf, o->mem, 0);
    if (host && vkMapMemory(dev, o->mem, 0, rq.size, 0, &o->map) != 0) {
        vkDestroyBuffer(dev, o->buf, NULL);
        vkFreeMemory(dev, o->mem, NULL);
        return false;
    }
    VkBufferDeviceAddressInfo ad = { ST_BUFFER_DEVICE_ADDRESS_INFO, NULL, o->buf };
    o->addr = vkGetBufferDeviceAddress(dev, &ad);
    o->size = bytes;
    return true;
}

static void drop_buf(Buf *b) {
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
}

/* b's buffer and memory freed, its entry removed */
static void remove_buf(Buf *b) {
    drop_buf(b);
    used_bytes -= b->size;
    memmove(b, b + 1, (nbufs - (size_t)(b - bufs) - 1) * sizeof *b);
    nbufs--;
}

static void add_buf(Buf b) {
    if (nbufs == capbufs) {
        capbufs = capbufs ? 2 * capbufs : 64;
        bufs = realloc(bufs, capbufs * sizeof *bufs);
    }
    size_t i = nbufs++;
    while (i > 0 && bufs[i - 1].addr > b.addr) bufs[i] = bufs[i - 1], i--;
    bufs[i] = b;
    used_bytes += b.size;
}

static uint64_t alloc_locked(size_t bytes, int at, void **map) {
    Buf b;
    if (!dev || !bytes || !make_buf(bytes, at, &b)) return 0;
    add_buf(b);
    if (map) *map = b.map;
    return b.addr;
}

uint64_t zinc_vk_buf_alloc(size_t bytes) {
    lock(&mu);
    uint64_t p = alloc_locked(bytes, AT_DEV, NULL);
    unlock(&mu);
    return p;
}

static bool idle_locked(void);

/* as cuMemFree: work queued or recorded before it may still use the buffer, so it runs first */
void zinc_vk_buf_free(uint64_t p) {
    if (!p) return;
    lock(&mu);
    idle_locked();
    Buf *b = find(p);
    if (b && b->addr == p) remove_buf(b);
    unlock(&mu);
}

/* ---- streams & reusable command-buffer graphs ---- */
enum { NCB = 8, NWAIT = 8, FLUSH_COMPUTE = 64, FLUSH_XFER = 256, STAGE_MAX = 64 << 20 };
enum { OP_NONE = 0, OP_COMPUTE = 1, OP_TRANSFER = 2 };
typedef struct { VkCommandBuffer cb; uint64_t value; } Cmd;
typedef struct {
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkSemaphore last_sem;
    uint64_t last_val;
    uint64_t xfer_lo, xfer_hi;
    int n, last_op;
    bool failed;
} VkGraph;
typedef struct {
    VkCommandPool pool, xpool;
    VkSemaphore tl;
    uint64_t submitted;
    Cmd ring[NCB], xring[NCB];
    int at, rec, xat, xrec, n, last_op; /* ring slot recording (rec/xrec), commands in it, last op */
    bool last_is_xfer, no_barrier;
    uint64_t xfer_lo, xfer_hi;
    VkGraph *cap; /* non-NULL while capturing a reusable command buffer */
    VkSemaphore wsem[NWAIT];
    uint64_t wval[NWAIT];
    int nw;
    Buf stage;
    uint64_t stage_used;
} Stream;
static Stream *def, **streams; /* the default stream; every live one (frees wait for them) */
static int nstreams;

static Stream *st(void *s) { return s ? (Stream *)s : def; }

static VkResult sem_value(VkSemaphore s, uint64_t *v) { return vkGetSemaphoreCounterValue(dev, s, v); }

/* wait until s reaches v: spin ~2 ms, then nap; false on device loss or timeout */
static bool wait_sem(VkSemaphore s, uint64_t v) {
    double t0 = mono_s();
    for (unsigned spins = 0;; spins++) {
        uint64_t got = 0;
        if (sem_value(s, &got) != 0) return false;
        if (got >= v) return true;
        if (spins % 16) continue;
        double t = mono_s() - t0;
        if (t < 2e-3) continue;
        nap();
        if (t > wait_limit_s()) {
            fprintf(stderr, "zn: Vulkan wait timed out\n");
            return false;
        }
    }
}

static void barrier_ex(VkCommandBuffer cb, uint32_t src_stage, uint32_t src_access, uint32_t dst_stage, uint32_t dst_access) {
    VkMemoryBarrier mb = { ST_MEMORY_BARRIER, NULL, src_access, dst_access };
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void barrier(VkCommandBuffer cb, uint32_t dst_stage, uint32_t dst_access) {
    barrier_ex(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER | STAGE_HOST, ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE | ACCESS_HOST_WRITE, dst_stage, dst_access);
}

static bool flush(Stream *s);

static VkCommandBuffer ensure_rec(Stream *s) {
    if (s->cap) return s->cap->cb;
    if (s->xrec >= 0 && !flush(s)) return NULL;
    if (s->rec < 0) {
        Cmd *c = &s->ring[s->at];
        if (c->value && !wait_sem(s->tl, c->value)) return NULL;
        vkResetCommandBuffer(c->cb, 0);
        VkCommandBufferBeginInfo bi = { ST_COMMAND_BUFFER_BEGIN_INFO, NULL, CB_ONE_TIME, NULL };
        vkBeginCommandBuffer(c->cb, &bi);
        s->rec = s->at, s->at = (s->at + 1) % NCB, s->n = 0, s->last_op = OP_NONE, s->xfer_lo = s->xfer_hi = 0;
    }
    return s->ring[s->rec].cb;
}

static VkCommandBuffer ensure_xrec(Stream *s) {
    if (s->xrec < 0) {
        Cmd *c = &s->xring[s->xat];
        if (c->value && !wait_sem(s->tl, c->value)) return NULL;
        vkResetCommandBuffer(c->cb, 0);
        VkCommandBufferBeginInfo bi = { ST_COMMAND_BUFFER_BEGIN_INFO, NULL, CB_ONE_TIME, NULL };
        vkBeginCommandBuffer(c->cb, &bi);
        s->xrec = s->xat, s->xat = (s->xat + 1) % NCB, s->n = 0, s->last_op = OP_TRANSFER, s->xfer_lo = s->xfer_hi = 0;
    }
    return s->xring[s->xrec].cb;
}

/* compute dispatch on s (or its active graph capture), with minimal compute-only barriers */
static VkCommandBuffer cmd_compute(Stream *s) {
    VkCommandBuffer cb = ensure_rec(s);
    if (!cb) return NULL;
    bool skip = s->no_barrier;
    s->no_barrier = false;
    int *pn = s->cap ? &s->cap->n : &s->n;
    int *pl = s->cap ? &s->cap->last_op : &s->last_op;
    if (*pn == 0) {
        barrier_ex(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER | STAGE_HOST,
                   ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE | ACCESS_HOST_WRITE,
                   STAGE_COMPUTE_SHADER, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE);
    } else if (*pl == OP_COMPUTE) {
        if (!skip) barrier_ex(cb, STAGE_COMPUTE_SHADER, ACCESS_SHADER_WRITE,
                              STAGE_COMPUTE_SHADER, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE);
    } else {
        barrier_ex(cb, STAGE_TRANSFER | STAGE_COMPUTE_SHADER, ACCESS_TRANSFER_WRITE | ACCESS_SHADER_WRITE,
                   STAGE_COMPUTE_SHADER, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE);
    }
    (*pn)++;
    *pl = OP_COMPUTE;
    return cb;
}

/* transfer copy on s (or capture); uses dedicated async DMA queue when idle on compute */
static VkCommandBuffer cmd_copy(Stream *s, uint64_t dst, uint64_t src, uint64_t len) {
    s->no_barrier = false;
    if (!s->cap && xfer_queue && s->xpool && s->rec < 0) {
        VkCommandBuffer cb = ensure_xrec(s);
        if (!cb) return NULL;
        if (s->n == 0) {
            barrier_ex(cb, STAGE_TRANSFER | STAGE_HOST, ACCESS_TRANSFER_WRITE | ACCESS_HOST_WRITE,
                       STAGE_TRANSFER, ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
            s->xfer_lo = dst, s->xfer_hi = dst + len;
        } else {
            bool ov = (dst < s->xfer_hi && dst + len > s->xfer_lo) || (src && src < s->xfer_hi && src + len > s->xfer_lo);
            if (ov) {
                barrier_ex(cb, STAGE_TRANSFER, ACCESS_TRANSFER_WRITE,
                           STAGE_TRANSFER, ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
                s->xfer_lo = dst, s->xfer_hi = dst + len;
            } else {
                if (dst < s->xfer_lo) s->xfer_lo = dst;
                if (dst + len > s->xfer_hi) s->xfer_hi = dst + len;
            }
        }
        s->n++;
        s->last_op = OP_TRANSFER;
        return cb;
    }
    VkCommandBuffer cb = ensure_rec(s);
    if (!cb) return NULL;
    int *pn = s->cap ? &s->cap->n : &s->n;
    int *pl = s->cap ? &s->cap->last_op : &s->last_op;
    uint64_t *lo = s->cap ? &s->cap->xfer_lo : &s->xfer_lo;
    uint64_t *hi = s->cap ? &s->cap->xfer_hi : &s->xfer_hi;
    if (*pn == 0) {
        barrier_ex(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER | STAGE_HOST,
                   ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE | ACCESS_HOST_WRITE,
                   STAGE_TRANSFER, ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
        *lo = dst, *hi = dst + len;
    } else if (*pl == OP_COMPUTE) {
        barrier_ex(cb, STAGE_COMPUTE_SHADER, ACCESS_SHADER_WRITE,
                   STAGE_TRANSFER, ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
        *lo = dst, *hi = dst + len;
    } else {
        bool ov = (dst < *hi && dst + len > *lo) || (src && src < *hi && src + len > *lo);
        if (ov) {
            barrier_ex(cb, STAGE_TRANSFER, ACCESS_TRANSFER_WRITE,
                       STAGE_TRANSFER, ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
            *lo = dst, *hi = dst + len;
        } else {
            if (dst < *lo) *lo = dst;
            if (dst + len > *hi) *hi = dst + len;
        }
    }
    (*pn)++;
    *pl = OP_TRANSFER;
    return cb;
}

/* general command (timestamps) */
static VkCommandBuffer cmd(Stream *s) {
    VkCommandBuffer cb = ensure_rec(s);
    if (!cb) return NULL;
    int *pn = s->cap ? &s->cap->n : &s->n;
    int *pl = s->cap ? &s->cap->last_op : &s->last_op;
    barrier(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
    (*pn)++;
    *pl = OP_NONE;
    return cb;
}

static bool submit_cb(Stream *s, VkCommandBuffer cb, bool on_xfer, uint64_t *out_val) {
    /* preserve in-stream order across compute <-> dedicated DMA queue switches */
    VkSemaphore wsem[NWAIT + 1];
    uint64_t wval[NWAIT + 1];
    uint32_t stages[NWAIT + 1];
    int nw = s->nw;
    for (int i = 0; i < nw; i++) wsem[i] = s->wsem[i], wval[i] = s->wval[i], stages[i] = STAGE_ALL;
    if (s->submitted > 0 && s->last_is_xfer != on_xfer) {
        wsem[nw] = s->tl, wval[nw] = s->submitted, stages[nw] = STAGE_ALL;
        nw++;
    }
    uint64_t v = ++s->submitted;
    VkTimelineSemaphoreSubmitInfo ti = { ST_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, (uint32_t)nw, wval, 1, &v };
    VkSubmitInfo si = { ST_SUBMIT_INFO, &ti, (uint32_t)nw, wsem, stages, 1, &cb, 1, &s->tl };
    VkResult r = vkQueueSubmit(on_xfer ? xfer_queue : queue, 1, &si, (uint64_t)0);
    s->nw = 0;
    if (r != 0) { /* nothing will signal v: no wait may hang on it */
        fprintf(stderr, "zn: Vulkan submit failed (%d)%s\n", r, r == -4 ? ": the device is lost (a kernel fault or hang)" : "");
        s->submitted--;
        return false;
    }
    s->last_is_xfer = on_xfer;
    *out_val = v;
    return true;
}

static bool flush(Stream *s) {
    if (s->xrec >= 0) {
        VkCommandBuffer cb = s->xring[s->xrec].cb;
        barrier_ex(cb, STAGE_TRANSFER, ACCESS_TRANSFER_WRITE, STAGE_HOST, ACCESS_HOST_READ | ACCESS_HOST_WRITE);
        vkEndCommandBuffer(cb);
        int idx = s->xrec;
        s->xrec = -1;
        uint64_t v = 0;
        if (!submit_cb(s, cb, true, &v)) return false;
        s->xring[idx].value = v;
        return true;
    }
    if (s->rec < 0) return true;
    VkCommandBuffer cb = s->ring[s->rec].cb;
    barrier_ex(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER, ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE,
               STAGE_HOST, ACCESS_HOST_READ | ACCESS_HOST_WRITE);
    vkEndCommandBuffer(cb);
    int idx = s->rec;
    s->rec = -1;
    uint64_t v = 0;
    if (!submit_cb(s, cb, false, &v)) return false;
    s->ring[idx].value = v;
    return true;
}

/* submit at FLUSH_COMPUTE commands, or early on compute when the GPU has run dry */
static void after_compute(Stream *s) {
    if (s->cap) return;
    uint64_t done = 0;
    if (s->n >= FLUSH_COMPUTE || (s->n >= eager && sem_value(s->tl, &done) == 0 && done >= s->submitted)) flush(s);
}

/* transfers batch up to FLUSH_XFER (recordEvent/sync flushes the whole burst in one submit) */
static void after_xfer(Stream *s) {
    if (s->cap) return;
    if (s->n >= FLUSH_XFER) flush(s);
}

/* AMD's Windows driver replays a captured buffer slower than one recorded again (decode, a
   Radeon 8060S: 5-8%), and the profiler sees only recorded launches. ZINC_VK_GRAPHS=1 / 0
   decides instead; ZINC_VK_NO_GRAPHS as before. */
bool zinc_vk_graphs_available(void) {
    static int ok = -1;
    if (!dev || getenv("ZINC_VK_NO_GRAPHS")) return false;
    if (ok < 0) {
        const char *v = getenv("ZINC_VK_GRAPHS"), *p = getenv("ZINC_VK_PROF");
        if (v && *v) ok = strcmp(v, "0") != 0;
        else ok = !(p && *p && strcmp(p, "0")) && driver_id != 1;
    }
    return ok;
}

void zinc_vk_no_barrier(void *sp) {
    if (!dev) return;
    const char *e = getenv("ZINC_VK_OVERLAP");
    if (e && strcmp(e, "0") == 0) return;
    lock(&mu);
    st(sp)->no_barrier = true;
    unlock(&mu);
}

bool zinc_vk_capture_begin(void *sp) {
    if (!dev) return false;
    lock(&mu);
    Stream *s = st(sp);
    if (s->cap) { unlock(&mu); return false; }
    s->no_barrier = false;
    VkGraph *g = calloc(1, sizeof *g);
    VkCommandPoolCreateInfo pi = { ST_COMMAND_POOL_CREATE_INFO, NULL, 0, qfam };
    VkCommandBufferAllocateInfo ai = { ST_COMMAND_BUFFER_ALLOCATE_INFO, NULL, 0, 0, 1 };
    VkCommandBufferBeginInfo bi = { ST_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL };
    bool ok = g != NULL && vkCreateCommandPool(dev, &pi, NULL, &g->pool) == 0;
    if (ok) {
        ai.commandPool = g->pool;
        ok = vkAllocateCommandBuffers(dev, &ai, &g->cb) == 0 && vkBeginCommandBuffer(g->cb, &bi) == 0;
    }
    if (ok) {
        s->cap = g;
    } else if (g) {
        if (g->pool) vkDestroyCommandPool(dev, g->pool, NULL);
        free(g);
    }
    unlock(&mu);
    return ok;
}

bool zinc_vk_capture_end(void *sp, void **exec) {
    if (exec) *exec = NULL;
    if (!dev) return false;
    lock(&mu);
    Stream *s = st(sp);
    VkGraph *g = s->cap;
    s->cap = NULL;
    if (!g) { unlock(&mu); return false; }
    if (g->failed || g->n == 0) {
        vkEndCommandBuffer(g->cb);
        vkDestroyCommandPool(dev, g->pool, NULL);
        free(g);
        unlock(&mu);
        return false;
    }
    barrier_ex(g->cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER, ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE,
               STAGE_HOST, ACCESS_HOST_READ | ACCESS_HOST_WRITE);
    bool ok = vkEndCommandBuffer(g->cb) == 0;
    if (!ok) {
        vkDestroyCommandPool(dev, g->pool, NULL);
        free(g);
    } else if (exec) {
        *exec = g;
    }
    unlock(&mu);
    return ok;
}

bool zinc_vk_graph_launch(void *exec, void *sp) {
    VkGraph *g = exec;
    if (!dev || !g) return false;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = flush(s);
    if (ok && g->last_val) {
        uint64_t got = 0;
        if (sem_value(g->last_sem, &got) != 0 || got < g->last_val) {
            VkSemaphore sem = g->last_sem;
            uint64_t val = g->last_val;
            unlock(&mu);
            ok = wait_sem(sem, val);
            lock(&mu);
        }
    }
    uint64_t v = 0;
    if (ok) ok = submit_cb(s, g->cb, false, &v);
    if (ok) g->last_sem = s->tl, g->last_val = v;
    unlock(&mu);
    return ok;
}

void zinc_vk_graph_destroy(void *exec) {
    VkGraph *g = exec;
    if (!dev || !g) return;
    lock(&mu);
    if (g->last_val) {
        VkSemaphore sem = g->last_sem;
        uint64_t val = g->last_val;
        unlock(&mu);
        wait_sem(sem, val);
        lock(&mu);
    }
    vkDestroyCommandPool(dev, g->pool, NULL);
    unlock(&mu);
    free(g);
}

/* submit and wait; mu is held on entry and exit, released while waiting */
static void prof_late(void); /* (vulkan_kern.c) */
static bool sync_locked(Stream *s) {
    if (!flush(s)) return false;
    uint64_t v = s->submitted;
    unlock(&mu);
    bool ok = wait_sem(s->tl, v);
    if (ok) prof_late();
    lock(&mu);
    if (ok && s->submitted == v && s->rec < 0 && s->xrec < 0) s->stage_used = 0;
    return ok;
}

/* every stream's work submitted and done (mu held, released while waiting) */
static bool idle_locked(void) {
    bool ok = true;
    for (int i = 0; i < nstreams; i++) ok = sync_locked(streams[i]) && ok;
    return ok;
}

static Stream *stream_new(void) {
    if (!dev) return NULL;
    Stream *s = calloc(1, sizeof *s);
    s->rec = -1;
    s->xrec = -1;
    VkCommandPoolCreateInfo pi = { ST_COMMAND_POOL_CREATE_INFO, NULL, POOL_RESET_COMMAND_BUFFER, qfam };
    VkSemaphoreTypeCreateInfo ty = { ST_SEMAPHORE_TYPE_CREATE_INFO, NULL, SEMAPHORE_TIMELINE, 0 };
    VkSemaphoreCreateInfo si = { ST_SEMAPHORE_CREATE_INFO, &ty, 0 };
    VkCommandBuffer cbs[NCB];
    VkCommandBufferAllocateInfo ai = { ST_COMMAND_BUFFER_ALLOCATE_INFO, NULL, 0, 0, NCB };
    if (vkCreateCommandPool(dev, &pi, NULL, &s->pool) != 0 || vkCreateSemaphore(dev, &si, NULL, &s->tl) != 0) return free(s), NULL;
    ai.commandPool = s->pool;
    if (vkAllocateCommandBuffers(dev, &ai, cbs) != 0) return free(s), NULL;
    for (int i = 0; i < NCB; i++) s->ring[i].cb = cbs[i];
    if (xfer_queue) {
        VkCommandPoolCreateInfo xpi = { ST_COMMAND_POOL_CREATE_INFO, NULL, POOL_RESET_COMMAND_BUFFER, xfer_fam };
        VkCommandBuffer xcbs[NCB];
        if (vkCreateCommandPool(dev, &xpi, NULL, &s->xpool) == 0) {
            ai.commandPool = s->xpool;
            if (vkAllocateCommandBuffers(dev, &ai, xcbs) == 0) {
                for (int i = 0; i < NCB; i++) s->xring[i].cb = xcbs[i];
            } else {
                vkDestroyCommandPool(dev, s->xpool, NULL);
                s->xpool = 0;
            }
        }
    }
    streams = realloc(streams, (size_t)(nstreams + 1) * sizeof *streams);
    streams[nstreams++] = s;
    return s;
}

void *zinc_vk_stream_create(void) {
    lock(&mu);
    Stream *s = stream_new();
    unlock(&mu);
    return s;
}

bool zinc_vk_stream_sync(void *sp) {
    if (!dev) return false;
    lock(&mu);
    bool ok = sync_locked(st(sp));
    unlock(&mu);
    return ok;
}

/* its work done, then its staging buffer and command buffers go; the timeline semaphore
 * stays, as events recorded on the stream may still be waited on */
void zinc_vk_stream_destroy(void *sp) {
    Stream *s = sp;
    if (!s || s == def || !dev) return;
    lock(&mu);
    sync_locked(s);
    for (int i = 0; i < nstreams; i++)
        if (streams[i] == s) streams[i] = streams[--nstreams];
    Buf *b = s->stage.size ? find(s->stage.addr) : NULL;
    if (b) remove_buf(b);
    if (s->xpool) vkDestroyCommandPool(dev, s->xpool, NULL);
    vkDestroyCommandPool(dev, s->pool, NULL);
    unlock(&mu);
    free(s);
}

/* ---- events: a point on a stream's timeline; timed ones also write a timestamp ---- */
typedef struct { VkSemaphore sem; uint64_t value; VkQueryPool qp; bool timed; } Event;

static void *event_new(bool timed) {
    if (!dev) return NULL;
    Event *e = calloc(1, sizeof *e);
    if (timed && ts_bits) {
        VkQueryPoolCreateInfo qi = { ST_QUERY_POOL_CREATE_INFO, NULL, 0, QUERY_TIMESTAMP, 1, 0 };
        e->timed = vkCreateQueryPool(dev, &qi, NULL, &e->qp) == 0;
    }
    return e;
}
void *zinc_vk_event_create(void) { return event_new(false); }
void *zinc_vk_event_create_timed(void) { return event_new(true); }
void zinc_vk_event_destroy(void *ep) {
    Event *e = ep;
    if (!e) return;
    if (e->timed) vkDestroyQueryPool(dev, e->qp, NULL);
    free(e);
}

bool zinc_vk_event_record(void *ep, void *sp) {
    Event *e = ep;
    if (!dev || !e) return false;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    if (e->timed) {
        VkCommandBuffer cb = (s->xrec >= 0 && xfer_ts_bits) ? s->xring[s->xrec].cb : cmd(s);
        if ((ok = cb != NULL)) {
            vkCmdResetQueryPool(cb, e->qp, 0, 1);
            vkCmdWriteTimestamp(cb, STAGE_BOTTOM, e->qp, 0);
        }
    }
    if (s->rec >= 0 || s->xrec >= 0) ok = ok && flush(s);
    e->sem = s->tl, e->value = s->submitted;
    unlock(&mu);
    return ok;
}

bool zinc_vk_event_sync(void *ep) {
    Event *e = ep;
    return e && (!e->sem || wait_sem(e->sem, e->value));
}

/* later work on s waits for e on the GPU (its next submission) */
bool zinc_vk_stream_wait_event(void *sp, void *ep) {
    Event *e = ep;
    if (!dev || !e) return false;
    if (!e->sem) return true;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    if (e->sem != s->tl) {
        flush(s); /* what is recorded so far does not wait */
        int i = 0;
        while (i < s->nw && s->wsem[i] != e->sem) i++;
        if (i == NWAIT) ok = sync_locked(s), i = s->nw;
        if (i == s->nw) s->wsem[s->nw++] = e->sem, s->wval[i] = 0;
        if (s->wval[i] < e->value) s->wval[i] = e->value;
    }
    unlock(&mu);
    return ok;
}

bool zinc_vk_event_elapsed(void *a, void *b, float *ms) {
    Event *x = a, *y = b;
    if (!x || !y || !x->timed || !y->timed || !zinc_vk_event_sync(x) || !zinc_vk_event_sync(y)) return false;
    uint64_t t0, t1;
    if (vkGetQueryPoolResults(dev, x->qp, 0, 1, sizeof t0, &t0, sizeof t0, QUERY_RESULT_64 | QUERY_RESULT_WAIT) != 0) return false;
    if (vkGetQueryPoolResults(dev, y->qp, 0, 1, sizeof t1, &t1, sizeof t1, QUERY_RESULT_64 | QUERY_RESULT_WAIT) != 0) return false;
    *ms = (float)((double)(int64_t)(t1 - t0) * props.properties.limits.timestampPeriod * 1e-6);
    return true;
}
