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

static bool make_buf(uint64_t bytes, bool host, Buf *o) {
    memset(o, 0, sizeof *o);
    bytes = (bytes + 255) & ~(uint64_t)255;
    VkBufferCreateInfo bi = { ST_BUFFER_CREATE_INFO, NULL, 0, bytes, USAGE_STORAGE | USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST | USAGE_DEVICE_ADDRESS, 0, 0, NULL };
    if (vkCreateBuffer(dev, &bi, NULL, &o->buf) != 0) return false;
    VkMemoryRequirements rq;
    vkGetBufferMemoryRequirements(dev, o->buf, &rq);
    uint32_t t = host ? pick_type(rq.memoryTypeBits, MEM_HOST_VISIBLE | MEM_HOST_COHERENT, MEM_HOST_CACHED)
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

static uint64_t alloc_locked(size_t bytes, bool host, void **map) {
    Buf b;
    if (!dev || !bytes || !make_buf(bytes, host, &b)) return 0;
    add_buf(b);
    if (map) *map = b.map;
    return b.addr;
}

uint64_t zinc_vk_buf_alloc(size_t bytes) {
    lock(&mu);
    uint64_t p = alloc_locked(bytes, false, NULL);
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

/* ---- streams ---- */
enum { NCB = 8, NWAIT = 8, FLUSH_AT = 64, STAGE_MAX = 64 << 20 };
typedef struct { VkCommandBuffer cb; uint64_t value; } Cmd;
typedef struct {
    VkCommandPool pool;
    VkSemaphore tl;
    uint64_t submitted;
    Cmd ring[NCB];
    int at, rec, n; /* ring slot recording (rec), commands in it */
    VkSemaphore wsem[NWAIT];
    uint64_t wval[NWAIT];
    int nw;
    Buf stage;
    uint64_t stage_used;
    /* graph capture (zinc_vk_capture_*): launches record into cap, which is kept and
       submitted again by zinc_vk_graph_launch; any other command breaks the capture (what
       it recorded is submitted at once and the rest runs as usual) */
    VkCommandBuffer cap;
    bool capturing, cap_broken;
    uint64_t cap_value;
    bool nobar; /* zinc_vk_no_barrier: the next command goes in without the barrier before it */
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

static void barrier(VkCommandBuffer cb, uint32_t dst_stage, uint32_t dst_access) {
    VkMemoryBarrier mb = { ST_MEMORY_BARRIER, NULL, ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE | ACCESS_HOST_WRITE, dst_access };
    vkCmdPipelineBarrier(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER | STAGE_HOST, dst_stage, 0, 1, &mb, 0, NULL, 0, NULL);
}

static bool flush(Stream *s);
static void cap_break(Stream *s);

/* the stream's recording command buffer, with a barrier after everything before it */
static VkCommandBuffer cmd(Stream *s) {
    if (s->capturing) cap_break(s); /* (a copy, a transfer: not in a graph) */
    if (s->rec < 0) {
        Cmd *c = &s->ring[s->at];
        if (c->value && !wait_sem(s->tl, c->value)) return NULL;
        vkResetCommandBuffer(c->cb, 0);
        VkCommandBufferBeginInfo bi = { ST_COMMAND_BUFFER_BEGIN_INFO, NULL, CB_ONE_TIME, NULL };
        vkBeginCommandBuffer(c->cb, &bi);
        s->rec = s->at, s->at = (s->at + 1) % NCB, s->n = 0;
    }
    VkCommandBuffer cb = s->ring[s->rec].cb;
    if (!s->nobar) barrier(cb, STAGE_COMPUTE_SHADER | STAGE_TRANSFER, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
    s->nobar = false;
    s->n++;
    return cb;
}

/* a launch's command buffer: the capture's while one is open */
static VkCommandBuffer cmd_launch(Stream *s) {
    if (!s->capturing) return cmd(s);
    if (!s->nobar) barrier(s->cap, STAGE_COMPUTE_SHADER | STAGE_TRANSFER, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_TRANSFER_READ | ACCESS_TRANSFER_WRITE);
    s->nobar = false;
    return s->cap;
}

/* cb submitted on s's timeline after its earlier work; its value in *v */
static bool submit_cb(Stream *s, VkCommandBuffer cb, uint64_t *v) {
    uint64_t val = ++s->submitted;
    uint32_t stages[NWAIT];
    for (int i = 0; i < s->nw; i++) stages[i] = STAGE_ALL;
    VkTimelineSemaphoreSubmitInfo ti = { ST_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, (uint32_t)s->nw, s->wval, 1, &val };
    VkSubmitInfo si = { ST_SUBMIT_INFO, &ti, (uint32_t)s->nw, s->wsem, stages, 1, &cb, 1, &s->tl };
    VkResult r = vkQueueSubmit(queue, 1, &si, (uint64_t)0);
    s->nw = 0;
    if (r != 0) {
        fprintf(stderr, "zn: Vulkan submit failed (%d)%s\n", r, r == -4 ? ": the device is lost (a kernel fault or hang)" : "");
        s->submitted--;
        return false;
    }
    *v = val;
    return true;
}

/* a command other than a launch in a capture: what it recorded runs now, in order */
static void cap_break(Stream *s) {
    s->capturing = false, s->cap_broken = true;
    flush(s); /* the work recorded before the capture began */
    barrier(s->cap, STAGE_HOST, ACCESS_HOST_READ | ACCESS_HOST_WRITE);
    vkEndCommandBuffer(s->cap);
    submit_cb(s, s->cap, &s->cap_value);
}

static bool flush(Stream *s) {
    if (s->capturing) cap_break(s);
    if (s->rec < 0) return true;
    VkCommandBuffer cb = s->ring[s->rec].cb;
    barrier(cb, STAGE_HOST, ACCESS_HOST_READ | ACCESS_HOST_WRITE);
    vkEndCommandBuffer(cb);
    uint64_t v = ++s->submitted;
    uint32_t stages[NWAIT];
    for (int i = 0; i < s->nw; i++) stages[i] = STAGE_ALL;
    VkTimelineSemaphoreSubmitInfo ti = { ST_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, (uint32_t)s->nw, s->wval, 1, &v };
    VkSubmitInfo si = { ST_SUBMIT_INFO, &ti, (uint32_t)s->nw, s->wsem, stages, 1, &cb, 1, &s->tl };
    VkResult r = vkQueueSubmit(queue, 1, &si, (uint64_t)0);
    s->rec = -1, s->nw = 0;
    if (r != 0) { /* nothing will signal v: no wait may hang on it */
        fprintf(stderr, "zn: Vulkan submit failed (%d)%s\n", r, r == -4 ? ": the device is lost (a kernel fault or hang)" : "");
        s->submitted--;
        return false;
    }
    s->ring[(s->at + NCB - 1) % NCB].value = v;
    return true;
}

/* submit at FLUSH_AT commands, or early when the GPU has run dry (so it starts) */
static void after(Stream *s) {
    if (s->capturing) return;
    uint64_t done = 0;
    if (s->n >= FLUSH_AT || (s->n >= eager && sem_value(s->tl, &done) == 0 && done >= s->submitted)) flush(s);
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
    if (ok && s->submitted == v && s->rec < 0) s->stage_used = 0;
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
    VkCommandPoolCreateInfo pi = { ST_COMMAND_POOL_CREATE_INFO, NULL, POOL_RESET_COMMAND_BUFFER, qfam };
    VkSemaphoreTypeCreateInfo ty = { ST_SEMAPHORE_TYPE_CREATE_INFO, NULL, SEMAPHORE_TIMELINE, 0 };
    VkSemaphoreCreateInfo si = { ST_SEMAPHORE_CREATE_INFO, &ty, 0 };
    VkCommandBuffer cbs[NCB];
    VkCommandBufferAllocateInfo ai = { ST_COMMAND_BUFFER_ALLOCATE_INFO, NULL, 0, 0, NCB };
    if (vkCreateCommandPool(dev, &pi, NULL, &s->pool) != 0 || vkCreateSemaphore(dev, &si, NULL, &s->tl) != 0) return free(s), NULL;
    ai.commandPool = s->pool;
    if (vkAllocateCommandBuffers(dev, &ai, cbs) != 0) return free(s), NULL;
    for (int i = 0; i < NCB; i++) s->ring[i].cb = cbs[i];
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
        VkCommandBuffer cb = cmd(s);
        if ((ok = cb != NULL)) {
            vkCmdResetQueryPool(cb, e->qp, 0, 1);
            vkCmdWriteTimestamp(cb, STAGE_BOTTOM, e->qp, 0);
        }
    }
    if (s->rec >= 0) ok = ok && flush(s);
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

/* ---- graphs: a segment of launches recorded once, submitted again as it is ---- */
typedef struct { VkCommandBuffer cb; VkCommandPool pool; Stream *s; uint64_t value; bool broken; } Graph;
static int graphs_ok = -1;

bool zinc_vk_graphs_available(void) {
    if (graphs_ok < 0) {
        /* opt-in (ZINC_VK_GRAPHS=1): replaying the captured buffers measured slower than
           recording them again on AMD's Windows driver (decode 82 -> 74 t/s, rounds of 3 streams
           111 -> 88) */
        const char *v = getenv("ZINC_VK_GRAPHS");
        graphs_ok = v && strcmp(v, "0") && !getenv("ZINC_VK_PROF");
    }
    return dev && graphs_ok;
}

bool zinc_vk_capture_begin(void *sp) {
    if (!zinc_vk_graphs_available()) return false;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = !s->capturing;
    VkCommandBuffer cb = NULL;
    VkCommandBufferAllocateInfo ai = { ST_COMMAND_BUFFER_ALLOCATE_INFO, NULL, s->pool, 0, 1 };
    ok = ok && vkAllocateCommandBuffers(dev, &ai, &cb) == 0;
    VkCommandBufferBeginInfo bi = { ST_COMMAND_BUFFER_BEGIN_INFO, NULL, 0x4 /* SIMULTANEOUS_USE */, NULL };
    ok = ok && vkBeginCommandBuffer(cb, &bi) == 0;
    if (ok) s->cap = cb, s->capturing = true, s->cap_broken = false, s->cap_value = 0;
    unlock(&mu);
    return ok;
}

bool zinc_vk_capture_end(void *sp, void **exec) {
    lock(&mu);
    Stream *s = st(sp);
    Graph *g = calloc(1, sizeof *g);
    g->cb = s->cap, g->pool = s->pool, g->s = s;
    if (s->cap_broken) {
        g->broken = true, g->value = s->cap_value;
    } else if (s->capturing) {
        barrier(s->cap, STAGE_HOST, ACCESS_HOST_READ | ACCESS_HOST_WRITE);
        vkEndCommandBuffer(s->cap);
    }
    s->capturing = false, s->cap_broken = false, s->cap = NULL;
    unlock(&mu);
    *exec = g;
    return true;
}

/* broken: its launches ran when the capture broke; never submitted again */
bool zinc_vk_graph_broken(void *exec) { return exec && ((Graph *)exec)->broken; }

/* the stream's next command may overlap the ones since the last barrier: the caller vouches
   that it reads nothing they write and writes nothing they read or write */
void zinc_vk_no_barrier(void *s) {
    lock(&mu);
    st(s)->nobar = true;
    unlock(&mu);
}

bool zinc_vk_graph_launch(void *exec, void *sp) {
    Graph *g = exec;
    if (!g || g->broken) return g != NULL;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = flush(s) && submit_cb(s, g->cb, &g->value);
    unlock(&mu);
    return ok;
}

void zinc_vk_graph_destroy(void *exec) {
    Graph *g = exec;
    if (!g || !dev) return;
    if (g->value) wait_sem(g->s->tl, g->value);
    lock(&mu);
    vkFreeCommandBuffers(dev, g->pool, 1, &g->cb);
    unlock(&mu);
    free(g);
}
