/* Part of vulkan_hal.c (included there): host <-> device: staging copies, imported host
 * memory, mapped rings and flag waits. */
/* ---- host memory imported in place (VK_EXT_external_memory_host): uploads from it skip
 * the staging copy. Pieces of at most 1 GiB, a buffer each; tag: the registered pointer ---- */
typedef struct { uintptr_t base; size_t len; VkBuffer buf; VkDeviceMemory mem; uintptr_t tag; } Host;
static Host *hosts;
static size_t nhosts, caphosts;

static void drop_hosts(uintptr_t tag) {
    size_t j = 0;
    for (size_t i = 0; i < nhosts; i++) {
        if (hosts[i].tag == tag) {
            vkDestroyBuffer(dev, hosts[i].buf, NULL);
            vkFreeMemory(dev, hosts[i].mem, NULL);
        } else hosts[j++] = hosts[i];
    }
    nhosts = j;
}

static bool import_piece(uintptr_t at, size_t len, uintptr_t tag) {
    VkMemoryHostPointerPropertiesEXT hp = { ST_MEMORY_HOST_POINTER_PROPERTIES, NULL, 0 };
    if (vkGetMemoryHostPointerPropertiesEXT(dev, HOST_ALLOCATION_HANDLE, (void *)at, &hp) != 0 || !hp.memoryTypeBits) return false;
    VkExternalMemoryBufferCreateInfo eb = { ST_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, HOST_ALLOCATION_HANDLE };
    uint32_t fams[2] = { qfam, xfer_fam };
    VkBufferCreateInfo bi = { ST_BUFFER_CREATE_INFO, &eb, 0, len, USAGE_TRANSFER_SRC | USAGE_TRANSFER_DST,
                              xfer_fam != UINT32_MAX ? 1u : 0u, xfer_fam != UINT32_MAX ? 2u : 0u, xfer_fam != UINT32_MAX ? fams : NULL };
    Host h = { at, len, 0, 0, tag };
    if (vkCreateBuffer(dev, &bi, NULL, &h.buf) != 0) return false;
    VkMemoryRequirements rq;
    vkGetBufferMemoryRequirements(dev, h.buf, &rq);
    uint32_t t = pick_type(rq.memoryTypeBits & hp.memoryTypeBits, MEM_HOST_VISIBLE, 0);
    VkImportMemoryHostPointerInfoEXT im = { ST_IMPORT_MEMORY_HOST_POINTER_INFO, NULL, HOST_ALLOCATION_HANDLE, (void *)at };
    VkMemoryAllocateInfo ai = { ST_MEMORY_ALLOCATE_INFO, &im, len, t };
    if (t == UINT32_MAX || vkAllocateMemory(dev, &ai, NULL, &h.mem) != 0) {
        vkDestroyBuffer(dev, h.buf, NULL);
        return false;
    }
    vkBindBufferMemory(dev, h.buf, h.mem, 0);
    if (nhosts == caphosts) caphosts = caphosts ? 2 * caphosts : 16, hosts = realloc(hosts, caphosts * sizeof *hosts);
    hosts[nhosts++] = h;
    return true;
}

bool zinc_vk_host_register(void *ptr, size_t bytes) {
    if (!dev || !has_hostmem || !bytes) return false;
    const size_t piece = (size_t)1 << 30;
    uintptr_t lo = (uintptr_t)ptr & ~(host_align - 1), hi = ((uintptr_t)ptr + bytes + host_align - 1) & ~(host_align - 1);
    bool ok = true;
    lock(&mu);
    for (uintptr_t at = lo; at < hi && ok; at += piece) ok = import_piece(at, hi - at < piece ? hi - at : piece, (uintptr_t)ptr);
    if (!ok) drop_hosts((uintptr_t)ptr);
    unlock(&mu);
    return ok;
}

void zinc_vk_host_unregister(void *ptr) {
    lock(&mu);
    idle_locked(); /* (copies from it may be queued) */
    drop_hosts((uintptr_t)ptr);
    unlock(&mu);
}

static const Host *host_at(uintptr_t p) {
    for (size_t i = 0; i < nhosts; i++)
        if (p >= hosts[i].base && p < hosts[i].base + hosts[i].len) return &hosts[i];
    return NULL;
}

/* [src, src + n) all imported: copy commands straight from it */
static bool upload_direct(Stream *s, uint64_t dst, const void *src, size_t n) {
    for (uintptr_t p = (uintptr_t)src, e = p + n; p < e;) {
        const Host *h = host_at(p);
        if (!h) return false;
        p = h->base + h->len;
    }
    Buf *d = find(dst);
    if (!d || dst + n > d->addr + d->size) return false;
    for (uintptr_t p = (uintptr_t)src, e = p + n; p < e;) {
        const Host *h = host_at(p);
        uint64_t k = (e < h->base + h->len ? e : h->base + h->len) - p;
        VkBufferCopy r = { p - h->base, dst + (p - (uintptr_t)src) - d->addr, k };
        VkCommandBuffer cb = cmd_copy(s, dst + (p - (uintptr_t)src), 0, k);
        if (!cb) return false;
        vkCmdCopyBuffer(cb, h->buf, d->buf, 1, &r);
        after_xfer(s);
        p += k;
    }
    return true;
}

/* ---- transfers: through the stream's host-visible staging buffer ---- */
static bool stage_room(Stream *s, uint64_t want) {
    uint64_t cap = s->stage.size;
    if (cap - s->stage_used >= want && cap) return true;
    if (s->stage_used && !sync_locked(s)) return false;
    if (cap >= want || cap >= STAGE_MAX) return true;
    if (cap) remove_buf(find(s->stage.addr));
    uint64_t sz = want < (4 << 20) ? (4 << 20) : want > STAGE_MAX ? STAGE_MAX : want;
    if (!make_buf(sz, true, &s->stage)) return memset(&s->stage, 0, sizeof s->stage), false;
    add_buf(s->stage);
    s->stage_used = 0;
    return true;
}

static bool copy_cmd(Stream *s, uint64_t dst, uint64_t src, uint64_t n) {
    Buf *d = find(dst), *a = find(src);
    if (!d || !a || dst + n > d->addr + d->size || src + n > a->addr + a->size) {
        fprintf(stderr, "zn: Vulkan copy: an address is not in a GPU buffer\n");
        return false;
    }
    VkBufferCopy r = { src - a->addr, dst - d->addr, n };
    VkCommandBuffer cb = cmd_copy(s, dst, src, n);
    if (!cb) return false;
    vkCmdCopyBuffer(cb, a->buf, d->buf, 1, &r);
    after_xfer(s);
    return true;
}

bool zinc_vk_buf_upload(uint64_t dst, const void *src, size_t n, void *sp) {
    if (!dev) return false;
    if (!n) return true;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    Buf *mb = find_by_map(src, n);
    if (mb) {
        ok = copy_cmd(s, dst, mb->addr + (uint64_t)((uintptr_t)src - (uintptr_t)mb->map), n);
        n = 0;
    } else if (nhosts && upload_direct(s, dst, src, n)) {
        n = 0;
    }
    for (size_t at = 0; at < n && ok;) {
        uint64_t left = n - at, want = left < STAGE_MAX ? left : STAGE_MAX;
        if (!(ok = stage_room(s, want))) break;
        uint64_t room = s->stage.size - s->stage_used, k = left < room ? left : room;
        memcpy((char *)s->stage.map + s->stage_used, (const char *)src + at, k);
        ok = copy_cmd(s, dst + at, s->stage.addr + s->stage_used, k);
        s->stage_used += (k + 255) & ~(uint64_t)255;
        at += k;
    }
    unlock(&mu);
    return ok;
}

bool zinc_vk_buf_download(void *dst, uint64_t src, size_t n, void *sp) {
    if (!dev) return false;
    if (!n) return true;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = true;
    Buf *mb = find_by_map(dst, n);
    if (mb) {
        ok = copy_cmd(s, mb->addr + (uint64_t)((uintptr_t)dst - (uintptr_t)mb->map), src, n) && sync_locked(s);
        n = 0;
    }
    for (size_t at = 0; at < n && ok;) {
        uint64_t left = n - at, want = left < STAGE_MAX ? left : STAGE_MAX;
        if (!(ok = stage_room(s, want))) break;
        uint64_t room = s->stage.size - s->stage_used, k = left < room ? left : room, off = s->stage_used;
        s->stage_used += (k + 255) & ~(uint64_t)255; /* (no upload lands there while we wait) */
        ok = copy_cmd(s, s->stage.addr + off, src + at, k) && sync_locked(s);
        if (ok) memcpy((char *)dst + at, (const char *)s->stage.map + off, k);
        at += k;
    }
    unlock(&mu);
    return ok;
}

bool zinc_vk_buf_copy(uint64_t dst, uint64_t src, size_t n, void *sp) {
    if (!dev) return false;
    lock(&mu);
    bool ok = n == 0 || copy_cmd(st(sp), dst, src, n);
    unlock(&mu);
    return ok;
}

/* ---- mapped host memory: kernels read and write it through its device address ---- */
typedef struct { void *host_ptr; uint64_t dev_ptr; size_t bytes; } Ring;
bool zinc_vk_host_ring_alloc(size_t bytes, Ring *r) {
    lock(&mu);
    void *map = NULL;
    uint64_t p = alloc_locked(bytes, AT_HOST, &map);
    unlock(&mu);
    if (!p) return false;
    memset(map, 0, bytes);
    r->host_ptr = map, r->dev_ptr = p, r->bytes = bytes;
    return true;
}
/* VRAM the CPU can address (uncached: read it a cache line at a time); not cleared */
bool zinc_vk_bar_alloc(size_t bytes, Ring *r) {
    lock(&mu);
    void *map = NULL;
    uint64_t p = alloc_locked(bytes, AT_BAR, &map);
    unlock(&mu);
    if (!p) return false;
    r->host_ptr = map, r->dev_ptr = p, r->bytes = bytes;
    return true;
}
void zinc_vk_host_ring_free(Ring *r) {
    zinc_vk_buf_free(r->dev_ptr);
    memset(r, 0, sizeof *r);
}

/* spin on a flag a kernel sets in mapped memory; the stream's progress catches errors */
bool zinc_vk_wait_flag(const volatile uint32_t *f, void *sp) {
    if (!dev) return false;
    lock(&mu);
    Stream *s = st(sp);
    bool ok = flush(s);
    uint64_t v = s->submitted;
    unlock(&mu);
    double t0 = mono_s();
    for (unsigned spins = 0; ok; spins++) {
        if (*f) return true;
        if (spins % 64) continue;
        uint64_t got = 0;
        if (sem_value(s->tl, &got) != 0) return false;
        if (got >= v) {
            for (int i = 0; i < 1000 && !*f; i++) {}
            return *f != 0;
        }
        double t = mono_s() - t0;
        if (t > 2e-3) {
            nap();
        }
        if (t > wait_limit_s()) return false;
    }
    return false;
}
