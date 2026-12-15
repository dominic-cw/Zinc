#ifndef ZINC_CUDA_HAL_H
#define ZINC_CUDA_HAL_H

#include <stddef.h>
#include <stdint.h>

typedef uint64_t ZincDevPtr;
typedef void    *ZincStream;
typedef void    *ZincEvent;
typedef void    *ZincModule;
typedef void    *ZincFunc;

typedef struct {
    char     name[128];
    uint64_t vram_total;
    uint64_t vram_free;
    int      cc_major, cc_minor, sm_count, warp_size;
    bool     has_int8_dot, has_fp16_mma;
    /* DRAM peak: memory clock (kHz) x bus width (bits); 0 when the device does not say. */
    uint32_t mem_clock_khz, mem_bus_bits;
} ZincDevInfo;

typedef struct {
    void        *host_ptr;
    ZincDevPtr  dev_ptr;
    size_t       bytes;
} ZincHostRing;

bool zinc_cuda_init(int device_ordinal);
int  zinc_cuda_device_count(void);
bool zinc_cuda_set_device(int device_ordinal);
void zinc_cuda_shutdown(void);
bool zinc_cuda_dev_info(ZincDevInfo *out);
/* 1: a display runs on this GPU (its kernel watchdog), 0: none, -1: unknown */
int  zinc_cuda_display(void);
bool zinc_cuda_mem_info(uint64_t *out_free, uint64_t *out_total);

ZincDevPtr zinc_cuda_buf_alloc(size_t bytes);
void        zinc_cuda_buf_free(ZincDevPtr ptr);
bool        zinc_cuda_buf_upload(ZincDevPtr dst, const void *src, size_t bytes, ZincStream stream);
bool        zinc_cuda_buf_download(void *dst, ZincDevPtr src, size_t bytes, ZincStream stream);
bool        zinc_cuda_buf_copy(ZincDevPtr dst, ZincDevPtr src, size_t bytes, ZincStream stream);

/* Virtual memory: a reserved range with slabs mapped and unmapped in it (0 granularity: none). */
size_t     zinc_cuda_vmm_granularity(void);
ZincDevPtr zinc_cuda_va_reserve(size_t bytes);
void       zinc_cuda_va_free(ZincDevPtr p, size_t bytes);
uint64_t   zinc_cuda_vmm_map(ZincDevPtr p, size_t bytes);
void       zinc_cuda_vmm_unmap(ZincDevPtr p, size_t bytes, uint64_t h);

ZincStream zinc_cuda_stream_create(void);
void        zinc_cuda_stream_destroy(ZincStream s);
bool        zinc_cuda_stream_sync(ZincStream s);
bool        zinc_cuda_wait_flag(const volatile uint32_t *f, ZincStream s);

ZincEvent  zinc_cuda_event_create(void);
ZincEvent  zinc_cuda_event_create_timed(void);
bool        zinc_cuda_event_elapsed(ZincEvent a, ZincEvent b, float *ms);
void        zinc_cuda_event_destroy(ZincEvent e);
bool        zinc_cuda_event_record(ZincEvent e, ZincStream s);
bool        zinc_cuda_event_sync(ZincEvent e);
bool        zinc_cuda_stream_wait_event(ZincStream s, ZincEvent e);
/* The last driver failure's CUresult in this thread (0: none yet); 2 is OOM
   (recoverable), 700/715/719-class codes are sticky context faults. Names only. */
int         zinc_cuda_last_error(void);
void        zinc_cuda_clear_last_error(void);
bool        zinc_cuda_host_register(void *p, size_t bytes);
void        zinc_cuda_host_unregister(void *p);
uint64_t    zinc_cuda_host_map(void *p, size_t bytes, bool *owned);

bool zinc_cuda_host_ring_alloc(size_t bytes, ZincHostRing *out);
void zinc_cuda_host_ring_free(ZincHostRing *ring);

/* Load PTX directly via CUDA Driver API (works without nvcc). */
ZincModule zinc_cuda_load_ptx(const char *ptx_src);
void        zinc_cuda_unload_module(ZincModule mod);
ZincFunc   zinc_cuda_get_func(ZincModule mod, const char *name);
bool        zinc_cuda_launch(ZincFunc fn,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t bx, uint32_t by, uint32_t bz,
                              uint32_t smem_bytes, ZincStream stream,
                              void **kernel_params);

#endif
