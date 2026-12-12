#ifndef ZINC_HW_PROBE_H
#define ZINC_HW_PROBE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    bool     gpu_available;
    char     gpu_name[128];
    int      cc_major, cc_minor, driver_version;
    uint64_t vram_total_bytes, vram_free_bytes, vram_used_bytes;
    double   pcie_h2d_gbs, vram_d2d_gbs;
    /* every card (up to 16), same order as ordinals; extras beyond the first */
    int      dev_count;
    struct {
        char     name[128];
        int      cc_major, cc_minor;
        uint64_t vram_total_bytes, vram_free_bytes;
    } devs[16];
} ZincCudaProbe;

typedef struct {
    bool has_avx512f, has_avx512bw, has_avx512vnni, has_avx512vbmi2, has_avx512bf16, has_gfni, has_f16c;
} ZincCpuFlags;

typedef struct {
    double   nvme_read_gbs;
    bool     used_odirect;
    uint64_t disk_free_bytes;
} ZincStorageProbe;

typedef struct {
    bool hugepage_2m_available, madv_collapse_ok;
} ZincHugepageProbe;

void   zinc_probe_cpu_flags(ZincCpuFlags *out);
void   zinc_probe_cuda(ZincCudaProbe *out, bool run_bench);
void   zinc_bench_ddr(uint32_t nthreads, const int *cpu_ids, double *out_triad_gbs, double *out_read_gbs);
void   zinc_probe_storage(ZincStorageProbe *out, bool run_bench);
void   zinc_probe_hugepages(ZincHugepageProbe *out);
bool   zinc_set_high_priority(int target_nice, int *out_actual_nice);
void   zinc_pin_thread_cpu(int cpu_id);
double zinc_now_sec(void);

#endif
