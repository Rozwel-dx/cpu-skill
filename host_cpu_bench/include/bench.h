#ifndef HOST_CPU_BENCH_H
#define HOST_CPU_BENCH_H

#include <stdint.h>

struct scene_cfg {
    const char *backend; /* cpu | ascend | cuda */
    const char *out_path; /* unused for now; reserved */
    int n, c, h, w;
    uint64_t iters;
    uint64_t warmup;
    int verbose;
};

struct scene_result {
    uint64_t iters_done;
    uint64_t bytes_in;     /* payload bytes processed (all iters) */
    uint64_t units_done;   /* samples / copies / launches */
    const char *unit_name; /* "samples" | "copies" | "launches" */
    uint64_t checksum;
    int skipped;
    const char *skip_reason;
};

struct scene {
    const char *name;
    const char *kind;  /* cpu | copy | launch | io | pipeline */
    const char *blurb;
    int (*run)(const struct scene_cfg *cfg, struct scene_result *out);
};

const struct scene *scene_find(const char *name);
const struct scene *scene_at(int i);
void scene_list(void);

int bind_cpu(int cpu);
void hostinfo_print(void);

struct pmu_snap {
    uint64_t cycles;
    uint64_t instructions;
    uint64_t misses;
    uint64_t refs;
    uint64_t enabled;
    uint64_t running;
    int ok;
};

struct pmu;

struct pmu *pmu_open_self(void);
void pmu_enable(struct pmu *p);
void pmu_disable(struct pmu *p);
int pmu_read(struct pmu *p, struct pmu_snap *s);
void pmu_close(struct pmu *p);

int scene_preprocess(const struct scene_cfg *cfg, struct scene_result *out);
int scene_h2d(const struct scene_cfg *cfg, struct scene_result *out);
int scene_d2h(const struct scene_cfg *cfg, struct scene_result *out);
int scene_launch(const struct scene_cfg *cfg, struct scene_result *out);
int scene_dataloader(const struct scene_cfg *cfg, struct scene_result *out);
int scene_pipeline(const struct scene_cfg *cfg, struct scene_result *out);

#endif
