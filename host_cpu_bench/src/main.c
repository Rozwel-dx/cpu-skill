#define _GNU_SOURCE
#include "bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint64_t nsec_of(clockid_t id) {
    struct timespec ts;
    clock_gettime(id, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void usage(void) {
    fputs(
        "usage: host-cpu-bench --scene NAME [options]\n"
        "  --scene NAME       preprocess | h2d | d2h | launch | dataloader | pipeline | all\n"
        "  --backend NAME     cpu | ascend | cuda | auto   (default cpu)\n"
        "  --cpu N            bind this physical CPU (default 0, -1 = no bind)\n"
        "  --iters N          timed iterations (default 20)\n"
        "  --warmup N         warmup iterations (default 1)\n"
        "  --n --c --h --w    tensor shape (default 8 64 128 128)\n"
        "  --list             print scenes and exit\n"
        "  -v                 verbose\n"
        "\n"
        "Score is wall seconds / rate. IPC, miss_rate, mhz, cpu_util explain only.\n",
        stdout);
}

static int parse_u64(const char *s, uint64_t *out) {
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!s || !end || *end)
        return -1;
    *out = (uint64_t)v;
    return 0;
}

static int parse_int(const char *s, int *out) {
    uint64_t v;
    if (parse_u64(s, &v) != 0)
        return -1;
    *out = (int)v;
    return 0;
}

static int run_one(const struct scene *sc, struct scene_cfg *cfg, int cpu) {
    struct scene_cfg warm_cfg = *cfg;
    struct scene_result warm = {0}, timed = {0};

    printf("scene=%s kind=%s backend=%s cpu=%d n=%d c=%d h=%d w=%d iters=%llu warmup=%llu\n",
           sc->name, sc->kind, cfg->backend, cpu, cfg->n, cfg->c, cfg->h, cfg->w,
           (unsigned long long)cfg->iters, (unsigned long long)cfg->warmup);

    if (cfg->warmup > 0) {
        warm_cfg.iters = cfg->warmup;
        if (sc->run(&warm_cfg, &warm) != 0 && !warm.skipped) {
            fprintf(stderr, "warmup failed for %s\n", sc->name);
            return 1;
        }
        if (warm.skipped) {
            printf("result scene=%s skipped=1 reason=%s\n", sc->name,
                   warm.skip_reason ? warm.skip_reason : "unknown");
            return 0;
        }
    }

    struct pmu *pmu = pmu_open_self();
    if (!pmu)
        fprintf(stderr, "[warn] perf_event_open failed (perf_event_paranoid); IPC unavailable\n");

    uint64_t wall0 = nsec_of(CLOCK_MONOTONIC);
    uint64_t cpu0 = nsec_of(CLOCK_PROCESS_CPUTIME_ID);
    if (pmu)
        pmu_enable(pmu);

    int rc = sc->run(cfg, &timed);

    if (pmu)
        pmu_disable(pmu);
    uint64_t cpu1 = nsec_of(CLOCK_PROCESS_CPUTIME_ID);
    uint64_t wall1 = nsec_of(CLOCK_MONOTONIC);

    if (rc != 0 && !timed.skipped) {
        fprintf(stderr, "scene %s failed\n", sc->name);
        pmu_close(pmu);
        return 1;
    }
    if (timed.skipped) {
        printf("result scene=%s skipped=1 reason=%s\n", sc->name,
               timed.skip_reason ? timed.skip_reason : "unknown");
        pmu_close(pmu);
        return 0;
    }

    double seconds = (wall1 > wall0) ? (wall1 - wall0) / 1e9 : 0.0;
    double cpu_s = (cpu1 > cpu0) ? (cpu1 - cpu0) / 1e9 : 0.0;
    double cpu_util = (seconds > 0) ? cpu_s / seconds : 0.0;
    double mbs = (seconds > 0) ? (timed.bytes_in / 1e6) / seconds : 0.0;
    double units_s = (seconds > 0) ? timed.units_done / seconds : 0.0;

    struct pmu_snap snap = {0};
    if (pmu)
        pmu_read(pmu, &snap);
    pmu_close(pmu);

    double ipc = 0, miss_rate = 0, mhz = 0;
    const char *pmu_st = "unavailable";
    if (snap.ok && snap.cycles > 0) {
        ipc = (double)snap.instructions / (double)snap.cycles;
        if (snap.refs > 0)
            miss_rate = (double)snap.misses / (double)snap.refs;
        if (cpu_s > 0)
            mhz = (snap.cycles / cpu_s) / 1e6;
        pmu_st = (snap.running < snap.enabled) ? "multiplexed" : "ok";
    }

    printf(
        "result scene=%s kind=%s backend=%s skipped=0 "
        "seconds=%.6f rate_mbs=%.3f %s_s=%.3f "
        "ipc=%.3f miss_rate=%.4f mhz=%.1f cpu_util=%.3f pmu=%s "
        "cycles=%llu instructions=%llu misses=%llu refs=%llu "
        "bytes_in=%llu units=%llu checksum=%llu\n",
        sc->name, sc->kind, cfg->backend, seconds, mbs, timed.unit_name, units_s,
        ipc, miss_rate, mhz, cpu_util, pmu_st,
        (unsigned long long)snap.cycles,
        (unsigned long long)snap.instructions,
        (unsigned long long)snap.misses,
        (unsigned long long)snap.refs,
        (unsigned long long)timed.bytes_in,
        (unsigned long long)timed.units_done,
        (unsigned long long)timed.checksum);

    printf(
        "score: compare rate_mbs (and seconds) across machines; "
        "ipc/miss_rate/mhz/cpu_util are explain-only\n");
    if (cpu_util < 0.2)
        printf("hint: cpu_util < 0.2 — likely waiting on device/IO, not a CPU-compute score\n");
    return 0;
}

int main(int argc, char **argv) {
    struct scene_cfg cfg = {
        .backend = "cpu",
        .n = 8,
        .c = 64,
        .h = 128,
        .w = 128,
        .iters = 20,
        .warmup = 1,
        .verbose = 0,
    };
    int cpu = 0;
    const char *scene_name = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--scene") && i + 1 < argc)
            scene_name = argv[++i];
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc)
            cfg.backend = argv[++i];
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) {
            if (parse_int(argv[++i], &cpu) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--iters") && i + 1 < argc) {
            if (parse_u64(argv[++i], &cfg.iters) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) {
            if (parse_u64(argv[++i], &cfg.warmup) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--n") && i + 1 < argc) {
            if (parse_int(argv[++i], &cfg.n) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--c") && i + 1 < argc) {
            if (parse_int(argv[++i], &cfg.c) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--h") && i + 1 < argc) {
            if (parse_int(argv[++i], &cfg.h) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--w") && i + 1 < argc) {
            if (parse_int(argv[++i], &cfg.w) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--list")) {
            scene_list();
            return 0;
        } else if (!strcmp(argv[i], "-v"))
            cfg.verbose = 1;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            usage();
            return 0;
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            usage();
            return 2;
        }
    }

    if (!scene_name) {
        usage();
        return 2;
    }

    hostinfo_print();
    if (bind_cpu(cpu) != 0)
        return 1;

    if (!strcmp(scene_name, "all")) {
        int rc = 0;
        for (int i = 0;; i++) {
            const struct scene *sc = scene_at(i);
            if (!sc)
                break;
            if (run_one(sc, &cfg, cpu) != 0)
                rc = 1;
        }
        return rc;
    }

    const struct scene *sc = scene_find(scene_name);
    if (!sc) {
        fprintf(stderr, "unknown scene: %s\n", scene_name);
        scene_list();
        return 2;
    }
    return run_one(sc, &cfg, cpu);
}
