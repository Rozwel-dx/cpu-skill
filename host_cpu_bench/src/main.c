#define _GNU_SOURCE
#include "bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Recorded in every JSON so compare.py can prove both sides used the same
 * build policy (README: --native must be on for both sides or neither). */
#ifndef HB_CC
#if defined(__clang__)
#define HB_CC "clang " __VERSION__
#elif defined(__GNUC__)
#define HB_CC "gcc " __VERSION__
#elif defined(__TINYC__)
#define HB_CC "tcc"
#else
#define HB_CC "unknown"
#endif
#endif


static int hb_color_stderr(void) {
    const char *force = getenv("HOST_CPU_BENCH_COLOR");
    if (force && (!strcmp(force, "1") || !strcmp(force, "true") || !strcmp(force, "yes") || !strcmp(force, "on")))
        return 1;
    if (getenv("NO_COLOR"))
        return 0;
    const char *term = getenv("TERM");
    if (term && !strcmp(term, "dumb"))
        return 0;
    return isatty(STDERR_FILENO);
}

static uint64_t nsec_of(clockid_t id) {
    struct timespec ts;
    clock_gettime(id, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void usage(void) {
    fputs(
        "usage: host-cpu-bench --scene NAME [options]\n"
        "  --scene NAME       dataloader | h2d | d2h | preprocess | tokenize | agent\n"
        "                     (speccpu is step 1; run it through ./run.sh)\n"
        "  --backend NAME     cpu | auto | ascend/npu | cuda/gpu | ppu\n"
        "                     (default cpu; device scenes treat cpu as auto)\n"
        "                     (xpu temporarily disabled; HOST_CPU_BENCH_ENABLE_XPU=1 re-enables)\n"
        "  --device N         only this GPU/NPU/PPU id (default -1 = first idle card)\n"
        "  --cpu N            bind this physical CPU (default 0, -1 = no bind)\n"
        "  --iters N          timed iterations (default 20)\n"
        "  --warmup N         warmup iterations (default 1)\n"
        "  --n --c --h --w    tensor shape (default 8 64 128 128)\n"
        "  --out FILE         write JSON report (compare.py input)\n"
        "  --label NAME       label stored in JSON (default: hostname)\n"
        "  --busy-pct N       warn if bound CPU is busier than N% before run (default 5)\n"
        "  --fail-if-busy     exit 3 when the idle check warns\n"
        "  --native           record that the binary was built with -march=native\n"

        "  --list             print scenes and exit\n"
        "  -v                 verbose\n"
        "\n"
        "Score is wall seconds / rate. IPC, miss_rate, mhz, cpu_util explain only.\n"
        "h2d/d2h need an idle card; otherwise exit 4.\n",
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

static int parse_double(const char *s, double *out) {
    char *end = NULL;
    double v = strtod(s, &end);
    if (!s || !end || *end)
        return -1;
    *out = v;
    return 0;
}

struct run_rec {
    char scene[32];
    char kind[16];
    int step;
    char backend[16];
    char unit_name[16];
    char method[16];
    char host_mem[16];
    char pmu[16];
    char skip_reason[160];
    int skipped;
    int bind_cpu;
    int n, c, h, w;
    uint64_t iters;
    uint64_t bytes_in;
    uint64_t units_done;
    uint64_t checksum;
    uint64_t cycles, instructions, misses, refs;
    double seconds, rate_mbs, units_s, ipc, miss_rate, mhz, cpu_util;
};

static void json_str(FILE *fp, const char *s) {
    fputc('"', fp);
    if (!s)
        s = "";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') {
            fputc('\\', fp);
            fputc((char)*p, fp);
        } else if (*p < 32)
            fprintf(fp, "\\u%04x", *p);
        else
            fputc((char)*p, fp);
    }
    fputc('"', fp);
}

static void write_run_json(FILE *fp, const struct run_rec *r) {
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"scene\": "); json_str(fp, r->scene); fprintf(fp, ",\n");
    fprintf(fp, "      \"kind\": "); json_str(fp, r->kind); fprintf(fp, ",\n");
    fprintf(fp, "      \"step\": %d,\n", r->step);
    fprintf(fp, "      \"backend\": "); json_str(fp, r->backend); fprintf(fp, ",\n");
    fprintf(fp, "      \"skipped\": %s,\n", r->skipped ? "true" : "false");
    if (r->skipped) {
        fprintf(fp, "      \"skip_reason\": "); json_str(fp, r->skip_reason); fprintf(fp, ",\n");
    }
    fprintf(fp,
            "      \"bind_cpu\": %d,\n"
            "      \"n\": %d, \"c\": %d, \"h\": %d, \"w\": %d,\n"
            "      \"iters\": %llu,\n"
            "      \"seconds\": %.6f,\n"
            "      \"rate_mbs\": %.3f,\n"
            "      \"units_s\": %.3f,\n"
            "      \"unit_name\": ",
            r->bind_cpu, r->n, r->c, r->h, r->w,
            (unsigned long long)r->iters, r->seconds, r->rate_mbs, r->units_s);
    json_str(fp, r->unit_name);
    fprintf(fp, ",\n");
    if (r->method[0]) {
        fprintf(fp, "      \"method\": ");
        json_str(fp, r->method);
        fprintf(fp, ",\n");
    }
    if (r->host_mem[0]) {
        fprintf(fp, "      \"host_mem\": ");
        json_str(fp, r->host_mem);
        fprintf(fp, ",\n");
    }
    fprintf(fp,
            "      \"ipc\": %.3f,\n"
            "      \"miss_rate\": %.4f,\n"
            "      \"mhz\": %.1f,\n"
            "      \"cpu_util\": %.3f,\n"
            "      \"pmu\": ",
            r->ipc, r->miss_rate, r->mhz, r->cpu_util);
    json_str(fp, r->pmu);
    fprintf(fp,
            ",\n"
            "      \"cycles\": %llu,\n"
            "      \"instructions\": %llu,\n"
            "      \"misses\": %llu,\n"
            "      \"refs\": %llu,\n"
            "      \"bytes_in\": %llu,\n"
            "      \"units_done\": %llu,\n"
            "      \"checksum\": %llu\n"
            "    }",
            (unsigned long long)r->cycles,
            (unsigned long long)r->instructions,
            (unsigned long long)r->misses,
            (unsigned long long)r->refs,
            (unsigned long long)r->bytes_in,
            (unsigned long long)r->units_done,
            (unsigned long long)r->checksum);
}

static void rec_init(struct run_rec *rec, const struct scene *sc, const struct scene_cfg *cfg, int cpu) {
    memset(rec, 0, sizeof(*rec));
    snprintf(rec->scene, sizeof(rec->scene), "%s", sc->name);
    snprintf(rec->kind, sizeof(rec->kind), "%s", sc->kind);
    rec->step = sc->step;
    snprintf(rec->backend, sizeof(rec->backend), "%s", cfg->backend ? cfg->backend : "cpu");
    rec->bind_cpu = cpu;
    rec->n = cfg->n;
    rec->c = cfg->c;
    rec->h = cfg->h;
    rec->w = cfg->w;
    rec->iters = cfg->iters;
}

static int run_one(const struct scene *sc, struct scene_cfg *cfg, int cpu, struct run_rec *rec) {
    struct scene_cfg warm_cfg = *cfg;
    struct scene_result warm = {0}, timed = {0};
    cfg->cpu = cpu;
    rec_init(rec, sc, cfg, cpu);

    /* agent pins one worker per CPU; expand the process mask to the whole
     * range before the timed section so workers cannot fall back to the
     * single --cpu core when the inherited mask is only that core. */
    if (!strcmp(sc->name, "agent") && cfg->n > 1) {
        if (bind_cpu_range(cpu, cfg->n) != 0) {
            rec->skipped = 1;
            snprintf(rec->skip_reason, sizeof(rec->skip_reason),
                     "cannot bind agent workers to cpu %d..%d",
                     cpu, cpu + cfg->n - 1);
            printf("result scene=%s skipped=1 reason=%s\n", sc->name,
                   rec->skip_reason);
            return 0;
        }
    }

    const char *resolved_backend = cfg->backend;
    if (scene_uses_device(sc)) {
        if (!device_ready()) {
            rec->skipped = 1;
            snprintf(rec->skip_reason, sizeof(rec->skip_reason), "%s",
                     "no idle accelerator (NPU/GPU/PPU)");
            printf("result scene=%s skipped=1 reason=%s\n", sc->name, rec->skip_reason);
            return 4;
        }
        resolved_backend = device_backend_name();
        snprintf(rec->backend, sizeof(rec->backend), "%s", resolved_backend);
    } else {
        /* CPU scenes do not use a device; labeling them with the requested
         * --backend would make cross-backend CPU JSON look device-specific. */
        resolved_backend = "cpu";
        snprintf(rec->backend, sizeof(rec->backend), "cpu");
    }

    printf("scene=%s step=%d kind=%s backend=%s cpu=%d n=%d c=%d h=%d w=%d iters=%llu warmup=%llu\n",
           sc->name, sc->step, sc->kind, resolved_backend, cpu, cfg->n, cfg->c, cfg->h, cfg->w,
           (unsigned long long)cfg->iters, (unsigned long long)cfg->warmup);

    if (cfg->warmup > 0) {
        warm_cfg.iters = cfg->warmup;
        if (sc->run(&warm_cfg, &warm) != 0 && !warm.skipped) {
            fprintf(stderr, "warmup failed for %s\n", sc->name);
            return 1;
        }
        if (warm.skipped) {
            rec->skipped = 1;
            snprintf(rec->skip_reason, sizeof(rec->skip_reason), "%s",
                     warm.skip_reason ? warm.skip_reason : "unknown");
            printf("result scene=%s skipped=1 reason=%s\n", sc->name, rec->skip_reason);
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
        rec->skipped = 1;
        snprintf(rec->skip_reason, sizeof(rec->skip_reason), "%s",
                 timed.skip_reason ? timed.skip_reason : "unknown");
        printf("result scene=%s skipped=1 reason=%s\n", sc->name, rec->skip_reason);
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
        sc->name, sc->kind, rec->backend, seconds, mbs, timed.unit_name, units_s,
        ipc, miss_rate, mhz, cpu_util, pmu_st,
        (unsigned long long)snap.cycles,
        (unsigned long long)snap.instructions,
        (unsigned long long)snap.misses,
        (unsigned long long)snap.refs,
        (unsigned long long)timed.bytes_in,
        (unsigned long long)timed.units_done,
        (unsigned long long)timed.checksum);

    if (timed.method || timed.host_mem)
        printf("scene_meta scene=%s method=%s host_mem=%s\n", sc->name,
               timed.method ? timed.method : "-", timed.host_mem ? timed.host_mem : "-");

    printf(
        "score: compare rate_mbs (and seconds) across machines; "
        "ipc/miss_rate/mhz/cpu_util are explain-only\n");
    if (cpu_util < 0.2)
        printf("hint: cpu_util < 0.2 — likely waiting on device/IO, not a CPU-compute score\n");

    snprintf(rec->unit_name, sizeof(rec->unit_name), "%s", timed.unit_name ? timed.unit_name : "units");
    if (timed.method)
        snprintf(rec->method, sizeof(rec->method), "%s", timed.method);
    if (timed.host_mem)
        snprintf(rec->host_mem, sizeof(rec->host_mem), "%s", timed.host_mem);
    snprintf(rec->pmu, sizeof(rec->pmu), "%s", pmu_st);
    rec->bytes_in = timed.bytes_in;
    rec->units_done = timed.units_done;
    rec->checksum = timed.checksum;
    rec->cycles = snap.cycles;
    rec->instructions = snap.instructions;
    rec->misses = snap.misses;
    rec->refs = snap.refs;
    rec->seconds = seconds;
    rec->rate_mbs = mbs;
    rec->units_s = units_s;
    rec->ipc = ipc;
    rec->miss_rate = miss_rate;
    rec->mhz = mhz;
    rec->cpu_util = cpu_util;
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
        .device_id = -1,
    };
    int cpu = 0;
    const char *scene_name = NULL;
    const char *out_path = NULL;
    const char *label = NULL;
    double busy_pct_lim = 5.0;
    int fail_if_busy = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--scene") && i + 1 < argc)
            scene_name = argv[++i];
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc)
            cfg.backend = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc)
            out_path = argv[++i];
        else if (!strcmp(argv[i], "--label") && i + 1 < argc)
            label = argv[++i];
        else if (!strcmp(argv[i], "--busy-pct") && i + 1 < argc) {
            if (parse_double(argv[++i], &busy_pct_lim) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--fail-if-busy"))
            fail_if_busy = 1;
        else if (!strcmp(argv[i], "--native"))
            cfg.native = 1;
        else if (!strcmp(argv[i], "--allow-copy-fallback"))
            cfg.allow_copy_fallback = 1;
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) {
            if (parse_int(argv[++i], &cfg.device_id) != 0)
                return 2;
        } else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) {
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
    device_set_allow_copy_fallback(cfg.allow_copy_fallback);
    if (bind_cpu(cpu) != 0)
        return 1;

    double busy_before = sample_cpu_busy_pct(cpu, 1.0);
    int busy_warn = 0;
    if (busy_before < 0) {
        fprintf(stderr, "[warn] could not sample /proc/stat for cpu %d\n", cpu);
    } else {
        printf("idle_check cpu=%d busy_pct=%.2f threshold=%.2f\n", cpu, busy_before, busy_pct_lim);
        if (busy_before > busy_pct_lim) {
            busy_warn = 1;
            fprintf(stderr,
                    "[warn] cpu %d is already %.2f%% busy (threshold %.2f%%). "
                    "Other tasks on this core can skew rate_mbs and IPC. "
                    "Pick an idle core, or pass --busy-pct N / --fail-if-busy. "
                    "Default is 5%% because 1%% often trips on ksoftirqd/timers.\n",
                    cpu, busy_before, busy_pct_lim);
            if (fail_if_busy)
                return 3;
        }
    }

    char host[128] = {0}, machine[64] = {0};
    hostinfo_ident(host, sizeof(host), machine, sizeof(machine));
    if (!label || !label[0])
        label = host;

    int need_dev = 0;
    if (!strcmp(scene_name, "all")) {
        for (int i = 0; ; i++) {
            const struct scene *sc = scene_at(i);
            if (!sc)
                break;
            if (scene_uses_device(sc))
                need_dev = 1;
        }
    } else {
        const struct scene *sc = scene_find(scene_name);
        if (sc && scene_uses_device(sc))
            need_dev = 1;
    }
    int device_rc = 0;
    if (need_dev) {
        char derr[768];
        if (device_acquire(cfg.backend, cfg.device_id, derr, sizeof(derr)) != 0) {
            if (hb_color_stderr()) {
                fprintf(stderr, "\033[1;31m[error] %s\033[0m\n", derr[0] ? derr : "no idle NPU/GPU");
                fprintf(stderr,
                        "\033[1;31m[error]\033[0m h2d/d2h/launch/operator/dispatch not executed. "
                        "Free a card (util<5%%, no compute process, used mem<10%% of capacity) "
                        "or omit those scenes.\n");
            } else {
                fprintf(stderr, "[error] %s\n", derr[0] ? derr : "no idle NPU/GPU");
                fprintf(stderr,
                        "[error] h2d/d2h/launch/operator/dispatch not executed. "
                        "Free a card (util<5%%, no compute process, used mem<10%% of capacity) "
                        "or omit those scenes.\n");
            }
            device_rc = 4;
        }
    }

    struct run_rec recs[16];
    int nrec = 0;
    int rc = 0;

    if (!strcmp(scene_name, "all")) {
        for (int i = 0; nrec < 16; i++) {
            const struct scene *sc = scene_at(i);
            if (!sc)
                break;
            int r = run_one(sc, &cfg, cpu, &recs[nrec]);
            nrec++;
            if (r != 0)
                rc = r;
        }
    } else {
        const struct scene *sc = scene_find(scene_name);
        if (!sc) {
            fprintf(stderr, "unknown scene: %s\n", scene_name);
            scene_list();
            return 2;
        }
        rc = run_one(sc, &cfg, cpu, &recs[0]);
        nrec = 1;
    }
    if (device_rc && rc == 0)
        rc = device_rc;

    if (out_path && nrec > 0) {
        FILE *fp = fopen(out_path, "w");
        if (!fp) {
            perror(out_path);
            device_release();
            return 1;
        }
        fprintf(fp, "{\n  \"schema\": \"host_cpu_bench/v1\",\n  \"label\": ");
        json_str(fp, label);
        fprintf(fp, ",\n  \"host\": ");
        json_str(fp, host);
        fprintf(fp, ",\n  \"machine\": ");
        json_str(fp, machine);
        fprintf(fp, ",\n  \"build\": {\"native\": %s, \"cc\": ", cfg.native ? "true" : "false");
        json_str(fp, HB_CC);
        fprintf(fp, "}");
        fprintf(fp,
                ",\n  \"idle_check\": {\"cpu\": %d, \"window_s\": 1.0, "
                "\"busy_pct\": %.3f, \"threshold_pct\": %.3f, \"warn\": %s}",
                cpu, busy_before, busy_pct_lim, busy_warn ? "true" : "false");
        if (need_dev || device_check_text()[0]) {
            fprintf(fp, ",\n  \"device_check\": {\"ok\": %s, \"backend\": ",
                    device_ready() ? "true" : "false");
            json_str(fp, device_backend_name());
            fprintf(fp, ", \"device_id\": %d, \"detail\": ", device_index());
            json_str(fp, device_check_text());
            fprintf(fp, "}");
        }
        fputs(",\n  \"runs\": [\n", fp);
        for (int i = 0; i < nrec; i++) {
            write_run_json(fp, &recs[i]);
            fputs(i + 1 < nrec ? ",\n" : "\n", fp);
        }
        fputs("  ]\n}\n", fp);
        fclose(fp);
        printf("wrote %s\n", out_path);
    }
    device_release();
    return rc;
}
