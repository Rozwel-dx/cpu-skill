#define _GNU_SOURCE
#include "bench.h"
#include "bpe.h"

#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Step 5 multi-core scene: concurrent serving / agent micro-model.
 *
 * Models many simultaneous agent/serving sessions. Each worker thread is one
 * session and, per turn, does what the host CPU actually does in that path:
 *   1. encode the prompt (BPE)                          -> compute-bound
 *   2. decode `c` steps, each streaming the shared model weights -> memory-bound
 *   3. append the step's K/V to its own session cache   -> per-session, no lock
 *
 * All sessions read the SAME read-only weight buffer concurrently, so the
 * shared L3/DRAM bandwidth is the realistic multi-session bottleneck (not a
 * synthetic lock). The single-core `tokenize` scene is the encode-only
 * reference; this scene is what an agent/serving deployment actually stresses.
 *
 * Shape: n = worker threads (= sessions); c = decode steps per turn;
 *        h*w = prompt bytes per turn. Weights = n*c*h*w floats (shared,
 *        read-only; size it past L3 for DRAM-bound decode).
 * Binding: threads pin to cores cfg->cpu .. cfg->cpu+n-1 (cfg->cpu == -1 means
 *          no pin, OS-scheduled).
 */

struct serving_worker {
    int tid;
    int base;
    struct bpe_slot *tab;
    unsigned char *prompt;   /* h*w bytes */
    uint32_t *cur, *nxt;     /* encode buffers (h*w ids) */
    const float *weights;    /* shared, read-only */
    size_t w_elems;
    float *kv;               /* session's own kv: c floats */
    int ntok_prev;           /* tokens from last encode */
    uint32_t doc_bytes;
    int decode_steps;
    uint64_t iters;
    uint64_t ntok;
    uint64_t checksum;
    int affinity_failed;
};

static void fill_prompt(unsigned char *text, size_t n) {
    static const char pat[] =
        "the quick brown fox jumps over the lazy dog 0123456789 "
        "Attention is all you need. Transformer tokenizer warmup. ";
    size_t plen = sizeof(pat) - 1;
    for (size_t i = 0; i < n; i++)
        text[i] = (unsigned char)pat[i % plen];
}

static void *serving_run(void *vp) {
    struct serving_worker *w = vp;

    if (w->base >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(w->base + w->tid, &set);
        int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        if (rc != 0) {
            fprintf(stderr,
                    "[error] agent tid=%d: pthread_setaffinity_np(cpu=%d) failed: %s\n",
                    w->tid, w->base + w->tid, strerror(rc));
            w->affinity_failed = 1;
        }
    }

    const float *W = w->weights;
    size_t wl = w->w_elems;

    for (uint64_t t = 0; t < w->iters; t++) {
        /* 1. encode the prompt */
        uint32_t ntok = bpe_encode(w->tab, w->prompt, w->doc_bytes, w->cur, w->nxt);
        w->ntok += ntok;
        w->checksum += w->cur[0] + w->cur[ntok - 1] + ntok + t;

        /* 2. decode: stream the whole weight buffer per step (memory-bound) */
        for (int s = 0; s < w->decode_steps; s++) {
            uint32_t tok = w->cur[(uint32_t)s % ntok];
            float acc = 0.0f;
            for (size_t i = 0; i < wl; i++)
                acc += W[i] * (float)((i + tok) & 1u);
            w->kv[s] = acc;                 /* 3. append to this session's KV */
            w->checksum += tok + (uint64_t)s + t;
        }
    }
    return NULL;
}

int scene_agent(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "tokens";

    int nthreads = cfg->n;
    int decode_steps = cfg->c;
    int doc_bytes = cfg->h * cfg->w;
    if (nthreads < 1 || decode_steps < 1 || doc_bytes < 1) {
        out->skipped = 1;
        out->skip_reason = "invalid shape (need n>=1 sessions, c>=1 decode steps, h*w>=1)";
        return -1;
    }

    struct bpe_slot *tab = bpe_table_build();
    size_t w_elems = (size_t)nthreads * (size_t)decode_steps * (size_t)doc_bytes;
    float *weights = malloc(w_elems * sizeof(float));
    if (!tab || !weights) {
        bpe_table_free(tab);
        free(weights);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }
    for (size_t i = 0; i < w_elems; i++)
        weights[i] = (float)((i * 2654435761u + 1u) & 0xffffu) * (1.0f / 65536.0f);

    struct serving_worker *workers = calloc((size_t)nthreads, sizeof(*workers));
    if (!workers) {
        bpe_table_free(tab);
        free(weights);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }

    int setup_ok = 1;
    for (int i = 0; i < nthreads; i++) {
        struct serving_worker *w = &workers[i];
        w->tid = i;
        w->base = cfg->cpu;
        w->tab = tab;
        w->weights = weights;
        w->w_elems = w_elems;
        w->decode_steps = decode_steps;
        w->doc_bytes = (uint32_t)doc_bytes;
        w->iters = cfg->iters;
        w->prompt = malloc((size_t)doc_bytes);
        w->cur = malloc((size_t)doc_bytes * sizeof(uint32_t));
        w->nxt = malloc((size_t)doc_bytes * sizeof(uint32_t));
        w->kv = malloc((size_t)decode_steps * sizeof(float));
        if (!w->prompt || !w->cur || !w->nxt || !w->kv) {
            setup_ok = 0;
            break;
        }
        fill_prompt(w->prompt, (size_t)doc_bytes);
    }

    if (!setup_ok) {
        for (int i = 0; i < nthreads; i++) {
            free(workers[i].prompt);
            free(workers[i].cur);
            free(workers[i].nxt);
            free(workers[i].kv);
        }
        free(workers);
        free(weights);
        bpe_table_free(tab);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }

    pthread_t *tids = malloc((size_t)nthreads * sizeof(*tids));
    if (!tids) {
        for (int i = 0; i < nthreads; i++) {
            free(workers[i].prompt);
            free(workers[i].cur);
            free(workers[i].nxt);
            free(workers[i].kv);
        }
        free(workers);
        free(weights);
        bpe_table_free(tab);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }

    for (int i = 0; i < nthreads; i++)
        pthread_create(&tids[i], NULL, serving_run, &workers[i]);
    for (int i = 0; i < nthreads; i++)
        pthread_join(tids[i], NULL);

    int affinity_failed = 0;
    for (int i = 0; i < nthreads; i++)
        affinity_failed |= workers[i].affinity_failed;
    if (affinity_failed) {
        free(tids);
        for (int i = 0; i < nthreads; i++) {
            free(workers[i].prompt);
            free(workers[i].cur);
            free(workers[i].nxt);
            free(workers[i].kv);
        }
        free(workers);
        free(weights);
        bpe_table_free(tab);
        out->skipped = 1;
        out->skip_reason =
            "pthread_setaffinity_np failed (check cgroup cpuset / CPU range)";
        return 0;
    }

    uint64_t checksum = 0, ntok_all = 0;
    for (int i = 0; i < nthreads; i++) {
        ntok_all += workers[i].ntok;
        checksum += workers[i].checksum;
    }

    size_t weights_bytes = w_elems * sizeof(float);
    uint64_t decode_tokens = (uint64_t)nthreads * cfg->iters * (uint64_t)decode_steps;
    /* dominant traffic = decode weight streaming; plus per-turn prompt bytes */
    out->iters_done = cfg->iters;
    out->bytes_in = (uint64_t)nthreads * cfg->iters * (weights_bytes * (uint64_t)decode_steps + (uint64_t)doc_bytes);
    out->units_done = decode_tokens;
    out->checksum = checksum;
    out->skipped = 0;

    free(tids);
    for (int i = 0; i < nthreads; i++) {
        free(workers[i].prompt);
        free(workers[i].cur);
        free(workers[i].nxt);
        free(workers[i].kv);
    }
    free(workers);
    free(weights);
    bpe_table_free(tab);
    return 0;
}