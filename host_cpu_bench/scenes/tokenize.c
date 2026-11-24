#include "bench.h"
#include "bpe.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Steady-state BPE encode (step 5: serving / agent prompt path).
 * Same C on x86/ARM; no HuggingFace / no files.
 * Shape: n documents / iter, each document is h*w bytes; c unused.
 * This is the single-core encode. The multi-core version is the `agent` scene.
 */

static void fill_corpus(unsigned char *text, size_t n) {
    static const char pat[] =
        "the quick brown fox jumps over the lazy dog 0123456789 "
        "Attention is all you need. Transformer tokenizer warmup. ";
    size_t plen = sizeof(pat) - 1;
    for (size_t i = 0; i < n; i++)
        text[i] = (unsigned char)pat[i % plen];
}

int scene_tokenize(const struct scene_cfg *cfg, struct scene_result *out) {
    memset(out, 0, sizeof(*out));
    out->unit_name = "tokens";

    int n_docs = cfg->n;
    int doc_bytes = cfg->h * cfg->w;
    if (n_docs < 1 || doc_bytes < 1) {
        out->skipped = 1;
        out->skip_reason = "invalid shape (need n>=1 and h*w>=1)";
        return -1;
    }

    struct bpe_slot *tab = bpe_table_build();
    size_t corpus = (size_t)n_docs * (size_t)doc_bytes;
    unsigned char *text = malloc(corpus);
    uint32_t *cur = malloc((size_t)doc_bytes * sizeof(uint32_t));
    uint32_t *nxt = malloc((size_t)doc_bytes * sizeof(uint32_t));
    if (!tab || !text || !cur || !nxt) {
        bpe_table_free(tab);
        free(text);
        free(cur);
        free(nxt);
        out->skipped = 1;
        out->skip_reason = "oom";
        return -1;
    }

    fill_corpus(text, corpus);

    uint64_t checksum = 0;
    uint64_t ntok_all = 0;
    uint64_t iters = cfg->iters;
    for (uint64_t t = 0; t < iters; t++) {
        for (int d = 0; d < n_docs; d++) {
            uint32_t ntok = bpe_encode(tab, text + (size_t)d * (size_t)doc_bytes,
                                       (uint32_t)doc_bytes, cur, nxt);
            ntok_all += ntok;
            checksum += cur[0];
            checksum += cur[ntok - 1];
            checksum += ntok;
            checksum += (uint64_t)t;
        }
    }

    out->iters_done = iters;
    out->bytes_in = corpus * iters;
    out->units_done = ntok_all;
    out->checksum = checksum;
    out->skipped = 0;

    bpe_table_free(tab);
    free(text);
    free(cur);
    free(nxt);
    return 0;
}