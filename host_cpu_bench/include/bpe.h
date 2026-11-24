#ifndef HOST_CPU_BENCH_BPE_H
#define HOST_CPU_BENCH_BPE_H

#include <stdint.h>

/* Shared deterministic BPE (byte-pair encode), used by tokenize (single core)
 * and agent (multi core). No HuggingFace, no files. */

#define BPE_BASE 256
#define BPE_MERGES 8192
#define BPE_HCAP 16384
#define BPE_MAX_PASSES 12

struct bpe_slot {
    uint32_t a, b, rank, nid;
    uint8_t used;
};

/* Build the merge hash table (deterministic). Returns NULL on OOM or table full. */
struct bpe_slot *bpe_table_build(void);
void bpe_table_free(struct bpe_slot *tab);

/* Left-to-right greedy encode; writes <= ntext ids into cur (caller also gives
 * a scratch buffer nxt of the same size). Returns the number of tokens. */
uint32_t bpe_encode(const struct bpe_slot *tab, const unsigned char *text,
                    uint32_t ntext, uint32_t *cur, uint32_t *nxt);

#endif