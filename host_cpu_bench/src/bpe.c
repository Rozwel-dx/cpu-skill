#include "bpe.h"

#include <stdlib.h>
#include <string.h>

static uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static void bpe_make_merges(uint32_t *a, uint32_t *b) {
    uint32_t s = 0x9e3779b9u;
    for (int k = 0; k < BPE_MERGES; k++) {
        s = s * 1664525u + 1013904223u;
        a[k] = s % (uint32_t)(BPE_BASE + k);
        s = s * 1664525u + 1013904223u;
        b[k] = s % (uint32_t)(BPE_BASE + k);
    }
}

static int bpe_build_hash(struct bpe_slot *tab, const uint32_t *a, const uint32_t *b) {
    memset(tab, 0, (size_t)BPE_HCAP * sizeof(*tab));
    for (int k = 0; k < BPE_MERGES; k++) {
        uint32_t h = mix32(a[k] * 0x9e3779b1u ^ b[k]);
        int placed = 0;
        for (int p = 0; p < BPE_HCAP; p++) {
            uint32_t j = (h + (uint32_t)p) & (BPE_HCAP - 1);
            if (!tab[j].used) {
                tab[j].used = 1;
                tab[j].a = a[k];
                tab[j].b = b[k];
                tab[j].rank = (uint32_t)k;
                tab[j].nid = (uint32_t)(BPE_BASE + k);
                placed = 1;
                break;
            }
            if (tab[j].a == a[k] && tab[j].b == b[k]) {
                placed = 1;
                break;
            }
        }
        if (!placed)
            return -1;
    }
    return 0;
}

static int bpe_lookup(const struct bpe_slot *tab, uint32_t a, uint32_t b,
                      uint32_t *rank, uint32_t *nid) {
    uint32_t h = mix32(a * 0x9e3779b1u ^ b);
    for (int p = 0; p < BPE_HCAP; p++) {
        uint32_t j = (h + (uint32_t)p) & (BPE_HCAP - 1);
        if (!tab[j].used)
            return 0;
        if (tab[j].a == a && tab[j].b == b) {
            *rank = tab[j].rank;
            *nid = tab[j].nid;
            return 1;
        }
    }
    return 0;
}

struct bpe_slot *bpe_table_build(void) {
    uint32_t *ma = malloc((size_t)BPE_MERGES * sizeof(uint32_t));
    uint32_t *mb = malloc((size_t)BPE_MERGES * sizeof(uint32_t));
    struct bpe_slot *tab = malloc((size_t)BPE_HCAP * sizeof(*tab));
    if (!ma || !mb || !tab) {
        free(ma);
        free(mb);
        free(tab);
        return NULL;
    }
    bpe_make_merges(ma, mb);
    if (bpe_build_hash(tab, ma, mb) != 0) {
        free(ma);
        free(mb);
        free(tab);
        return NULL;
    }
    free(ma);
    free(mb);
    return tab;
}

void bpe_table_free(struct bpe_slot *tab) {
    free(tab);
}

uint32_t bpe_encode(const struct bpe_slot *tab, const unsigned char *text,
                    uint32_t ntext, uint32_t *cur, uint32_t *nxt) {
    for (uint32_t i = 0; i < ntext; i++)
        cur[i] = text[i];
    uint32_t len = ntext;
    for (int pass = 0; pass < BPE_MAX_PASSES; pass++) {
        uint32_t out = 0;
        int merged = 0;
        for (uint32_t i = 0; i < len; i++) {
            uint32_t rank, nid;
            if (i + 1 < len && bpe_lookup(tab, cur[i], cur[i + 1], &rank, &nid)) {
                nxt[out++] = nid;
                i++;
                merged = 1;
            } else {
                nxt[out++] = cur[i];
            }
        }
        memcpy(cur, nxt, (size_t)out * sizeof(uint32_t));
        len = out;
        if (!merged)
            break;
    }
    return len;
}