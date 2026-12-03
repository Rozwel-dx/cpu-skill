#include "bench.h"

#include <stdio.h>
#include <string.h>

/*
 * Add a scene: implement scene_foo() in scenes/, add one row here.
 * Step 1 (speccpu) is driven by ./run.sh + speccpu.py. Steps 2–5 are here.
 */
static const struct scene SCENES[] = {
    {"dataloader", "cpu", 2,
     "in-memory varint decode + pad/collate (no disk, no device)", scene_dataloader},
    {"h2d", "copy", 3,
     "host-to-device memcpy on an idle CUDA/Ascend/PPU card", scene_h2d},
    {"d2h", "copy", 3,
     "device-to-host memcpy on an idle CUDA/Ascend/PPU card", scene_d2h},
    {"preprocess", "cpu", 4,
     "NHWC fp32 -> NCHW fp16 (host preprocess, no device)", scene_preprocess},
    {"launch", "launch", 4,
     "tiny Add dispatch x N on an idle card (real Add only; method must match)", scene_launch},
    {"graph", "launch", 4,
     "64-node Add graph replay on an idle card (capture once, time graph launch)", scene_graph},
    {"operator", "operator", 4,
     "full Add: H2D inputs -> device Add -> D2H output (method must match)", scene_operator},
    {"dispatch", "launch", 4,
     "64 async D2D dispatches + 1 sync (identical primitive on every backend)", scene_dispatch},
    {"tokenize", "cpu", 5,
     "steady-state BPE encode (serving / agent prompt path)", scene_tokenize},
    {"agent", "mt", 5,
     "multi-core serving/agent micro-model: encode + memory-bound decode on dedicated cores", scene_agent},
    {NULL, NULL, 0, NULL, NULL},
};

const struct scene *scene_find(const char *name) {
    if (!name)
        return NULL;
    for (int i = 0; SCENES[i].name; i++) {
        if (strcmp(SCENES[i].name, name) == 0)
            return &SCENES[i];
    }
    return NULL;
}

void scene_list(void) {
    fputs("scenes:\n", stdout);
    fputs("  step=1  speccpu          kind=spec      source shrc + runcpu on installed SPEC (not in --scene all)\n",
          stdout);
    for (int i = 0; SCENES[i].name; i++) {
        printf("  step=%d  %-16s kind=%-8s  %s\n",
               SCENES[i].step, SCENES[i].name, SCENES[i].kind, SCENES[i].blurb);
    }
}

const struct scene *scene_at(int i) {
    if (i < 0 || !SCENES[i].name)
        return NULL;
    return &SCENES[i];
}

int scene_uses_device(const struct scene *sc) {
    if (!sc || !sc->kind)
        return 0;
    return !strcmp(sc->kind, "copy") ||
           !strcmp(sc->kind, "launch") ||
           !strcmp(sc->kind, "operator");
}
