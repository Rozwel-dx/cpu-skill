#include "bench.h"

#include <stdio.h>
#include <string.h>

/*
 * Add a scene: implement scene_foo() in scenes/, add one row here.
 * main.c / run.sh do not need other changes.
 */
static const struct scene SCENES[] = {
    {"preprocess", "cpu",
     "NHWC fp32 -> NCHW fp16 (host preprocess, no device)", scene_preprocess},
    {"tokenize", "cpu",
     "steady-state BPE encode of in-memory text (no device)", scene_tokenize},
    {"tokenizer_init", "startup",
     "rebuild vocab+merge tables then one encode (cold start)", scene_tokenizer_init},
    {"dataloader", "cpu",
     "in-memory varint decode + pad/collate (no disk, no device)", scene_dataloader},
    {"h2d", "copy",
     "host-to-device memcpy on an idle CUDA/Ascend card", scene_h2d},
    {"d2h", "copy",
     "device-to-host memcpy on an idle CUDA/Ascend card", scene_d2h},
    {"launch", "launch",
     "tiny Add launch x N on an idle CUDA/Ascend card", scene_launch},
    {"pipeline", "pipeline",
     "serial preprocess -> h2d -> launch -> d2h", scene_pipeline},
    {NULL, NULL, NULL, NULL},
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
    for (int i = 0; SCENES[i].name; i++) {
        printf("  %-16s kind=%-8s  %s\n",
               SCENES[i].name, SCENES[i].kind, SCENES[i].blurb);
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
           !strcmp(sc->kind, "pipeline");
}
