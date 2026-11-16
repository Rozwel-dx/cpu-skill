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
    {"h2d", "copy",
     "host-to-device copy (reserved: backend=ascend|cuda)", scene_h2d},
    {"d2h", "copy",
     "device-to-host copy (reserved)", scene_d2h},
    {"launch", "launch",
     "operator dispatch / launch (reserved)", scene_launch},
    {"dataloader", "io",
     "dataloader / decode path (reserved)", scene_dataloader},
    {"pipeline", "pipeline",
     "serial preprocess->h2d->launch->d2h (reserved)", scene_pipeline},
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
        printf("  %-12s kind=%-8s  %s\n",
               SCENES[i].name, SCENES[i].kind, SCENES[i].blurb);
    }
}

const struct scene *scene_at(int i) {
    if (i < 0 || !SCENES[i].name)
        return NULL;
    return &SCENES[i];
}
