#include "bench.h"

#include <string.h>

static int skip(struct scene_result *out, const char *why) {
    memset(out, 0, sizeof(*out));
    out->skipped = 1;
    out->skip_reason = why;
    out->unit_name = "none";
    return 0;
}

int scene_h2d(const struct scene_cfg *cfg, struct scene_result *out) {
    (void)cfg;
    return skip(out, "reserved: implement backend memcpy (aclrtMemcpy/cudaMemcpy)");
}

int scene_d2h(const struct scene_cfg *cfg, struct scene_result *out) {
    (void)cfg;
    return skip(out, "reserved: implement backend memcpy D2H");
}

int scene_launch(const struct scene_cfg *cfg, struct scene_result *out) {
    (void)cfg;
    return skip(out, "reserved: implement N times same-op launch");
}

int scene_dataloader(const struct scene_cfg *cfg, struct scene_result *out) {
    (void)cfg;
    return skip(out, "reserved: implement fixed-sample decode path");
}

int scene_pipeline(const struct scene_cfg *cfg, struct scene_result *out) {
    (void)cfg;
    return skip(out, "reserved: serial preprocess -> h2d -> launch -> d2h");
}
