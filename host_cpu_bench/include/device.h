#ifndef HOST_CPU_BENCH_DEVICE_H
#define HOST_CPU_BENCH_DEVICE_H

#include <stddef.h>

struct scene;

int scene_uses_device(const struct scene *sc);

/* backend: cpu|auto|cuda|xpu|gpu|ascend. device_id -1 = first idle card.
 * Returns 0 if an idle card was claimed. On failure fills err and
 * device_check_text(); caller must not run copy/launch/operator. */
int device_acquire(const char *backend, int device_id, char *err, size_t errn);
void device_release(void);
int device_ready(void);
const char *device_backend_name(void);
int device_index(void);
const char *device_check_text(void);

int device_malloc(void **p, size_t n);
int device_free(void *p);
int device_host_alloc(void **p, size_t n, int *pinned); /* pinned if possible */
void device_host_free(void *p, int pinned);
int device_h2d(void *d, const void *h, size_t n);
int device_d2h(void *h, const void *d, size_t n);
int device_sync(void);
int device_launch_once(void);
int device_prepare_launch(void);
int device_prepare_operator(size_t nelem);
int device_operator_once(void);
int device_operator_roundtrip(const void *ha, const void *hb, void *hc, size_t bytes);

#endif
