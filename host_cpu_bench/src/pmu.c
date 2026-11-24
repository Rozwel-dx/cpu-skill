#define _GNU_SOURCE
#include "bench.h"

#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

struct pmu {
    int fd_cyc;
    int fd_ins;
    int fd_miss;
    int fd_refs;
};

static long sys_perf_event_open(struct perf_event_attr *attr, pid_t pid, int cpu,
                                int group_fd, unsigned long flags) {
    return syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}

static int open_hw(uint64_t config, int group) {
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = config;
    attr.disabled = 1;
    attr.exclude_kernel = 0;
    attr.exclude_hv = 1;
    attr.inherit = 1; /* count all threads (multi-core scenes) */
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    /* pid=0,cpu=-1: this process, any CPU (affinity already pinned). */
    return (int)sys_perf_event_open(&attr, 0, -1, group, 0);
}

static int read_ctr(int fd, uint64_t *value, uint64_t *enabled, uint64_t *running) {
    uint64_t buf[3] = {0};
    if (fd < 0)
        return -1;
    if (read(fd, buf, sizeof(buf)) != (ssize_t)sizeof(buf))
        return -1;
    *value = buf[0];
    if (enabled)
        *enabled = buf[1];
    if (running)
        *running = buf[2];
    return 0;
}

struct pmu *pmu_open_self(void) {
    struct pmu *p = calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    p->fd_cyc = open_hw(PERF_COUNT_HW_CPU_CYCLES, -1);
    if (p->fd_cyc < 0) {
        free(p);
        return NULL;
    }
    p->fd_ins = open_hw(PERF_COUNT_HW_INSTRUCTIONS, p->fd_cyc);
    p->fd_miss = open_hw(PERF_COUNT_HW_CACHE_MISSES, p->fd_cyc);
    p->fd_refs = open_hw(PERF_COUNT_HW_CACHE_REFERENCES, p->fd_cyc);
    return p;
}

void pmu_enable(struct pmu *p) {
    if (!p)
        return;
    ioctl(p->fd_cyc, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
    ioctl(p->fd_cyc, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
}

void pmu_disable(struct pmu *p) {
    if (!p)
        return;
    ioctl(p->fd_cyc, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
}

int pmu_read(struct pmu *p, struct pmu_snap *s) {
    memset(s, 0, sizeof(*s));
    if (!p)
        return -1;
    uint64_t en = 0, run = 0;
    if (read_ctr(p->fd_cyc, &s->cycles, &en, &run) != 0)
        return -1;
    s->enabled = en;
    s->running = run;
    read_ctr(p->fd_ins, &s->instructions, NULL, NULL);
    read_ctr(p->fd_miss, &s->misses, NULL, NULL);
    read_ctr(p->fd_refs, &s->refs, NULL, NULL);
    s->ok = 1;
    return 0;
}

void pmu_close(struct pmu *p) {
    if (!p)
        return;
    if (p->fd_cyc >= 0)
        close(p->fd_cyc);
    if (p->fd_ins >= 0)
        close(p->fd_ins);
    if (p->fd_miss >= 0)
        close(p->fd_miss);
    if (p->fd_refs >= 0)
        close(p->fd_refs);
    free(p);
}
