#define _GNU_SOURCE
#include "bench.h"

#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int read_cpu_times(int cpu, uint64_t *busy, uint64_t *total) {
    FILE *f = fopen("/proc/stat", "r");
    if (!f)
        return -1;
    char want[32];
    if (cpu < 0)
        snprintf(want, sizeof(want), "cpu ");
    else
        snprintf(want, sizeof(want), "cpu%d ", cpu);
    char line[512];
    int found = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, want, strlen(want)) != 0)
            continue;
        unsigned long long v[10] = {0};
        /* user nice system idle iowait irq softirq steal guest guest_nice */
        int n = sscanf(line + strlen(want),
                       "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu",
                       &v[0], &v[1], &v[2], &v[3], &v[4],
                       &v[5], &v[6], &v[7], &v[8], &v[9]);
        if (n < 4) {
            fclose(f);
            return -1;
        }
        unsigned long long idle = v[3] + (n > 4 ? v[4] : 0); /* idle + iowait */
        unsigned long long all = 0;
        int i;
        for (i = 0; i < n && i < 10; i++)
            all += v[i];
        if (all < idle)
            all = idle;
        *busy = all - idle;
        *total = all;
        found = 1;
        break;
    }
    fclose(f);
    return found ? 0 : -1;
}

double sample_cpu_busy_pct(int cpu, double window_s) {
    uint64_t b0 = 0, t0 = 0, b1 = 0, t1 = 0;
    if (read_cpu_times(cpu, &b0, &t0) != 0)
        return -1.0;
    if (window_s < 0.2)
        window_s = 0.2;
    struct timespec ts;
    ts.tv_sec = (time_t)window_s;
    ts.tv_nsec = (long)((window_s - (double)ts.tv_sec) * 1e9);
    nanosleep(&ts, NULL);
    if (read_cpu_times(cpu, &b1, &t1) != 0)
        return -1.0;
    if (t1 <= t0)
        return -1.0;
    return 100.0 * (double)(b1 - b0) / (double)(t1 - t0);
}

int bind_cpu(int cpu) {
    if (cpu < 0)
        return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
        return -1;
    }
    fprintf(stderr, "bind_cpu=%d pid=%d\n", cpu, (int)getpid());
    return 0;
}

int bind_cpu_range(int base, int count) {
    if (base < 0)
        return 0;
    if (count < 1)
        return -1;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < count; i++)
        CPU_SET(base + i, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
        return -1;
    }
    fprintf(stderr, "bind_cpu=%d-%d pid=%d\n", base, base + count - 1,
            (int)getpid());
    return 0;
}
