#define _GNU_SOURCE
#include "bench.h"

#include <stdio.h>
#include <string.h>
#include <sys/utsname.h>
#include <unistd.h>

static void print_cpu_model(void) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f)
        return;
    char line[512];
    char seen[8][512];
    int nseen = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "model name", 10) != 0 &&
            strncmp(line, "CPU part", 8) != 0 &&
            strncmp(line, "Hardware", 8) != 0 &&
            strncmp(line, "CPU implementer", 15) != 0)
            continue;
        int dup = 0;
        for (int i = 0; i < nseen; i++) {
            if (strcmp(seen[i], line) == 0) {
                dup = 1;
                break;
            }
        }
        if (dup)
            continue;
        if (nseen < 8) {
            strncpy(seen[nseen], line, sizeof(seen[0]) - 1);
            seen[nseen][sizeof(seen[0]) - 1] = 0;
            nseen++;
        }
        fputs(line, stdout);
    }
    fclose(f);
}

void hostinfo_ident(char *host, size_t host_n, char *machine, size_t machine_n) {
    struct utsname u;
    memset(&u, 0, sizeof(u));
    uname(&u);
    if (host && host_n)
        snprintf(host, host_n, "%s", u.nodename);
    if (machine && machine_n)
        snprintf(machine, machine_n, "%s", u.machine);
}

void hostinfo_print(void) {
    struct utsname u;
    uname(&u);
    printf("host=%s sysname=%s machine=%s release=%s\n",
           u.nodename, u.sysname, u.machine, u.release);
    print_cpu_model();
}
