CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
CPPFLAGS += -Iinclude
LDFLAGS ?=
# Fair default: no -march=native. Pass MARCH=native to let each CPU use its ISA.
ifneq ($(MARCH),)
CFLAGS += -march=$(MARCH)
endif

SRC = \
	src/main.c \
	src/pmu.c \
	src/bind.c \
	src/hostinfo.c \
	src/registry.c \
	scenes/preprocess.c \
	scenes/stubs.c

OBJ = $(SRC:.c=.o)
BIN = host-cpu-bench

.PHONY: all clean

all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS)

%.o: %.c include/bench.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJ) $(BIN)
