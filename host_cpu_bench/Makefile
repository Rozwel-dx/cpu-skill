CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
CPPFLAGS += -Iinclude
LDFLAGS ?=
LDLIBS += -ldl -pthread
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
	src/device.c \
	src/bpe.c \
	scenes/preprocess.c \
	scenes/tokenize.c \
	scenes/agent.c \
	scenes/dataloader.c \
	scenes/device_scenes.c

OBJ = $(SRC:.c=.o)
BIN = host-cpu-bench

.PHONY: all clean

all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS) $(LDLIBS)

%.o: %.c include/bench.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJ) $(BIN)
