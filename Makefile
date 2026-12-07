V ?= $(shell command -v v 2>/dev/null || echo $(HOME)/.local/bin/v)
CC ?= gcc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra
OUT_BIN = bin/engine-synthesis

.PHONY: all build check-c plan conformance clean

all: build

build:
	@mkdir -p bin
	$(V) -prod -o $(OUT_BIN) src/main.v

check-c:
	$(CC) $(CFLAGS) -fsyntax-only kernels/include/es_kernels.h
	$(CC) $(CFLAGS) -I kernels/include -fsyntax-only kernels/cuda/es_stub.c

plan:
	$(V) run src/main.v --plan

conformance:
	$(V) run src/main.v --conformance

clean:
	rm -rf bin
