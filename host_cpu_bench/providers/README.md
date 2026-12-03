# PPU Add provider

`ppu_hb_add.cu` is the out-of-tree Add kernel used by host_cpu_bench's
`launch`/`operator`/`graph` scenes on PPU. It implements the ABI in
`include/device.h` (`hb_add_setup` / `hb_add_enqueue` / `hb_add_sync`).

`run.sh` auto-builds `providers/libhbadd_ppu.so` on demand when:

- `--backend ppu` (or `auto` on a host with `ppu-smi`), and
- the scene is `launch` / `operator` / `graph` / `all`, and
- `HOST_CPU_BENCH_ADD_LIB` is not already set, and
- `hgcc` + the PPU SDK are present.

So the normal command is just `./run.sh run --scene graph --backend ppu ...`.
Set `HOST_CPU_BENCH_NO_AUTO_PROVIDER=1` to disable auto-build, or
`HOST_CPU_BENCH_ADD_LIB=/path/libhbadd_ppu.so` to use a prebuilt provider.
The manual build below is still useful for CI or when debugging the provider.

The kernel and launch method are copied from the working PPU reference
(`add.cu` / `launch.cu`): a `__global__` `c[i] = a[i] + b[i]` launched with
`hggcLaunchKernel`.

## Build (on the PPU server)

```bash
cd host_cpu_bench/providers
bash build_ppu.sh
```

Defaults:

- compiler: `hgcc` (override with `PPU_CC`)
- arch: `native` (same as `hgcc -O2 -arch=native add.cu -o add`; override with
  `PPU_ARCH`)
- SDK: `/usr/local/PPU_SDK` (override with `PPU_SDK_ROOT`)
- output: `providers/libhbadd_ppu.so` (or pass a path as `$1`)

Equivalent manual command:

```bash
hgcc -O2 -arch=native -shared -fPIC \
  -I../include \
  -I/usr/local/PPU_SDK/targets/x86_64-linux/include \
  -o libhbadd_ppu.so ppu_hb_add.cu \
  /usr/local/PPU_SDK/lib/libhggcrt.13.0.so \
  /usr/local/PPU_SDK/lib/libhggc.so
```

The SDK has **no `libhggcrt.so` symlink** (only `libhggcrt.13.0.so`), so
`-lhggcrt` fails; pass the real file as above. `ldd ./add` confirms both
libraries live under `/usr/local/PPU_SDK/lib`.

`-arch=native` is node-specific. For a different PPU node, rebuild there (or
pass the exact `PPU_ARCH` used by your `hgcc`).

## Run

```bash
HOST_CPU_BENCH_ADD_LIB=$PWD/libhbadd_ppu.so \
  ../run.sh run --scene launch --backend ppu --cpu 0 --iters 20 \
  --label ppu --out ppu-launch.json
```

Expected: the JSON run has `"method": "add"` and no `skip_reason`. For
`operator`, `host_mem` is `pinned` when the process can allocate pinned host
memory (the PPU SDK exports `hggcMallocHost`; the benchmark uses it).

## If `hgcc` rejects `-shared` / `-fPIC`

Some vendor wrappers want host flags behind `-Xcompiler`. Try:

```bash
hgcc -O2 -arch=native -shared -Xcompiler -fPIC ...
```

If `-shared` itself is unsupported, compile to an object and link with g++:

```bash
hgcc -O2 -arch=native -c -fPIC -I../include \
  -I/usr/local/PPU_SDK/targets/x86_64-linux/include -o ppu_hb_add.o ppu_hb_add.cu
g++ -shared -o libhbadd_ppu.so ppu_hb_add.o \
  /usr/local/PPU_SDK/lib/libhggcrt.13.0.so /usr/local/PPU_SDK/lib/libhggc.so
```

## Notes

- `hb_add_enqueue` only enqueues; `hb_add_sync` waits. The benchmark times
  `hggcLaunchKernel` + `hb_add_sync`, never a host-side add.
- The benchmark already calls `hggcSetDevice(id)` before allocating device
  buffers; `hb_add_setup` repeats it only as an idempotent check.
- XPU is temporarily disabled in this tree
  (`HOST_CPU_BENCH_ENABLE_XPU=1` restores it); there is no XPU provider here.
