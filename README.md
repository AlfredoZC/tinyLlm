# TinyLLM

TinyLLM is a small language model served end to end in C++ and CUDA: a GPU-trained BPE tokenizer, a transformer inference engine with a KV cache, token sampling, and a concurrent server with continuous batching.

## Build and test

CPU only (no CUDA needed; `.cu` files are compiled as C++ through `common/cuda_compat.h`, which emulates kernel launches with threads):

    ./run_all_tests.sh

With the GPU engine (needs `nvcc` and a GPU; also runs the CPU build first):

    ./run_all_tests.sh --cuda

Manual build:

    cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
    cmake -S . -B build-cuda -DUSE_CUDA=ON      # GPU engine, archs 75;89 by default
    cmake -S . -B build-tsan -DENABLE_TSAN=ON   # ThreadSanitizer (or -DENABLE_ASAN=ON)

Override GPU architectures with `-DCMAKE_CUDA_ARCHITECTURES=...`. Run TSan binaries with `setarch x86_64 -R ./prog` if they abort at startup.

Every `src/**/*.cpp` and `src/**/*.cu` goes into the `tinyllm_engine` library, every `apps/*.cpp` becomes an executable, and every `tests/test_*.cpp` or `tests/test_*.cu` becomes its own test: add a file and re-run the build.

The training corpus is the Spanish Bible, Reina-Valera 1909 (public domain, from eBible.org, about 3.9 MB once cleaned). It is downloaded and cleaned with `scripts/get_corpus.sh` into `data/corpus.txt`.

## Folder map

| Folder | Contents |
| --- | --- |
| `common/` | `cuda_compat.h`, the header that lets CUDA code build and run without a GPU |
| `src/tokenizer/` | BPE tokenizer (CPU and GPU training) |
| `src/model/`, `src/model/kernels/` | Transformer forward pass and its kernels, with a CPU version of each |
| `src/sampling/` | Temperature, top-k and top-p sampling |
| `src/server/` | Concurrent server and batching scheduler |
| `apps/` | Executables (one per `.cpp`) |
| `tests/` | Unit tests and the small test framework |
| `bench/` | Benchmarks |
| `reference/` | PyTorch reference model, training and export scripts, example server |
| `notebooks/` | Colab notebooks |
| `scripts/` | Helper scripts |
| `docs/` | Decision and problem log, source for the report |
| `data/` | Corpus and tokenized data (not tracked) |
