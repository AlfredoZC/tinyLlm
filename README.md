# TinyLLM

TinyLLM is a small language model served end to end in C++ and CUDA: a GPU-trained BPE tokenizer, a transformer inference engine with a KV cache, token sampling, and a concurrent server with continuous batching.

## Build and test

CPU only (no CUDA needed; `.cu` files are compiled as C++ through `common/cuda_compat.h`, which emulates kernel launches with threads). The GPU tests run emulated and in a reduced size (a few minutes in total):

    ./run_all_tests.sh

With the GPU engine, every test at full size on the GPU (needs `nvcc` and a GPU; also runs the CPU build first):

    ./run_all_tests.sh --cuda

With ThreadSanitizer (the multithreaded CPU code must report no data race; runs the CPU build first, then `build-tsan/`):

    ./run_all_tests.sh --tsan

With `compute-sanitizer` (memcheck, racecheck, initcheck and synccheck over the GPU tests of the CUDA build, in their reduced size; needs `nvcc` and a GPU):

    ./run_all_tests.sh --sanitizer

The options can be combined, the script exits non-zero if any step fails, and the build directories can be changed with `TINYLLM_BUILD_DIR`, `TINYLLM_CUDA_BUILD_DIR` and `TINYLLM_TSAN_BUILD_DIR` (defaults `build`, `build-cuda`, `build-tsan`). The reduced sizes of the GPU tests come from `TINYLLM_GPU_TEST_SMALL=1` and, for the GPU tokenizer test, `TINYLLM_BPE_MERGES`, `TINYLLM_BPE_CORPUS_BYTES` and `TINYLLM_BPE_FULL`; the script sets them for the default run, `--tsan` and `--sanitizer`, and leaves them unset for `--cuda`. The tests that run kernels carry the CTest label `gpu` and run one at a time, because each emulated launch already uses every core. Each test prints its duration. Under `--tsan` the emulated kernel tests (`test_gpu_*`) are left out by default (`TINYLLM_TSAN_SKIP`), while `test_server` and `test_server_gpu` always run.

Manual build:

    cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
    cmake -S . -B build-cuda -DUSE_CUDA=ON      # GPU engine, archs 75;89 by default
    cmake -S . -B build-tsan -DENABLE_TSAN=ON   # ThreadSanitizer (or -DENABLE_ASAN=ON)

Override GPU architectures with `-DCMAKE_CUDA_ARCHITECTURES=...`. Run TSan binaries with `setarch x86_64 -R ./prog` if they abort at startup.

Every `src/**/*.cpp` and `src/**/*.cu` goes into the `tinyllm_engine` library, every `apps/*.cpp` becomes an executable, and every `tests/test_*.cpp` or `tests/test_*.cu` becomes its own test: add a file and re-run the build.

The training corpus is the Spanish Bible, Reina-Valera 1909 (public domain, from eBible.org, about 3.9 MB once cleaned). It is downloaded and cleaned with `scripts/get_corpus.sh` into `data/corpus.txt`.

## Environment

C++ side: CMake 3.18 or newer and a C++17 compiler (g++ on Linux or WSL2). `nvcc` and a GPU are needed only for `--cuda`.

PyTorch side (training, export, reference timings): a Python 3.12 virtual environment. A venv in the home folder needs no `sudo`:

    python3 -m venv ~/venvs/tinyllm
    ~/venvs/tinyllm/bin/pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple

If `python3 -m venv` fails because `ensurepip` is missing (the `python3-venv` package is not installed), create the venv without pip and bootstrap pip into it:

    python3 -m venv --without-pip ~/venvs/tinyllm
    curl -sSL https://bootstrap.pypa.io/get-pip.py | ~/venvs/tinyllm/bin/python

`requirements.txt` pins the versions the results were measured with; torch comes from the CUDA 12.8 build. The scripts use `~/venvs/tinyllm/bin/python` by default (or take the interpreter as an argument). If `python3-venv` or `python3-dev` are not installed and there is no `sudo`, `scripts/fetch_python_headers.sh` extracts the Python headers that `torch.compile` needs into the home folder.

Never load a `.pt` checkpoint from a source you do not trust: PyTorch checkpoints are pickle files and loading one can run arbitrary code.

## Order of the scripts

| Step | Command | Writes |
| --- | --- | --- |
| 1. Corpus | `scripts/get_corpus.sh` (stops if the download does not match the expected checksum; `ALLOW_CHECKSUM_MISMATCH=1` overrides) | `data/corpus.txt` |
| 2. Tokenizer | `build/train_tokenizer` (see below) | `data/tokenizer/`, `data/train.bin`, `data/val.bin` |
| 3. Trained model | `scripts/train_model.sh` | `run_steps1500/`, `export/trained/` |
| 4. Test models | `scripts/export_references.sh` | `export/tiny_*` |
| 5. Scaling models | `scripts/export_scaling.sh` | `export/scale_*` |
| 6. Tests | `./run_all_tests.sh` | |
| 7. PyTorch timings | `scripts/bench_torch.sh` | `results/torch/` |
| 7b. PyTorch on the other scaling models | `scripts/bench_torch_scale.sh` (GPU, 512x6 to 1024x6; S2 batch 1 and 16, S3) | `results/torch/scale_<cfg>_cuda.csv` |
| 8. Our timings | `scripts/bench_ours.sh` | `results/ours/cpu_seq/` |
| 8b. CPU thread sweep | `scripts/bench_ours.sh --sweep` | `results/ours/cpu_mt/` |
| 8c. GPU parts | `scripts/bench_ours.sh --gpu` (or `--gpu-engine`, `--gpu-sampling`, `--server`, `--gpu-tokenizer`, `--corpus-sweep`; `--all` runs 8, 8b and 8c; `--smoke` is a tiny run that measures nothing; `bench_server --latencies PATH` also writes the latency of every request, which `--server` does in `latencies_gpu.csv` and `latencies_cpu_mt.csv`) | `results/ours/gpu_engine/`, `gpu_sampling/`, `server/`, `gpu_tokenizer/` (`corpus_sweep.csv`), `cpu_mt/tokenizer_corpus_sweep.csv` |
| 8d. Scoreboard S1 to S7 | `python scripts/make_scoreboard.py` | `results/scoreboard.csv` |
| 8e. Profiles (nsys, ncu, roofline) | `scripts/profile_gpu.sh` | `results/profiles/` (raw files in `results/profiles/raw/`, not versioned) |

The logs written to `results/` pass through `scripts/sanitize_paths.sh`, which replaces the repository path with `<repo>` and the home folder with `~`.

## Tests against PyTorch

`test_cpu_engine` compares the engine with the logits and greedy tokens that PyTorch produced (`export/*/reference.txt`, from steps 3 to 5). A machine without those files cannot run the comparison, and that must not look like a pass:

- If every comparison is skipped, the test exits with code 77 and CTest lists it as skipped; `run_all_tests.sh` prints how many tests were skipped.
- With `TINYLLM_REQUIRE_REFERENCES=1` a missing export is a failure: `TINYLLM_REQUIRE_REFERENCES=1 ./run_all_tests.sh`.

`tests/apps_error_paths.sh` (the CTest test `apps_error_paths`) runs `generate`, `train_tokenizer`, `server_demo`, `bench_tokenizer` and `bench_server` with bad input (including `--device gpu` in a build without CUDA, `--impl` without `--device gpu`, `--threads` together with `--device gpu`, `--clients 0`, a bad `--max-batch` and a missing model) and checks exit codes and messages: 1 is a failure while running, 2 is a mistake in the command line.

The GPU tests (`test_gpu_ops`, `test_gpu_engine`, `test_gpu_sampling`, `test_gpu_bpe`, `test_server_gpu`) compare every kernel and the batched engine with their CPU versions; `test_cpu_engine` also checks that a decode step reuses its work buffers (one allocation per step, the logits it returns).

## Apps

Train the tokenizer on a text file (writes `merges.txt`, `vocab.txt`, `train.bin` and `val.bin`; it checks that decoding the encoded corpus gives back the original bytes before writing anything):

    build/train_tokenizer --corpus data/corpus.txt --merges 768 --out-dir data

`--threads N` trains and encodes with a pool of N workers (same merges and tokens). `--device gpu` (a build with `-DUSE_CUDA=ON`) uses the CUDA kernels of `src/tokenizer/gpu_bpe.cu`, with `--impl naive|optimized` (default `optimized`) choosing the version of the kernels; `--threads` cannot be combined with `--device gpu`, and `--impl` needs `--device gpu`. `bench/bench_tokenizer` takes the same three flags.

Generate text with the CPU engine (greedy by default; `--temperature`, `--top-k`, `--top-p` and `--seed` switch to sampling). It prints the text, the prefill time and the time per generated token (one decode step plus its sampling):

    build/generate --weights export/trained/weights.bin --merges data/tokenizer/merges.txt \
                   --prompt "En el principio" --tokens 50 --temperature 0.8 --top-k 40 --seed 1

`generate` also takes `--threads N` (CPU-mt) and `--device gpu --impl naive|optimized` (GPU engine, CUDA build only).

Run the concurrent server for a number of seconds with several client threads and live metrics (`--device cpu|gpu`, `--threads` and `--cpu-mode intra|across` for the CPU, `--max-batch`, `--clients`, `--tokens`):

    build/server_demo --weights export/trained/weights.bin --merges data/tokenizer/merges.txt \
                      --clients 16 --max-batch 16 --seconds 10

`demo/server_demo.mp4` is the three-minute demo: `server_demo` on the GPU with four clients sending prompts at the same time, the answers as they arrive and the live metrics printed once per second.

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
| `notebooks/` | `tinyllm_colab.ipynb`: clones, builds, rebuilds data and model, runs the tests and the measurements on a Colab T4 (generated by `scripts/make_colab.py`) |
| `scripts/` | Helper scripts |
| `demo/` | The demo video of the server |
| `docs/` | Decision and problem log, source for the report |
| `data/` | Corpus and tokenized data (not tracked) |
