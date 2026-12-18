# TinyLLM

TinyLLM is a small language model served end to end in C++ and CUDA: a GPU-trained BPE tokenizer, a transformer inference engine with a KV cache, token sampling, and a concurrent server with continuous batching.

## Build and test

CPU only (no CUDA needed; `.cu` files are compiled as C++ through `common/cuda_compat.h`, which emulates kernel launches with threads):

    ./run_all_tests.sh

With the GPU engine (needs `nvcc` and a GPU; also runs the CPU build first):

    ./run_all_tests.sh --cuda

With ThreadSanitizer (the multithreaded CPU code must report no data race; runs the CPU build first, then `build-tsan/`; `TINYLLM_TSAN_SKIP=regex` leaves out the test programs whose name matches):

    ./run_all_tests.sh --tsan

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
| 8. Our timings | `scripts/bench_ours.sh` | `results/ours/cpu_seq/` |
| 8b. CPU thread sweep | `scripts/bench_ours.sh --sweep` | `results/ours/cpu_mt/` |

The logs written to `results/` pass through `scripts/sanitize_paths.sh`, which replaces the repository path with `<repo>` and the home folder with `~`.

## Tests against PyTorch

`test_cpu_engine` compares the engine with the logits and greedy tokens that PyTorch produced (`export/*/reference.txt`, from steps 3 to 5). A machine without those files cannot run the comparison, and that must not look like a pass:

- If every comparison is skipped, the test exits with code 77 and CTest lists it as skipped; `run_all_tests.sh` prints how many tests were skipped.
- With `TINYLLM_REQUIRE_REFERENCES=1` a missing export is a failure: `TINYLLM_REQUIRE_REFERENCES=1 ./run_all_tests.sh`.

`tests/apps_error_paths.sh` (the CTest test `apps_error_paths`) runs `generate` and `train_tokenizer` with bad input (including a bad `--threads`) and checks exit codes and messages: 1 is a failure while running, 2 is a mistake in the command line.

## Apps

Train the tokenizer on a text file (writes `merges.txt`, `vocab.txt`, `train.bin` and `val.bin`; it checks that decoding the encoded corpus gives back the original bytes before writing anything):

    build/train_tokenizer --corpus data/corpus.txt --merges 768 --out-dir data

`--threads N` trains and encodes with a pool of N workers (same merges and tokens). `--device gpu` (a build with `-DUSE_CUDA=ON`) uses the CUDA kernels of `src/tokenizer/gpu_bpe.cu`, with `--impl naive|optimized` (default `optimized`) choosing the version of the kernels; `--threads` cannot be combined with `--device gpu`, and `--impl` needs `--device gpu`. `bench/bench_tokenizer` takes the same three flags.

Generate text with the CPU engine (greedy by default; `--temperature`, `--top-k`, `--top-p` and `--seed` switch to sampling). It prints the text, the prefill time and the time per generated token (one decode step plus its sampling):

    build/generate --weights export/trained/weights.bin --merges data/tokenizer/merges.txt \
                   --prompt "En el principio" --tokens 50 --temperature 0.8 --top-k 40 --seed 1

`generate` also takes `--threads N` (the multithreaded engine, CPU-mt; the logits are bit-identical to the sequential ones) and `--device gpu --impl naive|optimized` (the GPU engine, a build with `-DUSE_CUDA=ON` only).

Run the concurrent server for a number of seconds with several client threads and live metrics (`--device cpu|gpu`, `--threads` and `--cpu-mode intra|across` for the CPU, `--max-batch`, `--clients`, `--tokens`):

    build/server_demo --weights export/trained/weights.bin --merges data/tokenizer/merges.txt \
                      --clients 16 --max-batch 16 --seconds 10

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
