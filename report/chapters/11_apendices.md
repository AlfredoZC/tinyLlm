# 11. Apéndices

## A. Comandos

Todos los comandos se ejecutan en WSL2 desde la raíz del repositorio. El entorno de Python es `~/venvs/tinyllm` (`requirements.txt`: `torch==2.11.0+cu128`, `numpy==2.5.5`, `tokenizers==0.23.3`; P14).

### A.1 Compilar y probar

```
# CPU (los .cu se compilan como C++ con cuda_compat.h)
cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
# motor de GPU; arquitecturas 75 (T4) y 89 (RTX 4050)
cmake -S . -B build-cuda -DUSE_CUDA=ON
# ThreadSanitizer
cmake -S . -B build-tsan -DENABLE_TSAN=ON
# CPU, con las pruebas de GPU emuladas y reducidas
./run_all_tests.sh
# GPU real, ThreadSanitizer y compute-sanitizer
./run_all_tests.sh --cuda --tsan --sanitizer
# una exportación faltante es un fallo (P11)
TINYLLM_REQUIRE_REFERENCES=1 ./run_all_tests.sh
# un binario de TSan en WSL2 (P16)
setarch x86_64 -R ./build-tsan/test_thread_pool
```

### A.2 Datos, tokenizador, modelo y exportaciones

```
# data/corpus.txt; verifica el SHA-256 (P12)
scripts/get_corpus.sh
# cifras de D2 y D4
~/venvs/tinyllm/bin/python scripts/corpus_stats.py
# tokenizador: CPU-seq, CPU-mt y GPU (mismas fusiones)
build/train_tokenizer --corpus data/corpus.txt --merges 768 --out-dir data
build/train_tokenizer --corpus data/corpus.txt --merges 768 --out-dir data --threads 4
build-cuda/train_tokenizer --corpus data/corpus.txt --merges 768 --out-dir data \
                           --device gpu --impl optimized
# entrena 1500 pasos y exporta export/trained/ (D19)
scripts/train_model.sh 1500
# modelos de prueba export/tiny_* (D18) y de escalado export/scale_* (D20)
scripts/export_references.sh
scripts/export_scaling.sh
```

El barrido de E1 es `scripts/train_model.sh N` con N en 750, 1000, 1500, 2000 y 3000; cada uno escribe `run_stepsN/`, y las curvas de esas corridas están en `results/training/losses_stepsN.csv`.

### A.3 Generar texto y servir

```
build/generate --weights export/trained/weights.bin --merges data/tokenizer/merges.txt \
               --prompt "En el principio" --tokens 50 --temperature 0.8 --top-k 40 --seed 1
build-cuda/generate ... --device gpu --impl optimized
build/server_demo --weights export/trained/weights.bin --merges data/tokenizer/merges.txt \
                  --clients 16 --max-batch 16 --seconds 10
build-cuda/server_demo ... --device gpu
```

### A.4 Mediciones

```
# results/torch/: CUDA eager y compiled; CPU con 1, 2, 4, 6, 8, 12 y 16 hilos
scripts/bench_torch.sh
# results/torch/scale_<cfg>_cuda.csv: PyTorch en la GPU sobre los otros cinco modelos de escalado (E64, D135)
scripts/bench_torch_scale.sh
# results/ours/cpu_seq/ (D25, D26)
scripts/bench_ours.sh
# results/ours/cpu_mt/: 1, 2, 4, 6, 8, 12 y 16 hilos (D29)
scripts/bench_ours.sh --sweep
# results/ours/gpu_engine/ (seis modelos de escalado), gpu_sampling/, server/ (con latencies_*.csv),
# gpu_tokenizer/ y el barrido del corpus (corpus_sweep.csv y cpu_mt/tokenizer_corpus_sweep.csv)
scripts/bench_ours.sh --gpu
# sólo el barrido del tokenizador sobre prefijos del corpus (E65, D135)
scripts/bench_ours.sh --corpus-sweep
# results/ours/gpu_engine/kernels_cpu_mt.csv: cruce de la GPU contra CPU-mt, kernel por kernel (E62)
bench_gpu_engine --part kernels --impl none --cpu 1 --cpu-mt 2,4,6,8,12,16 --preliminary 0
# todo lo anterior
scripts/bench_ours.sh --all
# results/scoreboard.csv: el marcador S1 a S7 (D131)
~/venvs/tinyllm/bin/python scripts/make_scoreboard.py
# results/profiles/: nsys, ncu, torch.profiler y el roofline (D132)
scripts/profile_gpu.sh
~/venvs/tinyllm/bin/python scripts/profile_summary.py
~/venvs/tinyllm/bin/python scripts/profile_nsys_report.py
```

### A.5 Segunda sesión de medición (D134)

Los cinco modelos de escalado que faltaban en la GPU (E63), PyTorch en la GPU sobre esos modelos (E64), el tokenizador con prefijos del corpus (E65), la latencia por petición del servidor (E66) y la salida de ThreadSanitizer (E67). Estos son los comandos tal como se corrieron; desde D135 los mismos comandos están en `scripts/bench_ours.sh --gpu` (E63, E65, E66) y en `scripts/bench_torch_scale.sh` (E64), que llama el notebook de Colab. Cada medición se lanzó sola, con la carga de 1 minuto por debajo de 1,0, y la salida pasó por `scripts/sanitize_paths.sh`. `<cfg>` es `512x6`, `512x12`, `768x6`, `768x12` o `1024x6`.

```
# E63: results/ours/gpu_engine/scale_<cfg>.csv (agregadas después al final de all.csv)
build-cpumt-cuda/bench_gpu_engine --runs 10 --warmup 3 --export export/scale_<cfg> \
    --part prefill,decode,nokv,batch,pcie --lengths 32,128,512,2048 --preliminary 0
~/venvs/tinyllm/bin/python scripts/make_scoreboard.py
# E64: results/torch/scale_<cfg>_cuda.csv (P78, P79)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
~/venvs/tinyllm/bin/python reference/bench_torch.py --scale export/scale_<cfg>/model.pt \
    --device cuda --only S2,S3 --runs 10 --warmup 3 --csv part.csv
# 768x12 y 1024x6: cada caso en su proceso; el lote 16 con la caché llenada al azar
S2_BATCH=1 ~/venvs/tinyllm/bin/python reference/s2_driver.py --scale export/scale_<cfg>/model.pt \
    --device cuda --runs 10 --warmup 3 --csv part_b1.csv
S2_BATCH=16 ~/venvs/tinyllm/bin/python reference/s2_fill_driver.py --scale export/scale_<cfg>/model.pt \
    --device cuda --runs 10 --warmup 3 --csv part_b16.csv
~/venvs/tinyllm/bin/python reference/bench_torch.py --scale export/scale_<cfg>/model.pt \
    --device cuda --only S3 --runs 10 --warmup 3 --csv part_s3.csv
# E65: prefijos del corpus cortados en el último salto de línea antes de 0,25, 0,5, 1 y 2 MiB, y el corpus entero
build-cpumt-cuda/bench_tokenizer --runs 10 --warmup 3 --corpus corpus_<n>.txt --device gpu --impl naive
build-cpumt-cuda/bench_tokenizer --runs 10 --warmup 3 --corpus corpus_<n>.txt --device gpu --impl optimized
build-cpumt/bench_tokenizer --runs 10 --warmup 3 --corpus corpus_<n>.txt --threads 1   # y --threads 4, 6
~/venvs/tinyllm/bin/python reference/bench_hf_tokenizer.py --runs 10 --warmup 3 \
    --corpus corpus_<n>.txt --skip-noregex
# E66: results/ours/server/latencies_{gpu,cpu_mt}.csv
build-cpumt-cuda/bench_server --runs 10 --warmup 3 --device gpu --only concurrency \
    --preliminary 0 --latencies results/ours/server/latencies_gpu.csv
build-cpumt-cuda/bench_server --runs 10 --warmup 3 --device cpu --threads 8 --cpu-mode across \
    --only concurrency --preliminary 0 --latencies results/ours/server/latencies_cpu_mt.csv
# E67: results/tests/tsan.log
./run_all_tests.sh --tsan 2>&1 | scripts/sanitize_paths.sh > results/tests/tsan.log
```

Las líneas de tiempo de `results/profiles/timeline_*.png` las dibuja `scripts/profile_nsys_report.py` desde las capturas de `results/profiles/raw/` (fuera de git); `build.py` sólo las copia.

`bench_ours.sh` pasa `--preliminary 0` por omisión; con `BENCH_PRELIMINARY=1` las filas de la GPU y del servidor llevan la marca preliminar en el nombre del escenario (D58, D101). La sesión final corrió sin argumentos (CPU-seq), con `--sweep` y con `--gpu`, un grupo a la vez y nunca en paralelo con una compilación (D130).

### A.6 Este informe

```
# compila build-rep/, compara el motor con PyTorch y genera las muestras (report/data/)
bash report/collect.sh
# figuras, HTML e impresión a report.pdf
~/venvs/tinyllm/bin/python report/build.py
```

`build.py` redibuja todas las figuras desde los CSV de `results/` y de `report/data/`, arma `report/report.html` e imprime el PDF con Chrome o Edge sin interfaz desde Windows; imprime dos veces para poner en el índice la página de cada título.

## B. Entorno de las mediciones

{{tab env_files | Archivos de entorno guardados junto a cada serie de mediciones.}}

| Archivo | Contenido |
|---|---|
| `results/torch/environment.txt` | 2026-12-15; RTX 4050 Laptop, driver 576.80, 6141 MiB; CUDA 12.9 (driver), runtime 12.8; torch 2.11.0+cu128; i7-13620H, 16 CPU lógicas; WSL2 6.6.87.2 |
| `results/ours/cpu_seq/environment.txt` | 2026-12-15; i7-13620H, 16 CPU lógicas; g++ 13.3.0, Release `-O3 -DNDEBUG`; 10 corridas tras 3 de calentamiento, presupuesto de 150 s por caso |
| `report/data/collect_environment.txt` | entorno de la corrida de `report/collect.sh` (comparación con PyTorch y muestras) |
| `results/environment.txt` | 2026-12-17, sesión de medición final: GPU, reloj máximo, controlador, CUDA 12.9, Nsight Systems 2025.1.3, Nsight Compute y compute-sanitizer 2025.2.1, i7-13620H, Ubuntu 24.04.1, g++ 13.3.0, CMake 3.28.3, Python 3.12.3, torch 2.11.0+cu128, compilación Release `-O3 -DNDEBUG`, carga al empezar |
| `results/ours/gpu_engine/environment.txt`, `results/torch/environment.txt`, `results/ours/gpu_tokenizer/environment.txt`, `results/ours/server/environment.txt` | un bloque agregado al final con el entorno de la segunda sesión (2026-12-19, D134); el de PyTorch incluye `PYTORCH_CUDA_ALLOC_CONF` y `TORCHINDUCTOR_COMPILE_THREADS` |
| `results/ours/cpu_mt/environment.txt` | 2026-12-19: entorno del barrido del tokenizador según el corpus (E65) |
| `results/tests/environment.txt` | 2026-12-19: entorno de `./run_all_tests.sh --tsan` (E67): compilaciones `build/` y `build-tsan/`, commit de partida |
| `results/*/*.log` | la carga de la máquina antes y después de cada grupo de mediciones (`load before`, `load after`) |

## C. Datos crudos

Este apéndice reproduce las filas de los CSV de las dos sesiones, generadas en `build.py` directamente desde los archivos: escenario, caso y modo como los escribe cada benchmark, mediana, mínimo y máximo, unidad, corridas e hilos. Las series demasiado largas para ir fila por fila van como tablas cruzadas al final: los 145 casos por kernel (`kernels.csv` con el mejor CPU-mt de `kernels_cpu_mt.csv`) y los pasos y el greedy del muestreo. Del tokenizador según el corpus van las filas en ms (las de MB/s y tokens/s son la misma medición en otra unidad), y la latencia por petición va resumida en la tabla {{ref latency_table}} (sus 960 filas están en el repositorio). Quedan fuera sólo el despacho del linear (`linear_dispatch.csv`, sección E16) y las filas de vocabularios grandes del muestreo, que no usa ninguna figura. La tabla {{ref raw_counts}} lista todos los archivos con su número de filas.

Dos notas sobre las filas de PyTorch. `bench_torch.py` no escribe la columna de corridas: todas sus filas son la mediana de 10 corridas tras 3 de calentamiento (sus valores por omisión, que la segunda sesión pasó también en la línea de comandos), salvo Hugging Face en S6 (modo `cpu`), que el propio `bench_torch.py` limita a 3 corridas (`min(args.runs, 3)`; cada entrenamiento de 768 fusiones tarda unos 1,5 s); la columna «Corr.» lo dice fila por fila. Y sus filas de S2 con lote 16 miden un paso que genera 16 tokens, uno por solicitud, aunque el CSV diga `ms/token`: en estas tablas su unidad es «ms/paso de 16 tokens» (el marcador las trata así desde D131).

{{tab raw_counts | Archivos de resultados y número de filas (sin las series preliminares de `results/ours/gpu_prelim/` ni las curvas de entrenamiento).}}

{{gen raw_counts}}

{{gen raw_data}}

### Casos por kernel: `results/ours/gpu_engine/kernels.csv` y `kernels_cpu_mt.csv`

Mediana en ms de cada caso: CPU-seq; el mejor CPU-mt (sólo linear, unembed y atención tienen versión paralela) con su número de hilos; y las dos versiones de la GPU, sólo el kernel (eventos de CUDA) y con las copias de cada llamada. Todas son medianas de 10 corridas, salvo los casos de más de 5·10<sup>8</sup> multiplicaciones-sumas en la CPU, con 3 (9 casos de CPU-seq y 63 filas de `kernels_cpu_mt.csv`); las filas de la GPU son las de la repetición del 18 de diciembre (P77).

{{gen raw_kernels}}

### Muestreo en la GPU: `results/ours/gpu_sampling/all.csv`

{{gen raw_sampling}}
