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
# results/ours/cpu_seq/ (D25, D26)
scripts/bench_ours.sh
# results/ours/cpu_mt/: 1, 2, 4, 6, 8, 12 y 16 hilos (D29)
scripts/bench_ours.sh --sweep
# results/ours/gpu_engine/, gpu_sampling/, server/ y gpu_tokenizer/
scripts/bench_ours.sh --gpu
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

`bench_ours.sh` pasa `--preliminary 0` por omisión; con `BENCH_PRELIMINARY=1` las filas de la GPU y del servidor llevan la marca preliminar en el nombre del escenario (D58, D101). La sesión final corrió sin argumentos (CPU-seq), con `--sweep` y con `--gpu`, un grupo a la vez y nunca en paralelo con una compilación (D130).

### A.5 Este informe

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
| `results/*/*.log` | la carga de la máquina antes y después de cada grupo de mediciones (`load before`, `load after`) |

## C. Datos crudos

Este apéndice reproduce las filas de los CSV de la sesión final, generadas en `build.py` directamente desde los archivos: escenario, caso y modo como los escribe cada benchmark, mediana, mínimo y máximo, unidad, corridas e hilos. Para no ocupar decenas de páginas se dejan fuera tres grupos que están completos en el repositorio: las 700 filas por kernel de `results/ours/gpu_engine/all.csv` (escenarios `kernel` y `linear-dispatch`, resumidas en las tablas {{ref e15}} y {{ref engine_steps}}), el barrido de hilos de `results/ours/cpu_mt/all.csv` (figura {{ref threads_sweep}}) y los pasos, el greedy y los vocabularios grandes de `results/ours/gpu_sampling/all.csv`. La tabla {{ref raw_counts}} lista todos los archivos con su número de filas.

{{tab raw_counts | Archivos de resultados y número de filas (sin las series preliminares de `results/ours/gpu_prelim/` ni las curvas de entrenamiento).}}

{{gen raw_counts}}

{{gen raw_data}}
