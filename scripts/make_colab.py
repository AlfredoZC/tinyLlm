"""Generate notebooks/tinyllm_colab.ipynb, the Google Colab notebook of the project.

The notebook clones the repository, builds it with and without CUDA, rebuilds the data, the
tokenizer and the trained model with the same scripts used on the development machine, runs every
test and reproduces the measurement tables of the report. It only calls the scripts of the
repository, so it never holds a second copy of a command: what it runs is what the README lists.

Same idea as lia-221-2026/ec2/make_colab.py (the notebook is generated, never edited by hand).

Run after changing the order of the scripts:  python3 scripts/make_colab.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "tinyllm_colab.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


CELLS = [
    md("""
# TinyLLM en Google Colab

Este notebook reproduce el proyecto completo en un entorno de Colab con una GPU T4: compila el motor
con y sin CUDA, reconstruye el corpus, el tokenizador y el modelo entrenado, corre todas las pruebas y
repite las mediciones del informe. Cada celda llama a un script del repositorio; el orden es el de la
tabla "Order of the scripts" del README.

Antes de empezar: *Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU*.

Diferencias con la máquina de desarrollo, que hay que tener en cuenta al comparar números:

| | Máquina de desarrollo | Colab |
|---|---|---|
| GPU | RTX 4050 Laptop 6 GB (sm_89) | Tesla T4 16 GB (sm_75) |
| CPU | i7-13620H, 16 hilos lógicos | 2 núcleos virtuales |
| PyTorch | 2.11.0+cu128 (requirements.txt) | el que trae Colab |

Con 2 núcleos, el barrido de CPU-mt sólo tiene sentido hasta 2 hilos; los puntos de 4 a 16 hilos
de `bench_ours.sh --sweep` se miden igual, pero no aceleran.
"""),
    md("## 1. Comprobar la GPU"),
    code("""
!nvidia-smi
!nvcc --version
!nproc
"""),
    md("""
## 2. Clonar el repositorio

`BRANCH` es la rama con el código del proyecto.
"""),
    code("""
REPO_URL = "https://github.com/AlfredoZC/tinyLlm.git"
BRANCH = "dev"
!git clone --branch {BRANCH} --depth 1 {REPO_URL} tinyLlm
%cd tinyLlm
!git log -1 --oneline
"""),
    md("""
## 3. Dependencias de Python

Colab ya trae PyTorch; falta `tokenizers` (la referencia de Hugging Face del tokenizador) y
`matplotlib`/`markdown`/`pypdf` para generar los gráficos y el informe. Los scripts reciben el
intérprete como argumento (`python3`) o por la variable `BENCH_PYTHON`.
"""),
    code("""
!pip install -q tokenizers matplotlib markdown pypdf
import torch, sys
print(sys.version, torch.__version__, torch.cuda.is_available())
"""),
    md("""
## 4. Compilar

`build/` es la versión sin CUDA (CPU-seq, CPU-mt y los kernels emulados en la CPU); `build-cuda/` es
la de GPU, compilada para la arquitectura de la T4 (`75`).
"""),
    code("""
!cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j 2 2>&1 | tail -3
!cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 > /dev/null && cmake --build build-cuda -j 2 2>&1 | tail -3
"""),
    md("""
## 5. Corpus, tokenizador y modelo

El corpus es la Reina-Valera 1909 (dominio público); `get_corpus.sh` verifica la suma de control del
archivo descargado. El tokenizador se entrena con 768 fusiones (vocabulario 1024) y el modelo con
1500 pasos (unos minutos en la T4). Los dos últimos scripts exportan los modelos chicos de las pruebas
y los modelos de escala de las mediciones.
"""),
    code("""
!scripts/get_corpus.sh
!build/train_tokenizer --corpus data/corpus.txt --merges 768 --out-dir data
!scripts/train_model.sh 1500 python3
!scripts/export_references.sh python3
!scripts/export_scaling.sh python3
"""),
    md("""
## 6. Pruebas

La primera corrida usa el build sin CUDA (los kernels de GPU se prueban emulados, en tamaño reducido);
`--cuda` repite las pruebas de GPU en la T4 en tamaño completo y `--sanitizer` pasa compute-sanitizer
(memcheck, racecheck, initcheck y synccheck). `TINYLLM_REQUIRE_REFERENCES=1` hace que la comparación
contra PyTorch falle si falta algún modelo exportado, en vez de saltearse.
"""),
    code("""
!TINYLLM_REQUIRE_REFERENCES=1 ./run_all_tests.sh --cuda
"""),
    code("""
!./run_all_tests.sh --sanitizer
"""),
    md("""
## 7. Mediciones

`bench_torch.sh` mide PyTorch (Torch-CPU, Torch-GPU y `torch.compile`) y `bench_torch_scale.sh`, PyTorch
en la GPU con los otros cinco modelos de escala (512 × 6 a 1024 × 6). `bench_ours.sh --all` mide el motor
propio: CPU-seq, el barrido de CPU-mt, la GPU (kernels, motor con los seis modelos de escala, muestreo,
tokenizador, el barrido del tokenizador sobre prefijos del corpus) y el servidor, con la latencia de cada
pedido. Cada punto es la mediana de 10 corridas después de 3 de calentamiento.

Por defecto se mide sólo la parte de GPU (`--gpu`), que en una T4 toma minutos. La parte de CPU
(CPU-seq con el modelo de escalado y el barrido de 1 a 16 hilos) tarda varias horas y en los 2 núcleos
de Colab no muestra la escala; para medirla igual, poné `MEDIR_TODO = True`. Conviene guardar
`results/` en Drive al terminar (celda 9).
"""),
    code("""
!scripts/bench_torch.sh python3
!scripts/bench_torch_scale.sh python3
"""),
    code("""
MEDIR_TODO = False  # True: también CPU-seq y el barrido de hilos (varias horas)
modo = "--all" if MEDIR_TODO else "--gpu"
!BENCH_PYTHON=python3 scripts/bench_ours.sh {modo}
"""),
    md("""
### Perfiles (Nsight Systems y Nsight Compute)

`profile_gpu.sh` captura con `nsys` una petición y un lote de 16 (rangos NVTX `tokenize`, `prefill`,
`decode` y `sample`), el mismo bucle en PyTorch, y con `ncu` las métricas del roofline. Genera los
timelines (`results/profiles/timeline_*.png`) y las tablas. Si Colab no trae `nsys`, la celda instala
`nsight-systems-cli`; si `ncu` no tiene permiso para leer los contadores, esa parte se omite con un aviso.
Los `.nsys-rep` quedan en `results/profiles/raw/` para abrirlos en Nsight Systems en una laptop.
"""),
    code("""
!which nsys || (apt-get -qq update && apt-get -qq install -y nsight-systems-cli)
!scripts/profile_gpu.sh python3
"""),
    md("""
## 8. La demo del servidor

Cuatro clientes envían prompts a la vez durante 30 segundos; el servidor imprime las métricas en vivo
y cada respuesta con su latencia.
"""),
    code("""
!build-cuda/server_demo --device gpu --weights export/trained/weights.bin --merges data/tokenizer/merges.txt --clients 4 --seconds 30
"""),
    md("""
## 9. Informe y resultados

`report/build.py` regenera los gráficos desde `results/` y el informe en HTML. La impresión a PDF usa
Chrome sin interfaz, que Colab no trae: el HTML queda en `report/report.html`. La última celda copia
los resultados a Google Drive, porque el disco de Colab se borra al cerrar la sesión.
"""),
    code("""
!python3 report/build.py || true
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/tinyllm && cp -r results report/report.html /content/drive/MyDrive/tinyllm/
"""),
]


def main():
    notebook = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
