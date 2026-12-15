# Registro de decisiones y problemas

Fuente de trabajo para los capítulos del informe "Diseño", "Qué salió mal y qué salió bien" y la
bitácora de experimentos. Cada entrada dice cuándo, qué se decidió, qué alternativas había, por qué se
eligió así (con números cuando los hay) y a qué afecta. Una entrada nueva por cada decisión o problema,
en el momento en que ocurre.

## Decisiones

### D1. Corpus: Biblia Reina-Valera 1909 (2026-12-14)
- **Decisión:** entrenar el tokenizador y el modelo con la Biblia completa en español, Reina-Valera 1909,
  de eBible.org (`spaRV1909_readaloud.zip`), en vez de Don Quijote.
- **Alternativas:** Don Quijote (Project Gutenberg, 2,1 MB); Nuevo Testamento de Gutenberg (186 kB, por
  debajo del mínimo de 1 MB); Reina-Valera 1960 (descartada: tiene derechos de autor).
- **Por qué:** casi el doble de texto (3,94 MB frente a 2,1 MB). El entrenamiento usa un presupuesto fijo
  de 3000 pasos de 32 × 256 tokens, así que con más texto el modelo lo recorre menos veces y memoriza
  menos. Es de dominio público y la edición ya viene sin números de versículo ni notas.
- **Afecta a:** tokenizador (las fusiones que aprende), entrenamiento del modelo, tiempos de
  entrenamiento de BPE (cada fusión recorre todo el corpus: con el doble de texto, tarda cerca del doble).
- **Pendiente de medir:** cuántas veces recorre el corpus el entrenamiento con cada texto (depende de
  cuántos tokens deja el tokenizador).

### D2. Limpieza del corpus (2026-12-14)
- **Decisión:** el nombre de cada libro queda una vez, como título antes de su primer capítulo; se quitan
  las líneas con el número de capítulo, la marca BOM, los retornos de carro y los espacios sobrantes; los
  capítulos se separan con una línea en blanco. Implementado en `scripts/get_corpus.sh`.
- **Alternativas:** dejar el número de capítulo en cada capítulo; quitar también los títulos de libro;
  usar la edición con un versículo por línea con su referencia (`spaRV1909_vpl.zip`).
- **Por qué:** los números de capítulo no son texto del libro y el modelo gastaría capacidad en
  aprenderlos; los títulos sí aportan estructura y son pocos (66).
- **Resultado medido:** 3.940.820 bytes, 3.813.563 caracteres, 1189 capítulos, 704.374 palabras.
- **Reproducibilidad:** el script verifica el SHA-256 del archivo descargado y avisa si cambió.

### D3. Tokenizador BPE a nivel de byte, con catálogo inicial de 256 (2026-12-14)
- **Decisión:** el catálogo empieza con los 256 valores posibles de un byte; el texto se lee como bytes
  UTF-8 tal como está en el archivo.
- **Alternativas:** empezar con los caracteres distintos del corpus (letras); empezar con palabras.
- **Por qué:** cualquier texto, en cualquier idioma, es una fila de bytes, así que ningún prompt puede
  traer un símbolo desconocido. El tamaño inicial es fijo (2^8 = 256) y no depende del corpus. En la
  Biblia, 127.257 caracteres ocupan 2 bytes (á, í, é, ó, ñ, ú, ¿, ¡...); el par de bytes de cada uno es
  tan frecuente (á aparece 47.946 veces) que BPE lo fusiona en las primeras rondas.
- **Consecuencia:** un token puede contener media letra. Al volver a texto se juntan primero todos los
  bytes y recién después se interpretan como UTF-8.

### D4. Tamaño del catálogo: 1024, es decir 768 fusiones (2026-12-14)
- **Decisión:** vocabulario de 1024 tokens (configuración inicial del modelo). Cada fusión agrega
  exactamente un token, así que 1024 − 256 = 768 fusiones.
- **Alternativas:** 512 (textos más largos en tokens), una entrada por palabra (28.113 en la Biblia).
- **Por qué, con números de la Biblia:**
  - 28.113 palabras distintas, pero 12.786 aparecen una sola vez y 20.557 menos de 5 veces: un token tan
    raro no le da al modelo ejemplos suficientes. Esas palabras se escriben con varios tokens comunes.
  - Las 1024 palabras más comunes cubren el 81,9 % del texto.
  - La tabla de embeddings tiene una fila de d_model = 256 números por token: 1024 × 256 = 262.144
    números; con 28.113 tokens serían 7.196.928, más que el modelo entero (unos 5 M de parámetros).
  - En cada paso de decode se calcula un logit por token del catálogo: más catálogo, más costo por token.
  - Rendimiento decreciente: BPE fusiona de mayor a menor frecuencia, así que cada fusión nueva ahorra
    menos tokens que la anterior, mientras que el costo de cada token nuevo (una fila de 256 números, un
    logit más por paso) es siempre el mismo. Las palabras de la Biblia muestran la misma caída: la
    1.ª más común aparece 48.446 veces, la 100.ª 824, la 1000.ª 59 y la 10.000.ª 3.
  - 1024 no está demostrado como óptimo: es un punto razonable para este tamaño de modelo; el
    experimento de tamaños lo mide.
- **Experimento posible:** comparar 512, 1024 y 2048 (largo del corpus en tokens, pérdida del modelo).

### D5. Regla de parada del entrenamiento de BPE (2026-12-14, a implementar)
- **Decisión propuesta:** detenerse antes de las 768 fusiones si el par más frecuente aparece una sola
  vez.
- **Por qué:** fusionar un par que aparece una vez no acorta el texto en nada útil y agrega un token que
  el modelo nunca vuelve a ver. Con la Biblia no se espera que se active; se prueba con textos chicos.

### D6. Desarrollo y mediciones en la máquina local (2026-12-14)
- **Decisión:** todo se desarrolla, entrena y mide en una laptop con RTX 4050 Laptop (6 GB), WSL2
  Ubuntu, 16 núcleos. El docente autorizó trabajar sin Colab a quien tenga GPU propia.
- **Previsión:** todo se ejecuta con scripts del repositorio, con rutas relativas, y CMake compila también
  para la arquitectura de la T4 (sm_75), por si se pide un notebook de Colab.
- **Afecta a:** cada tabla del informe reporta el entorno (GPU, driver, CUDA, CPU).

### D7. Build: CMake con CUDA opcional y código CUDA compilable sin GPU (2026-12-14)
- **Decisión:** `cmake .. && make` compila sin CUDA; `-DUSE_CUDA=ON` agrega nvcc. Los `.cu` se compilan
  como C++ con `common/cuda_compat.h` cuando no hay CUDA. Arquitecturas por defecto 75 (T4) y 89
  (RTX 4050).
- **Por qué:** cada kernel tiene que poder probarse contra su versión de CPU en cualquier máquina.

### D8. Tests con una cabecera propia, sin GoogleTest (2026-12-14)
- **Decisión:** `tests/test_framework.h` (TEST, EXPECT_EQ, EXPECT_NEAR) y CTest.
- **Alternativas:** GoogleTest o Catch2 descargados por CMake.
- **Por qué:** cero dependencias externas: compila igual en cualquier máquina sin descargar nada.

## Problemas

### P1. CMake no compila un `.cu` como C++ aunque se le fuerce el lenguaje (2026-12-14)
- **Síntoma:** `linker input file unused because linking not done` y `cannot find ...cu.o` en el build sin
  CUDA.
- **Causa:** `LANGUAGE CXX` no basta: gcc decide el lenguaje por la extensión y trató el `.cu` como
  entrada del enlazador.
- **Corrección:** agregar `-x c++` como opción de compilación de cada `.cu` cuando no hay CUDA.
- **Verificación:** el test `test_cuda_compat_smoke` compila y pasa en los dos modos (emulación en CPU y
  RTX 4050).

## Ideas de experimentos (para la bitácora)
- Tamaño del catálogo: 512, 1024 y 2048.
- Compresión del tokenizador: bytes por token en la Biblia y en el Quijote; tokens por palabra en un
  texto muy distinto (inglés).
