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
- **Reproducibilidad:** el script verifica el SHA-256 del archivo descargado y se detiene si cambió (con
  `ALLOW_CHECKSUM_MISMATCH=1` lo construye igual, avisando; ver P12).
- **Regla de palabras de las estadísticas:** el texto se pasa a minúsculas y una palabra es una racha máxima
  de `[a-záéíóúüñâêîôû]+`; dígitos, puntuación y espacios la separan. Con esa regla: 704.374 palabras (con
  `\w+`, que también junta dígitos y guion bajo, una revisión obtuvo 704.391 palabras y 28.116 distintas, 0,003 %
  de diferencia: la regla forma parte del número). `scripts/corpus_stats.py` calcula todas las cifras de D2,
  D3 y D4 con esa regla; se ejecutó el 2026-12-15 y reprodujo los valores ya escritos, sin cambios.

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
- **Por qué, con números de la Biblia** (palabras según la regla de D2, calculadas con `scripts/corpus_stats.py`):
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

### D5. Regla de parada del entrenamiento de BPE (2026-12-14, implementada)
- **Decisión propuesta:** detenerse antes de las 768 fusiones si el par más frecuente aparece una sola
  vez.
- **Por qué:** fusionar un par que aparece una vez no acorta el texto en nada útil y agrega un token que
  el modelo nunca vuelve a ver. Con la Biblia no se espera que se active; se prueba con textos chicos.
- **Cómo se cuenta ese "una sola vez":** con los conteos con solapamiento de D9. En "aaa" el par (a, a)
  cuenta 2, así que BPE lo fusiona, aunque la fusión sin solapamiento (D11) sólo reemplaza una vez de
  verdad ("aaa" pasa a "X a"). La regla de parada mira el conteo, no los reemplazos reales, y por eso es
  coherente con D9.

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

### D9. Conteo de pares en un arreglo plano, contando las posiciones que se solapan (2026-12-14)
- **Decisión:** en cada ronda se cuentan todas las posiciones de pares adyacentes y el resultado va a un
  arreglo de `vocab * vocab` contadores indexado por `izquierda * vocab + derecha`. En "a a a" el par
  (a, a) cuenta 2. El arreglo se pone en cero en cada ronda y se reutiliza (no se pide memoria de nuevo).
- **Alternativas:** un `unordered_map` de par a contador; contar sólo los pares que no se solapan.
- **Por qué:** el tamaño es fijo (1.048.576 entradas para 1024, 4 MB) y el resultado no depende del orden
  en que se recorre el texto. Es el mismo histograma que se calcula en la GPU, con un contador atómico por
  entrada. Contar cada posición es la definición más simple y se reparte entre hilos sin coordinarlos.
- **Afecta a:** las versiones de varios hilos y de CUDA, que deben producir el mismo arreglo de conteos.
- **Forma del código:** las tres operaciones de una ronda se escribieron con la estructura de los programas
  secuenciales del curso (histograma, reducción de máximo, filtro) para que cada versión paralela las
  reemplace una por una: `count_pairs_sequential`, `find_best_pair_sequential`, `merge_pair_sequential`.

### D10. Desempate: gana el par más chico en orden (izquierda, derecha) (2026-12-14)
- **Decisión:** el par elegido es el de mayor conteo; si hay empate, el de menor `izquierda` y, si también
  empatan, el de menor `derecha`. Se implementa recorriendo el arreglo en orden de índice y reemplazando
  sólo cuando el conteo es estrictamente mayor.
- **Alternativas:** el par que aparece primero en el texto; el último; uno al azar.
- **Por qué:** en una reducción paralela (hilos de CPU o GPU) no hay un orden definido en que se ven los
  pares, así que "el primero que aparece" daría resultados distintos según la ejecución. El desempate por
  identificadores sólo depende de los números de los pares. Es lo que permite exigir que las tres
  versiones aprendan exactamente las mismas fusiones.
- **Verificado con:** tests con el mismo texto en dos órdenes distintos; cambiar `>` por `>=` en el código
  hace fallar los tests.

### D11. Fusión de una pasada, sin solapamiento; codificar repite las mismas pasadas (2026-12-14)
- **Decisión:** fusionar es una sola pasada de izquierda a derecha: al encontrar el par se escribe el token
  nuevo y se saltan los dos originales, así que "a a a" queda [aa] a. El token nuevo es
  `256 + índice de la fusión`. Codificar un texto nuevo aplica las fusiones aprendidas en el orden en que
  se aprendieron, cada una como una pasada completa, con la misma función de fusión del entrenamiento.
- **Alternativas:** fusionar de derecha a izquierda; codificar con una tabla de rangos por par (como hacen
  otras bibliotecas), que con solapamientos podría dar otra secuencia.
- **Por qué:** con la misma función en ambos lados, codificar el texto de entrenamiento da exactamente la
  secuencia con la que terminó el entrenamiento (hay un test, y el programa lo verifica con la Biblia
  antes de escribir los archivos).
- **Costo:** codificar recorre la secuencia una vez por fusión (768 pasadas); con la Biblia tarda menos de
  un segundo, así que no es el cuello de botella.

### D12. Identificadores de 16 bits y archivos del tokenizador (2026-12-14)
- **Decisión:** cada token es un `uint16_t` (el catálogo de 1024 cabe de sobra; el límite es 65.536). Se
  guardan `data/tokenizer/merges.txt` (una línea por fusión, "izquierda derecha"; la línea k define el
  token 256 + k), `data/tokenizer/vocab.txt` (id, tabulador y los bytes del token escapados para poder
  leerlos) y `data/train.bin` / `data/val.bin` (arreglos planos de `uint16` little-endian; validación =
  último 10 % de los tokens).
- **Alternativas:** `uint32_t` (el doble de espacio en disco y en memoria de GPU sin necesidad); guardar el
  catálogo en JSON o en binario.
- **Por qué:** `merges.txt` se lee en pocas líneas de Python y basta para reconstruir todo el catálogo (sólo
  guarda los números de los pares, no los bytes). Los `.bin` son el formato que `reference/train.py` ya
  espera. `vocab.txt` es sólo para inspeccionar y para el informe; no se lee de vuelta.
- **Cuidado:** un token puede ser media letra UTF-8 (el byte 195 solo). Al volver a texto se juntan los
  bytes de todos los tokens y recién después se interpretan; decodificar token por token rompe las letras
  con tilde.
- **Resultado medido (Biblia, 768 fusiones, build Release, WSL2):** entrenar 3,1 s (3,09 a 3,18 s en tres corridas); codificar 0,69 s;
  1.282.848 tokens (1.154.564 de entrenamiento y 128.284 de validación); 3,0719 bytes por token; la última
  fusión (token 1023) aparece 422 veces, así que la regla de parada de D5 no se activa. Los `.bin`
  decodificados con `merges.txt` reproducen `corpus.txt` byte por byte (comprobado con Python).
- **Límites de lectura (2026-12-15, P9):** `loadMerges` y el constructor de `BpeTokenizer` rechazan más de
  `MAX_VOCAB_SIZE - 256` fusiones y un token de más de `MAX_TOKEN_BYTES` (4096) bytes.

### D13. Motor CPU: una función por operación, con la forma de los programas del curso (2026-12-15)
- **Decisión:** `src/model/cpu_ops.{h,cpp}` tiene una función suelta por operación (`layer_norm_sequential`,
  `matmul_sequential`, `matvec_sequential`, `linear_sequential`, `causal_conv1d_sequential`,
  `split_qkv_sequential`, `attention_sequential`, `gelu_sequential`, ...). Todas reciben punteros a arreglos
  `float` en orden de filas más sus tamaños, sin clases ni reserva de memoria; los bucles son los de los
  programas del curso (`07_matmul.cu`, `12_matvec.cu`, `05_conv/01_conv1d.cu`,
  `13_attention/01_attention_reference.cu`, `02_softmax_kernel.cu`, `06_kv_cache.cu`). El nombre sigue la
  convención `_sequential` que ya usa el tokenizador. `src/model/cpu_engine.{h,cpp}` sólo encadena esas
  funciones (`CpuEngine`).
- **Alternativas:** una clase por capa (`LayerNorm`, `Attention`, ...) con métodos; plantillas o lambdas para
  reutilizar bucles; llamar a una biblioteca de álgebra (BLAS, Eigen).
- **Por qué:** cada kernel de CUDA se compara contra una función de CPU con la misma firma, así que la
  función es lo que se imita. Con clases el kernel tendría que adivinar qué estado usa cada método. La
  biblioteca queda fuera por la regla del proyecto (el motor no usa cuBLAS ni equivalentes) y porque el
  objetivo es entender cada bucle.
- **Lo que el curso no trae y se agregó:** `layer_norm_sequential` (dos recorridos por fila con el patrón de
  `sum_sequential` de `08_reduction`: la media y luego la suma de cuadrados), `gelu_sequential` (mapa elemento a
  elemento con `erf`), `residual_add_sequential`, `embedding_lookup_sequential` (copia indexada),
  `argmax_sequential` (reducción de máximo que devuelve el índice) y la convolución con historia
  (`conv_history_update_sequential`): el curso muestra la convolución sobre una señal completa, no el
  estado que queda para el decode.
- **Prefill y decode comparten código:** `runLayers` procesa `n` tokens que empiezan en la posición
  `cache.length`. El prefill lo llama con `n` = largo del prompt; el decode con `n` = 1. Sólo cambia la
  forma del producto (`linear_sequential` si hay varias filas, `linear_vector_sequential` si hay una, como
  `07_matmul.cu` frente a `12_matvec.cu`). `forward` (sin caché) corre las mismas capas con una caché
  temporal del tamaño de la secuencia; es el trabajo que hace PyTorch sin caché y lo que mide "decode sin KV
  cache".
- **Verificación:** cada función tiene un test con números calculados a mano, incluidos los bordes (inicio de la
  secuencia, historia de la convolución, ventana, caché con posiciones sin usar, puntajes de 1000 que
  desbordarían `exp`). Cambiar la ventana en uno, quitar la escala, quitar la resta del máximo, usar la
  GELU de `tanh` o la varianza con `n - 1` hace fallar los tests.
- **Regla de nombres (2026-12-15):** hay dos estilos y cada uno dice algo. `snake_case` con el sufijo
  `_sequential` es para los bloques que imitan una función del curso (`layer_norm_sequential`,
  `attention_sequential`, `softmax_sequential`, `count_pairs_sequential`...): cada uno es la referencia en CPU de un
  kernel futuro y sus parámetros también van en `snake_case` (`d_model`, `head_dim`), como en los programas del
  curso. `camelCase` es la API de C++ propia del proyecto (`CpuEngine`, `KvCache`, `loadWeights`, `prefill`,
  `decodeStep`, `trainBpe`, los campos como `numLayers`). Así, al ver `_sequential` se sabe que existe o existirá
  un kernel con la misma firma.
- **Construcciones de C++ que el curso no muestra, y por qué están:** `namespace tinyllm` (agrupa el código del proyecto y evita choques de nombres
  con otras bibliotecas y con los programas del curso), `[[noreturn]]` (sólo en `printUsageAndExit` de las apps,
  para que el compilador sepa que la función no vuelve), `std::istringstream` (leer una línea de `merges.txt` y
  detectar campos de más) y `std::filesystem` (crear carpetas y medir archivos). Son comodidades de las apps y de
  la entrada y salida: ninguna aparece dentro de las funciones `_sequential` que los kernels imitan, que usan sólo
  bucles, punteros y `std::vector`, como el curso.

### D14. Tolerancia frente a PyTorch: 1e-3 absoluto y relativo, medida en 1,6e-5 (2026-12-15)
- **Decisión:** el motor CPU coincide con `reference.json` si, para cada prompt, el error absoluto máximo de los
  logits del último token es ≤ 1e-3, el error relativo máximo es ≤ 1e-3 y los tokens greedy son idénticos. El
  error relativo es `|motor − PyTorch| / max(|PyTorch|, 1)`: el piso de 1 evita que un logit cercano a 0 dé un
  error relativo enorme con una diferencia absoluta mínima.
- **Medido (FP32, `tests/test_cpu_engine.cpp`):** modelo entrenado (d_model 256, 6 capas): error absoluto
  máximo entre 7,2e-6 y 1,5e-5 (relativo hasta 6,9e-6) en prompts de 1, 8, 32, 128 y 256 tokens. Modelos aleatorios chicos: entre
  9e-8 (pesos de desviación 0,02, puntajes de atención casi 0) y 1,4e-5 (pesos de desviación 0,3). Los tokens
  greedy son idénticos en los 27 prompts de los cinco modelos.
- **De dónde vienen las diferencias:** el orden de las sumas. PyTorch suma un producto punto en bloques
  vectorizados y por árbol; el motor suma de izquierda a derecha, y cada orden redondea distinto (el épsilon
  de FP32 es 1,2e-7 y cada suma de 256 o 1024 términos acumula unas pocas unidades de eso). También difieren
  la implementación de `exp` y `erf` (la biblioteca de C frente a la de PyTorch) y que PyTorch calcula la
  atención con `scaled_dot_product_attention` y no con las tres pasadas. Los errores se acumulan capa a capa (no se
  midió cuánto aporta cada una).
- **Alternativas:** 1e-5 (justo encima de lo medido: cualquier cambio de orden de sumas, como una reducción en
  paralelo en la GPU, lo rompería); 1e-6 (imposible con FP32 en 6 capas); comparar sólo el token elegido.
- **Por qué 1e-3:** la medida da 60 veces de margen y un error de lógica (ventana, escala, máscara, GELU
  aproximada, varianza con n − 1) supera 1e-3: los tests fallan cuando se cambia el código a propósito. Los
  kernels de CUDA, con otro orden de sumas y funciones `expf` y `erff` propias, se miden contra esta misma
  tolerancia, así que se deja un margen que ellos también usen. Que los tokens greedy sean idénticos es un
  criterio más estricto que cualquier tolerancia numérica y no se relaja.

### D15. Disposición de la KV cache: `[cabeza][posición][componente]` por capa (2026-12-15)
- **Decisión:** por cada capa, un arreglo de K y otro de V con forma `[n_heads][capacity][head_dim]`. El
  elemento de la cabeza h, posición p, componente i está en `(h * capacity + p) * head_dim + i`. Las
  posiciones de una misma cabeza son contiguas. `capacity` es el contexto (256) en el uso normal.
- **Memoria:** `2 (K y V) × n_layers × n_heads × capacity × head_dim × 4 bytes = 2 × n_layers × capacity ×
  d_model × 4`. Modelo inicial: `2 × 6 × 256 × 256 × 4 = 3.145.728 bytes = 3 MiB` por secuencia. Más la historia de
  la convolución: `n_layers × (conv_width − 1) × d_model × 4 = 6 × 3 × 256 × 4 = 18 KiB`. Es la fórmula
  `2 · l · h_q · d · p · N` de `07_kv_cache_size.cu` con `N = capacity`. Hay una función (`kvCacheBytes`) y un
  test que la comprueban.
- **Alternativas:** `[posición][cabeza][componente]` (una fila de `d_model` por token, como la matriz de
  `06_kv_cache.cu` con todas las cabezas juntas); `[posición][d_model]` pegado a la salida de la proyección
  QKV; un anillo de `window` posiciones cuando hay ventana.
- **Por qué:** un paso de decode lee, para cada cabeza, todas las K y luego todas las V. Con la disposición
  elegida esa lectura es un solo bloque secuencial de `posiciones × head_dim` floats; con la otra salta
  `d_model` floats entre posiciones y usa `head_dim` de cada `d_model`. Es la misma forma que `new_cache` de
  `model.py` (`[batch, heads, context, head_dim]`), así que la comparación con PyTorch es directa, y es la que
  permite que un bloque de la GPU recorra posiciones contiguas de una cabeza. Escribir un token nuevo toca
  una fila de `head_dim` floats por cabeza (la escritura es la parte barata).
- **Con ventana:** la caché guarda todas las posiciones igual que `model.py` y la atención sólo lee las
  últimas `window`. Un anillo ahorraría memoria pero cambiaría el índice de cada kernel; se deja como
  mejora posible, no como comportamiento de referencia.
- **Costo:** `capacity` es fija por secuencia, así que una secuencia corta reserva igual 3 MiB. Para muchos
  usuarios a la vez (el servidor) habrá que decidir entre una reserva fija por pedido o bloques.

### D16. Lectura de `weights.bin`: vectores planos, tamaño exacto, errores claros (2026-12-15)
- **Decisión:** `loadWeights` lee el encabezado (magia `TLLM`, versión 1, siete enteros), valida la
  configuración (todo positivo y ≤ 100.000, `d_model` divisible por `n_heads`, ventana ≥ 0, vocabulario ≤ 65.536 y
  productos que no desborden el `int` de `cpu_ops`: ver P7) y exige que el
  tamaño del archivo sea exactamente `36 + 4 × parámetros` antes de leer un solo tensor. Cada tensor es un
  `std::vector<float>` plano (`ModelWeights`, `LayerWeights`).
- **Alternativas:** `mmap` del archivo (sin copiar); aceptar archivos más largos o cortos con una advertencia;
  un solo vector gigante con desplazamientos.
- **Por qué:** un archivo truncado o de otra configuración daría logits basura sin ningún error, que es el peor
  fallo posible en un motor de inferencia; el chequeo del tamaño lo detecta de entrada y el mensaje dice los dos
  tamaños. Los vectores planos se copian a la GPU con un solo `cudaMemcpy` por tensor y se leen una vez al
  arrancar (20 MB), así que `mmap` no ahorra nada que importe. El límite de 100.000 evita que un
  encabezado corrupto desborde el cálculo del tamaño. Se asume una máquina little-endian como el archivo
  (x86-64).

### D17. Salidas de referencia: `reference.json` convertido a texto plano (2026-12-15)
- **Decisión:** `scripts/reference_to_text.py` convierte `reference.json` en `reference.txt` (líneas
  `config`, `entries`, y por prompt `prompt`, `logits`, `greedy`, separadas por espacios, logits con 9 cifras
  significativas) y el test de C++ lo lee con `std::ifstream`. El script usa sólo la biblioteca estándar de
  Python.
- **Alternativas:** escribir un lector de JSON en C++; un archivo binario con los floats; copiar los
  números dentro del test.
- **Por qué:** un lector de JSON es código que no es del curso y que nadie va a defender; el texto se lee con
  `>>` y se puede abrir con cualquier editor para depurar. 9 cifras significativas reproducen exactamente un
  `float` de 32 bits, así que la conversión no agrega error. El test avisa si `reference.txt` es más viejo que
  `reference.json` (pesos distintos) en vez de comparar contra números viejos.
- **Cómo se usa:** `scripts/export_references.sh` genera los modelos chicos; el modelo entrenado se exporta con
  `reference/export.py --ckpt ...` y luego `python scripts/reference_to_text.py export/trained`. Sin los archivos
  el test imprime `SKIPPED` (un clon nuevo no tiene pesos).

### D18. Modelos aleatorios de prueba: uno con inicialización por defecto y tres con pesos grandes (2026-12-15)
- **Decisión:** los tests de integración usan `export/tiny_full` (`export.py --random`: d_model 64, 2 capas, 2
  cabezas, contexto 64), `tiny_peaky` (la misma forma con pesos de desviación 0,3), `tiny_window` (con ventana
  16) y `tiny_odd` (d_model 48, 3 capas, 3 cabezas, contexto 40, convolución de ancho 3, ventana 5, vocabulario
  100). Los tres últimos salen de `scripts/make_random_checkpoint.py` + `export.py --ckpt`.
- **Alternativas:** usar sólo `export.py --random`.
- **Por qué:** con la inicialización de entrenamiento (desviación 0,02) los puntajes de atención son casi 0 y el
  softmax reparte pesos iguales: una máscara, una ventana o una escala equivocadas casi no cambian los logits,
  y el test pasaría con el código mal. Con pesos de 0,3 el softmax queda marcado y el error se nota (se
  comprobó cambiando el código a propósito). `tiny_odd` usa tamaños que no son potencias de dos para
  detectar errores de índices. Los modelos de escalado (hasta 150 M de parámetros) no entran en los tests
  unitarios.

### D19. Entrenamiento del modelo: 1500 pasos en FP32, no los 3000 por defecto (2026-12-15)
- **Decisión:** `scripts/train_model.sh` entrena la configuración inicial (5,08 M de parámetros) durante 1500
  pasos de 32 × 256 tokens, en FP32, en la RTX 4050. Tarda 136 s.
- **Alternativas:** el presupuesto por defecto de 3000 pasos; 750, 1000 o 2000 pasos; entrenamiento con
  precisión mixta (`--amp`).
- **Por qué:** la Biblia codificada deja 1.154.564 tokens de entrenamiento. Con 3000 pasos (24,6 M de tokens
  vistos) el modelo la recorre unas 21 veces y la memoriza: la pérdida de validación toca su mínimo cerca
  del paso 1000 y después sube hasta 4,75 mientras la de entrenamiento sigue bajando. El barrido de E1 dio
  la menor pérdida de validación final con 1500 pasos (3,65, unas 10,6 pasadas por el corpus). FP32 porque el
  modelo es chico (cada entrenamiento tarda minutos) y así no se mezclan precisiones en ningún punto.
- **Afecta a:** los pesos de `export/trained`, las muestras de texto y el error contra PyTorch (D14 se volvió
  a medir con este modelo).

### D20. Configuraciones de escalado exportadas (2026-12-15)
- **Decisión:** `scripts/export_scaling.sh` exporta con pesos aleatorios d_model 512, 768 y 1024 con 6 y 12
  capas, contexto 2048, cabezas de 64 (d_model / 64 cabezas), y el modelo de 1024 × 12 con ventanas de 128
  y 512. El mayor tiene 154,39 M de parámetros (617,6 MB de pesos en FP32).
- **Por qué:** la velocidad no depende de que los pesos estén entrenados. Cabezas de tamaño 64 en todos, como
  el modelo entrenado, para que lo único que cambie entre configuraciones sea el ancho y la profundidad. Cada
  configuración se exporta una sola vez y la usan el motor (`weights.bin`) y PyTorch (`model.pt`), así que
  los dos lados corren siempre los mismos pesos.

### D21. Muestreo: una función por paso, en el orden temperatura, softmax, orden, top-k, top-p, sorteo (2026-12-15)
- **Decisión:** `src/sampling/sampler.{h,cpp}` define cada paso como una función sobre arreglos de floats con
  su tamaño, con el estilo de `cpu_ops.h` (`softmax_sequential`, `top_k_filter_sequential`, etc.), y una clase
  `Sampler` que las encadena para una fila de logits (`sample`) o varias (`sampleBatch`). El orden es:
  dividir por la temperatura, softmax estable (se resta el máximo), ordenar de mayor a menor, cortar a los
  `top_k` primeros, renormalizar, suma acumulada exclusiva, cortar el top-p, suma acumulada inclusiva y sorteo
  por función de distribución inversa (primer puesto cuya suma acumulada supera `u * total`).
- **Equivalencia con PyTorch:** `sample_top_p` de `reference/bench_torch.py` (S5) hace softmax, `torch.sort`
  descendente, `cumsum`, deja un token si `cumsum - prob < 0,9` y sortea con `torch.multinomial`. Nuestro
  `top_k = 0, top_p = 0,9` hace lo mismo: se deja el puesto `i` mientras la probabilidad de los anteriores sea
  menor que `p`, así el token que cruza `p` se queda y el primero siempre se queda. Diferencias: PyTorch no usa
  temperatura ni top-k (equivale a temperatura 1 y `top_k = 0`); `torch.sort` no es estable, así que con
  probabilidades iguales el orden de PyTorch no está definido y el nuestro sí (D22); `multinomial` no
  necesita probabilidades normalizadas y nuestro sorteo tampoco (escala `u` por el total).
- **Top-k antes que top-p:** el top-p se mide sobre las probabilidades renormalizadas después del top-k, que es
  el orden habitual en las bibliotecas de generación. Si sólo hay uno de los dos filtros, el resultado es el
  de ese filtro solo.
- **Alternativas:** una sola función que haga todo (no se puede reemplazar paso a paso por un kernel);
  top-p antes que top-k (da otro conjunto cuando se usan juntos); aplicar la temperatura después del
  softmax (no es lo mismo: hay que dividir los logits).
- **Por qué:** el curso resuelve cada operación con una función secuencial que el kernel imita; cada paso del
  muestreo tiene su equivalente (reducción de máximo y suma, scan, ordenamiento estable, filtro) y se prueba
  por separado con números calculados a mano.

### D22. Ordenar todo el vocabulario con merge sort estable; empates por id menor (2026-12-15)
- **Decisión:** `sort_by_probability_sequential` ordena las 1024 probabilidades de mayor a menor con un merge
  sort de abajo hacia arriba (corridas de 1, 2, 4, ... elementos, 10 pasadas) que arrastra el id del token. El
  `merge_sequential` es el de `ec2/11_merge` con `>=` en lugar de `<=` (descendente) y, en un empate, sale
  primero el elemento de la corrida izquierda. Como los ids entran en orden creciente, entre probabilidades
  iguales queda primero el id menor. Un corte de top-k o de top-p que cae dentro de un grupo empatado conserva
  los ids menores. Es la misma regla de D10 (par menor) y la de `argmax_sequential`.
- **Alternativas:** (a) buscar el máximo `k` veces (reducción de máximo, `ec2/08_reduction`): costo `k * V`, con
  `k = 40` son 41.000 comparaciones, pero el top-p no sabe de antemano cuántos tokens necesita y habría que
  repetirlo hasta llegar a `p`; (b) radix sort (`ec2/12_sorting/01..04`): ordena enteros, los floats necesitan
  una transformación de bits y 32 bits son 32 pasadas (o 8 con 4 bits por pasada) contra 10 del merge sort;
  (c) `std::sort` (no es estable, el orden de los empates cambia con la implementación); (d) `std::stable_sort`
  (sirve, pero oculta lo que un kernel tendría que hacer).
- **Por qué:** con vocabulario 1024 una fila cabe en la memoria compartida de un solo bloque, y un solo
  ordenamiento sirve para top-k y para top-p. El merge sort estable es el del curso y es el que
  el test compara contra `std::stable_sort` en 10 tamaños con muchos empates.
- **Costo:** el CPU ordena toda la fila aunque `top_k` sea 1; con 1024 tokens es despreciable frente a un
  paso de decode (microsegundos contra 10 ms).

### D23. Generador de números aleatorios: `std::mt19937` con conversión propia a [0, 1) (2026-12-15)
- **Decisión:** `Sampler` usa `std::mt19937(seed)`, el generador que usa el curso (`sorting.cu`, `scan.cu`,
  `tiny_server.cpp`), y convierte su salida de 32 bits con `uniform_from_random_bits`: los 24 bits altos por
  2^-24, que da un float exacto en [0, 1) y nunca 1,0. Un sorteo por fila de logits, en el orden de las filas;
  una fila greedy no consume ningún número, así que un batch da los mismos tokens que sus filas muestreadas
  una tras otra con la misma semilla.
- **Alternativas:** `std::uniform_real_distribution<float>` (el estándar no fija el algoritmo, así que el
  resultado cambia entre bibliotecas, y algunas implementaciones pueden devolver 1,0 por redondeo);
  `std::discrete_distribution` (la usa `tiny_server.cpp`, pero esconde el sorteo y no se puede reemplazar por
  un kernel); un generador propio xorshift o Philox (lo natural para la GPU, pero no hay equivalente en el
  curso; si la versión CUDA lo necesita se decidirá allí).
- **Por qué:** es lo único del muestreo sin equivalente en el curso (el curso sólo genera datos de prueba); se
  mantiene el generador conocido y se evita lo que el estándar deja sin especificar, para que una semilla dé
  la misma secuencia en cualquier compilador.
- **Límite:** la secuencia depende de `mt19937`, no es la de `torch.multinomial`; comparar con PyTorch se hace
  por distribución (frecuencias), no por tokens idénticos.

### D24. Casos límite del muestreo (2026-12-15)
- **Decisión:** temperatura menor que 1e-6 (0 incluido) es greedy: `argmax_sequential`, que ante un empate
  devuelve el id menor. `top_k = 0` o `top_k >= vocab` no filtra; `top_p >= 1` no filtra; `top_p = 0` o muy
  chico deja sólo el mejor token (el puesto 0 nunca se corta); `top_k = 1` es greedy a cualquier temperatura.
  Temperatura negativa, `top_k` negativo, `top_p` negativo o NaN, y `vocab_size < 1` lanzan
  `std::invalid_argument`. Los logits NaN no se validan (el motor no los produce).
- **Alternativas:** tratar temperatura 0 como error (obliga al llamador a distinguir greedy de muestreo);
  otro umbral (logits de 100 divididos por 1e-6 dan 1e8, lejos de los 3e38 que admite un float, y una
  temperatura de 1e-5 por encima del umbral se calcula bien: está probado); `top_p = 0` como error.
- **Por qué:** `generate` usa temperatura 0 por defecto, de modo que sin opciones su salida no cambia; los
  límites fijan lo que la versión CUDA debe reproducir.

### D25. Cómo se mide: mediana de 10 corridas tras calentamiento, con mínimo y máximo (2026-12-15)
- **Decisión:** cada número es la **mediana** de 10 corridas cronometradas con `std::chrono::steady_clock`,
  después de 3 corridas de calentamiento que se descartan; junto a la mediana se guardan el **mínimo** y el
  **máximo** (la dispersión) y la **cantidad de corridas**. Los casos más lentos de CPU-seq (por ejemplo un
  prefill de 2048 tokens en el modelo 1024x12, unos 160 s) usan menos corridas: `scripts/bench_ours.sh` mide cada caso
  una vez (sonda), y si 10 corridas más 3 de calentamiento no caben en el presupuesto por caso (150 s) le
  da `floor(presupuesto / tiempo) - 1` corridas, nunca menos de 3, y un solo calentamiento. El número de
  corridas queda en la última columna del CSV y el total esperado se imprime antes de empezar.
- **Qué mide cada caso:**
  - *Tiempo hasta el primer token (prefill):* un `CpuEngine::prefill` de un prompt de L tokens con el cache
    vacío (se pone `cache.length = 0` antes de cada corrida, sin cronometrar). No incluye muestrear.
  - *ms por token con KV cache (decode):* el cache tiene L - 1 posiciones (un prefill sin cronometrar, hecho
    una sola vez hasta el contexto más largo: el modelo es causal, así que las posiciones 0 a L - 2 son las
    mismas) y se cronometra un `decodeStep` en la posición L - 1. Antes de cada corrida `cache.length` vuelve a
    L - 1; el paso sólo sobrescribe la K y la V de esa posición. Es lo que hace el lado de PyTorch.
  - *ms por token con muestreo (S1, S2):* el mismo paso más `Sampler::sample` con top-p 0,9 (temperatura 1).
  - *ms por token sin KV cache:* `CpuEngine::forwardLastLogits` sobre los L tokens: sin cache hay que volver
    a procesar toda la secuencia para sacar un token, o sea el costo de un prefill por token. Se mide sólo en
    `trained`, `scale_512x6` y `scale_1024x12`, y con contextos de hasta 512 en los grandes.
  - *Tokenizador (S6):* `trainBpe` sobre el corpus entero con 256, 512 y 768 fusiones (768 = vocabulario de
    1024), y `encode` del corpus entero; el rendimiento (MB/s y tokens/s) sale de los mismos tiempos.
- **Prompts:** tokens reales del comienzo de `data/val.bin`. El tiempo de un paso no depende de qué ids entran,
  y PyTorch usó ids al azar; con tokens reales las corridas se parecen a lo que imprime `generate`. Los
  modelos de prueba (`tiny_*`, vocabulario menor) toman el id módulo el vocabulario.
- **Alternativas:** el promedio (lo arrastra una corrida perturbada por otro proceso); sólo el mínimo
  (optimista, no repetible); 10 corridas en todos los casos (más de una hora extra por el prefill de 2048 en
  los modelos grandes); correr el decode sin cronometrar de a muchos pasos seguidos (el contexto cambiaría en
  cada paso).
- **Por qué:** la mediana resiste las corridas lentas por ruido y el mínimo y el máximo muestran cuánto
  ruido hubo; el calentamiento saca de la medición los fallos de página y la frecuencia de la CPU.

### D26. Formato de los CSV de los benchmarks propios (2026-12-15)
- **Decisión:** las mismas siete columnas que `results/torch/*.csv` (`scenario,case,mode,median,min,max,unit`)
  más `runs`. `mode` nombra la implementación: `cpu-seq` ahora, `cpu-mt-<hilos>` y `gpu` después; el decode
  sin cache usa `cpu-seq-nokv`. Los casos que existen en PyTorch (S1, S2, S3, S5 y S6) usan su mismo texto de
  caso (`batch 1, context 32`, `prompt 512`, `top-p 0.9, vocab 1024, batch 64`), así que se unen por
  `scenario,case`. Los demás casos llevan el modelo en el texto (`scale_512x6: prompt 128`) y un `scenario`
  propio (`prefill`, `decode`, `decode-nokv`, `tokenizer`). Los CSV se escriben agregando filas (el
  encabezado una sola vez) y `scripts/bench_ours.sh` junta todo en `results/ours/cpu_seq/all.csv`.
- **Alternativas:** una columna `label` separada de `mode` (duplicaría `mode`); un archivo por
  implementación sin columna de modo (no se podría concatenar); poner las corridas dentro del texto del
  caso (impide usarlas como número).
- **Por qué:** el que arma la tabla final necesita unir las tres implementaciones con PyTorch sin volver a
  procesar los textos.
- **Pendiente:** S2 con lote 16 necesita decode por lotes, que el motor todavía no tiene; el benchmark lo
  imprime como pendiente y no escribe fila.

### D27. CPU-mt: un pool de hilos y cada operación partida por salidas (2026-12-17)
- **Decisión:** `src/parallel/thread_pool.h` trae el `ThreadPool` del ejemplo 55 del curso (`09_task_parallelism`:
  N hilos creados una vez, cola con mutex y variable de condición, `submit` devuelve un `future`) y
  `parallelFor(pool, desde, hasta, fn)`, que es el reparto en franjas del ejemplo 58 (`10_data_parallelism`,
  `blurParallel`): franjas de `ceil(n / partes)` elementos, una tarea por franja, y quien llama espera todas antes de
  seguir. `src/model/cpu_ops_mt.{h,cpp}` tiene `matvec_parallel`, `linear_vector_parallel`, `linear_parallel`,
  `unembed_parallel` y `attention_parallel` (D30); cada franja llama a la función `_sequential` del mismo
  nombre sobre su porción, así que el resultado es idéntico bit a bit al secuencial con cualquier cantidad de hilos.
  `CpuEngine(pesos, ThreadPool* pool = nullptr)`: sin pool es el motor secuencial (CPU-seq); con pool es CPU-mt.
  Siguiendo la regla de nombres de D13, las funciones nuevas llevan `_parallel`.
- **Alternativas:** `std::async` por operación (el ejemplo 51 del curso); partir el prefill por tokens en vez de por
  salidas; OpenMP; un pool propio con espera activa (spin).
- **Por qué:** un paso de decode tiene unas 25 regiones paralelas (4 productos por capa por 6 capas, más el unembed)
  en 1,9 ms; crear un hilo cuesta 50 a 100 us, así que `std::async` por región costaría más que el paso entero. Partir
  por salidas (y no por tokens) hace que un prompt corto (menos tokens que hilos) también use todos los hilos, y que
  cada salida se calcule con la misma suma en el mismo orden: por eso el test exige `==`, no una tolerancia. OpenMP no
  está en el curso. La espera activa gastaría núcleos que el sistema necesita (E2).
- **Lo que el curso no trae y se agregó:** el tamaño mínimo de franja (D28) y el reparto por pares (fila, cabeza)
  de la atención (D30).
- **Regla de uso:** nunca llamar a `parallelFor` desde dentro de una tarea del mismo pool (la tarea bloquearía un
  hilo esperando a otras que no pueden correr si todos los hilos están bloqueados).
- **Verificado con:** `tests/test_thread_pool.cpp`, `tests/test_cpu_ops_mt.cpp` (formas que no se reparten parejo,
  menos salidas que hilos, con y sin sesgo) y `tests/test_cpu_engine.cpp` (logits `==` con 1, 2, 3, 8 y 16 hilos, con y
  sin ventana, y la caché de K y V idéntica); sin avisos con ThreadSanitizer (D37).

### D28. Una franja nunca tiene menos trabajo que su costo de sincronizar (2026-12-17)
- **Decisión:** `parallelFor` recibe `min_items` (por defecto 1): no hay franjas con menos elementos que eso, así que
  un trabajo chico usa menos hilos o ninguno. Los productos usan `MIN_MULTIPLY_ADDS_PER_STRIP = 32768`
  multiplicaciones-sumas por franja (`cpu_ops_mt.h`): `min_items` = 32768 / trabajo por salida (en el producto de 256
  entradas, 128 salidas por franja como mínimo). Las funciones `_parallel` lo aceptan como último argumento y el motor
  lo expone con `setMinStripWork` (los tests ponen 1 para forzar el reparto más fino en los modelos de prueba).
- **Alternativas:** una franja por hilo siempre (la primera versión); un umbral fijo de elementos igual para todos los
  productos; decidir el número de hilos del pool según el modelo.
- **Por qué:** cada franja le cuesta a quien llama unos 6 us (tomar el mutex, avisar, esperar el `future`). Se midió en
  el decode del modelo entrenado: con 16 hilos pasaba de 1,88 ms (secuencial) a 3,9 ms, es decir 2,0 ms de más en 25
  regiones, unos 80 us por región o 5 us por franja de 16. A unas 3 multiplicaciones-sumas por nanosegundo (el paso
  hace unos 5 millones en 1,88 ms), 32768 dan unos 11 us de trabajo por franja: la sincronización queda en cerca de la
  mitad del trabajo de la franja (el valor se eligió con esa cuenta y no se barrió: 16384 y 65536 quedan por probar). Con el umbral, el decode con 16 hilos bajó a 2,1 a 2,3 ms (E3).
- **Pendiente:** el costo por franja podría bajar con una sola tarea por hilo que reparta trabajo desde un contador
  atómico (ejemplo 60) o con un pool que espere activamente; no se intentó para quedarse con la estructura del curso.

### D29. `--threads`, el modo `cpu-mt-N`, la columna `threads` y el barrido 1, 2, 4, 6, 8, 12, 16 (2026-12-17)
- **Decisión:** `generate`, `train_tokenizer`, `bench_engine` y `bench_tokenizer` aceptan `--threads N` (1 a 256).
  1 es el motor secuencial sin pool (la línea base CPU-seq, modo `cpu-seq`); N > 1 crea un pool de N hilos (modo
  `cpu-mt-N`). Los CSV de `bench/` ganan una última columna `threads` (se mantienen las ocho anteriores; D26 queda como
  está), y `generate` imprime `threads:`. `scripts/bench_ours.sh --sweep` repite los grupos `tokenizer`,
  `engine_trained` y `engine_scale_1024x12` con 1, 2, 4, 6, 8, 12 y 16 hilos y deja `results/ours/cpu_mt/threads_N/` y
  `results/ours/cpu_mt/all.csv`. `BENCH_THREADS=N` mide un solo valor. `run_all_tests.sh --tsan` (D37).
- **Alternativas:** una columna `threads` sólo en el modo (`cpu-mt-8`) sin número aparte; barrer sólo potencias de 2;
  barrer todos los valores de 1 a 16.
- **Por qué esos valores:** el i7-13620H tiene 6 núcleos de rendimiento con 2 hilos cada uno y 4 núcleos eficientes,
  16 hilos lógicos. 1 es la línea base (se mide de nuevo en la misma sesión para que toda la curva vea la misma
  máquina), 2 y 4 son las potencias de 2, 6 es un hilo por núcleo de rendimiento, 8 es la cantidad que se comparó
  con PyTorch en E2, 12 son los dos hilos de esos seis núcleos y 16 es todo el procesador: debe estar, porque E2 mostró que con
  todos los hilos ocupados el tiempo se vuelve impredecible. Barrer 1 a 16 completo triplicaría el tiempo de medición
  sin cambiar las conclusiones.
- **Qué grupos:** el muestreo y los modelos de escalado intermedios no agregan nada sobre cómo escala el motor; se
  usan el entrenado (el que sirve) y el más grande (el más favorable al paralelismo).
- **Pendiente:** los CSV que ya están en `results/ours/cpu_seq/` tienen ocho columnas; se vuelven a generar cuando se
  repitan las mediciones finales.

### D30. La atención se reparte por pares (fila, cabeza) y sólo cuando hay trabajo suficiente (2026-12-17)
- **Decisión:** `attention_parallel` reparte los `filas * cabezas` pares entre las franjas; cada par es una llamada a
  `attention_head_sequential`, el cuerpo que se sacó de `attention_sequential` (el resultado de la secuencial no cambió: el
  test de equivalencia con su primera versión sigue en verde). Cada franja necesita su propia fila de `scores`
  (`pool.size() * (primera_posición + filas)` floats). El motor la usa sólo si la capa tiene al menos
  `DEFAULT_PARALLEL_ATTENTION_MIN_WORK = 1048576` multiplicaciones-sumas
  (`2 * filas * cabezas * posiciones * head_dim`, sin contar la mitad causal); por debajo sigue siendo secuencial.
- **Alternativas:** no paralelizar la atención; paralelizarla siempre; sólo por cabeza (el decode del modelo entrenado
  tiene 4 cabezas).
- **Por qué:** se midió antes de decidir (E5). En el decode del modelo entrenado la atención es el 1 al 5 % del paso y en
  paralelo tarda más (0,127 ms secuencial contra 0,21 a 0,30 ms): la sincronización cuesta más que el trabajo. En el
  decode del modelo 1024x12 con contexto 2048 es el 15 % del paso y baja de 10,3 a 3,7 ms con 8 hilos; en el prefill
  del modelo entrenado con 256 tokens baja de 15,2 a 4,4 ms. Además, cuando los productos escalan 6 veces la atención
  secuencial pasaría del 7 % al 33 % del prefill de 2048 tokens (ley de Amdahl: 0,07 / (0,07 + 0,93 / 6,5)).
  El umbral de 1.048.576 (unos 0,1 ms de trabajo secuencial por capa) queda entre el decode corto (0,02 ms por
  capa, pierde) y una capa del 1024x12 con contexto 2048 (0,86 ms, gana).
- **Verificado con:** `tests/test_cpu_ops_mt.cpp` (8 formas: prefill, trozo intermedio, decode, ventana, una sola
  cabeza, una sola fila, 16 cabezas; 1, 2, 3, 4, 7, 8 y 16 hilos; igualdad por bits) y `test_cpu_engine` con el límite
  en 0 (el motor entero, logits y caché idénticos).

### D31. Tokenizador CPU-mt: el mismo resultado con cualquier número de hilos (2026-12-17)
- **Decisión:** `count_pairs_parallel`, `find_best_pair_parallel` y `merge_pair_parallel` reemplazan una por una a las
  tres funciones `_sequential` de D9 a D11; `trainBpe(texto, fusiones, ThreadPool* pool = nullptr)` y
  `BpeTokenizer::encode(texto, pool = nullptr)` las usan si hay pool. Las fusiones aprendidas, sus conteos, la
  secuencia final y los tokens codificados son iguales a los secuenciales con cualquier pool (los tests comparan con
  `==`). `apps/train_tokenizer` y `bench/bench_tokenizer` aceptan `--threads`.
- **Alternativas:** una versión del entrenamiento con otra regla de desempate o de solapamiento que fuera más fácil
  de repartir (daría un vocabulario distinto: no se podría comparar con CPU-seq ni con la GPU).
- **Por qué:** el enunciado compara CPU-seq, CPU-mt y GPU sobre el mismo trabajo; si las fusiones difieren, el
  modelo entrenado sobre ellas difiere. D10 y D11 ya fijaron reglas que no dependen del orden en que se recorre el
  texto, y eso es lo que permite repartirlo.
- **Verificado con:** `tests/test_bpe_tokenizer_mt.cpp`: todas las secuencias binarias de hasta 10 tokens y las ternarias
  de hasta 6, con 4 pares distintos, con 2 a 16 hilos y franjas de 1 token (cada posición posible del borde,
  cada largo y paridad de las corridas de "aaaa"); textos con corridas de hasta 70.000 tokens; el entrenamiento con
  textos de juguete y con corridas largas; y el corpus real: 96 fusiones de la Biblia entera con 2, 5 y 16 hilos, 768
  fusiones de los primeros 400.000 bytes con 3 y 16, y la codificación del corpus entero con las fusiones de
  `data/tokenizer/merges.txt` con 2, 7 y 16 hilos.

### D32. Conteo de pares: una tabla privada por franja y una suma en paralelo por rangos de bins (2026-12-17)
- **Decisión:** cada franja cuenta sus posiciones en su propia tabla de `vocab^2` contadores (sin ningún acceso
  compartido: ni mutex ni atómicos) y después las tablas se suman a la tabla del resultado repartiendo los bins en
  rangos entre los hilos: cada hilo suma el mismo rango de todas las tablas privadas. Las tablas privadas están en un
  `PairCountWorkspace` que se crea una vez por entrenamiento (con 16 franjas son 64 MB) y cada franja pone la suya en
  cero antes de contar.
- **Alternativas:** una tabla compartida de atómicos (ejemplo 61, variante b); tablas privadas sumadas por un solo hilo
  (variante c tal cual está en el ejemplo); tablas privadas con la suma en paralelo que además busca el mejor par de
  su rango en la misma pasada ("fusionada").
- **Por qué:** el ejemplo 61 mide 750 ms con mutex, 1200 ms con atómicos y 3 ms con tablas privadas, pero con 32
  bins; acá hay un millón de bins y 4 millones de posiciones, así que el costo de sumar cambia la respuesta. E4 midió
  cuatro diseños: los atómicos son de 3,6 a 5,4 veces más lentos que el secuencial en el estado inicial (de 17,5 a 26 ms contra 4,8)
  porque muchas posiciones caen en los mismos pocos bins y todos los hilos se pelean por esas líneas de caché; las tablas
  privadas con suma en un solo hilo empeoran al subir los hilos (7,3 ms con 16, contra 4,8 secuencial) porque ese hilo
  recorre 16 tablas de 4 MB; la suma en paralelo por rangos es la que más baja (2,1 ms con 4 hilos, 2,3 veces más
  rápido); la fusionada gana hasta 25 % más (0,95 contra 1,26 ms con 4 hilos en el estado de 700 fusiones).
- **Por qué no la fusionada:** deja de ser reemplazar una función por otra. Con las tres operaciones separadas, el
  kernel de la GPU de cada una se compara contra la suya, y la diferencia es de décimas de milisegundo por ronda.
- **Verificado con:** los tests de D31 y `bench/bench_pair_counting.cpp` (comprueba que los cuatro diseños eligen el
  mismo par y se detiene si no).

### D33. Mejor par: un parcial por franja de bins y una combinación con `pair_beats` (2026-12-17)
- **Decisión:** la tabla se parte en franjas de bins; cada franja devuelve su mejor par con el recorrido de
  `find_best_pair_sequential` y la combinación final recorre esos parciales (como máximo uno por hilo) con la misma
  comparación `pair_beats` de D10 (mayor conteo, y a igual conteo el menor par).
- **Por qué:** `pair_beats` es un orden total, así que la operación es asociativa y conmutativa y el resultado no
  depende de cómo se parte la tabla ni de quién termina primero (el ejemplo 56: sólo así se puede reducir por
  trozos). La identidad es el par (0, 0) con conteo 0, que también es lo que da la secuencial con una tabla en cero.
- **Verificado con:** 200 tablas al azar de 1 a 12 de vocabulario con sólo 4 valores distintos (muchos empates) con
  1, 2, 3, 5 y 16 hilos, una tabla en cero, y un empate entre dos franjas distintas donde gana el par menor.

### D34. Fusión en paralelo: contar, sumar y escribir (tres fases), y qué hace cada franja con su primer token (2026-12-17)
- **Decisión:** `merge_pair_parallel` sigue las tres fases del escaneo del ejemplo 54: cada franja cuenta cuántos tokens
  va a escribir, un escaneo exclusivo de esos conteos (de un número por franja, secuencial) da dónde escribe cada una,
  y cada franja escribe en su lugar. Antes hay una fase 0 secuencial que decide, para cada franja, si su primer token ya
  lo usó un par que empezó en la franja anterior. Esa parte no está en el curso: la fusión es sin solapamiento (D11).
  - Si `izquierda != derecha`, un par que empieza en `s - 1` no puede ser a la vez la segunda mitad de otro (eso
    pediría `entrada[s - 1] == derecha`), así que el token `s` está usado exactamente si
    `entrada[s-1] == izquierda` y `entrada[s] == derecha`.
  - Si `izquierda == derecha` (una corrida del mismo token), la secuencial toma los pares en los desplazamientos 0, 2,
    4, ... desde el inicio de la corrida. El token `s` está usado si la corrida que termina en `s - 1` tiene largo
    impar `m` (entonces `s - 1` es un desplazamiento par, un inicio de par) y `entrada[s]` sigue la corrida. El largo se
    cuenta hacia atrás dentro de la franja anterior; si la franja entera es ese token, el largo sigue del límite
    anterior (se arrastra), así que el costo total es lineal aunque una corrida cruce muchas franjas.
  La franja que recibe `saltar_primero` empieza una posición más adelante, y una franja que termina con un par que
  empezó en su última posición lee un token más allá de su final (la entrada es compartida y sólo se lee).
- **Alternativas:** simular cada franja con las dos suposiciones (usado o no) y elegir después (el doble de trabajo en
  la fase 1); cortar las franjas sólo donde no hay corridas (no se puede garantizar); un escaneo paralelo de la fase 2
  (son como máximo 16 números).
- **Por qué:** una fusión recorre 4 millones de tokens en unos 0,8 ms, así que cada decisión extra por token costaría
  más que la fase 0, que sólo mira los bordes.
- **Verificado con:** los tests de D31, y con mutaciones: cambiar la paridad (`% 2 == 1` por `% 2 == 0`) hizo fallar los
  tests; quitar el arrastre del largo (`runLength = trailing`) hizo fallar 4 tests.

### D35. Codificar en paralelo: cada pasada en paralelo, no el texto en trozos (2026-12-17)
- **Decisión:** `encode` con pool aplica las 768 fusiones en orden y cada una con `merge_pair_parallel`.
- **Alternativa:** partir el texto en trozos, codificar cada uno por completo con un hilo y pegarlos.
- **Por qué no:** daría otros tokens. Un par que cruza el borde entre dos trozos no se fusionaría, y una corrida que
  cruza el borde se partiría en dos corridas con otra paridad. Con la fusión en paralelo de D34 el resultado es el de
  una sola secuencia por construcción.
- **Costo:** 768 pasadas, cada una con dos sincronizaciones (las fases 1 y 3 de D34; las fases 0 y 2 son secuenciales); la ganancia es limitada (E6: 630 ms secuencial, 370 ms
  con 4 hilos).

### D36. Una franja del tokenizador tiene al menos 262144 tokens (2026-12-17)
- **Decisión:** `MIN_STRIP_TOKENS = 1 << 18` para el conteo y la fusión (`min_strip_tokens` es un parámetro, con ese valor
  por defecto, y los tests pasan 1 o unos miles para forzar los bordes en textos chicos).
- **Alternativas:** 16384 (la primera versión), 65536, 131072, 524288 (E6).
- **Por qué:** con pocos hilos da casi igual, pero con 8 y 16 las franjas pequeñas empeoran el entrenamiento (3,54 s con
  16 hilos y franjas de 16384, contra 1,97 s con 262144) porque 16 tablas privadas de 4 MB cuestan más que el
  conteo que reparten. 262144 mantiene la codificación (370 a 380 ms con 4, 8 y 16 hilos) y el entrenamiento
  (1,66 s con 4, 1,94 s con 8, 1,97 s con 16). Con 524288 el entrenamiento mejora algo más pero la codificación se
  ve afectada (510 ms), porque quedan 2 a 3 franjas en las pasadas tardías, cuando ya hay 1,3 millones de tokens.

### D37. `run_all_tests.sh --tsan`: cada programa de pruebas bajo ThreadSanitizer, sin ASLR (2026-12-17)
- **Decisión:** `./run_all_tests.sh --tsan` hace la corrida normal y después configura `build-tsan/` con
  `-DENABLE_TSAN=ON`, compila y ejecuta cada `build-tsan/test_*` envuelto en `setarch <arquitectura> -R` (si existe),
  con `TSAN_OPTIONS="halt_on_error=1 exitcode=66"`. No usa `ctest -j`: los programas con muchos hilos se frenarían
  entre sí bajo TSan, y el lanzador tiene que envolver cada binario. La prueba de shell de las apps (`apps_error_paths`)
  no corre ahí: usa los ejecutables de la compilación normal.
- **Alternativas:** `ctest` con un lanzador; apagar ASLR para toda la sesión (`sysctl`), que pide permisos de root y
  cambia la máquina entera.
- **Por qué:** sin `setarch -R` el núcleo de WSL2 reparte la memoria de modo que TSan muere al empezar (P16).
- **`TINYLLM_TSAN_SKIP=regex`:** deja fuera de la corrida TSan los programas cuyo nombre coincide (por ejemplo `gpu`, las pruebas de
  CUDA emuladas, que lanzan miles de hilos y tardan muchísimo bajo TSan).
- **Verificado con:** una copia del script que usa `build-mt-tsan/` en vez de `build/` y `build-tsan/` (esos los usa otra línea de
  trabajo a la vez), con `TINYLLM_TSAN_SKIP="gpu|test_cpu_engine|tokenizer_mt"`: compiló, corrió los demás programas y terminó con
  "no data race reported". Los dos programas que se omitieron en esa corrida (los más lentos: unos 3 y 8 minutos bajo TSan) se corrieron
  por separado con el mismo lanzador: 20 y 17 pruebas, cero avisos. `test_thread_pool` y `test_cpu_ops_mt` se repitieron 5 veces cada uno.

### D40. Un `Sampler` por petición y un lote que sólo reparte filas (2026-12-17)
- **Decisión:** cada petición del servidor tiene su propio `Sampler` (generador `mt19937`, parámetros y semilla).
  `sample_requests(samplers, logits, n, vocab, tokens)` toma una fila de logits por petición y la muestrea con el
  `Sampler` de esa fila; `GpuSampler::sampleRequests` hace lo mismo en la GPU. Una fila greedy no consume ningún
  número aleatorio. El resultado de una petición depende sólo de su sampler y de su fila, no de qué otras
  peticiones comparten el lote ni de en qué posición va: está probado con la misma petición sola, primera de
  tres y última de dos, en CPU y en GPU, con 30 y 12 pasos seguidos. `Sampler` ganó tres cosas públicas:
  `isGreedy()`, `nextUniform()` (el número que `sample` gasta) y `sampleWithUniform(logits, vocab, u)` (el
  mismo cálculo con el número dado, sin tocar el generador); `sample` es `nextUniform()` más
  `sampleWithUniform`. Un lote rechazado (sampler nulo, vocabulario fuera de rango) no adelanta ningún generador.
- **Alternativas:** un solo generador compartido por el lote (el resultado de una petición dependería de las
  otras y del orden, y dos peticiones con la misma semilla por defecto 0 repetirían el mismo texto); una semilla
  derivada del índice de fila (cambia el resultado según la posición en el lote); un generador en la GPU con un
  estado por fila (Philox o xorshift: no hay equivalente en el curso y habría que reproducirlo en la CPU para
  poder comparar).
- **Por qué:** el servidor mezcla peticiones que entran y salen del lote en cada paso; si el token de una
  petición cambiara por quién la acompaña, no se podría reproducir una conversación ni probar el servidor.
- **Afecta a:** `src/sampling/sampler.{h,cpp}` (cierra el primer punto de "Pendientes de diseño"), el servidor
  (usará un `Sampler` por conexión) y `bench_sampling`, que mide con un sampler por fila.

### D41. Muestreo en la GPU: un bloque por fila, un kernel por paso y uno fusionado (2026-12-17)
- **Decisión:** `src/sampling/gpu_sampling.{h,cu}`. Un bloque de 256 hilos por fila de logits `[rows, vocab]`
  (D48). Hay un kernel por paso, cada uno con su versión CPU y su test: `argmax_kernel` (greedy),
  `softmax_kernel` (temperatura y softmax), `sort_kernel` (orden de mayor a menor con empates por id menor),
  `top_k_select_kernel` (los k mejores), `scan_kernel` (suma acumulada), `top_p_count_kernel` (cuántos puestos
  deja el top-p) y `draw_kernel` (el sorteo); y uno fusionado, `sample_kernel`, que encadena todo en memoria
  compartida y es el que usa `GpuSampler`. Cada kernel es una plantilla sobre `GpuImpl` (`Naive` u `Optimized`,
  D45) y tiene una función de lanzamiento `gpu_<paso>_rows` que espera al kernel y lanza `std::runtime_error` si
  falla. Convención de nombres: `<paso>_kernel<GpuImpl>` para los kernels, `gpu_<paso>_rows` para los
  lanzadores, funciones `__device__` en snake_case como en el curso (`block_max`, `warp_sum`, `inclusive_scan`),
  clase `GpuSampler`. La cabecera `gpu_sampling.h` tiene la tabla de "qué archivo del curso imita cada kernel".
  Los pasos y su orden son los de `Sampler` (D21): temperatura, softmax, orden, corte top-k, renormalizar, corte
  top-p, sorteo.
- **Por qué un bloque por fila:** una fila de 1024 logits son 4 KB y sus probabilidades más los ids son 8 KB, caben
  en memoria compartida; con un bloque por fila las reducciones (máximo y suma), el scan y el orden no
  necesitan otro bloque ni sincronización global, y el kernel fusionado lee los logits una vez y escribe un
  token. Un lote de 64 filas son 64 bloques independientes. El costo es que un lote de 1 usa un solo SM de la
  GPU: no hay nada que ganar ahí, y el cruce con la CPU (E12) lo muestra.
- **Por qué fusionado y también por pasos:** la versión fusionada evita escribir y leer las probabilidades en
  memoria global entre pasos (cada paso suelto cuesta 4 a 6 µs de kernel aun para una fila, E11, del orden del costo
  fijo de un lanzamiento: un kernel por paso lo multiplicaría por seis); los kernels por pasos existen porque la asignación pide que cada kernel
  tenga su versión CPU y su test, y porque permiten medir cada paso (E11).
- **Dos atajos del fusionado, con su razón:** (1) el recorte top-k no pone ceros: sólo los primeros
  `m = min(top_k, vocab)` puestos pueden salir, así que renormalizar, acumular y sortear sobre `m` puestos
  equivale al pase de la CPU sobre la fila con ceros (los ceros no suman, repiten el último valor del scan y no
  tienen peso); (2) la segunda suma acumulada de la CPU (la de después del top-p) no se calcula: hasta el corte
  es igual a la primera y después es constante, así que el sorteo recorre sólo los puestos que quedan.
- **Alternativas:** un bloque por varias filas (con vocabulario 1024 no hay trabajo para repartir y se pierde la
  memoria compartida por fila); varios bloques por fila (obliga a sincronizar entre bloques para ordenar 1024
  valores, que no lo justifican); CUB o Thrust (prohibidos por el enunciado, sección 5).
- **Afecta a:** CMake (el `.cu` y `tests/test_gpu_sampling.cu` entran solos; el build sin CUDA los compila como
  C++ con `cuda_compat.h`) y al servidor, que llamará a `GpuSampler`.

### D42. Los tokens se ordenan por el logit dividido por la temperatura, no por la probabilidad (2026-12-17)
- **Decisión:** `Sampler` y la GPU ordenan por el logit ya dividido por la temperatura (empates por id menor) y
  después toman las probabilidades en ese orden. Antes (D22) se ordenaba por la probabilidad en float. Cambia
  `Sampler::sampleWithUniform` (un vector más, `scaled_`) y `sort_by_probability_sequential` se reutiliza sin
  cambios (ordena cualquier arreglo de floats). En la GPU los kernels `sort_kernel`, `top_k_select_kernel` y el
  fusionado ordenan esa clave; el fusionado guarda la clave, ordena y recién entonces calcula
  `exp(clave - máximo) / suma` para los `m` puestos que pueden salir.
- **Por qué:** (1) corrige un error real: con logits `{-1e-9, 0}` las dos probabilidades son exactamente 0,5f
  (`exp(-1e-9)` redondea a 1), el desempate por id ponía primero al token 0 y `top_k = 1` daba el token 0
  aunque el logit mayor es el del token 1, contra lo que dice D24 ("top_k = 1 es greedy a cualquier
  temperatura"); P26 tiene el síntoma y el test. (2) Hace que el orden sea idéntico en CPU y GPU: dividir por la
  temperatura es una operación IEEE exacta en las dos, mientras que `exp` y las sumas difieren en los últimos
  bits, y un orden por probabilidad podía intercambiar dos puestos casi empatados.
- **Cuándo da lo mismo que D22:** siempre que logits distintos den probabilidades distintas, y con logits
  iguales (que dan probabilidades iguales) el empate se resuelve igual, por id menor.
- **Alternativas:** ordenar por la probabilidad y compararla con una tolerancia (un orden con tolerancia no es un
  orden total, el merge sort y la red bitónica dejarían de coincidir); mantener D22 y aceptar que `top_k = 1`
  no sea greedy en esos casos (rompe una regla documentada).
- **Afecta a:** D22 (queda reemplazada en lo que se ordena; el algoritmo, la estabilidad y el desempate por id no
  cambian), `tests/test_sampling.cpp` (un test nuevo) y a todo lo que compare tokens entre CPU y GPU.

### D43. El número aleatorio lo genera la CPU por petición y la GPU sólo lo recibe; qué significa "mismo token" (2026-12-17)
- **Decisión:** el kernel recibe un `u` en [0, 1) por fila, calculado en la CPU con el generador de esa petición
  (`Sampler::nextUniform`, que usa `uniform_from_random_bits` de D23). La GPU no tiene generador. Una fila greedy
  no recibe ni gasta ningún número. Con los mismos logits, parámetros y `u`, la GPU elige el token de la CPU salvo
  cuando una suma en otro orden mueve un valor acumulado por un error de redondeo al otro lado de `u * total`
  (o de `top_p`); el test acepta una diferencia sólo si ese error, acotado por la tolerancia declarada (D44),
  la explica, y mide cuántas hay (E10).
- **Por qué `u` en la CPU:** es lo único que hace posible comparar token contra token: los dos lados usan el mismo
  número y la misma secuencia del mismo generador, así que una petición da lo mismo en la CPU y en la GPU y el
  estado de su generador queda igual después (probado: el siguiente número es el mismo). Un generador en la GPU
  daría otra secuencia y sólo se podría comparar por frecuencias (D23 ya lo dice para PyTorch).
- **El orden de las sumas:** la CPU suma en secuencia y la GPU en árbol, por warps y por bloques de 4 o 16
  elementos por hilo, así que dos sumas de 4096 términos pueden diferir en 2e-6 (medido) aunque los términos sean
  los mismos. Eso no se puede evitar sin sumar en el mismo orden que la CPU, que serializaría el kernel. Lo que
  se hace es acotarlo y demostrar que explica las diferencias: cuando hay un token distinto, el test recalcula la
  CPU, lista los cortes top-p que la tolerancia permite y comprueba que todos los límites acumulados entre la
  posición de la CPU y la de la GPU están a menos de la tolerancia del punto del sorteo.
- **Casos exactos:** logits iguales dan probabilidades que son potencias de dos (`1/1024`) y sumas que son exactas en
  cualquier orden, así que hay tests con `u` justo en un límite (`k / 1024`, el float anterior, el posterior)
  y con `top_p` justo en `0,5` y en el float siguiente: ahí CPU y GPU deben coincidir siempre.
- **Alternativas:** un generador Philox en la GPU (D23); sumar la GPU en el orden de la CPU (un hilo por fila);
  comparar sólo por frecuencias (no detecta un error de un puesto).

### D44. Tolerancias declaradas para los kernels (2026-12-17)
- **Decisión:** probabilidades (softmax): `|gpu - cpu| <= 1e-6` absoluto; suma acumulada: `|gpu - cpu| <= 1e-5 *
  total`; tokens, orden, cuentas de top-p y posiciones del sorteo: exactos. Entran en `tests/test_gpu_sampling.cu`
  con la cuenta en un comentario.
- **Por qué esos números:** una probabilidad vale a lo sumo 1. `expf` de CUDA difiere del de la CPU en hasta 2 ulp
  (2,4e-7 relativo), la suma de 4096 términos en otro orden en unos pocos ulp y la división agrega un
  redondeo: la diferencia máxima medida fue 1,3e-7 (hasta 4096 logits normales, temperatura 0,5 a 2,5), diez veces
  menos que 1e-6. Un valor acumulado redondea con 6e-8 relativo en cada suma: dos órdenes de 4096 términos
  positivos difieren como mucho 4096 * 6e-8 = 2,4e-4 en el peor caso y alrededor de raíz(4096) * 6e-8 = 4e-6 en
  promedio; se midió 1,8e-6 como máximo. 1e-5 deja un margen de 5 veces sobre lo medido y detecta un offset
  de scan mal sumado siempre que el tramo afectado pese más de 1e-5 (el de un hilo en las primeras posiciones, que
  tienen probabilidades de 1e-3 o más, lo hace).
- **Alternativas:** una tolerancia relativa por elemento (una probabilidad de 1e-8 pasaría con error 100%: lo que
  importa es el efecto sobre la suma acumulada y el sorteo); una tolerancia pegada a lo medido (1e-7, falla con
  otro orden de sumas sin que haya error).

### D45. Dos versiones de cada kernel: la ingenua y la optimizada (2026-12-17)
- **Decisión:** `Naive` hace lo que el curso enseña primero y `Optimized` reemplaza la parte lenta; ambas se
  conservan y se prueban con los mismos tests.
  - Reducción de máximo y suma en el bloque: Naive es el árbol en memoria compartida de
    `ec2/08_reduction/04_shared_memory_kernel.cu` (8 pasos con `__syncthreads` para 256 hilos); Optimized es una
    mariposa con `__shfl_xor_sync` dentro de cada warp (`05/06_warp_*`) y 8 parciales combinados en el mismo
    orden por todos los hilos (el máximo y la suma quedan en todos los hilos, sin difundir).
  - Argmax: igual, con pares (valor, índice) y el desempate por índice menor; cada hilo toma antes el mejor de
    sus elementos (`11_coarsened_max_kernel.cu`), así que sirve para cualquier vocabulario.
  - Scan: el scan "coarsened" de `ec2/09_scan/05_coarsened_scan.cu` (cada hilo acumula su tramo contiguo, se
    acumulan los totales de los tramos y se suma el total de la izquierda); la fase 2 es Kogge-Stone en memoria
    compartida en Naive y Kogge-Stone con `__shfl_up_sync` dentro de cada warp en Optimized.
  - Orden: Naive es un orden por enumeración (cada elemento cuenta cuántos van antes que él, O(V^2) trabajo, sin
    mover datos hasta conocer todos los puestos); Optimized es una red bitónica en memoria compartida
    (`log2(n) * (log2(n) + 1) / 2` etapas de comparaciones independientes, 55 para 1024), con las `n / 2` parejas
    de cada etapa repartidas entre todos los hilos. El criterio (clave descendente, id ascendente) es un orden
    total, así que las dos dan el resultado del merge sort estable de la CPU (D22).
  - Sorteo: Naive recorre con un hilo como `draw_from_cumulative_sequential`; Optimized prueba todas las posiciones
    a la vez (una sola cumple "cruza el punto aquí y no antes").
  - Top-k chico: selección (D46), sólo en Optimized.
- **Técnicas que el curso no trae:** el orden por enumeración y la red bitónica. El curso sólo nombra la red
  bitónica en `ec2/12_sorting/README.md` (sección 10) sin código, y su merge sort (`05_merge_sort.cu`) es para
  arreglos grandes en varios bloques con `co_rank`, mucho más complejo de lo que necesita una fila de 1024 en un
  bloque. Se agregaron porque con un vocabulario de 1024 el orden es lo que más cuesta (E11) y porque son
  comparaciones que no dependen de los datos, sin divergencia.
- **Alternativas:** el merge sort de `05_merge_sort.cu` en memoria compartida (necesita un segundo buffer de la
  misma fila y `co_rank`; la red bitónica trabaja en el lugar); radix sort (`12_sorting/01..04`: ordena
  enteros y los floats necesitan una transformación de bits, y 32 bits son 8 pasadas de 4 bits con un scan cada
  una); reducciones sólo con atómicos (`08_multi_block_atomic.cu`: no hace falta con un bloque por fila).
- **Medido:** E11.

### D46. Para un top-k de hasta 32 se seleccionan los k mejores en vez de ordenar la fila (2026-12-17)
- **Decisión:** en la versión Optimized, si `0 < top_k < vocab` y `top_k <= GPU_TOPK_SELECT_MAX` (32), el kernel
  fusionado no ordena la fila: hace `k` rondas del argmax del bloque, cada una toma el mejor de los que quedan
  (el id menor si hay empate) y lo marca con NaN, que `is_better` nunca prefiere (así un `-inf` real sigue
  siendo seleccionable). Los `k` elegidos salen ya ordenados como saldrían del orden completo, y el resto del
  pipeline (renormalizar, scan, top-p, sorteo) trabaja sobre esos `k`. Naive siempre ordena.
- **Por qué 32:** el costo de la selección crece con `k` (cada ronda es una reducción del bloque más dos
  barreras) y el de la red bitónica no depende de `k`. Medido con vocabulario 1024 (kernel, ms, lote 1 y lote 64):
  `k = 1`: 0,0061 y 0,0102; 8: 0,0082 y 0,0174; 16: 0,0113 y 0,0246; 24: 0,0143 y 0,0317; 32: 0,0171 y 0,0389;
  con orden completo (k = 33): 0,0225 y 0,0521. Cada ronda cuesta unos 0,0003 ms, así que la selección deja de
  ganar cerca de `k = 48`; 32 es una potencia de dos por debajo de ese cruce, con margen, y es el tamaño de los
  arreglos compartidos de los elegidos (`SELECT_MAX`), que son memoria por bloque.
- **Alternativas:** un umbral de 16 (primera versión: el cruce se midió después y deja ganancia sin usar entre 17 y
  32); un umbral de 48 (empate con el orden completo, sin margen); ordenar siempre (la red bitónica 0,0225 ms contra 0,0061 ms
  para `k = 1`, un factor 3,7).
- **Respuesta a la pregunta de la sección 4 (la forma más barata de top-k/top-p):** el top-k con k chico se
  resuelve con k reducciones de máximo, O(k * V), y no hace falta ordenar; el top-p no sabe de antemano cuántos
  tokens necesita (depende de las probabilidades), así que necesita el orden completo y un scan: la red bitónica
  de 1024 elementos son 55 etapas y 0,02 ms de kernel. En la GPU vale la pena hacer todo el muestreo cuando
  los logits ya están allí (copiar `batch * 1024 * 4` bytes de ida y vuelta cuesta más que el kernel, E14); si los
  logits están en la CPU, la GPU gana con lote de 4 a 16 según el vocabulario (E12).

### D47. Vocabulario máximo 4096 en el muestreo con memoria compartida; el greedy acepta cualquiera (2026-12-17)
- **Decisión:** `GPU_SAMPLING_MAX_VOCAB = 4096`. Una fila ocupa `4096 * (4 + 4)` bytes = 32 KB de los 48 KB de memoria
  compartida estática por bloque (las probabilidades o claves en float y los ids en int), más unos cientos de
  bytes de parciales de reducción. `GpuSampler` lanza `std::invalid_argument` si algún `vocab` no greedy lo supera;
  si todas las filas son greedy acepta cualquier vocabulario, porque el argmax no usa memoria compartida (E14
  lo mide con 16384 y 65536). El tamaño de los arreglos es el máximo, no el vocabulario de cada lanzamiento
  (la ocupación es la misma para 16 que para 4096: unos 3 bloques por SM con los 100 KB de un SM de la RTX 4050).
- **Por qué:** el modelo del proyecto tiene vocabulario 1024, así que 4096 deja 4 veces de margen para el
  barrido del cruce sin cambiar el diseño. Ordenar más de 4096 valores obliga a sacar la red bitónica de la
  memoria compartida de un bloque (varios bloques o memoria global) o a usar un radix sort por varios bloques, y
  no hay modelo que lo pida.
- **Limitaciones declaradas:** memoria compartida dinámica del tamaño exacto de la fila daría más bloques por SM
  para vocabularios chicos; `launch` de `cuda_compat.h` no tiene el tercer parámetro del lanzamiento y ampliar ese
  archivo compartido queda fuera de este trabajo. Los logits NaN no se validan (D24): con NaN el orden por
  enumeración puede repetir puestos.

### D48. Bloque de 256 hilos en la GPU y de 64 en la emulación sin CUDA (2026-12-17)
- **Decisión:** `GPU_SAMPLING_BLOCK_THREADS` es 256 con nvcc y 64 cuando el `.cu` se compila como C++.
- **Por qué 256 (razonado, no se midió contra otros tamaños):** una fila de 1024 son 4 elementos por hilo y 8 warps; divide a 4096 (16 por hilo en los
  registros del orden por enumeración); la RTX 4050 admite 1536 hilos por SM, es decir 6 bloques de 256, y la
  memoria compartida (32 KB) limita a 3, así que 256 ya no es lo que limita la ocupación. Con 128 cada hilo
  haría el doble de trabajo en las etapas de la red bitónica; 512 igualaría las 512 parejas de una fila de 1024
  pero deja hilos sin trabajo con vocabularios menores y baja a 3 los bloques por SM por cantidad de hilos
  (1536 / 512), igual que la memoria compartida.
- **Por qué 64 en la emulación:** `cuda_compat.h` crea un hilo del sistema por hilo del bloque y cada barrera
  gira cediendo la CPU: con 256 hilos el test tardó más de 9 minutos (P25). Con 64 (dos warps) siguen
  ejercitados los caminos de varios warps (parciales por warp, offsets del scan) y el test corre en segundos.
  Los tests usan además menos tamaños y filas sin GPU (`REAL_GPU` en el test).

### D49. Cómo se mide el muestreo y qué filas escribe el benchmark (2026-12-17)
- **Decisión:** `bench_sampling --device cpu|cpu-mt|gpu` con el método de D25 (mediana de 10 corridas tras 3 de
  calentamiento, mínimo y máximo) y el CSV de D26. Sin argumentos hace lo de antes (CPU secuencial, top-p 0,9,
  vocabulario 1024, lote 1 y 64) y las filas son las mismas (`S5`, `top-p 0.9, vocab 1024, batch 64`, modo
  `cpu-seq`), así que `scripts/bench_ours.sh` no cambia. Opciones nuevas: `--vocabs` y `--batches` (listas),
  `--sampling topp|greedy|steps`, `--top-k`, `--impl naive|optimized`, `--threads`. Cada petición del lote tiene su
  propio `Sampler` (D40), también en el CPU.
  - `cpu-seq` / `cpu-mt-<n>`: `sample_requests` secuencial o repartido con `parallelFor` (cada franja tiene sus
    propios samplers, no comparte nada).
  - GPU, dos filas por caso: `gpu-opt-kernel` / `gpu-naive-kernel`, sólo el kernel con eventos de CUDA (se suben los
    datos una vez y se lanza el kernel en cada corrida); y `gpu-opt-e2e` / `gpu-naive-e2e`, de punta a punta con
    `steady_clock`: generar los `u` con los generadores de las peticiones, validar, copiar logits y la
    configuración por fila (una sola copia de 16 bytes por fila, E14) al dispositivo, el kernel, la espera y la
    copia de los tokens. Los logits están en memoria paginable del host (no `cudaMallocHost`).
  - `--sampling steps`: cada kernel por paso, ingenuo y optimizado, escenario `S5-steps`, casos
    `<paso>, vocab V, batch B`. `--sampling greedy`: escenario `S5-greedy`.
  - Claves de `--case-runs` y de la sonda: `sampling:<lote>` para el caso por defecto,
    `sampling:<tipo>:<vocab>:<lote>` en los demás, y `:kernel` para la medición del kernel.
- **Por qué los eventos sólo alrededor del kernel:** una primera versión esperaba al kernel antes de registrar el
  evento final y medía la latencia de la espera como si fuera kernel (P29).
- **Por qué el benchmark rechaza `--device gpu` sin `-DUSE_CUDA=ON`:** sin CUDA los kernels corren emulados con hilos y
  los tiempos no significan nada; mejor un error que una fila falsa en el CSV.
- **Mediciones:** las de E11 a E14 son preliminares (el equipo no estaba ocioso); las finales se hacen con la
  máquina quieta.

## Problemas

### P1. CMake no compila un `.cu` como C++ aunque se le fuerce el lenguaje (2026-12-14)
- **Síntoma:** `linker input file unused because linking not done` y `cannot find ...cu.o` en el build sin
  CUDA.
- **Causa:** `LANGUAGE CXX` no basta: gcc decide el lenguaje por la extensión y trató el `.cu` como
  entrada del enlazador.
- **Corrección:** agregar `-x c++` como opción de compilación de cada `.cu` cuando no hay CUDA.
- **Verificación:** el test `test_cuda_compat_smoke` compila y pasa en los dos modos (emulación en CPU y
  RTX 4050).

### P2. El modelo entrenado con 3000 pasos memoriza el corpus (2026-12-15)
- **Síntoma:** en `losses.csv` la pérdida de validación baja hasta 3,68 en el paso 1000 y luego sube hasta
  4,75 en el paso 3000, mientras la de entrenamiento baja hasta 1,27.
- **Cómo se encontró:** leyendo la curva de pérdida al terminar el primer entrenamiento.
- **Causa:** 3000 pasos de 32 × 256 tokens son unas 21 pasadas por 1,15 M de tokens: el modelo de 5 M de
  parámetros alcanza a memorizar el texto de entrenamiento.
- **Corrección:** barrido de pasos (experimento E1) y entrenamiento final con 1500 (D19).
- **Verificación:** la pérdida de validación final baja de 4,75 a 3,65; el motor C++ sigue coincidiendo con
  PyTorch con los pesos nuevos (error máximo 1,5e-5, 50 tokens greedy idénticos).

### P3. `reference.txt` desactualizado al reemplazar un modelo exportado (2026-12-15)
- **Síntoma:** al reemplazar `export/trained/` el test del modelo entrenado no encontraba `reference.txt`,
  el archivo de texto que leen los tests de C++.
- **Causa:** `export.py` escribe `reference.json`; la conversión a texto era un paso manual aparte.
- **Corrección:** `train_model.sh` y `export_scaling.sh` llaman a `scripts/reference_to_text.py` después de
  cada exportación. El test además detecta si `reference.txt` es más viejo que `reference.json` y lo dice.

### P4. `torch.compile` no funciona: falta `Python.h` (2026-12-15)
- **Síntoma:** al medir PyTorch, cada intento de `torch.compile` imprime
  `cuda_utils.c:7:10: fatal error: Python.h: No such file or directory`, y la columna Torch-compiled del
  marcador quedaría vacía.
- **Causa:** Triton, el generador de código de `torch.compile`, compila un archivo C que incluye `Python.h`,
  que viene en el paquete `python3.12-dev`; no estaba instalado y no había permisos de administrador.
- **Corrección:** `scripts/fetch_python_headers.sh` descarga los paquetes de la misma versión con
  `apt-get download` y los descomprime en una carpeta del usuario; `scripts/bench_torch.sh` los pasa al
  compilador con `CPATH`.
- **Verificación:** una función compilada da el mismo resultado que la original en CUDA y en CPU; la
  medición de PyTorch se repitió completa con `torch.compile` funcionando.

### P5. Reusar una KV cache arrastraba la historia de la convolución de otra petición (2026-12-15)
- **Síntoma:** un prefill sobre una caché reusada (con `length = 0` puesto a mano) daba logits distintos a los de
  una caché nueva: la revisión midió una diferencia de 3,7 en un logit.
- **Cómo se encontró:** revisión de código del motor, que probó reusar una caché entre dos prompts.
- **Causa:** `prefill` sólo comprobaba `cache.length == 0`, pero `runLayers` lee `convHistory` tal como está, y
  esa historia (las últimas `conv_width - 1` filas normalizadas) quedaba de la petición anterior. K y V no
  molestan porque la atención sólo lee posiciones menores que `length`.
- **Corrección:** `KvCache::reset()` (longitud 0 e historia en ceros) y `prefill` pone a cero la historia por su
  cuenta, porque empieza una secuencia nueva. Además `runLayers` lanza un error si `length + numTokens`
  supera la capacidad (protección barata: el decode por lotes será un llamador nuevo).
- **Verificación:** dos tests nuevos en `tests/test_cpu_engine.cpp`: prefill A, `reset()`, prefill B es
  exactamente igual (`==`) a prefill B con una caché nueva, y lo mismo poniendo `length = 0` a mano. El segundo
  falló antes de la corrección (rojo) y pasa después.

### P6. `CpuEngine` guarda una referencia: un temporal quedaba colgando (2026-12-15)
- **Síntoma:** `CpuEngine engine(loadWeights(path));` compilaba y usaba memoria ya liberada.
- **Causa:** el motor guarda `const ModelWeights&` y una referencia constante acepta un temporal.
- **Corrección:** constructores borrados para `ModelWeights&&` y `const ModelWeights&&`: el error sale al compilar.
- **Verificación:** los tests y las apps compilan sin cambios (todos pasan una variable); un temporal ya no compila.

### P7. Configuraciones que desbordan los índices `int` o los identificadores de 16 bits (2026-12-15)
- **Síntoma:** un `weights.bin` con `vocab_size` mayor que 65.536 o con `d_model` muy grande se aceptaba, y los
  identificadores de token (`uint16_t`) o los índices de `cpu_ops.cpp` (`int`) se desbordaban en silencio.
- **Causa:** `validateConfig` sólo limitaba cada dimensión a 100.000, no los productos que el código calcula.
- **Corrección:** `validateConfig` rechaza `vocab_size > 65536` y cualquiera de `4 · d_model²`,
  `vocab_size · d_model` y `4 · context · d_model` (contiene `n_heads · context · head_dim`, y es el
  desplazamiento máximo de la capa oculta de un prefill completo) mayor que `INT_MAX`.
- **Verificación:** dos tests nuevos en `tests/test_weights.cpp` (vocabulario de 65.536 pasa y de 65.537 falla;
  tres configuraciones que desbordan fallan con "too large"; un modelo de 4096 × 1024 sigue siendo válido).

### P8. La línea base de CPU era más lenta de lo necesario en la atención (2026-12-15)
- **Síntoma:** la revisión midió que el decode bajaba de 1,89 a 1,57 ms y el prefill de 512 tokens de 887 a 628 ms
  con otra forma del mismo cálculo, con salida idéntica byte por byte. Una línea base inflada hace parecer
  mejor a cualquier versión en GPU.
- **Causa:** `attention_sequential` calculaba `exp` dos veces por puntaje y, para `P·V`, recorría la matriz V con
  la componente de salida como bucle externo (salto de `head_dim` floats entre lecturas).
- **Corrección:** `exp(s - max)` se calcula una vez (queda en `scores`, se suma y se divide) y el bucle de `P·V`
  tiene la posición como bucle externo y acumula en `out[i]`; cada componente suma los mismos términos en el mismo
  orden, así que el resultado es idéntico bit a bit. Los tiempos de la revisión no se repitieron aquí: las
  mediciones largas se hacen después.
- **Verificación:** los errores máximos contra PyTorch de `test_cpu_engine` antes y después son los mismos
  números en los 5 modelos y 27 prompts (capturas comparadas con `diff`), y un test nuevo en
  `tests/test_cpu_ops.cpp` compara la función nueva con una copia de la versión anterior, con igualdad exacta, en
  prefill, decode, ventana y puntajes dispersos.
- **Aclaración sobre `matmul_sequential`:** recorre B por columnas y es unas 10 veces más lenta que
  `linear_sequential`; sólo refleja `matMulOnCpu` del curso y se usa en los tests. `cpu_ops.h` lo dice y ningún
  benchmark de `bench/` lo llama (comprobado con `grep`).

### P9. Un `merges.txt` hostil podía agotar la memoria o desbordar los identificadores (2026-12-15)
- **Síntoma:** un archivo donde cada línea usa el token anterior dos veces duplica el largo del token en cada
  línea: 28 líneas pedían 568 MB. Además no había tope de líneas: con más de 65.280 fusiones los ids
  (`256 + k` guardado en `uint16_t`) dan la vuelta y se repiten. El tope elegido, 16.128 fusiones (16.384
  tokens), es el mismo que ya exigía el entrenamiento por el tamaño de la tabla de pares.
- **Causa:** `loadMerges` y el constructor de `BpeTokenizer` sólo verificaban que los ids existieran.
- **Corrección:** se rechazan más de `MAX_VOCAB_SIZE - 256` fusiones y tokens de más de `MAX_TOKEN_BYTES` (4096)
  bytes; `loadMerges` lleva el largo de cada token sin construir las cadenas.
- **Verificación:** tests con entradas chicas en `tests/test_bpe_tokenizer.cpp` (16.128 fusiones pasan y 16.129
  fallan; 12 duplicaciones, justo 4096 bytes, pasan y 13 fallan; el archivo de 40 duplicaciones se rechaza al leerlo).

### P10. Apps: números mal leídos, tiempo sin muestreo, salida cortada y archivos parciales (2026-12-15)
- **Síntoma:** `--tokens abc` valía 0 y `--seed -1` daba un número enorme sin avisar; el tiempo por token de
  `generate` no incluía el muestreo; un byte 0 generado cortaba el texto impreso con `printf("%s")`;
  `train_tokenizer` con un corpus vacío imprimía `-nan` y, si fallaba la comprobación de codificación, dejaba
  `merges.txt` y `vocab.txt` a medio escribir.
- **Causa:** `atoi`/`strtoul` sin comprobar el final ni el rango; el cronómetro rodeaba sólo `decodeStep`;
  `printf` con `%s`; los archivos se escribían antes de comprobar.
- **Corrección:** `apps/cli_numbers.h` (`strtol`/`strtoul`/`strtof` con puntero final, `errno` y rango; error de uso
  con código 2). `generate` mide "un paso de decode más el muestreo de su token" (el primer token sale del
  prefill y no se mide) e imprime con `fwrite` y el tamaño. `train_tokenizer` rechaza corpus de menos de 2 bytes,
  comprueba que la codificación reproduce el entrenamiento y que `decode(encode(corpus))` es el corpus, todo antes
  de escribir nada, y avisa si `val.bin` queda vacío.
- **Verificación:** `tests/apps_error_paths.sh` (test de CTest `apps_error_paths`): códigos de salida y mensajes
  para prompt vacío, pesos inexistentes, `--tokens abc`, `-3`, `5x`, `--seed -1`, `--temperature nan`, corpus
  inexistente, vacío y de un byte, `--merges abc`, `-5` y 99999 (sin dejar archivos), una corrida válida con
  un modelo de ceros que genera bytes 0 y deben llegar intactos, y una corrida válida de `train_tokenizer`.

### P11. La comparación con PyTorch podía no ejecutarse y aun así figurar como aprobada (2026-12-15)
- **Síntoma:** sin la carpeta `export/`, `test_cpu_engine` imprimía "SKIPPED" y terminaba con éxito; un
  `reference.txt` truncado se leía como ceros; el modelo grande con ventana no tenía cobertura; el épsilon de
  `layer_norm_sequential` sólo se probaba con las exportaciones.
- **Corrección:** con `TINYLLM_REQUIRE_REFERENCES=1` un export faltante falla; si todas las comparaciones se
  omiten, el test sale con código 77 y CTest (`SKIP_RETURN_CODE`) lo muestra como omitido, y `run_all_tests.sh`
  imprime cuántos tests se omitieron; el lector de `reference.txt` lanza un error ante cualquier lectura mala; un test
  nuevo compara `export/scale_1024x12_w128` (prompts de hasta 32 tokens y 4 tokens greedy; error máximo 4,3e-6);
  un test de `layer_norm_sequential` con una fila casi constante depende de épsilon sin necesitar exportaciones.
- **Costo:** el test del modelo grande tarda unos 15 s porque lee 617 MB de pesos desde el disco montado de WSL.

### P12. `get_corpus.sh` seguía con un archivo distinto del esperado y podía dejar un `.tmp` (2026-12-15)
- **Síntoma:** un SHA-256 distinto sólo producía un aviso y el corpus se construía igual; un fallo dejaba
  `data/corpus.txt.tmp`.
- **Corrección:** el script termina con código 1 salvo `ALLOW_CHECKSUM_MISMATCH=1`; un `trap` borra el archivo
  temporal y el `.tmp` al salir.
- **Verificación:** con un `curl` falso que entrega bytes cualquiera el script sale con 1 y no deja archivos; con
  `ALLOW_CHECKSUM_MISMATCH=1` avisa y sigue (y falla después, porque no es un zip, sin dejar el `.tmp`).

### P13. Los logs de `results/` tenían rutas personales (2026-12-15)
- **Síntoma:** `results/torch/cuda.log` mostraba rutas con el nombre de usuario de WSL y de Windows (advertencias
  y trazas de PyTorch).
- **Corrección:** `scripts/sanitize_paths.sh` (filtro de `sed`: ruta del repositorio a `<repo>`, `$HOME` y
  `/home/<usuario>` o `/mnt/<disco>/Users/<usuario>` a `~`) en la tubería de `bench_torch.sh` y `bench_ours.sh`; se
  aplicó al `cuda.log` ya existente (7 líneas cambiadas, el resto idéntico byte por byte).
- **Verificación:** un `grep -rn` de `/home/`, `/mnt/c/Users` y de los dos nombres de usuario sobre `results/` no encuentra nada.

### P14. El entorno de Python no se podía reconstruir (2026-12-15)
- **Síntoma:** no había lista de versiones: los resultados de PyTorch dependen de `torch` 2.11 con CUDA 12.8.
- **Corrección:** `requirements.txt` con `torch==2.11.0+cu128`, `numpy==2.5.5` y `tokenizers==0.23.3` (las versiones
  del entorno `~/venvs/tinyllm`, leídas con `pip freeze`; el resto de dependencias las resuelve pip) y una
  sección del README con la instalación, el orden de los scripts y el aviso de no cargar `.pt` de origen desconocido
  (son pickle y pueden ejecutar código).

### P15. `ctest` ejecutaba una prueba de la GPU emulada que tarda horas y dejó la máquina saturada (2026-12-17)
- **Síntoma:** `ctest --test-dir build-mt --output-on-failure` no terminaba; `uptime` daba un promedio de carga de 316
  y los benchmarks de CPU que corrían a la vez medían 10 veces más lento (por ejemplo la codificación del corpus a
  0,7 MB/s en vez de 6).
- **Causa:** el CMake toma cada `tests/test_*.cu` con `CONFIGURE_DEPENDS`; apareció `test_gpu_sampling`, que sin una GPU
  se compila como C++ y emula el lanzamiento de kernels con hilos: tarda mucho y usa los 16 hilos.
- **Solución:** `ctest -E gpu_sampling` para el trabajo de CPU; esa prueba se corre sola, a propósito, y con la
  máquina libre. No se tocó el CMake.
- **Cómo evitarlo:** antes de una medición, `cat /proc/loadavg` y `ps` para ver qué más corre; `bench_ours.sh` ya espera a
  que la carga de 1 minuto baje de 2,5 antes de cada caso.

### P16. ThreadSanitizer moría al arrancar: "unexpected memory mapping" (2026-12-17)
- **Síntoma:** `FATAL: ThreadSanitizer: unexpected memory mapping 0x5a6a5bea0000-0x5a6a5bea5000` en 3 de 3 corridas
  de `build-mt-tsan/test_thread_pool` (otras direcciones en las otras dos).
- **Causa:** el núcleo `6.6.87.2-microsoft-standard-WSL2` tiene `randomize_va_space = 2` y a veces coloca la imagen
  del programa donde TSan reserva su memoria sombra.
- **Solución:** correr con `setarch x86_64 -R` (desactiva la aleatorización para ese proceso). Con eso, 10 corridas
  seguidas de `test_thread_pool` y `test_cpu_ops_mt` sin el error. `run_all_tests.sh --tsan` lo hace (D37).
- **Cómo evitarlo:** el mismo lanzador en cualquier prueba con `-fsanitize=thread` en WSL2.

### P17. Con 16 hilos el decode era 2,1 veces más lento que el secuencial (2026-12-17)
- **Síntoma:** en el modelo entrenado, `decode, contexto 32`: 1,88 ms con 1 hilo, 2,16 con 2, 3,04 con 8 y 3,91 con
  16; el prefill sí escalaba.
- **Causa:** cada franja le cuesta a quien llama unos 5 a 6 us de sincronización y el decode tiene unas 25 regiones
  paralelas de 5 a 60 us de trabajo; con una franja por hilo, la sincronización sumaba 2 ms por paso (D28).
- **Solución:** tamaño mínimo de franja (D28): con 16 hilos el decode bajó a 2,1 a 2,3 ms, ya sin empeorar al subir los
  hilos (E3). Sigue sin ganarle de verdad a 1 hilo con el modelo entrenado.
- **Cómo evitarlo:** medir el decode con 2, 4, 8 y 16 hilos apenas existe una versión paralela, no sólo el prefill.

### P18. Las pruebas del tokenizador dejaron de repartir en franjas al subir el tamaño mínimo (2026-12-17)
- **Síntoma:** al pasar `MIN_STRIP_TOKENS` de 16384 a 262144, razonando sobre qué usaba cada prueba, cuatro de ellas
  (`merge_parallel_long_random_runs...`, `count_parallel_..._long_text`, el entrenamiento con corridas largas y el de
  los 400.000 bytes) quedaban con una sola franja: habrían pasado sin probar nada de lo repartido.
- **Causa:** usaban el valor por defecto como "tamaño de producción" y los textos son más cortos que la franja.
- **Solución:** `trainBpe`, `encode` y las funciones `_parallel` reciben `min_strip_tokens`, y esas pruebas lo fijan
  (4096, 2048, 8192, 1) para que haya franjas aunque el texto sea corto.
- **Cómo evitarlo:** una prueba de un reparto tiene que afirmar que hubo reparto; la fusión se probó además con mutaciones
  (D34).

### P19. Los archivos `bench_engine.cpp` y `bench_tokenizer.cpp` tienen finales de línea CRLF (2026-12-17)
- **Síntoma:** un parche con `\n` no encontraba texto que se veía idéntico (`no match`).
- **Causa:** esos dos archivos están guardados con CRLF y el resto del repositorio con LF.
- **Solución:** los parches se aplican convirtiendo a LF y devolviendo CRLF al escribir.
- **Cómo evitarlo:** `file archivo` antes de un cambio por script; conviene normalizarlos algún día, pero eso se vería
  como un cambio de todas las líneas.

### P20. Dos corridas del mismo barrido a la vez contaminaron las mediciones (2026-12-17)
- **Síntoma:** las filas del CSV de un barrido de hilos no coincidían con el registro de la misma corrida (1 hilo:
  3288 ms en el CSV, 3233 ms en el registro) y faltaban filas de 1 hilo.
- **Causa:** otro proceso de la máquina ejecutó el mismo script de barrido, con el mismo nombre de archivo y los mismos
  CSV de salida, al mismo tiempo; los dos escribían en `sweep/`, borraban los CSV del otro y competían por los 16
  hilos.
- **Solución:** los números de esa corrida (tokenizador y modelo grande) se descartaron; los del modelo entrenado se
  tomaron antes de que apareciera el segundo proceso (carga 3,2 a 3,4). El tokenizador y el modelo grande se repitieron
  después (E3, segunda corrida) con archivos de nombre propio; los CSV de esa corrida no se guardaron en el repositorio.
- **Cómo evitarlo:** nombres únicos para los scripts y las salidas de cada medición y mirar `ps` antes de empezar.

### P25. El test de los kernels tardaba más de 9 minutos sin GPU (2026-12-17)
- **Síntoma:** `./build-samp/test_gpu_sampling` (sin CUDA) no terminaba: `real 9m22s, user 31m15s, sys 116m6s`; el
  proceso usaba 1679 % de CPU y la mayor parte del tiempo era del sistema operativo.
- **Causa:** `cuda_compat.h` emula cada hilo del bloque con un hilo del sistema y cada `__syncthreads` es una espera
  activa con `yield`. Con bloques de 256 hilos y cientos de barreras por fila (la red bitónica sola son 55
  etapas), 16 núcleos pasan el tiempo cediéndose la CPU.
- **Solución:** en el build sin CUDA el bloque es de 64 hilos (D48, dos warps: siguen ejercitados los caminos con
  varios warps) y los tests con barridos grandes usan menos tamaños y filas (`REAL_GPU`); el barrido largo se
  controla con `TINYLLM_SWEEP_ROWS`. Resultado: el test sin CUDA tarda unos 12 s en la máquina libre y 78 s dentro
  de `ctest` mientras otros procesos usaban la CPU; con CUDA, 11 a 15 s.
- **Cómo evitarlo:** al escribir un test para el emulador, contar las barreras por lanzamiento y poner el tamaño del
  bloque más chico que el de la GPU.

### P26. `top_k = 1` no era greedy cuando dos logits distintos daban la misma probabilidad en float (2026-12-17)
- **Síntoma:** con logits `{-1e-9, 0}`, `Sampler(temperature 1, top_k 1).sample` devolvía el token 0 (el de logit menor) en
  las 20 semillas probadas; `top_p = 0,1` también. D24 dice que `top_k = 1` es greedy a cualquier temperatura.
- **Causa:** `exp(-1e-9)` redondea a 1,0f, así que las dos probabilidades son 0,5f exactamente; el orden por
  probabilidad con empate por id ponía primero al token 0. La encontré al buscar la causa de P27 (la hipótesis
  de entonces era que el orden de probabilidades casi iguales difería entre CPU y GPU; la hipótesis era falsa para esas
  filas, pero revisar el orden mostró este error).
- **Solución:** ordenar por el logit dividido por la temperatura (D42). Test primero (`top_k_one_is_greedy_even_when_...`):
  falló antes del cambio (en las 20 semillas, con `top_k` y con `top_p`) y pasa después; el test equivalente de la GPU
  (`different_logits_with_the_same_float_probability_are_ordered_by_logit_like_the_cpu`) también.
- **Cómo evitarlo:** ordenar por la clave de entrada y no por un valor calculado que redondea.

### P27. Tres filas de 20000 daban otro token en la GPU con vocabulario 4096 (2026-12-17)
- **Síntoma:** `the_gpu_sampler_gets_the_same_tokens_as_the_cpu_over_random_rows_and_parameters`: `optimized vocab 4096: 3 of 20000
  rows differ` (y las mismas 3 filas con la versión ingenua; sin diferencias con vocabulario 2, 10, 100 y 1024).
  Con 200000 filas aparecieron 36 diferencias con 4096 y 4 con 1024, y 6 de ellas no las explicaba el sorteo.
- **Causa:** el orden de las sumas. Medido en las filas con diferencia: las probabilidades difieren hasta 1,3e-7, el scan
  hasta 1,8e-6 (la propia suma de la CPU tiene ese error: su `cum[last]` vale 1,0000021 y 0,9999971 en dos filas),
  el orden de los tokens es idéntico en las tres. Un valor acumulado con error de 1e-6 mueve el puesto que
  cruza `u * total` cuando las probabilidades de esa zona son menores que ese error (las de la cola: de 1e-8 a
  1e-5), y mueve un corte top-p cuando `before[i]` queda a menos de 1e-6 de `p` (eso explicó las 6 filas que el sorteo
  no explicaba, todas con `top_p < 1`).
- **Solución:** no es un error del kernel sino la consecuencia de otro orden de sumas (D43). El test compara exacto donde
  las sumas son exactas y, en el barrido aleatorio, acepta una diferencia sólo si la tolerancia de D44 la explica
  (sorteo cerca de un límite o corte top-p dentro de la tolerancia); una diferencia no explicada falla. E10 mide
  cuántas hay.
- **Cómo evitarlo / límite:** la diferencia no desaparece con otro algoritmo de suma; es del orden de 2e-5 por fila con 1024
  logits y 1,4e-4 con 4096 (E10). No se intentó sumar en doble precisión: cambiaría la CPU respecto de PyTorch.

### P28. Un nombre de script genérico en la carpeta temporal compartida ejecutó el script de otro trabajo (2026-12-17)
- **Síntoma:** al lanzar mi barrido de `bench_sampling` como `sweep.sh`, `ps` mostraba `bench_engine --threads 8` y el
  log no tenía mis filas de muestreo; unos 11 minutos de pruebas del motor corrieron a la vez que otras que ya
  estaban en marcha, y borré (`rm -f $OUT/*.csv`) los CSV de esa otra carpeta de salida.
- **Causa:** otro trabajo escribió su propio `sweep.sh` en la misma carpeta temporal compartida un minuto antes; mi
  comando ejecutó el archivo que había en ese momento, no el mío.
- **Solución:** corté mi proceso (`kill` de mi `bash` y de su `bench_engine`), renombré mis scripts con prefijo
  propio (`samp_...`) y rehice los barridos. Las mediciones de motor y tokenizador de esa ventana de tiempo
  (01:52 a 02:03) hay que repetirlas, porque estuvieron con la CPU compartida y sus CSV pudieron borrarse.
- **Cómo evitarlo:** nombres de scripts temporales con prefijo del trabajo, y abrir el archivo (`head`) antes de
  ejecutarlo si otro proceso escribe en la misma carpeta.

### P29. El tiempo del kernel con eventos de CUDA incluía la latencia de esperar al kernel (2026-12-17)
- **Síntoma:** el kernel fusionado optimizado, vocabulario 1024, lote 1, medía 0,0711 ms con eventos; la versión
  corregida 0,0343 ms (antes del cambio de la red bitónica) y el tiempo por paso sumaba menos que el total.
- **Causa:** `launch_rows` llamaba a `cudaDeviceSynchronize` antes de que `GpuSampler::run` registrara el evento
  final, así que el intervalo medido incluía lo que tarda el procesador en volver de la espera (decenas de µs, tanto
  como el propio kernel).
- **Solución:** un alcance `TimedLaunches` desactiva la espera dentro de la medición: se registra el evento de inicio,
  se lanza, se registra el evento final y recién después se espera (`cudaEventSynchronize`); lo usan `run()` y
  `gpu_step_times`. Verificado: el kernel fusionado medido por pasos (0,0236 ms con 1024 y lote 1) y el medido por `run()` (0,0215 ms)
  coinciden.
- **Cómo evitarlo:** nunca poner una espera del procesador entre dos eventos que miden un kernel.

## Experimentos realizados

### E1. ¿Cuántos pasos de entrenamiento? (2026-12-15)
- **Pregunta:** con 1,15 M de tokens de entrenamiento, ¿cuántos pasos dan la menor pérdida de validación?
  Se esperaba que 3000 (el valor por defecto) sobreentrenara, por el tamaño chico del corpus.
- **Qué se cambió:** sólo `--steps` (750, 1000, 1500, 2000, 3000); todo lo demás fijo (configuración inicial,
  lote 32 × 256, tasa de aprendizaje 1e-3 con calentamiento de 100 pasos y caída coseno hasta 1e-4, semilla
  1337). Como la caída coseno se estira hasta el último paso, cada corrida es un entrenamiento completo, no
  un corte de la de 3000.
- **Cómo se midió:** pérdida de validación sobre 20 lotes de `val.bin` al final de cada corrida; una corrida
  por valor, RTX 4050 Laptop.
- **Resultado:**

  | Pasos | Pasadas por el corpus | Entrenamiento | Validación | Tiempo |
  |---|---|---|---|---|
  | 750 | 5,3 | 3,288 | 3,820 | 67 s |
  | 1000 | 7,1 | 2,955 | 3,669 | 92 s |
  | 1500 | 10,6 | 2,470 | 3,655 | 136 s |
  | 2000 | 14,2 | 2,035 | 3,870 | 182 s |
  | 3000 | 21,3 | 1,266 | 4,747 | 268 s |

  Curvas completas en `results/training/losses_steps*.csv`.
- **Conclusión:** 1500 pasos. Entre 1000 y 1500 la diferencia es chica (0,014); a partir de 2000 el modelo
  memoriza. La brecha entre entrenamiento y validación (2,47 contra 3,65) muestra que el límite es la
  cantidad de texto, no el tamaño del modelo.
- **Lo que llevó a probar después:** muestras de texto (`results/training/samples_greedy.txt`): el estilo
  bíblico se aprendió, pero greedy entra en bucles ("á mi señor... á mi señor"), lo que motiva el muestreo
  con temperatura y top-p. Además, un prompt que termina en "los" sin espacio se continúa como "lostarán",
  porque el tokenizador aprendió "los " con espacio como un token frecuente.

### E2. ¿PyTorch en CPU con 16 hilos es realmente tan lento? (2026-12-15)
- **Pregunta:** en la primera medición, PyTorch con 16 hilos tardó 213 ms por token en S1, contra 1,65 ms
  con 1 hilo. ¿Fue ruido de otro programa o pasa siempre?
- **Qué se cambió:** nada del código; se repitió dos veces sólo el caso de 16 hilos, con la máquina quieta
  (carga 0,56 al empezar), separadas por un minuto.
- **Resultado (mediana, mínimo y máximo de S1, contexto 32, ms por token):**

  | Hilos | Mediana | Mínimo | Máximo |
  |---|---|---|---|
  | 8 | 1,77 | 1,43 | 2,30 |
  | 16, primera | 213 | 72 | 295 |
  | 16, repetición 1 | 17,5 | 1,7 | 29,3 |
  | 16, repetición 2 | 72,8 | 3,0 | 162 |

  El prefill de 2048 tokens (S3) no empeora con 16 hilos: unos 2,5 s, parecido a 8 hilos (2,1 s).
  Archivos: `results/torch/cpu_threads_16.csv` y `cpu_threads_16_rerun{1,2}.csv`.
- **Conclusión:** no fue ruido: el tiempo de un decode chico con 16 hilos es impredecible en las tres
  corridas. El i7-13620H tiene 16 hilos lógicos (6 núcleos rápidos con 2 hilos cada uno y 4 núcleos
  eficientes). Con 16 hilos no queda ningún núcleo libre: cuando el sistema o WSL usan uno, todos los demás
  esperan a ese hilo en cada sincronización. Si el trabajo es poco (un token del modelo chico), esa espera
  domina. Si el trabajo es mucho (prefill de 2048), se nota menos.
- **Consecuencia para el proyecto:** para comparar con nuestra CPU-mt se usa la mejor cantidad de hilos de
  cada lado, no 16 por defecto. El barrido de CPU-mt tiene que incluir 16, para mostrar el mismo efecto en
  nuestra implementación.

### E3. ¿Cómo escala CPU-mt con la cantidad de hilos? Barrido preliminar (2026-12-17)
- **Hipótesis (antes de medir):** el decode lee unos 20 MB de pesos por token en unos 1,9 ms, es decir unos 10 GB/s: está
  limitado por el ancho de banda de memoria y dejará de escalar mucho antes de 16 hilos. El prefill, que reutiliza cada peso
  para muchos tokens, sí debería escalar, hasta que lo frene el costo de sincronizar. Con 16 hilos esperamos el efecto de E2
  (el tiempo se vuelve impredecible porque no queda ningún núcleo libre).
- **Qué se midió:** `bench_engine --threads N` con N en 1, 2, 4, 6, 8, 12, 16 sobre `export/trained` (9 corridas, 3 de
  calentamiento) y sobre `export/scale_1024x12` (prompts de 128 y 512, 3 corridas, sólo N = 1, 2, 4, 8, 16);
  `bench_tokenizer --threads N` (3 corridas). **Preliminar:** otra carga ocupaba la máquina (promedio de carga de 3 a 6 en el
  modelo entrenado, y la primera corrida del tokenizador y del modelo grande se descartó por P20 y se repitió); las cifras sirven para ver la forma
  de la curva, no para el informe. Las definitivas se miden con la máquina libre (`scripts/bench_ours.sh --sweep`).
- **Resultado, modelo entrenado, antes del tamaño mínimo de franja (D28), mediana en ms con carga de 3:**

  | Caso | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
  |---|---|---|---|---|---|---|---|
  | prefill 32 tokens | 49,2 | 28,2 | 17,8 | 18,1 | 17,6 | 14,7 | 13,1 |
  | prefill 128 tokens | 205 | 114 | 63,8 | 63,6 | 62,1 | 52,2 | 44,6 |
  | prefill 256 tokens | 417 | 229 | 134 | 125 | 122 | 89,1 | 84,8 |
  | decode, contexto 32 | 1,88 | 2,16 | 2,04 | 2,19 | 3,04 | 3,40 | 3,91 |
  | decode, contexto 256 | 2,02 | 2,04 | 1,99 | 2,43 | 3,55 | 3,27 | 3,92 |

- **Resultado, mismo modelo con el tamaño mínimo de franja (carga de 5 a 6 por otra carga a la vez):**

  | Caso | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
  |---|---|---|---|---|---|---|---|
  | prefill 256 tokens | 475 | 232 | 136 | 118 | 109 | 90,0 | 89,0 |
  | decode, contexto 32 | 2,08 | 1,79 | 2,18 | 2,28 | 2,52 | 4,56 | 2,12 |
  | decode, contexto 256 | 2,19 | 1,93 | 2,38 | 2,65 | 2,53 | 4,83 | 2,29 |

- **Resultado, modelo 1024x12 (unos 609 MB de pesos leídos por token), ms:**

  | Caso | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | prefill 512 tokens (S3) | 30903 | 15582 | 8262 | 4814 | 3709 |
  | prefill 128 tokens | 7671 | 3844 | 1941 | 1277 | 1025 |
  | decode, contexto 128 | 62,6 | 37,3 | 19,7 | 19,0 | 16,7 |
  | decode, contexto 512 | 64,3 | 35,1 | 20,5 | 20,3 | 17,2 |

  (Segunda corrida, repetida después de P20, con el tamaño mínimo de franja y la carga de 1 a 2; la primera, contaminada, daba el
  decode en 66,4 / 38,8 / 35,0 / 34,0 / 30,8 ms y el prefill de 512 en 31136 / 16380 / 9487 / 6119 / 4789 ms.)

- **Resultado, tokenizador, ms (repetido después de P20, con franjas de 262144 tokens, 3 corridas; la primera corrida, contaminada, se descartó):**
  entrenamiento de 768 fusiones 2977 (1 hilo), 2366 (2), 1640 (4), 1901 (6), 2064 (8), 1881 (12), 2064 (16);
  codificación del corpus 622, 659, 385, 394, 381, 370, 381.
- **Lectura:**
  - El prefill escala: 4,9 veces con 16 hilos en el modelo entrenado (417 a 85 ms con 256 tokens) y 8,3 veces en el 1024x12
    (30,9 s a 3,7 s con 512 tokens; 6,4 veces con 8 hilos); 12 casi iguala a 16 en el entrenado.
  - El decode del modelo entrenado no mejora con hilos: antes del tamaño mínimo de franja empeoraba hasta 2,1 veces (P17);
    con él queda en 1,8 a 2,3 ms con 1 a 16 hilos, y con 2 hilos 1,8 a 1,9 contra 1,9 a 2,3 de 1 hilo (menos de 15 % de
    ganancia, dentro del ruido). La hipótesis no se puede separar del costo de sincronizar con este modelo. El valor de 12 hilos
    (4,6 ms) es un caso aislado que se parece al de E2; no se puede afirmar con la carga que había.
  - El decode del modelo grande sí muestra el límite de memoria: unos 609 MB por token (los 617,6 MB de D20 menos la tabla de
    posiciones, 8,4 MB, de la que el decode lee una sola fila) en 64,3 ms son 9,5 GB/s con 1 hilo;
    con 2 hilos 17 GB/s, con 4: 30, con 8: 30 y con 16: 35. La curva se aplana desde 4 hilos (entre 4 y 8 no hay ganancia), como
    predice la hipótesis (la velocidad máxima de la memoria de esta máquina bajo WSL queda por medir con un programa que sólo lea).
  - El tokenizador sólo escala hasta unos 4 hilos (entrenamiento 1,8 veces, codificación 1,6 veces) y con más no mejora: las
    tablas privadas de 4 MB por franja y las sincronizaciones pesan más que el conteo (E6).
- **Qué se cambió después:** el tamaño mínimo de franja (D28) y de 262144 tokens en el tokenizador (D36).
- **Pendiente:** repetir con la máquina libre y las 10 corridas (`scripts/bench_ours.sh --sweep`); medir el ancho de banda
  de lectura de un solo programa para dar el techo de decode en GB/s.

### E4. ¿Qué diseño cuenta los pares más rápido? (2026-12-17)
- **Pregunta:** el ejemplo 61 del curso compara mutex, atómicos y tablas privadas con 32 bins. Nuestra tabla tiene un
  millón de bins (4 MB), así que ¿gana lo mismo?
- **Hipótesis:** las tablas privadas ganan, pero la suma (16 tablas de 4 MB por ronda, 768 rondas) cuesta tanto como el
  conteo y hay que repartirla.
- **Qué se midió:** `bench/bench_pair_counting` (mediana de 5 corridas, 2 de calentamiento, promedio de carga cerca de 1),
  el paso completo de una ronda: poner la tabla en cero, contar y buscar el mejor par, con el texto después de 0, 300 y 700
  fusiones (3,94 M, 1,63 M y 1,31 M de tokens). Todos los diseños dan el mismo par (el programa lo comprueba).
- **Resultado (ms; hilos 2, 4, 8, 16):**

  | Estado | Diseño | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | 0 fusiones (secuencial 4,81) | atómicos | 26,0 | 23,8 | 18,8 | 17,5 |
  | | privadas, suma en 1 hilo | 4,12 | 3,85 | 5,48 | 7,30 |
  | | privadas, suma por rangos | 3,15 | 2,12 | 2,93 | 3,79 |
  | | privadas, suma y mejor par juntos | 3,17 | 1,92 | 2,33 | 3,43 |
  | 300 fusiones (secuencial 3,03) | atómicos | 5,29 | 3,03 | 3,10 | 2,63 |
  | | privadas, suma en 1 hilo | 2,94 | 3,17 | 4,59 | 7,53 |
  | | privadas, suma por rangos | 2,06 | 1,33 | 2,47 | 4,17 |
  | | privadas, suma y mejor par juntos | 1,93 | 1,26 | 1,95 | 3,68 |
  | 700 fusiones (secuencial 2,33) | atómicos | 4,41 | 2,50 | 2,22 | 2,46 |
  | | privadas, suma en 1 hilo | 2,57 | 2,96 | 4,54 | 7,53 |
  | | privadas, suma por rangos | 1,71 | 1,26 | 2,72 | 4,44 |
  | | privadas, suma y mejor par juntos | 1,45 | 0,95 | 1,73 | 3,93 |

- **Conclusión:** la hipótesis se cumple: gana el diseño de tablas privadas con suma por rangos de bins (D32), con su mejor
  punto en 4 hilos (2,3 veces más rápido que el secuencial en el estado inicial y 1,8 veces en el de 700 fusiones). Con 8 y 16
  hilos cada diseño con tablas privadas empeora porque 16 tablas de 4 MB no caben en la caché y hay que ponerlas en cero en
  cada ronda; los atómicos sólo igualan al secuencial o ganan por poco (hasta 13 %) en los estados avanzados y son 3,6 a 5,4 veces más
  lentos en el estado inicial. Estas cifras usaron franjas de 16384; D36 las cambia.
- **Qué se haría para ir más lejos:** restringir la suma y el cero a las filas realmente usadas de la tabla (en la ronda k
  sólo hay 256 + k identificadores); no se hizo porque cambiaría también la versión secuencial y la línea base dejaría de
  ser la que usan la GPU y PyTorch.

### E5. ¿Vale la pena paralelizar la atención? (2026-12-17)
- **Pregunta:** ¿cuánto pesa la atención en un paso de decode y en un prefill, y cuánto se gana al repartirla por
  (fila, cabeza)?
- **Hipótesis:** poco en el decode del modelo entrenado (4 cabezas, contexto corto), bastante en prefill largo y en decode
  con contexto largo.
- **Qué se midió:** (a) el porcentaje de `attention_sequential` en el tiempo total del motor secuencial, con un programa de
  prueba que cronometra el motor y la función sola con las mismas formas; (b) `attention_sequential` contra
  `attention_parallel` para el modelo completo (todas las capas), mediana de 30 corridas (3 para los prefill).
- **Resultado (a):**

  | Caso | Paso total | Atención | Parte |
  |---|---|---|---|
  | entrenado, decode, contexto 32 | 1,87 ms | 0,016 ms | 0,9 % |
  | entrenado, decode, contexto 255 | 2,39 ms | 0,125 ms | 5,2 % |
  | entrenado, prefill 255 tokens | 422 ms | 16,1 ms | 3,8 % |
  | 1024x12, decode, contexto 2047 | 74,7 ms | 11,2 ms | 15,0 % |
  | 1024x12, prefill 2047 tokens | 132 s | 9,4 s | 7,1 % |

- **Resultado (b), ms para todas las capas:**

  | Caso | secuencial | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | entrenado, decode, contexto 32 | 0,018 | 0,163 | 0,263 | 0,219 | 0,201 |
  | entrenado, decode, contexto 255 | 0,127 | 0,208 | 0,304 | 0,258 | 0,259 |
  | entrenado, prefill 256 | 15,2 | 12,2 | 7,62 | 5,88 | 4,40 |
  | 1024x12, decode, contexto 2048 | 10,3 | 5,67 | 3,89 | 3,69 | 4,10 |
  | 1024x12, prefill 512 | 530 | 392 | 242 | 166 | 134 |

- **Conclusión:** la hipótesis se cumple. En el decode corto la versión paralela es 15 veces más lenta con contexto 32 y
  2 a 2,4 veces con contexto 255 (pura sincronización: 25 a 40 us por llamada, por 6 capas); en el prefill y en el decode largo gana
  2,8 a 4 veces. Se implementó y se
  usa sólo cuando una capa tiene al menos 1.048.576 multiplicaciones-sumas (D30). Las cifras de (a) para el modelo grande se
  midieron con carga de otros programas; la proporción importa, no el valor absoluto.

### E6. ¿Cuántos tokens por franja en el tokenizador? (2026-12-17)
- **Pregunta:** la primera versión usaba franjas de al menos 16384 tokens. ¿Es un buen valor con 4, 8 y 16 hilos?
- **Hipótesis:** una franja de 16384 tokens (unos 3 us de fusión) cuesta menos que su sincronización (unos 6 us) y las 16
  tablas privadas del conteo (64 MB) empeoran con muchos hilos; hará falta una franja mucho mayor.
- **Qué se midió:** 768 pasadas de fusión del corpus con las fusiones de `data/tokenizer/merges.txt` (codificar) y el
  entrenamiento de 768 fusiones, con franjas de 2^14, 2^16, 2^17, 2^18, 2^19 y 2^30 tokens (esta última no reparte ni el conteo ni
  la fusión: sólo la puesta en cero y la búsqueda del mejor par son paralelas). Mínimo de 3 corridas, con la máquina con una
  carga de 3 a 5 por otro programa (preliminar).
- **Resultado (ms, codificar / entrenar):**

  | Hilos | 2^14 | 2^16 | 2^17 | 2^18 | 2^19 | 2^30 |
  |---|---|---|---|---|---|---|
  | 4 | 371 / 1593 | 365 / 1568 | 376 / 1630 | 371 / 1659 | 545 / 1816 | 630 / 2416 |
  | 8 | 391 / 2360 | 394 / 2328 | 390 / 2295 | 373 / 1938 | 513 / 1771 | 611 / 2362 |
  | 16 | 353 / 3537 | 351 / 3439 | 357 / 2756 | 381 / 1973 | 511 / 1746 | 622 / 2302 |

- **Conclusión:** la hipótesis se cumple. Con 4 hilos todos los valores hasta 2^18 dan lo mismo; con 8 y 16 las franjas chicas
  hacen perder hasta 1,8 veces el entrenamiento. 2^18 es el valor que no pierde en ningún caso (la mejor suma de codificación y
  entrenamiento con 8 y 16 hilos entre los valores que no dañan la codificación); 2^19 mejora un poco el entrenamiento pero
  deja de repartir bien la codificación (menos de 3 franjas en las pasadas tardías). Quedó en 2^18 (D36). Ni con el mejor valor se
  pasa de 2 veces sobre CPU-seq en el entrenamiento con 4 hilos (1,66 s contra unos 3,2 s) ni de 1,7 en la codificación.

### E10. ¿Cuántas veces la GPU elige otro token que la CPU con los mismos logits y el mismo número? (2026-12-17)
- **Pregunta:** D43 acepta que otro orden de sumas cambie el token cuando el sorteo cae cerca de un límite
  acumulado. ¿Con qué frecuencia pasa y depende del vocabulario?
- **Método:** `TINYLLM_SWEEP_ROWS=200000 ./build-samp-cuda/test_gpu_sampling`: por vocabulario, 200000 filas de logits
  normales (desviación 2) con temperatura de {0; 0,3; 0,7; 1; 1,5}, top-k de {0, 1, 3, 8, 16, 17, 32, 33, 40,
  5000}, top-p de {0,05; 0,5; 0,9; 1} y un `u` al azar por fila; se cuentan las filas con otro token y cuántas no las
  explica la tolerancia de D44.
- **Resultado (200000 filas por vocabulario, ingenua / optimizada):** vocabulario 2, 10 y 100: 0 / 0 diferencias; 1024: 4 / 4
  (2e-5 por fila); 4096: 27 / 28 (1,4e-4 por fila). No explicadas por la tolerancia: 0 en todas. Una corrida anterior con otro
  juego de top-k dio 36 y 35 con 4096; el orden de magnitud no cambia.
- **Lectura:** con vocabulario 100 o menor no hubo ninguna diferencia; la tasa sube con el vocabulario porque las
  probabilidades de la cola caen por debajo del error de redondeo de una suma cercana a 1 (2e-6 medido). Las
  versiones ingenua y optimizada difieren casi igual (se suman casi igual de mal en otro orden). Todas las diferencias
  caen a menos de la tolerancia declarada de un límite del sorteo o del corte top-p, que es lo que el test
  exige. Con 20000 filas (lo que corre el test) hay 0 con vocabulario 1024 y 3 con 4096.

### E11. Ingenuo contra optimizado, paso por paso (2026-12-17)
- **Pregunta:** ¿qué paso del muestreo cuesta, y cuánto gana cada optimización?
- **Método:** `bench_sampling --device gpu --sampling steps --vocabs 256,1024,4096 --batches 1,64`; kernel de cada paso
  medido con eventos de CUDA, mediana de 10 corridas tras 3 de calentamiento (D25), RTX 4050 Laptop, CUDA 12.9,
  `Release`. Preliminar: la máquina no estaba ociosa.
- **Resultado (ms, mediana; ingenuo / optimizado):**

  Orden de las columnas en cada línea: vocabulario 1024 lote 1, 1024 lote 64, 4096 lote 1, 4096 lote 64.
  - argmax: 0,0045 / 0,0041; 0,0045 / 0,0050; 0,0048 / 0,0041; 0,0061 / 0,0061.
  - softmax: 0,0055 / 0,0051; 0,0062 / 0,0056; 0,0075 / 0,0072; 0,0113 / 0,0106.
  - orden: 0,0553 / 0,0203; 0,1546 / 0,0460; 0,8213 / 0,0690; 2,3760 / 0,2099.
  - scan: 0,0049 / 0,0045; 0,0061 / 0,0056; 0,0088 / 0,0082; 0,0225 / 0,0213.
  - sorteo: 0,0133 / 0,0051; 0,0137 / 0,0049; 0,0376 / 0,0069; 0,0389 / 0,0211.
  - fusionado: 0,0818 / 0,0236; 0,1843 / 0,0543; 1,1743 / 0,0799; 2,7441 / 0,2376.

- **Lectura:** el orden es lo que cuesta (con 1024 y con 4096 son del 85 al 88 % del kernel fusionado optimizado). El
  orden por enumeración crece con V al cuadrado (de 1024 a 4096: 15 veces, 0,055 a 0,82 ms) y la red bitónica casi
  con V log2(V)^2 (3,4 veces); el fusionado optimizado es 3,4 veces más rápido que el ingenuo con 1024 y de 12 a 15 con
  4096. Argmax, softmax y scan están en el piso de unos 4 a 6 µs de un kernel de una fila (una sola barrera, cuatro
  elementos por hilo): las reducciones con warps no se notan con 256 hilos, y se anotan igual porque con un bloque
  más grande o un vocabulario mayor serían lo que cuenta. El sorteo ganó con la versión paralela (0,0133 a 0,0051 ms) porque el recorrido de un
  solo hilo mira hasta 1024 puestos. Con 4096 el sorteo paralelo también se nota (0,0376 a 0,0069 ms).
- **Primera versión de la red bitónica:** recorría todos los índices y sólo la mitad hacía una comparación (los hilos
  con `partner > i`); medida con 1024: 0,0321 ms (lote 1) y 0,0757 ms (lote 64), con 4096: 0,1137 y 0,3624 ms.
  Repartiendo las `n / 2` parejas entre todos los hilos bajó a 0,0195, 0,0461, 0,0695 y 0,2106 ms (1,6 a 1,7
  veces menos). Los tests pasaron igual antes y después.
- **Por qué sirve la comparación:** el ingenuo y el optimizado dan los mismos tokens (los mismos tests); lo que
  cambia es el tiempo.

### E12. ¿Desde qué tamaño le gana la GPU a la CPU, contando las copias? (2026-12-17)
- **Pregunta:** la sección 6.2 pide el tiempo del kernel y el de punta a punta, y el cruce con la CPU. ¿Cuándo
  conviene muestrear en la GPU si los logits están en la CPU?
- **Método:** `bench_sampling --device cpu|cpu-mt|gpu --vocabs 16,64,256,1024,4096 --batches 1,4,16,64,256`, top-p 0,9,
  mediana de 10 corridas; `cpu-mt` con 8 hilos (`parallelFor` sobre las filas); punta a punta incluye generar los `u`,
  las dos copias a la GPU, el kernel y la copia de los tokens. Preliminar.
- **Resultado (ms; cpu-seq / cpu-mt-8 / GPU de punta a punta, optimizada; entre paréntesis el kernel solo):**

  Cada línea: cpu-seq / cpu-mt-8 / GPU de punta a punta (y, entre paréntesis, el kernel solo), para lote 1, 4, 16, 64 y 256.
  - vocabulario 16: 0,0002 / 0,0224 / 0,135 (0,0070); 0,0007 / 0,0361 / 0,062; 0,0028 / 0,0690 / 0,055; 0,0118 / 0,0714 / 0,081; 0,0755 / 0,0844 / 0,104 (0,0297).
  - vocabulario 64: 0,0007 / 0,0244 / 0,071; 0,0027 / 0,0331 / 0,070; 0,0135 / 0,0790 / 0,069; 0,0905 / 0,0863 / 0,074; 0,4066 / 0,1573 / 0,107.
  - vocabulario 256: 0,0031 / 0,0255 / 0,065; 0,0193 / 0,0422 / 0,070; 0,1169 / 0,0826 / 0,128; 0,5408 / 0,1853 / 0,103; 2,1304 / 0,4982 / 0,169.
  - vocabulario 1024: 0,0318 / 0,0614 / 0,113 (0,0215); 0,1494 / 0,0820 / 0,131; 0,6313 / 0,2136 / 0,142; 2,5668 / 0,6728 / 0,164 (0,0485); 10,40 / 2,241 / 0,422 (0,1505).
  - vocabulario 4096: 0,1762 / 0,3167 / 0,155 (0,0736); 0,9152 / 0,2799 / 0,166; 3,048 / 0,7406 / 0,189; 12,31 / 2,606 / 0,429 (0,2166); 48,30 / 9,547 / 1,148 (0,6809).

- **Lectura:** el piso de la GPU de punta a punta es de 0,06 a 0,13 ms (copias, lanzamiento, espera y la
  generación de `u`), unas 5 veces el kernel con 1024 y lote 1. La CPU de un solo hilo gana con lote 1 y vocabulario
  hasta 1024. El cruce de punta a punta con un hilo está en el lote 1 con 4096 logits, en 4 filas con 1024 (0,131 contra 0,149 ms), en
  16 a 64 con 256 y en 64 con 64; con 8 hilos hace falta el doble de filas (16 con 1024; 4096 gana ya con 1 fila; con 16
  logits ni 256 filas alcanzan). El kernel solo, con los logits ya en la GPU, es unas 50 veces más rápido que la CPU de un hilo con lote 64
  (0,0485 contra 2,57 ms con 1024; 0,2166 contra 12,3 ms con 4096).
- **Conclusión:** para el modelo del proyecto (vocabulario 1024), con los logits ya en la GPU el muestreo conviene siempre
  (0,0215 contra 0,0318 ms con lote 1); si hay que copiarlos, desde 4 filas contra un hilo y 16 contra ocho hilos, y
  no con un lote de 1.
  Las cifras finales se miden con la máquina quieta.

### E13. ¿Hasta qué `k` conviene seleccionar en vez de ordenar? (2026-12-17)
- **Pregunta:** la selección de los `k` mejores cuesta `k` rondas; el orden completo, un tiempo fijo. ¿Dónde se cruzan?
- **Método:** `bench_sampling --device gpu --impl optimized --top-k K --vocabs 1024 --batches 1,64 --runs 30`, kernel con
  eventos; con el umbral en 32 (con 16 se vieron `k = 17` y `k = 40` por el camino del orden completo).
- **Resultado (ms, lote 1 / lote 64):** `k = 1`: 0,0061 / 0,0102; 8: 0,0082 / 0,0174; 16: 0,0113 / 0,0246; 24: 0,0143 / 0,0317;
  32: 0,0171 / 0,0389; 33 (orden completo): 0,0225 / 0,0521; 40 y 64 (orden completo): 0,0215 / 0,0510 y 0,0215 / 0,0512.
- **Lectura:** la selección sube 0,0003 ms por ronda y el orden completo cuesta 0,0215 ms con lote 1 sin importar `k`: se
  cruzan cerca de `k = 48`. Con `k = 32` la selección ya ahorra un 24 % del kernel; D46 deja el umbral en 32.

### E14. Greedy con vocabulario grande y qué pesa más: el kernel o las copias (2026-12-17)
- **Pregunta:** el greedy es una sola reducción. ¿Vale la pena en la GPU con logits en la CPU, y con un vocabulario de
  16384 o 65536?
- **Método:** `bench_sampling --sampling greedy --vocabs 1024,16384,65536 --batches 1,64` en `cpu`, `cpu-mt` (8 hilos) y `gpu`.
- **Resultado (ms; cpu-seq / cpu-mt-8 / GPU kernel / GPU de punta a punta):**

  Cada línea: cpu-seq / cpu-mt-8 / kernel de la GPU / GPU de punta a punta.
  - 1024, lote 1: 0,0008 / 0,0096 / 0,0041 / 0,1285; lote 64: 0,0516 / 0,0983 / 0,0051 / 0,1412.
  - 16384, lote 1: 0,0126 / 0,0363 / 0,0059 / 0,1199; lote 64: 0,8345 / 0,2947 / 0,0102 / 0,4387.
  - 65536, lote 1: 0,0529 / 0,0860 / 0,0102 / 0,0936; lote 64: 3,4068 / 0,5739 / 0,0240 / 1,4727.

- **Lectura:** con los logits en la CPU el greedy no conviene en la GPU en ningún caso medido salvo contra un
  solo hilo con lote 64 y 16384 o más (0,44 contra 0,83 ms): el kernel tarda 0,005 a 0,024 ms, pero copiar los logits
  (65536 * 64 * 4 B = 16,8 MB) lleva la mayor parte de 1,47 ms de punta a punta, 60 veces el kernel. El piso de unos 0,09 a 0,13 ms es el costo fijo de
  copiar, lanzar y esperar. La razón de muestrear en la GPU es no sacar los logits: el motor GPU deja `[batch, vocab]` en
  memoria del dispositivo y sólo vuelven los tokens (`batch * 4` bytes).
- **Copias de la configuración (cambio hecho):** por fila se mandan temperatura, top-k, top-p y `u`: cuatro copias pequeñas
  al principio, una sola de 16 bytes por fila después (`RowConfig`). La ganancia no se midió aislada (el equipo cambió
  de carga entre una medición y otra: 0,24 ms antes y 0,177 ms después para 1024, lote 1); se espera que sea de unas pocas
  decenas de microsegundos por copia evitada.

## Pendientes de diseño

- **Estado del muestreo por petición (servidor), resuelto en D40:** `sample_requests` y `GpuSampler::sampleRequests` toman una
  fila por petición con el `Sampler` de esa petición (su propio generador, parámetros y semilla), y el resultado de una petición no
  depende de con quién comparte el lote. `sampleBatch` (un solo `Sampler` para todo el lote) sigue existiendo para los
  benchmarks y las apps de una sola petición. El servidor creará un `Sampler` por petición.
- **Muestreo en la GPU:** memoria compartida dinámica del tamaño de la fila (más bloques por SM con vocabularios
  chicos, D47), vocabularios mayores de 4096 (hoy lanza `std::invalid_argument`), memoria del host fijada
  (`cudaMallocHost`) y flujos para solapar las copias con el kernel, y las mediciones finales de E11 a E14 con la
  máquina quieta.
- **Memoria de trabajo y caché para el lote:** `runLayers` pide sus vectores temporales en cada llamada. El
  decode por lotes necesita buffers de trabajo reservados una vez (por lote máximo) y un conjunto (pool) de
  `KvCache` reusables con `reset()` en vez de reservar y llenar de ceros una caché por petición.
- **Comparación greedy con casi empates para CUDA:** con otro orden de sumas, dos logits casi iguales pueden
  intercambiar el máximo y el token greedy cambia sin que haya un error. Hace falta una función de comparación
  que acepte un token greedy distinto sólo si la diferencia entre el primero y el segundo logit de la referencia
  es menor que la tolerancia (D14); si la diferencia es mayor, los tokens deben ser idénticos.

## Ideas de experimentos (para la bitácora)
- Tamaño del catálogo: 512, 1024 y 2048.
- Compresión del tokenizador: bytes por token en la Biblia y en el Quijote; tokens por palabra en un
  texto muy distinto (inglés).
