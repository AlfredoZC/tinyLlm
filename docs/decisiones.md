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

### D14. Tolerancia frente a PyTorch: 1e-3 absoluto y relativo, medida en 1,5e-5 (2026-12-15)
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
- **Actualización (D42):** lo que se ordena es el logit dividido por la temperatura y no la probabilidad en float; el
  algoritmo, la estabilidad y el desempate por id menor son los de esta entrada.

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
  **Actualización:** los NaN ya se tratan: P62 (el muestreo de GPU no escribe fuera de la memoria compartida ni devuelve un
  token inválido) y D115 (`validate_sampling_params` exige parámetros finitos).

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

### D90. Un hilo planificador es dueño del modelo y los clientes sólo hablan con una cola (2026-12-17)
- **Decisión:** `Server` (`src/server/server.{h,cpp}`) arranca un único hilo planificador en el constructor. Es el único que llama al
  backend (motor, y con GPU el contexto CUDA). Los hilos cliente llaman a `submit`, que valida y tokeniza el prompt en el hilo del
  cliente (`BpeTokenizer::encode` es `const` y sólo lee: es seguro desde varios hilos), lo mete en una cola y devuelve un
  `std::future<Completion>`. `submit` nunca lanza: todo fallo llega como excepción en el future (`RequestRejected`, `ServerBusy`,
  `ServerStopped`, `InternalError`). Es el diseño de `reference/server_example/tiny_server.cpp`: `Server::submit` mirra su
  `Server::submit` (promise y future, `04_tasks_futures_promises/example_20.cpp`, el error por el future es `example_22.cpp`),
  `RequestQueue` mirra el suyo (monitor con mutex y variable de condición, `07_condition_variables_queue/example_39.cpp`, `41` y
  el cierre de `42`), `Server::schedulerLoop` mirra el suyo (tomar sin esperar, prefill, un paso de decode, sacar las terminadas con
  `std::stable_partition`) y `Counters` mirra `Metrics` (`08_atomics_memory_model/example_43.cpp`). Lo que el ejemplo no tiene y es
  nuestro: la interfaz de backend (D91), el pool de slots (D92), la validación (D93), la capacidad de la cola (D94), el apagado
  con cancelación (D95) y el registro de errores en JSON.
- **Alternativas:** (a) un mutex alrededor del motor y que cada cliente llame a `generate` por su cuenta: serializa todo, no hay
  batching y con GPU varios hilos tocarían CUDA, lo que el enunciado (sección 5) prohíbe; (b) `std::async` o un `ThreadPool` con una
  tarea por petición: cada petición tendría su hilo y su caché pero nadie decide qué entra a un paso de decode, así que no hay
  batching continuo (`09_task_parallelism/example_55.cpp` es el pool que sí usamos, pero dentro del backend de CPU, D99); (c) un bucle
  de eventos con `epoll`: no hay red en este proyecto, los clientes son hilos.
- **Por qué:** el batching continuo exige una sola mano que, entre dos pasos, decida quién entra y quién sale (el diagrama del
  enunciado). El planificador espera en la variable de condición **sólo cuando el batch está vacío** (`take(espaciosLibres,
  batchVacío)`); con trabajo en curso toma lo que haya y sigue. Nadie hace espera activa ni duerme para esperar: las dos esperas
  del servidor (la cola y el informe en vivo) son esperas con variable de condición.
- **Cómo se prueba:** `only_the_scheduler_thread_calls_the_backend` registra los hilos que llaman al backend: exactamente uno, y no
  es el de los clientes. `every_request_answered_exactly_once_with_sixteen_clients` (16 hilos × 5 peticiones).
- **Afecta a:** todo el servidor; `apps/server_demo.cpp` y `bench/bench_server.cpp` usan sólo `submit` y `snapshot`.

### D91. `InferenceBackend`: slots, prefill por lote, decode por lote y el muestreo dentro (2026-12-17)
- **Decisión:** el servidor no conoce `CpuEngine` ni `GpuEngine`; habla con `InferenceBackend` (`src/server/backend.h`):
  `prefill(items, n, primerosTokens)` (corre los prompts y muestrea el primer token de cada uno), `decodeStep(items, n,
  siguientesTokens)` (un paso para `n` peticiones activas, cada una con su slot, su último token y su `Sampler`), `numSlots()`,
  `kvBytesPerSlot()` y `config()`. Implementaciones: `CpuBackend` (D99) y `GpuBackend` (D100). El hilo planificador es el único que
  las llama, así que no llevan locks.
- **Alternativas:** que el backend devuelva los logits y el servidor muestree (la forma "dame sus logits"): obliga al backend de GPU
  a copiar los logits al host aunque vaya a muestrear en la GPU, y deja al servidor depender de dónde viven los logits; un `template`
  sobre el motor (sin funciones virtuales): el costo de una llamada virtual por paso (microsegundos) es nada frente a un paso de
  milisegundos, y la interfaz permite probar el servidor con un decorador (`SpyBackend` en `tests/test_server.cpp`, que detiene al
  planificador dentro de prefill y registra lo que se le pide).
- **Por qué:** el muestreo va en el backend porque la GPU puede muestrear sin sacar los logits (D43); el resultado de una petición
  depende sólo de sus logits y de su `Sampler` (D40), no de dónde se calculó.
- **Afecta a:** `GpuBackend` copiaba los logits al host y `GpuSampler::sampleRequests` los volvía a subir (ver D100). **Actualización:**
  resuelto en D110, los logits se muestrean donde los dejó el motor.

### D92. Un pool de slots de KV reservado una vez; la petición sólo toma y devuelve un número (2026-12-17)
- **Decisión:** el backend crea `numSlots` cachés al construirse (`CpuBackend`: un `KvCache` por slot; `GpuBackend`: un slot del
  motor por slot, todos adquiridos al inicio). El servidor tiene una lista de slots libres (`freeSlots_`, reservada con `maxBatch`
  elementos); al admitir una petición saca un slot, al terminar o fallar lo devuelve. `prefill` reinicia el slot (`KvCache::reset`:
  `length = 0` y la historia de la convolución en ceros, P5), así que un slot reusado no arrastra nada de la petición anterior.
  Durante el servicio estable no se reserva ninguna caché: lo que sí se reserva por petición es el `Sampler` (sus vectores de
  trabajo, ver abajo) y el vector de tokens generados (con `reserve(límite)`).
- **Alternativas:** `engine.newCache()` por petición (cada una reserva y llena de ceros 3,00 MiB); un pool dinámico que crece.
- **Por qué, medido (E39):** `newCache()` 1,8 a 3,0 ms contra `reset()` 0,0002 ms, mediana de 101 repeticiones, con la máquina
  saturada. Para una petición de cientos de milisegundos es poco (1 %), pero el pendiente de diseño del lote pedía un pool y el pool
  además fija la memoria máxima desde el arranque: `maxBatch` × 3,00 MiB, sin sorpresas ni fallos de memoria a mitad del servicio.
- **No resuelto (dicho claro):** `CpuEngine::runLayers` sigue pidiendo sus vectores temporales en cada paso (es el pendiente "Memoria de
  trabajo" de esta bitácora y es código de `src/model/`, que no toqué), y cada `Sampler` reserva su memoria de trabajo la primera vez
  que muestrea. "Sin reservas en el estado estable" vale para las cachés, no para esos temporales. `KvCache::sizeInBytes` cuenta la
  historia de la convolución (18 KiB de 3 MiB); `kvBytesPerSlot` cuenta sólo K y V (P51).
- **Afecta a:** la memoria del batching: 1, 4, 16 y 64 slots son 3, 12, 48 y 192 MiB con el modelo entrenado (E37).

### D93. Qué se rechaza en `submit`, qué se recorta y por qué (2026-12-17)
- **Decisión:** se rechaza con `RequestRejected` (por el future): `maxNewTokens < 1`, parámetros de muestreo inválidos
  (`validate_sampling_params`), prompt vacío, y prompt con más tokens que el contexto. Antes de tokenizar se rechaza también un prompt
  con más bytes que `contexto × (bytes del token más largo)`: ningún prompt más largo cabe, y tokenizar 10 MB cuesta una pasada de
  BPE por fusión (768 pasadas), que un cliente hostil podría pedir sin límite. Un `maxNewTokens` que no cabe **no se rechaza, se
  recorta**: un prompt de `n` tokens deja lugar a `contexto − n + 1` tokens generados (el primero sale del prefill, cada uno de los
  siguientes de un paso de decode en la posición siguiente; es la cuenta de `apps/generate.cpp`), y la `Completion` dice
  `FinishReason::ContextLimit` si el recorte lo puso el contexto y `MaxTokens` si lo pidió el cliente.
- **Alternativas:** rechazar todo `maxNewTokens` que no quepa (obliga al cliente a conocer el contexto y a calcular
  `contexto − n + 1` sobre tokens que sólo el servidor cuenta); lanzar excepciones desde `submit` (cada cliente tendría dos caminos de
  error, uno al llamar y otro en `get`).
- **Por qué:** `generate.cpp` ya recorta con aviso; un servidor que además dice por qué terminó (`finish`) deja al cliente decidir. Los
  mensajes que llegan al cliente son genéricos; el detalle de un fallo interno va al registro en JSON (una línea por evento, con los
  identificadores de las peticiones: es el identificador de correlación).
- **Cómo se prueba:** `bad_requests_are_rejected_through_the_future` (siete rechazos, incluido un prompt de 10 MB), y
  `prompt_that_fills_the_context_gets_one_token_and_longer_requests_are_clamped`: un prompt de exactamente 40 tokens (el contexto
  del modelo de prueba) produce 1 token, y el resultado es igual al de `generate`.

### D94. La cola tiene capacidad: llena, `submit` contesta `ServerBusy` (2026-12-17)
- **Decisión:** `ServerConfig::maxQueued` (por defecto 1024) limita las peticiones que esperan. Con la cola llena, `submit` devuelve un
  future con `ServerBusy`; el cliente decide si reintenta. `queueDepth` (atómico) se incrementa antes del `push` y se deshace si falla,
  para que nunca sea negativo cuando el planificador es más rápido que el cliente.
- **Alternativas:** cola sin límite (la memoria crece con la demanda y la latencia también, sin que nadie se entere); bloquear al
  cliente en `submit` hasta que haya lugar (el cliente deja de poder responder, y viola la regla de que `submit` devuelve de
  inmediato).
- **Por qué:** una cola sin límite convierte una sobrecarga en latencias de minutos; con un límite el cliente se entera. 1024 es una
  cota holgada para las pruebas y el demo (16 clientes), no un número medido: el valor útil depende de cuánta latencia tolera el
  cliente, y se cambia por configuración.
- **Cómo se prueba:** `full_queue_answers_server_busy_and_the_accepted_requests_still_finish` (el planificador detenido dentro de
  prefill con una compuerta de `promise`/`future`, sin dormir; cola de 2; la cuarta petición recibe `ServerBusy` y las tres aceptadas
  terminan; `submitted` cuenta 3, no 4).

### D95. Apagado: `Drain` termina todo, `Cancel` falla todo, y cada promesa se cumple una sola vez (2026-12-17)
- **Decisión:** `stop(modo)` no bloquea: cierra la cola (nadie más entra) y deja al planificador terminando; `join()` espera al hilo;
  `shutdown(modo)` es los dos. `Drain` (el del destructor) atiende todo lo que ya estaba en la cola o en el batch; `Cancel` hace que
  el planificador falle con `ServerStopped` lo que está en la cola y lo que está en el batch. Se puede llamar cualquier número de veces
  y desde varios hilos (el `join` va dentro de un mutex, porque `std::thread::join` desde dos hilos a la vez es comportamiento
  indefinido). Cada promesa se cumple en un único lugar por camino (`complete`, `failSequences`, `failPending`, `refuse`) y una
  petición pasa de la cola al batch moviendo su `unique_ptr`, así que no hay copia que cumplir dos veces; y si el hilo planificador
  muriera por una excepción inesperada, `schedulerMain` cierra la cola y falla lo pendiente. Un `push` y el cierre se ordenan con el
  mismo mutex: una petición aceptada antes del cierre siempre la toma el planificador, una posterior recibe `ServerStopped`.
- **Alternativas:** sólo `Drain` (un servidor ocupado no se puede abortar); sólo `Cancel` (el destructor descartaría trabajo
  aceptado); dejar que el destructor de `std::promise` avise con `broken_promise` (el cliente vería `std::future_error` en vez de un
  error del servidor).
- **Cómo se prueba:** `drain_shutdown_finishes_every_pending_request` (6 peticiones, el planificador detenido, `stop(Drain)`, una
  petición nueva recibe `ServerStopped`, al soltar las 6 terminan con los mismos tokens que el motor solo),
  `cancel_shutdown_fails_every_pending_request_exactly_once` (las 6 fallan con `ServerStopped`, `completed + failed = submitted`,
  profundidad de cola y batch en 0), `clients_racing_with_shutdown_get_a_value_or_server_stopped_never_nothing` (8 clientes que siguen
  enviando mientras se cancela: 80 respuestas de 80), `shutdown_twice_and_from_two_threads_is_harmless`.
- **Mutación:** al quitar a mano `releaseAll()` del camino de cancelación, la prueba seguía pasando: es una redundancia deliberada,
  porque `schedulerMain` repite la liberación al salir. Por eso no cuenta como prueba de ese renglón.

### D96. Métricas: contadores atómicos, una lista de latencias con mutex y los contadores antes que la promesa (2026-12-17)
- **Decisión:** `Counters` (`src/server/metrics.h`) son `std::atomic` actualizados con `fetch_add`: aceptadas, rechazadas, terminadas,
  fallidas, tokens de prompt, tokens generados (el primero de cada petición incluido), pasos de decode, suma de tamaños de batch,
  profundidad de la cola y batch activo. `LatencyLog` guarda la latencia total de cada petición terminada detrás de un mutex (una
  lista que crece no puede ser un atómico; se escribe una vez por petición, no por token). `snapshot()` copia todo; p50 y p95 son
  interpolación lineal entre rangos (la de `numpy.percentile`, para comparar con el lado de Python del informe). Los contadores y la
  latencia se actualizan **antes** de cumplir la promesa, así un cliente que recibe su respuesta ya la ve contada.
- **Alternativas:** todo detrás de un mutex (el costo se mide en E35); contadores `memory_order_relaxed` (medido en E35: la diferencia
  con el orden por defecto es menor que el ruido de la corrida); percentil por rango más cercano (salta de a escalones con pocas
  peticiones).
- **Por qué:** el lector (el informe en vivo) corre mientras los demás escriben; con atómicos no bloquea a nadie. Una instantánea tomada
  con el servidor andando puede estar un paso desfasada entre dos campos (se leen uno por uno); tras el apagado es exacta, y las
  pruebas (`metrics_add_up_after_a_run`) verifican las identidades: `tokensGenerated` = suma de tokens de las respuestas,
  `batchSlotsUsed` = tokens − peticiones (el primer token de cada petición sale del prefill, no de un paso), `submitted` = `completed +
  failed`.

### D97. Cinco marcas de tiempo por petición para poder repartir su tiempo (2026-12-17)
- **Decisión:** `Completion` lleva `submittedAt`, `enqueuedAt`, `admittedAt`, `firstTokenAt` y `finishedAt` (`steady_clock`), y los
  métodos `tokenizeMs`, `queueMs`, `prefillMs`, `decodeMs` y `totalMs`, que suman exactamente el total (prueba
  `completion_timestamps_are_ordered`). El cliente toma la sexta marca cuando `get()` devuelve: `get() − finishedAt` es el costo de
  despertar. Es la respuesta a la pregunta 7 de la sección 6.7 (E38). El ejemplo tenía tres duraciones; con cinco puntos se pueden
  calcular también las que no se pensaron antes.
- **Por qué:** el `prefillMs` de una petición incluye esperar a que terminen los prefills de las otras que entraron en el mismo
  turno (el prefill de varias peticiones nuevas bloquea los pasos de las activas); eso es una consecuencia del batching continuo que el
  desglose deja ver.

### D98. Lo que una petición produce no depende de con quién comparte el batch (2026-12-17)
- **Decisión:** cada petición tiene su `Sampler` (semilla propia, D40) y su slot, y los pasos de los distintos lotes dan los mismos
  logits (el motor de CPU es determinista, también con hilos, D27). El resultado: los tokens de una petición salen iguales a los del
  bucle de `apps/generate.cpp` con la misma semilla, cualquiera que sea el tamaño del batch, el orden de llegada o los hilos.
- **Cómo se prueba (cada una contra una corrida de una sola petición con `CpuEngine`):** greedy con batch 1, 3 y 8 (8 prompts),
  muestreo con temperatura, top-k y top-p con batch 1 y 4 (y los dos resultados entre sí), 16 clientes × 5 peticiones mezclando
  greedy y muestreo, y los tres modos del backend de CPU (D99). Mutaciones probadas a mano (se rompe el código, se corre la suite, se restaura): con el muestreo por defecto en vez del de la
  petición fallan varias pruebas; con el límite de contexto desfasado en uno fallan 2; con los tokens sin contar en las métricas falla 1; si
  una petición rechazada por cola llena se contara como aceptada falla 1; si no se liberara el slot tras un fallo de decode la suite se
  colgaba (el límite de tiempo la cortó).
- **Con la GPU:** el resultado no es idéntico bit a bit al de la CPU (otro orden de sumas, D14, D43): `tests/test_server_gpu.cpp`
  acepta una diferencia de token sólo si los dos logits de la referencia difieren menos de 1e-3. La prueba pasa, pero no registra
  cuántas diferencias de token aceptó por casi empate.

### D99. `CpuBackend`: `IntraOp` o `AcrossRequests` (2026-12-17)
- **Decisión:** el motor de CPU no tiene un decode por lotes, así que el lote es un bucle sobre las peticiones; con más de un hilo hay
  dos formas de repartir. `IntraOp`: cada petición pasa por `CpuEngine` con el pool (CPU-mt de D27), los hilos se reparten la
  petición. `AcrossRequests`: cada petición del paso es un trabajo del pool y corre por un motor secuencial: los hilos se reparten el
  batch (un `future` por petición y se esperan todos al final, como el reparto de `09_task_parallelism/example_50.cpp`; si un trabajo
  lanza, los demás terminan antes de relanzar la primera excepción, porque tienen referencias al llamador). Los dos dan los mismos
  tokens (prueba `cpu_backend_modes_give_the_same_tokens`).
- **Alternativas:** sólo `IntraOp` (con batch 16 usaría 8 hilos para una sola multiplicación de matrices pequeñas, cuando D28 y E5 ya
  mostraron que repartir poco trabajo cuesta más de lo que ahorra).
- **Por qué:** `AcrossRequests` es el análogo en CPU de lo que hace el batching en GPU: a más peticiones activas, más trabajo
  independiente. Medido (E36, E37, preliminar): con 8 hilos y 16 clientes, 336 tokens/s contra 64 del secuencial. `IntraOp` no se midió
  dentro del servidor (sí en `bench_engine`); la prueba sólo comprueba que da los mismos tokens.

### D100. `GpuBackend`: `GpuEngine` y `GpuSampler`, sólo del hilo planificador (2026-12-17)
- **Decisión:** `GpuBackend` (`src/server/gpu_backend.{h,cpp}`) crea un `GpuEngine` con `maxBatch = numSlots = lote máximo` y
  adquiere todos sus slots al construirse. `prefill` corre cada prompt (`GpuEngine::prefill`, cada uno de otra longitud) y muestrea los
  primeros tokens de todos con una llamada de `GpuSampler::sampleRequests`; `decodeStep` llama a `GpuEngine::decodeBatch` con
  todas las peticiones y muestrea con `sampleRequests`. `--device gpu` en una compilación sin `USE_CUDA` falla con un error claro
  (`createBackend`): sin CUDA el motor de GPU es una emulación con hilos pensada para las pruebas, miles de veces más lenta que la CPU.
  El backend compila siempre (no hay `#ifdef` en `gpu_backend.cpp`); sólo `gpuBackendAvailable()` mira `USE_CUDA`.
- **Qué falta y por qué:** `decodeBatch` devuelve los logits al host y `sampleRequests` los sube otra vez; los logits del último paso
  están en la GPU (`GpuEngine::deviceLogits`) y un muestreo directo desde ahí ahorraría ese viaje (tamaño: `maxBatch × 1024 × 4`
  bytes por paso), pero `GpuSampler` hoy sólo acepta logits del host. Es una mejora de `src/sampling/`, que no toqué.
  **Actualización:** resuelto en D110: `GpuBackend` usa `decodeBatchDevice` y `sampleRequestsDevice`, y los logits ya no pasan por el host.
- **Estado de la verificación:** con `-DUSE_CUDA=ON` en la RTX 4050, `test_server_gpu` pasa (4 pruebas: mismos tokens greedy que la
  CPU, reproducible e independiente del lote) y el demo y el benchmark corren en la GPU (E36, E37). Pero `test_gpu_engine` (del
  motor, no mío) dio 10 de 15 pruebas fallidas cuando lo corrí, a las 03:00 del 2026-12-17, con el motor aún en edición por otra
  línea de trabajo: el servidor funciona con él en las pruebas del backend, pero los números de la GPU no se deben dar por
  definitivos hasta que ese test pase. **Actualización:** con el motor terminado, `test_gpu_engine` pasa entero en la RTX 4050 y
  `run_all_tests.sh --cuda` sale sin fallas (E46).

### D101. El demo y el benchmark: opciones, esperas y la etiqueta preliminar (2026-12-17)
- **Decisión:** `apps/server_demo.cpp` y `bench/bench_server.cpp` toman `--device`, `--threads`, `--cpu-mode intra|across`, `--tokens`,
  `--max-batch` (demo), `--clients`, `--seconds`, `--seed` y el muestreo; el demo imprime, con un solo mutex para que ninguna línea
  se mezcle, el encabezado (modelo, backend, batch, KV), una línea de métricas cada `--metrics-ms` (1000 por defecto: batch activo,
  cola, terminadas, tokens/s del último intervalo y promedio, p50 y p95 hasta ahora), cada respuesta a medida que llega (cliente,
  tokens de prompt y generados, tiempos, prompt y texto en una línea) y un resumen con el reparto del tiempo de una petición. `main`
  espera `--seconds` con `wait_for` sobre una variable de condición (no `sleep`). El benchmark escribe el CSV de `bench_common.h` y,
  por defecto, antepone `prelim-` al nombre del escenario (`--preliminary 0` lo quita): mientras otras líneas de trabajo comparten la
  máquina un cuadro de números no debe poder confundirse con el definitivo. 5 corridas y 1 de calentamiento por defecto (una corrida del
  servidor dura segundos; las demás mediciones usan 10 y 3), y la columna `runs` lo dice.
- **Alternativas:** `sleep_for` en `main` (la regla del enunciado es no dormir para esperar); medir sólo la mediana sin dispersión.
- **Qué mide:** el cliente es de ciclo cerrado (envía, espera el future, repite); para 1, 4 y 16 clientes se reparten `max(8, 2 × clientes)`
  peticiones de 32 tokens. En el escenario de batching los clientes son igual al lote máximo, así el batch se llena.

### D50. Kernels del motor en `src/model/kernels/`, una familia por operación, ingenuo y optimizado (2026-12-17)
- **Decisión:** `src/model/kernels/gpu_ops.{h,cu}` tiene una familia de kernels por operación del motor CPU
  (`gpu_embedding_lookup`, `gpu_layer_norm`, `gpu_linear`, `gpu_unembed`, `gpu_causal_conv1d`,
  `gpu_conv_history_update`, `gpu_conv_decode_batch`, `gpu_gelu`, `gpu_residual_add`, `gpu_split_qkv`, `gpu_attention`),
  cada una con `GpuImpl::Naive` (una hebra por salida, lo primero que enseña el curso) y `GpuImpl::Optimized`
  (coalescencia, mosaicos en memoria compartida, reducciones por warp, coarsening, fusión). El motor
  (`src/model/gpu_engine.{h,cu}`) sólo encadena esas llamadas, igual que `CpuEngine` encadena `cpu_ops.h`. Cada
  familia tiene su contraparte en `cpu_ops.h` y su test en `tests/test_gpu_ops.cu`. El nombre sigue la regla de D13:
  `gpu_*` en `snake_case` para lo que imita una función del curso o de `cpu_ops.h`, `camelCase` para la API (`GpuEngine`).
- **Por qué esa carpeta:** estaba vacía y reservada; `GLOB_RECURSE` del CMake recoge los archivos sin tocar nada; separa lo que
  se prueba kernel por kernel (`gpu_ops`) de lo que se prueba contra `CpuEngine` (`gpu_engine`). La alternativa
  `src/model/gpu_*.cu` mezclaría los kernels con el motor.
- **Tamaños de bloque** (razonados, no barridos; lo único que se midió es E16):
  - elementales 256 hebras (64 emulado, 32 desde P35): una hebra por elemento, la ocupación no depende del tamaño mientras
    sea múltiplo de 32 y sobren bloques;
  - LayerNorm 128 hebras por fila: 4 warps, para d_model 256 son 2 elementos por hebra y para 1024 son 8, y el costo es
    una reducción de dos pasos;
  - linear por warp: 4 warps (128 hebras) por bloque, cada warp una fila de W;
  - linear con mosaicos: 16 x 16 (256 hebras), mosaicos de x y de W de 16 x 17 floats (el 17 es el relleno contra
    conflictos de banco), 2 x 1088 B de memoria compartida por bloque;
  - convolución: 128 canales por bloque y 16 tokens por hebra (halo de conv_width - 1 = 3 lecturas por cada 16 tokens, 19 %);
  - atención: 128 hebras por (fila, cabeza), trozos de 256 claves (1 KiB de puntajes en memoria compartida). 128 son 4 warps:
    el máximo head_dim que acepta el kernel (el modelo usa 64).
- **Emulación sin CUDA:** los bloques son más chicos (mosaico 8 x 8, 64 hebras en LayerNorm, atención y convolución, trozo de
  16 claves) por lo mismo que D48: cada hebra es una hebra del sistema y cada barrera gira. Los caminos de varios warps y de
  varios mosaicos siguen ejercitados. El mismo código, con constantes por `BY_BACKEND(gpu, emulado)`.
- **Qué no tiene equivalente en el curso** (dicho también en los comentarios de cada kernel): la LayerNorm (el curso sólo trae
  la suma), GELU, la suma residual, la copia indexada del embedding, la atención con ventana, el historial de la convolución
  (`gpu_conv_history_update`, `gpu_conv_decode_batch`) y el reparto de q, K y V (`gpu_split_qkv`).

### D51. Linear: una hebra por salida, o un warp por fila de W (hasta 8 filas), o mosaicos; el epílogo se fusiona (2026-12-17)
- **Decisión:** Ingenuo: `rows == 1` es `12_matvec.cu` (una hebra por salida) y `rows > 1` es `07_matmul.cu` (una hebra por
  elemento de una rejilla 2D). Optimizado: hasta 8 filas, **un warp por fila de W** (las 32 hebras leen 32 floats seguidos de
  la fila, acumulan y combinan con `__shfl_xor_sync`, como `05_warp_reduce.cu`); con más de 8 filas, **mosaicos** de
  `04_tiled_matmul_boundary.cu` con las dos cargas a lo largo de `in_features` (la vuelta de esquina de `03_corner_turning.cu`
  para la W transpuesta) y el relleno de `05_bank_conflicts_padding.cu`. El warp acumula hasta 8 filas de x en registros
  mientras lee cada valor de W una sola vez: es lo que hace útil al decode por lotes (hasta 8 solicitudes).
- **Fusión:** `gpu_linear` y `gpu_causal_conv1d` reciben un epílogue (`None`, `Gelu`, `AddToOutput`). El optimizado lo aplica
  en el mismo kernel (GELU tras fc1, suma al flujo residual tras la convolución, proj y fc2: 4 kernels menos por capa); el ingenuo ejecuta el kernel elemental separado que reemplaza (con un
  buffer temporal para `AddToOutput`). Así el motor llama igual a las dos versiones y el informe puede comparar las dos versiones completas (E18; el efecto de la fusión sola no se aisló).
- **Por qué 8 filas:** E16. Con 1 a 8 filas el warp gana a los mosaicos en las cuatro formas del modelo (1024 x 4096: 0,067 ms
  contra 0,207 ms con 1 fila y 0,077 contra 0,247 con 8; 256 x 768 con 8 filas: 0,012 contra 0,024) y empata sólo en la forma
  angosta de 1024 -> 256 con 8 filas (0,0370 y 0,0348 ms). Más de 8 no se probó: el arreglo de acumuladores del kernel es de
  8 registros por hebra y con 16 filas el mosaico ya reutiliza W entre filas.
- **Alternativas:** un solo kernel con mosaicos (4 veces más lento con 1 fila, E16); `float4` en las cargas (el kernel por
  warp ya pide 128 B por warp, un acceso completo); cuBLAS (prohibido en el motor).
- **Límite conocido:** el mosaico de 16 x 16 no usa bloques de registros (cada hebra calcula una sola salida), así que el
  prefill de la configuración 1024 x 12 llega a unos 0,6 TFLOP/s (2048 tokens en 1091 ms, E18) y queda lejos del pico de la
  GPU. Es el kernel del curso; una versión con 4 x 4 salidas por hebra es el siguiente paso.

### D52. Tolerancia de los kernels: 1e-4 por elemento, medida en 8e-6 como máximo (2026-12-17)
- **Decisión:** `|gpu - cpu| <= 1e-4 * max(1, |cpu|)` para todo resultado en float de `test_gpu_ops`; los índices y las
  copias (historial de la convolución, reparto de q, K y V, embedding) son exactos. Para el motor completo se usa la tolerancia
  de D14 (1e-3, mismo error con piso de 1).
- **Por qué:** la suma de n términos en otro orden difiere como mucho n * 6e-8 del total de los valores absolutos (1024
  términos: 6e-5, cota que no se alcanza: lo normal es raíz(n) * 6e-8 = 2e-6) y `expf`, `erff` y `sqrtf` de CUDA difieren de
  los de C en pocos ulp (unos 1e-7). Un error de lógica (máscara, desfase, término faltante) cambia el resultado en O(1), cuatro
  órdenes sobre la tolerancia. Medido en la RTX 4050: linear 7,6e-6 (el peor), unembed 3,4e-6, atención 4,2e-7,
  convolución 3,3e-7, LayerNorm 7,8e-7, GELU y suma 1,2e-7; motor contra `CpuEngine`: 5,6e-6 con pesos aleatorios hasta 3
  capas y 300 posiciones, 4,2e-6 con el modelo entrenado (6 capas), contra el 1e-3 de D14.
- **Que los tests detectan errores reales** (mutaciones, P33): desplazar la ventana en uno, quitar el reescalado del softmax en
  línea, usar la fila equivocada de W en el mosaico, no desplazar el historial, cambiar la GELU, la varianza con n - 1 y no
  sumar al residual hacen fallar entre 1 y 11 pruebas cada uno.

### D53. Greedy con casi empates: regla y comprobación (2026-12-17)
- **Decisión:** dos comprobaciones por prompt (`tests/test_gpu_engine.cu`, cabecera del archivo). (1) Con forzado del maestro:
  los dos motores leen la secuencia greedy de la CPU; en cada paso el argmax de la GPU es el de la CPU, o la diferencia entre
  los dos mejores logits de la CPU en ese paso es menor que 1e-3; además los logits cumplen D14 en cada paso. (2) Corrida
  libre: `generateGreedy` produce los 50 tokens de la CPU, o la primera diferencia ocurre en un paso donde la diferencia
  entre los dos primeros logits de la CPU es menor que 1e-3 (después los textos divergen y no se comparan). Una diferencia
  con brecha mayor es un error. En la emulación sólo corre (2), con una capa (cada lanzamiento cuesta milisegundos).
- **Por qué 1e-3:** es la tolerancia declarada de los logits (D14): una GPU que ordena las sumas distinto puede intercambiar
  dos logits que difieren menos que el error numérico; con brecha mayor eso sería un error.
- **Resultado:** 0 casi empates en todos los casos medidos: 50 tokens iguales en 2 configuraciones chicas, 2 medianas con
  contexto 300 (con y sin ventana) y 4 prompts (1, 8, 32 y 128 tokens) del modelo entrenado, en las dos versiones.

### D54. Atención: tres kernels con S en global (ingenuo) o un kernel fusionado con softmax en línea (optimizado) (2026-12-17)
- **Decisión:** Ingenuo = `03_attention_three_kernels.cu`: un kernel escribe los puntajes `S [fila][cabeza][capacity]` en
  memoria global (una hebra por (fila, cabeza, posición)), otro hace el softmax en el lugar (una hebra por (fila, cabeza),
  `02_softmax_kernel.cu`) y otro calcula P·V (una hebra por elemento de la salida). Como S es grande (prefill de 2048 filas con 16
  cabezas: 268 MB) las filas se procesan en trozos que caben en un buffer de hasta 64 MB. Optimizado = un solo kernel por
  (fila, cabeza) sin matriz de puntajes en global: trozos de 256 claves, cada warp calcula el producto punto de una clave
  con lecturas coalescidas y reducción por warp, el máximo y la suma corren en línea (`04_online_softmax.cu`, igual que
  `05_flash_attention.cu`) y el resultado se acumula repartiendo las claves entre grupos de `head_dim` hebras.
- **Caché y ventana:** el kernel lee `[slot][cabeza][capacity][head_dim]` (D15) y, con ventana w, sólo las `w` últimas claves
  (`first = max(0, pos - w + 1)`): el costo no crece con el contexto. Las posiciones fuera de la máscara no se leen nunca (los
  tests las llenan de basura).
- **Respuesta a la pregunta 6.7.3 (qué ahorra fusionar):** los puntajes no pasan por la memoria global: con 2048 filas y
  16 cabezas son 2048 x 16 x 2048 x 4 B = 268 MB de escritura y otros tantos de lectura (más la lectura del softmax) que el
  fusionado no hace. En tiempo (kernel, RTX 4050, preliminar, E17): prefill de 512 filas 4 cabezas 9,95 -> 0,47 ms (21 veces),
  de 2048 filas con 16 cabezas 68,6 -> 25,8 ms (2,7 veces); decode de 64 solicitudes con contexto 2048 y 16 cabezas
  11,1 -> 6,8 ms (1,6 veces). Con una solicitud y contexto de 256 a 2048 empatan o el ingenuo gana (0,19 contra 0,30 ms con
  contexto 2048 y 4 cabezas): el fusionado lanza sólo `cabezas` bloques y no ocupa la GPU.
- **Lo que no se hizo:** el kernel fusionado procesa una consulta por bloque, así que en el prefill cada bloque relee K y V
  desde la caché; `05_flash_attention.cu` tiene un mosaico de consultas que reutiliza los mosaicos de K y V en memoria
  compartida. Y con una sola solicitud en decode hay pocos bloques (16 con 16 cabezas, de 20 SM): partir las claves entre
  bloques ("flash decoding") es el siguiente paso. Quedan en pendientes.
- **Límite:** `head_dim <= 128` (el bloque); el motor lo valida al construirse.

### D55. Pool de cachés KV por solicitud, buffers de trabajo reservados una vez y sin reservas en el decode (2026-12-17)
- **Decisión (cierra los pendientes de buffers de trabajo y pool de `KvCache`):** el constructor de `GpuEngine` reserva en la
  GPU, una sola vez: los pesos (una sola reserva, cada tensor alineado a 256 B, copiados una vez, `weightsUploadMs()`), el
  pool de KV con `numSlots + 1` huecos, el historial de la convolución y los buffers de trabajo para
  `max(maxBatch, maxPrefillTokens)` filas (flujo, normalizadas, salida de la convolución, qkv, q, atención, proyección,
  oculta de 4 d_model, salida del MLP, logits, y para el ingenuo el arreglo de puntajes de la atención). `decodeBatch` no reserva
  nada: copia `tokens | huecos | posiciones` en una sola `cudaMemcpy` de `3 * B` enteros. Un test con `cudaMemGetInfo` comprueba
  que la memoria libre no cambia en 10 pasos.
- **Disposición:** K y V son `[capa][hueco][cabeza][capacity][head_dim]`: dentro de un hueco es la de D15 y un kernel llega al
  hueco de una solicitud con `base + hueco * (cabezas * capacity * head_dim)`. El historial de la convolución es
  `[hueco][capa][conv_width - 1][d_model]`: un `cudaMemset` reinicia un hueco. El hueco extra (el último) es del motor:
  `forward`, `forwardLastLogits` y `generateGreedy` lo usan sin quitar uno a las solicitudes.
- **Memoria (medida):** un hueco del modelo entrenado son 3 MiB (la fórmula de D15: `kvCacheBytes`, comprobada por un test);
  de la configuración 1024 x 12 con contexto 2048 son 192 MiB; con 16 solicitudes son 3072 MiB, con 64 no entra en los 6 GiB de
  la RTX 4050 (12 GiB). Por eso `capacity` es una opción: a contexto 128 el modelo entrenado usa 1,5 MiB por hueco y 96 MiB con
  64 solicitudes.
- **Un solo hilo dueño:** el motor no tiene candados; lo usa el hilo planificador. `acquireSlot` / `releaseSlot` entregan y
  reciben huecos limpios (longitud 0, historial en cero: P5 de la CPU, probado). Dos filas del mismo hueco en un paso, un
  hueco no adquirido, un token fuera del vocabulario, un lote mayor que `maxBatch` o un hueco lleno son errores explícitos
  (`std::invalid_argument` o `std::runtime_error`), no comportamiento indefinido.
- **Alternativas:** un `KvCache` en el heap de la GPU por solicitud con `cudaMalloc` al llegar (reserva en el camino caliente);
  bloques paginados tipo vLLM (más memoria aprovechada, un nivel de indirección en cada lectura de K y V: no hizo falta con
  un contexto de 256); un anillo de `window` posiciones (D15, sigue pendiente).
- **Los logits en el dispositivo:** `deviceLogits()` expone `[maxBatch, vocab]`, para que el servidor muestree sin pasar por el
  host (`gpu_sampling.h` ya trabaja con punteros del dispositivo en `gpu_argmax_rows`).

### D56. Convolución: ventana deslizante en registros, historial en un kernel aparte, decode con una hebra por (solicitud, canal) (2026-12-17)
- **Decisión:** Ingenuo = `05_conv/01_conv1d.cu`, una hebra por salida (t, c). Optimizado: una hebra es dueña del canal `c` y
  recorre 16 tokens seguidos con los últimos `conv_width` valores y el filtro en registros (plantilla por el ancho, 1 a 8,
  para que los bucles se desenrollen): cada entrada se lee una vez en vez de `conv_width` veces. El "halo" de
  `04_conv2d_tiled.cu` es aquí leer `conv_width - 1 = 3` entradas anteriores al empezar un mosaico de 16 tokens, 19 % de lecturas
  de más. El historial se actualiza en otro kernel (una hebra por canal: lee las filas viejas a registros antes de escribir las
  nuevas, sin carrera); el decode por lotes lee y desplaza el historial de cada solicitud en el mismo kernel, porque la hebra
  (solicitud, canal) es la única que toca esa columna.
- **¿Merece un kernel propio la convolución (pregunta 4 de 6.7)?** Sola cuesta 7 a 70 µs (2048 tokens de 1024 canales: 0,072 ms
  optimizada, 0,25 ms ingenua, 3,5 veces, E15) y lo que se fusionó es lo barato: la suma al flujo residual (un kernel menos por
  capa). Fusionarla con la LayerNorm anterior exigiría recalcular la LayerNorm de las 3 filas previas (4 veces el trabajo de
  esa LayerNorm) o intercambiar halos entre bloques; no se hizo. Con pocos tokens (1 a 16) las dos versiones empatan: son
  lanzamientos de 5 a 10 µs.
- **Alternativas:** filtro en memoria constante (`03_conv2d_const_mem.cu`: el filtro es distinto en cada canal, no se
  comparte); mosaicos en memoria compartida con halo (los vecinos de un token están en filas distintas de la misma
  columna, así que cada hebra puede llevarlos en registros).
- **Límite:** `conv_width <= 8` en el kernel optimizado y en el historial (el motor lo valida); el ingenuo sirve cualquier ancho.

### D57. Rangos NVTX con la cabecera del toolkit, sin cambiar el CMake (2026-12-17)
- **Decisión:** `common/nvtx_ranges.h` define `NvtxRange` (RAII) y los nombres `tokenize`, `prefill`, `decode`, `sample`. Usa la
  API en C de NVTX3 (sólo cabeceras: `nvtxRangePushA` y `Pop`, el perfilador se carga por su cuenta), así que no se enlaza nada.
  Con `USE_CUDA` y `nvtx3/nvToolsExt.h` disponible compila los rangos; sin CUDA, o sin la cabecera, es un objeto vacío y las
  llamadas desaparecen. `GpuEngine::prefillInternal` abre `prefill`, `decodeBatch` abre `decode` y el argmax de
  `generateGreedy` abre `sample`. Comprobado con `nsys profile --trace=cuda,nvtx` sobre `generate --device gpu`: aparecen
  `:prefill` (1 instancia, 7,2 ms) y `:decode` (9 instancias, 1,26 ms de promedio).
- **`tokenize` y `sample`:** el motor no tokeniza y el muestreo de `generate` es del llamador, así que `apps/generate` abre
  `tokenize` alrededor de `encode` y `sample` alrededor de cada `sampler.sample`; `nsys stats -r nvtx_sum` sobre
  `generate --device gpu --tokens 10` muestra los cuatro rangos (`prefill` 1, `decode` 9, `tokenize` 1, `sample` 10). El
  servidor debe abrirlos igual (ver el informe).
- **CMake:** no hizo falta tocarlo (la cabecera está en el include del toolkit, que `CUDA::cudart` ya agrega).

### D58. Cómo se mide el motor de GPU y qué filas escribe `bench_gpu_engine` (2026-12-17)
- **Decisión:** un archivo nuevo, `bench/bench_gpu_engine.cpp`, con partes `kernels`, `linear`, `prefill`, `decode`, `nokv`,
  `batch`, `pcie`. Método de D25 (mediana de 10 corridas tras 3 de calentamiento, mínimo y máximo) y CSV de D26. Se rechaza
  sin `-DUSE_CUDA=ON`, como `bench_sampling`.
  - `kernels`: por caso, `gpu-naive-kernel` y `gpu-opt-kernel` (eventos de CUDA alrededor de los lanzamientos, sin esperas en
    medio: P29), `gpu-<impl>-e2e` (copiar todas las entradas al dispositivo, ejecutar y copiar el resultado, `steady_clock`)
    y `cpu-seq` con las funciones de `cpu_ops.h` en las mismas formas. Los casos de CPU de más de 5e8 multiplicaciones-sumas
    usan 3 corridas. Las formas van desde una fila hasta las del modelo de 1024 (hasta 2048 filas, hasta 64 solicitudes por
    lote, contexto 32 a 2048, ventana 0 y 128). Desde P77 (2026-12-18) se miden primero las filas de la GPU de todos los casos y después
    las de la CPU: intercaladas caso por caso, la GPU bajaba sus relojes durante las referencias largas de CPU.
  - `prefill`, `decode`, `nokv`: como `bench_engine`, con filas extra: `-kernels` (eventos de CUDA dentro del paso),
    `-upload` y `-download` (las copias de tokens y logits).
  - `batch`: pasos de B = 1, 4, 16, 64 solicitudes, filas de ms por paso, tokens por segundo (cociente con mínimo y máximo
    intercambiados) y MiB de la caché KV; un lote que no entra en la memoria se omite con un aviso.
  - `pcie`: copia de los pesos (con memoria paginable), construcción del motor (reservas más copia tensor por tensor) y
    bajada de los logits de 1, 4, 16 y 64 filas.
- **Preliminar:** con `--preliminary 1` (por omisión, hasta tener la máquina quieta) cada escenario lleva el sufijo
  `-prelim` y el programa imprime un aviso: esas filas no se pueden mezclar con las finales por su nombre. Se escriben en
  `results/ours/gpu_prelim/`.
- **Límite de la medición:** la máquina tenía una carga de 60 a 110 hilos por 16 núcleos (otras tareas) y una GPU compartida;
  las medianas del decode con un modelo grande saltaban de 4 a 25 ms. Se reportan mediana y mínimo, y las conclusiones se
  apoyan en el mínimo cuando la dispersión lo exige.

### D59. `--device gpu --impl naive|optimized` en `generate` y `bench_engine` (2026-12-17)
- **Decisión:** las dos aplicaciones aceptan `--device cpu|gpu` y `--impl naive|optimized` (sólo con GPU). Sin
  `-DUSE_CUDA=ON`, `--device gpu` es un error de uso (código 2) con un mensaje que lo dice, igual que `bench_sampling`;
  `--threads` con GPU y `--impl` con CPU son errores de uso. `bench_engine` etiqueta las filas `gpu-naive` y `gpu-opt` (hilos
  1) en el mismo CSV; el tiempo de GPU de punta a punta incluye copiar el token y los logits. Para medir un paso de decode a
  un contexto dado sin repetir el prefill, `GpuEngine::setSlotLength` hace lo que `cache.length = L - 1` en la CPU.
- **Tests:** `tests/apps_error_paths.sh` comprueba los valores inválidos, las combinaciones prohibidas, el aviso sin CUDA y, en
  un build con CUDA, que las dos versiones generen el mismo texto (los bytes cero del modelo de ceros).

### D70. Tokenizador en la GPU: la secuencia de tokens se queda en el dispositivo durante todo el entrenamiento (2026-12-17)
- **Decisión:** `src/tokenizer/gpu_bpe.{h,cu}`. `trainBpeGpu(impl, texto, fusiones)` aprende exactamente las fusiones, los
  conteos y la secuencia final de `trainBpe`, y `encodeGpu(impl, fusiones, texto)` da exactamente los tokens de
  `BpeTokenizer::encode`. El texto sube una vez (un byte por token) y un kernel lo ensancha a 16 bits; dos buffers
  de tokens se alternan en cada ronda; la secuencia final baja una vez. Por ronda sólo viajan al procesador el mejor par
  (8 bytes, para decidir la parada de D5 y lanzar la fusión) y el largo nuevo (4 bytes, para dimensionar los lanzamientos
  siguientes). Cada paso es un kernel con versión ingenua y optimizada (D71) y su equivalente en CPU
  (`count_pairs_sequential`, `find_best_pair_sequential`, `merge_pair_sequential`), y el test compara cada uno con el suyo.
  Compila sin CUDA igual que `gpu_sampling` (pasa por `common/cuda_compat.h`); `GpuImpl` es el enum de `gpu_sampling.h`.
- **Alternativas:** (a) la regla de la ronda en el dispositivo: un kernel de una hebra escribe el par ganador en
  `reglas[k]` y la fusión lo lee de ahí, así el procesador espera una sola vez por ronda; se descartó porque la fusión
  ya no sabe si el par es `izquierda == derecha` y habría que lanzar siempre el escaneo de inicios de corrida (D73), que
  cuesta casi lo mismo que el escaneo de banderas, en 767 de las 768 rondas del corpus donde no hace falta (sólo una fusión de `data/tokenizer/merges.txt` tiene `izquierda == derecha`); (b) devolver el texto al
  procesador en cada ronda (copias de 8 MB por ronda, inaceptable); (c) contar sólo los pares de los tokens que cambiaron
  en la ronda anterior (conteo incremental): daría los mismos números pero deja de ser reemplazar una función por su
  versión paralela, y el enunciado compara kernels contra CPU.
- **Por qué:** el texto de la Biblia son 3,9 millones de tokens (7,8 MB como 16 bits) y se hacen 768 rondas; mover los
  tokens costaría más que los kernels. Con los tokens fijos en el dispositivo la ronda es: poner en cero la tabla
  (4 MB), contar, reducir, fusionar.
- **Límites:** el texto tiene menos de 2^30 bytes (los escaneos usan enteros de 32 bits con signo) y el vocabulario es
  `<= MAX_VOCAB_SIZE` como en la CPU; `trainBpeGpu` lanza `std::invalid_argument` si no se cumple. Las fusiones de
  `encodeGpu` se validan como las de `BpeTokenizer` (una fusión sólo usa ids menores que el suyo).
- **Verificado con:** `tests/test_gpu_bpe.cu` (21 pruebas, en la compilación sin CUDA y con CUDA) y, con CUDA, el corpus
  entero con 256, 512 y 768 fusiones comparado con `==` contra `trainBpe` para las dos versiones; además
  `train_tokenizer --device gpu` (naive y optimized) escribe `merges.txt`, `train.bin` y `val.bin` idénticos byte a byte
  a los de la CPU y a los de `data/tokenizer/merges.txt`.

### D71. Las dos versiones de cada kernel del tokenizador: qué cambia en cada una (2026-12-17)
- **Decisión:** `GpuImpl::Naive` es lo que el curso enseña primero y `GpuImpl::Optimized` reemplaza la parte lenta; las dos
  pasan los mismos tests. La tabla "kernel, equivalente en CPU, archivo del curso que imita" está en la cabecera de
  `gpu_bpe.h`.
  - **Conteo:** ingenuo = un átomo global por posición (`07_histogram/02_race_and_atomic.cu`); optimizado = histograma
    privado por bloque en memoria compartida con la coarsening de `05_coarsening.cu` (D74).
  - **Mejor par:** ingenuo = árbol en memoria compartida (`08_reduction/04_shared_memory_kernel.cu`) y dos lanzamientos
    (parciales por bloque y un bloque que reduce los parciales, como `07_two_stage_warp_kernel.cu`); optimizado = reducción
    por warp con `__shfl_xor_sync` (`06_warp_level_kernel.cu`), un máximo por hebra sobre sus bins (`11_coarsened_max_kernel.cu`)
    y un solo `atomicMax` por bloque (`08_multi_block_atomic.cu`): un lanzamiento y sin arreglo de parciales (D72).
  - **Fusión (marcar, escanear, dispersar):** ingenuo = un kernel que escribe las banderas a memoria, escaneo Kogge-Stone
    en memoria compartida (`02_kogge_stone.cu`), un kernel que suma los totales de cada tile y el kernel de dispersión;
    optimizado = las banderas se calculan al cargar el tile (sin arreglo de banderas), escaneo con `__shfl_up_sync`
    dentro de cada warp, y la suma de los totales se hace en el kernel que lee el resultado (D75).
- **Por qué dos:** el informe compara ingenuo contra optimizado (D45) y los números de E25 a E27 dicen cuánto vale cada
  idea; en el conteo la ganancia es chica y está medida, no supuesta.
- **Construcciones que el curso no trae:** la tabla hash en memoria compartida (D74), la clave de 64 bits con el desempate
  (D72) y la paridad de las corridas (D73). Están dichas en la cabecera y en los comentarios de cada kernel.

### D72. Mejor par: una clave de 64 bits cuyo máximo ya es el desempate de D10 (2026-12-17)
- **Decisión:** cada bin se convierte en la clave `(conteo << 32) | (0xffffffff - bin)` con `bin = izquierda * vocab +
  derecha`, y el mejor par es el máximo entero de las claves. Conteo 0 significa "no hay par": se devuelve (0, 0, 0)
  como `find_best_pair_sequential`.
- **Alternativas:** reducir una estructura `(conteo, izquierda, derecha)` con `pair_beats` como operador en cada paso del
  árbol y de los shuffles (3 valores por paso, el doble de registros); dos reducciones, una por el conteo máximo y otra
  por el menor bin con ese conteo (dos pasadas sobre 4 MB).
- **Por qué:** `bin` ordena los pares por `izquierda` y luego por `derecha` porque `derecha < vocab`, así que "menor
  par" es "menor bin", y complementarlo hace que el menor bin dé la mayor clave. El máximo de enteros es asociativo y
  conmutativo y no depende del orden en que terminan los bloques (es el argumento de D33, con un solo entero); también
  evita comparar dos campos en cada paso de un shuffle de 64 bits.
- **`atomicMax` de 64 bits:** CUDA lo trae; `cuda_compat.h` no (sólo `atomicMax` de `int` y `unsigned`), así que en la
  emulación es un bucle de comparar e intercambiar con `__atomic_compare_exchange_n` (P41).
- **Verificado con:** 12 tablas al azar con sólo cuatro valores distintos (casi todo empata) por versión, un empate entre
  dos bins lejanos (decide el menor par), un conteo de 70000 (pasa de 16 bits) y una tabla en cero; cambiar
  `0xffffffff - bin` por `bin` (prefiere el mayor) hace fallar 5 pruebas.

### D73. Fusión paralela con corridas: el desplazamiento dentro de la corrida decide cada par (2026-12-17)
- **Decisión:** la fusión secuencial de D11 toma pares de izquierda a derecha sin solaparse. En paralelo, la posición `i`
  empieza un par si "izquierda derecha" aparece en `i` y no está ya usada:
  - `izquierda != derecha`: nunca está usada (un par que empezó en `i - 1` pediría `entrada[i] == derecha != izquierda`),
    así que se toman todas las apariciones;
  - `izquierda == derecha`: dentro de una corrida de largo `m` que empieza en `s` se toman los desplazamientos 0, 2, 4, ...
    es decir, `i` empieza un par si `(i - s)` es par y hay un siguiente token igual. `s` se obtiene con un escaneo de
    máximo (inclusivo) sobre `i + 1` en las posiciones donde empieza una corrida (`entrada[i] == izquierda` y
    `entrada[i-1] != izquierda`) y 0 en el resto: `s + 1 = escaneo[i]`.
  La bandera de "se conserva" es `i == 0 || !empieza_par(i - 1)`; la posición de salida es el escaneo inclusivo de esa
  bandera, menos 1 (`10_filter/04_flags_scan_scatter.cu`); un token que empieza un par se escribe como el token nuevo y la
  segunda mitad no se escribe.
- **Por qué:** es lo mismo que hace `merge_pair_parallel` de la CPU en sus bordes (D34), pero sin franjas: acá cada
  posición conoce su desplazamiento a través del escaneo de máximo, así que no hay fase 0 secuencial ni arrastre. Es
  **nuevo respecto del curso**: el filtro del curso (`10_filter`) decide por elemento sin mirar a los vecinos; aquí la
  decisión de un elemento depende de la paridad de su posición en una corrida, que es lo que D11 pide para "aaaa" y
  "aaaaa".
- **Cuándo se lanza:** sólo si `izquierda == derecha` (las otras rondas se ahorran 3 a 5 lanzamientos y un pase por 16 MB).
  En las 768 fusiones del corpus de la Biblia pasa en una.
- **Alternativas:** que cada hilo cuente hacia atrás cuántos tokens iguales hay antes (costo cuadrático en una corrida
  larga: "a" repetida 70000 veces, que los tests de la CPU ya usan); un escaneo segmentado con reinicio en cada corrida
  (más código que el escaneo de máximo, que reutiliza el mismo kernel con otro operador).
- **Verificado con:** todas las secuencias binarias de hasta 8 tokens y ternarias de hasta 5 (unidas con un separador, en
  un solo lanzamiento), con los pares (0,1), (1,0), (0,0), (1,1), (2,0) y (2,2); corridas de todos los largos de 0 a 40 y
  de largos que cruzan los tiles y los niveles del escaneo; corridas separadas por otro token. Mutaciones: invertir la paridad
  (`== 0` por `== 1`) hace fallar 6 pruebas; usar `empieza_par(i)` en lugar de `i - 1` en la bandera de "se conserva" hace
  fallar 10.

### D74. Conteo optimizado: el histograma privado de cada bloque es una tabla hash en memoria compartida (2026-12-17)
- **Decisión:** `count_pairs_shared_kernel`. Cada bloque cuenta 4096 posiciones consecutivas (16 por hebra en 256 hilos; las
  hebras consecutivas toman posiciones consecutivas, así que las lecturas son coalescidas) en una tabla de 4096 ranuras
  (clave de 32 bits = el bin, y su conteo) en memoria compartida con direccionamiento abierto y hasta 8 sondeos
  (hash de Knuth: `bin * 2654435761 >> 20`). Al terminar, cada ranura ocupada suma su conteo a la tabla global con un solo
  átomo. Un par que no encuentra ranura en 8 sondeos se cuenta directo en la tabla global, así el resultado no depende
  de que la tabla se llene.
- **Alternativas:** el histograma denso privado de `07_histogram/04_private_shared.cu` (la tabla global tiene
  vocab^2 = 1 048 576 bins = 4 MB; la memoria compartida estática son 48 KB, 12 288 contadores: no entra); una tabla
  global privada por bloque (4 MB por bloque: con 3800 bloques son 15 GB); dividir los bins en rangos y recorrer el
  texto una vez por rango (85 pasadas); `06_most_recent_bin.cu` (acumular en un registro mientras el bin no cambia): en
  texto casi nunca se repite el mismo par en posiciones vecinas.
- **Por qué esta forma:** en un bloque de 4096 posiciones del texto hay pocos pares distintos (unos cientos al principio,
  unos miles al final) comparados con 4096, así que casi todas las posiciones se cuentan con un átomo de memoria
  compartida, y a la tabla global llega un átomo por par distinto y bloque, en vez de uno por posición.
- **Parámetros medidos (E25):** 4096 posiciones y 4096 ranuras dan el menor tiempo de conteo (114,8 ms en 768 rondas); con
  1024 posiciones sube a 119,0 (más bloques, más vaciados) y con 16384 a 149,6 (se llena la tabla y los pares caen al
  global); con 2048 ranuras 119,9 y con 1024 ranuras 124,2. La tabla de 4096 ranuras ocupa 32 KB de los 48 KB.
- **Verificado con:** textos al azar con alfabetos de 2, 40 y 300 tokens y largos que cruzan los bloques, un texto con 10 000
  pares distintos en 20 000 tokens (la tabla se desborda y los pares usan el camino global) y una corrida de 5000 tokens
  iguales (4999 pares solapados, D9). Quitar el camino de desborde (`atomicAdd` global) hace fallar el test del
  desborde. compute-sanitizer racecheck: 0 peligros.

### D75. Escaneo en tiles: un bloque escanea los totales, y el optimizado suma el desplazamiento del tile al leer (2026-12-17)
- **Decisión:** el escaneo inclusivo de `n` valores usa tiles de `bloque x 4` elementos (1024 con 256 hilos): el paso 1 escanea
  cada tile y escribe su total (cada hebra escanea sus 4 elementos contiguos en registros, `05_coarsened_scan.cu`, y el
  bloque escanea los totales por hebra: Kogge-Stone en memoria compartida en Naive, `__shfl_up_sync` por warp en Optimized);
  el paso 2 escanea los totales de todos los tiles con **un solo bloque** que los recorre por trozos arrastrando el
  total acumulado; el paso 3 suma a cada tile el total de los anteriores. En Naive el paso 3 es un kernel
  (`06_hierarchical_scan.cu`); en Optimized no se lanza: el kernel que lee el arreglo (`scatter_kernel`, y las banderas de
  corrida) suma `escaneado[tile - 1]` cuando lee el elemento `i` (`MergeView::run_start_at`).
- **Alternativas:** la recursión de `06_hierarchical_scan.cu` (escanear los totales con más tiles, y sus totales con más):
  para 3,9 M elementos son 3,8 mil totales, y la recursión suma dos lanzamientos y dos pasadas por escaneo; un escaneo de una
  pasada con "dominó" (`07_single_pass_domino.cu`, depende de que los bloques avancen en orden: la emulación de
  `cuda_compat.h` los ejecuta uno a uno y no lo prueba bien).
- **Por qué:** el entrenamiento hace 768 rondas y cada ronda de Naive lanza una docena de kernels: el tiempo de lanzamiento
  (decenas de microsegundos en WSL) es parte importante de la ronda, y quitar lanzamientos y pasadas por 16 MB es
  lo que más baja el tiempo de la fusión (E27). Un bloque basta para los totales porque son `n / 1024`: 3,8 mil para
  el corpus entero, 4 trozos.
- **Verificado con:** tamaños 0, 1, tile - 1, tile, tile + 1, varios tiles y más de tile^2 + tile (tres niveles) para suma y
  máximo, Naive y Optimized, contra `std::inclusive_scan` y un máximo corrido.

### D76. Tamaños en la GPU y en la emulación, y cómo se acota el test sin CUDA (2026-12-17)
- **Decisión:** con CUDA, bloques de 256 hilos, 4 elementos por hebra en el escaneo (tile de 1024) y 256 bloques en la reducción del
  mejor par. Sin CUDA, bloques de 32 hilos (un warp), 2 elementos por hebra (tile de 64) y 16 bloques: la emulación crea un
  hilo del sistema por cada hilo CUDA en cada lanzamiento y cada barrera gira, y con 64 hilos una corrida de
  `test_gpu_bpe` tardaba de 4 a 10 minutos con la máquina cargada. Con un warp y tiles chicos, 3 niveles del escaneo
  aparecen con 4 mil elementos (en la GPU hacen falta más de un millón) y las secuencias cortas cruzan muchos bordes de tile.
  Los caminos que necesitan varios warps (sumar los totales de los warps) corren en la compilación con CUDA y bajo
  compute-sanitizer.
- **Tamaños de las pruebas sin CUDA:** menos fusiones y un prefijo de 1500 bytes del corpus (`TINYLLM_BPE_MERGES`,
  `TINYLLM_BPE_CORPUS_BYTES`; con CUDA el corpus entero y 768), secuencias exhaustivas de hasta 7 tokens (8 con CUDA), y
  el corpus entero con 256, 512 y 768 fusiones sólo con CUDA (`TINYLLM_BPE_FULL=1` lo fuerza sin CUDA: tarda horas). Las
  secuencias cortas se unen con un token separador para que un lanzamiento revise miles de ellas.
- **Medido:** sin CUDA la prueba tarda 23 s con la máquina cargada (carga 50 en 16 hilos); con CUDA, 50 s casi todo en la CPU de
  referencia (6 entrenamientos del corpus entero).

### D77. `--device cpu|gpu --impl naive|optimized` en `train_tokenizer` y `bench_tokenizer` (2026-12-17)
- **Decisión:** las mismas reglas que `generate` (D59): `--device gpu` pide una compilación con `-DUSE_CUDA=ON` (sin ella
  los kernels corren como emulación en CPU y los tiempos no significan nada), `--threads` es sólo para la CPU y `--impl` sólo
  para la GPU (combinarlos es un error de uso, código 2). `--impl` por defecto es `optimized`. `train_tokenizer` imprime los
  tiempos por fase de la GPU (subida, conteo, mejor par, fusión, bajada) y verifica que `encodeGpu` reproduce la secuencia
  del entrenamiento y que decodificar devuelve el corpus, como con la CPU. `bench_tokenizer` escribe el modo `gpu-naive` o
  `gpu-opt` (de punta a punta, con las copias y las lecturas por ronda, como las filas de la CPU) y `gpu-naive-kernel` o
  `gpu-opt-kernel` (sólo el tiempo dentro de los kernels, medido con eventos de CUDA), con la columna `threads` en 1.
  `bench_tokenizer.cpp` conserva sus finales de línea CRLF.
- **Por qué dos filas:** el enunciado pide el tiempo del kernel y el de punta a punta; en la GPU del equipo la diferencia
  entre los dos es de la mitad del tiempo (E30), y verla separada dice qué optimizar.

### D78. La referencia de Hugging Face `tokenizers`: dos modos, porque son dos trabajos distintos (2026-12-17)
- **Decisión:** `reference/bench_hf_tokenizer.py` escribe el mismo formato de CSV que `bench_tokenizer`. Modo
  `hf-bytelevel-regex`: lo que se usa normalmente (`ByteLevel` con su expresión regular: las fusiones no cruzan palabras),
  entrenamiento con 256, 512 y 768 fusiones y codificación del corpus entero. Modo `hf-ourmerges-noregex`: se cargan
  **nuestras** fusiones (`data/tokenizer/merges.txt`, con la tabla byte a carácter de GPT-2) sin la expresión regular, que es
  el mismo trabajo que hace nuestro tokenizador (el texto es una sola secuencia y las fusiones cruzan espacios); la
  biblioteca codifica el corpus entero así en 1,7 s con la máquina quieta (sin la expresión regular no hay caché de palabras)
  y `--noregex-bytes N` permite codificar sólo un prefijo.
- **Resultado de la comparación de ids:** el script compara los ids de la biblioteca (con nuestras fusiones) con nuestros
  `train.bin` y `val.bin` unidos: son **idénticos** en los 1,28 millones de tokens del corpus. La biblioteca aplica las fusiones por
  rango y la nuestra una pasada completa por fusión (D11), así que en general podrían diferir en corridas como "aaaa"; en
  la Biblia no lo hacen. Es una confirmación externa de que la secuencia de tokens es la correcta.

### D110. El muestreo de la GPU lee los logits donde el motor los dejó, sin pasar por el host (2026-12-17)
- **Decisión:** dos puntos de entrada nuevos y el viejo intacto. `GpuEngine::decodeBatchDevice(slots, tokens, count)` hace el mismo paso
  que `decodeBatch` (mismas validaciones y excepciones, mismos kernels en el mismo orden) pero no baja los logits: quedan en
  `deviceLogits()`, filas `0..count-1` en el orden de `slots`, y `decodeBatch` es ahora `decodeBatchDevice` más la bajada.
  `GpuSampler::sampleRequestsDevice(samplers, d_logits, n, vocab, tokens)` hace lo de `sampleRequests` (parámetros y un número `u`
  por petición, sacados del `Sampler` de cada una, D40 y D43) pero el kernel lee `d_logits` en vez de una copia propia: sólo suben
  los parámetros de las filas (16 bytes por fila) y sólo bajan los `n` ids. `GpuBackend::decodeStep` usa el camino nuevo; `prefill`
  sigue con los logits en el host (una vez por petición, no por paso) y `sampleRequests` queda para los benchmarks y las pruebas.
- **Por qué:** D100 dejó anotado el viaje de ida y vuelta: `decodeBatch` bajaba `batch × 1024 × 4` bytes por paso y `sampleRequests`
  los volvía a subir. Una copia por PCIe desde memoria paginable cuesta decenas de microsegundos (D58, E45), del
  orden del kernel de muestreo (E11 y E13: 6 a 39 µs según el lote y el corte), así que quitar dos copias pesa justo en el paso de decode de un lote chico.
- **Por qué no hay carrera:** el motor y el muestreador usan el flujo por omisión de CUDA y `decodeBatchDevice` espera sus kernels
  (`StepClock::stop`, que sincroniza) antes de volver; el lanzamiento del muestreo viene después en el mismo flujo, así que no puede
  leer logits a medias. El nombre `stream` de `GpuEngineBuffers` es el flujo residual del modelo (un buffer de floats), no un flujo de CUDA.
- **Un detalle que importa:** `GpuSampler` guarda el puntero que `run()` lee (`inputLogits_`); `upload` lo apunta a su copia y
  `uploadDevice` al buffer del que llama. Cada subida lo reasigna, así que alternar `sampleRequests` y `sampleRequestsDevice` en el mismo
  objeto no deja un puntero ajeno (hay una prueba de eso) y el buffer de logits propio sólo se reserva si alguien lo usa.
- **Alternativas descartadas:** (1) que `GpuBackend` copie los logits dispositivo a dispositivo al buffer del muestreador: evita tocar
  el muestreador pero agrega una copia y un buffer más de `maxBatch × vocab × 4` bytes; (2) que el motor llame al muestreador:
  acopla `src/model/` con `src/sampling/`, que hoy no se conocen; (3) un solo kernel que haga el decode y el muestreo: mezcla dos
  módulos y no deja medir cada parte.
- **Pruebas:** `test_gpu_sampling` compara, token por token y con el estado del generador al final, el camino con logits del
  dispositivo contra el del host con ambas versiones (`Naive` y `Optimized`), tres semillas (1, 99, 12345), lotes de 1, 2, 7, 16 y 64 filas,
  20 pasos y una mezcla de peticiones greedy y muestreadas con cortes distintos; `test_gpu_engine` comprueba que
  `decodeBatchDevice` deja bit a bit los mismos logits que devuelve `decodeBatch` y avanza los slots igual; y una prueba de rechazos
  (logits nulos, vocabulario mayor que el límite). `test_server_gpu` (4 pruebas, mismos tokens greedy que la CPU) pasa sobre el camino
  nuevo. Sin CUDA las mismas pruebas corren con una semilla y lotes de 1 y 3 filas.
- **Estado:** `test_gpu_engine` pasa 17 de 17 en la RTX 4050 con CUDA; D100 anotaba 10 de 15 fallidas con el motor aún en edición.

### D111. `CpuEngine` no reserva memoria en cada paso: un juego de buffers por hilo, reservado la primera vez (2026-12-17)
- **Decisión:** los buffers de trabajo de `runLayers` (la corriente residual, la salida de cada normalización, `qkv`, `q`, la atención,
  la proyección, la capa oculta del MLP, el scratch de las puntuaciones, y la fila normalizada final de `lastLogits`) viven en una
  estructura `thread_local` de `cpu_engine.cpp`. Se reservan la primera vez que ese hilo corre un paso y se reutilizan en toda llamada de
  cualquier motor en ese hilo. Sólo crecen: un buffer guarda el tamaño de la llamada más grande hasta ahora (un paso de decode necesita una
  fila; un prefill del contexto entero, lo máximo) y cada llamada usa sus primeros `n` floats. `runLayers` y `lastLogits` toman punteros
  (`float*`), no `std::vector<float>&`. Un paso de decode de CPU-seq hace una sola reserva de memoria: el vector de logits que
  `decodeStep` devuelve por valor (API que no cambié).
- **Por qué por hilo y no en el motor ni por tamaño de lote:** los métodos del motor son `const` y `CpuBackend` en modo
  `AcrossRequests` (D99) llama al mismo motor desde varios hilos del pool con cachés distintas; un buffer en el motor sería una carrera
  de datos entre esas peticiones, y uno por tamaño de lote no resuelve eso. Un hilo no corre dos pasos a la vez, así que su juego
  no se comparte. Los trabajadores del pool de `IntraOp` no llaman a `runLayers`: el hilo que llama es dueño del scratch y se lo pasa
  a `attention_parallel` como antes (una fila por trabajador).
- **Por qué es seguro reutilizar sin limpiar:** ninguna función de `cpu_ops.h` lee su salida antes de escribirla entera (se comprobó
  con las pruebas de igualdad `==` entre CPU-seq y CPU-mt, que pasan sin tocar, y con las de PyTorch).
- **Costo:** memoria retenida por hilo, `≈ 14 × tokens × d_model × 4` bytes en el prefill más grande que ese hilo hizo. Con el modelo
  entrenado (contexto 256, d_model 256) son unos 3,7 MiB por hilo. Con la configuración 1024 × 12 y un prefill de 2048 serían unos
  117 MiB por hilo, pero esos modelos sólo se miden con un hilo.
- **Alternativas descartadas:** (1) los buffers dentro de `KvCache` (un juego por petición): crece con el número de slots
  (el servidor reserva un `KvCache` por slot) aunque sólo un puñado esté activo a la vez; (2) un `Workspace&` que el llamador pasa
  explícito: cambia la firma de `prefill`/`decodeStep` en el motor, el backend, los benchmarks y las apps por el mismo resultado;
  (3) un mutex alrededor de un juego en el motor: serializa el modo `AcrossRequests`.
- **Pruebas:** `test_cpu_engine` reemplaza `operator new` en el binario de la prueba y cuenta: tras los primeros pasos, cada
  `decodeStep` hace exactamente una reserva (los logits devueltos) y un segundo prefill del mismo largo también una. Antes de la
  corrección las dos pruebas fallaban. Las pruebas `parallel_engine_gives_the_same_logits_*` (CPU-mt `==` CPU-seq, con 1, 2, 3, 8 y
  16 hilos y la atención partida) y `test_server` (incluye `across`) pasan sin cambios.

### D112. `run_all_tests.sh`: tamaños reducidos sin CUDA, pruebas de GPU de a una, y dos modos más (2026-12-17)
- **Decisión:** (1) sin CUDA, las pruebas emuladas (`test_gpu_sampling`, `test_gpu_engine`, `test_gpu_ops`, `test_gpu_bpe`,
  `test_server_gpu`) corren con `TINYLLM_GPU_TEST_SMALL=1` y, en `test_gpu_bpe`, `TINYLLM_BPE_MERGES=12`,
  `TINYLLM_BPE_CORPUS_BYTES=1500` y `TINYLLM_BPE_FULL=0` (los valores que ya tenía como predeterminados sin CUDA, ahora explícitos y que
  un valor exportado por quien llama reemplaza). Ese `TINYLLM_GPU_TEST_SMALL` en la emulación recorta los lazos: 2 pasos de decode en
  vez de 5, 2 + 2 + 1 pasos de decode por lote en vez de 6 + 6 + 2 (siguen estando el orden de filas distinto del de slots, el
  slot reutilizado y el lote de uno), y 10 tokens greedy en vez de 50 (los 50 los corre `--cuda`; y los 50 contra PyTorch los corre
  `test_cpu_engine`). (2) CMake pone la etiqueta `gpu` a las pruebas que lanzan kernels y el script corre primero `ctest -LE gpu -j` y
  después `ctest -L gpu` de a una: cada prueba emulada ya usa todos los núcleos con una hebra por hebra de CUDA y barreras que
  giran, y juntas se pisan. (3) `--cuda` corre todo a tamaño completo (sin las variables). (4) `--tsan` sigue con `setarch -R`, ahora cuenta que
  `test_server` corrió (si no, falla), y por omisión deja fuera `test_gpu_*` (`TINYLLM_TSAN_SKIP`, antes vacío): sus kernels
  emulados bajo TSan tardan horas y el código de hilos del servidor está en `test_server` y `test_server_gpu`, que sí corren.
  (5) `--sanitizer` es nuevo: `compute-sanitizer` con `memcheck` (más `--leak-check full`), `racecheck`, `initcheck` y `synccheck`
  sobre las pruebas de GPU del build CUDA, tamaños reducidos (24 fusiones y 3000 bytes en el tokenizador, porque con la GPU real los
  valores predeterminados son 768 y el corpus entero, y `compute-sanitizer` frena de 20 a 100 veces). (6) Los directorios de build son
  `build`, `build-cuda` y `build-tsan` y se cambian con `TINYLLM_BUILD_DIR`, `TINYLLM_CUDA_BUILD_DIR` y `TINYLLM_TSAN_BUILD_DIR`. (7) Cada paso
  que falla se anota y el script sigue; al final imprime la lista y sale con 1 (antes `set -e` cortaba en la primera). (8)
  `tests/test_framework.h` imprime lo que tarda cada prueba, para ver cuáles dominan. (9) En `test_gpu_sampling`, con `TINYLLM_GPU_TEST_SMALL` y en la GPU real, el barrido aleatorio usa 200 filas por tamaño y no 20000 (con `racecheck`, 20000 filas por tamaño no terminaban en una hora); `TINYLLM_SWEEP_ROWS` sigue mandando.
- **Por qué:** el enunciado (secciones 5 y 8) pide que `run_all_tests.sh` exista y que el proyecto compile sin CUDA, y quien corrija
  lo va a correr en una máquina sin GPU: tiene que terminar en minutos, no en horas. Los tiempos medidos están en E46.
- **Alternativas descartadas:** no emular nunca (que las pruebas de GPU se salten sin CUDA): pierde la prueba de que la fuente compila y
  se comporta igual como C++; reducir los tamaños dentro de cada prueba sin variable: no deja que `--cuda` y `--sanitizer` elijan.

### D113. `apps_error_paths.sh` cubre `server_demo`, `train_tokenizer --device` y `bench_tokenizer` (2026-12-17)
- **Decisión:** el script recibe como tercer y cuarto argumento `server_demo` y `bench_tokenizer` (CMake los pasa) y comprueba:
  `--clients 0`, `abc` y `99999`; `--max-batch` en 0, `-4`, `1.5` y `100000`; `--seconds`, `--tokens`, `--threads` en 0; `--device tpu`;
  `--cpu-mode` inválido; `--temperature nan`; `--seed -1`; opción desconocida y opción sin valor (todos exit 2); un modelo que falta, unas
  fusiones que faltan y un tokenizador de 257 tokens contra un modelo de 256 (exit 1); y `--device gpu` sin CUDA, que es un fallo de
  ejecución (exit 1, "USE_CUDA") y no un error de línea de comandos porque los argumentos están bien. En `train_tokenizer` y
  `bench_tokenizer`: `--device tpu`, `--impl fast`, `--impl naive` sin `--device gpu` y `--threads 2` con `--device gpu` (exit 2) y
  `--device gpu` sin CUDA (exit 2, "USE_CUDA"); con CUDA, `train_tokenizer --device gpu` con ambas versiones aprende las mismas
  fusiones que la CPU (`cmp`). Una corrida válida de `server_demo` de un segundo en CPU (y en GPU con CUDA).
- **Por qué fallaba la corrida válida de `server_demo` al principio:** ver P61: el modelo de ceros del script tiene contexto 4 y el demo
  manda frases de unos 50 bytes sin fusiones, así que el servidor las rechaza todas (correctamente) y el demo sale con 1. La corrida
  válida usa ahora un segundo modelo de ceros con contexto 128; los casos rechazados siguen con el de contexto 4.

### D114. Modos de GPU en `scripts/bench_ours.sh` (2026-12-17)
- **Decisión:** `--gpu-engine`, `--gpu-sampling`, `--server`, `--gpu-tokenizer`, `--gpu` (los cuatro) y `--all` (cpu_seq, el barrido de
  hilos y `--gpu`, uno tras otro). Compilan en `build-bench-cuda` (Release, `USE_CUDA=ON`; `BENCH_CUDA_BUILD_DIR`) y escriben un CSV, un
  log, `environment.txt` y `all.csv` por directorio: `results/ours/gpu_engine/`, `gpu_sampling/`, `server/` y `gpu_tokenizer/`
  (`BENCH_GPU_OUT_ROOT` cambia la raíz). Cada comando lleva `--runs 10 --warmup 3`, la mediana de 10 corridas o más que pide 6.2
  (los de muestreo `--runs 30` porque cuestan microsegundos); esperan, como los de CPU, a que el promedio de carga baje de 2,5.
  `--preliminary` es 0 salvo `BENCH_PRELIMINARY=1`. `--gpu-tokenizer` incluye `reference/bench_hf_tokenizer.py` (el venv
  `~/venvs/tinyllm`, o `BENCH_PYTHON`) para la comparación con `tokenizers`. `--plan-only` sólo imprime los comandos.
- **`--smoke`:** una corrida por caso, tamaños mínimos y un corpus de 20 KB, en un directorio temporal que se borra; comprueba que cada
  comando arranca y escribe su CSV, y no mide nada. Es lo que se corrió acá (no se corrieron las mediciones).
- **Riesgo:** el entrenamiento de BPE ingenuo en la GPU sobre el corpus entero, 10 corridas más 3 de calentamiento, puede tardar mucho;
  `bench_tokenizer --case-runs train:768=3` lo baja si hace falta (la columna `runs` queda en el CSV).

### D115. Correcciones de la revisión de seguridad que tocan el servidor y el muestreo (2026-12-17)
- **Decisión:** (1) `validate_sampling_params` exige que `temperature` y `top_p` sean finitos además de no negativos y no NaN (el
  servidor ya rechaza por esta función: una temperatura infinita aplana todos los logits y un `top_p` infinito no corta, las dos son un error
  de quien pide, no un ajuste); la prueba `bad_requests_are_rejected_through_the_future` tiene tres casos más y `invalid_parameters_and_sizes_are_rejected`
  dos. (2) `Server::admit` saca el slot de la lista libre después de construir el `Sequence`, no antes (si la construcción lanzaba, el slot
  se perdía para siempre), y en el `catch` contesta con `InternalError` a las peticiones que aún no se habían convertido en `Sequence`, que
  quedaban con la promesa rota. (3) El `logSink` y el callback de `MetricsReporter` van dentro de `try/catch(...)`: un callback que lanza en el
  hilo planificador o en el del reporte habría llamado a `std::terminate`. (4) El cliente de `server_demo` ya no reenvía de inmediato una petición
  fallida: espera su petición más antigua en vuelo (`future.wait()`, la espera del futuro) o, si no tiene ninguna, una espera con
  tiempo sobre una variable de condición que `main` interrumpe al terminar (no un `sleep`, regla de la sección 5); antes, contra una cola llena
  o contra un modelo que rechaza todo, daba 190.000 a 818.000 rechazos por segundo. (5) `CpuBackend::prefill` y `decodeStep` rechazan con
  `std::invalid_argument` un lote que repite un slot, como `GpuEngine` (dos peticiones sobre un mismo `KvCache` a la vez es una carrera en
  `AcrossRequests`); el planificador nunca lo hace, es una defensa para quien use el backend directamente. (6) `torch.load(...,
  weights_only=True)` explícito en `reference/bench_torch.py`, `export.py` y `train.py`; los tres formatos (`model.pt` de `export/trained` y
  `ckpt.pt` con el estado del optimizador) cargan así. (7) `.gitignore` ignora `scratch*/`. (8) Los NaN del muestreo de GPU: P62.
- **Por qué:** son los hallazgos de la revisión de seguridad previa al cierre; cada uno tiene su prueba o su comprobación donde aplica
  (`test_server`: rechazos y el backend con slot repetido en los dos modos de CPU; `test_cpu_engine`/`test_sampling`; el resto, a mano).

### D116. Notebook de Colab generado por un script, no editado a mano (2026-12-17)
- **Decisión:** `notebooks/tinyllm_colab.ipynb` lo genera `scripts/make_colab.py`, igual que hace el curso con `ec2/make_colab.py`. El
  notebook clona el repo (rama `dev`), compila `build` (sin CUDA) y `build-cuda` (`-DUSE_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75` para la T4),
  rearma corpus, tokenizador (768 fusiones) y modelo con los mismos scripts del repo, corre `run_all_tests.sh --cuda` y `--sanitizer`, las
  mediciones (`bench_torch.sh` y `bench_ours.sh --gpu`; `--all` con `MEDIR_TODO = True`, porque CPU-seq y el barrido de hilos tardan
  horas y en 2 núcleos no muestran la escala), una demo corta del servidor y el informe, y copia `results/` a Drive.
- **Por qué:** el profesor autorizó medir en la máquina local (RTX 4050, sm_89), pero el enunciado pide que el proyecto corra en Colab. Un
  notebook escrito a mano se desincroniza de los scripts; generado desde un `.py` se revisa como código y cada celda llama a un script del repo,
  así la verdad de qué se corre vive en el repo y no duplicada en el notebook. Alternativa descartada: celdas con los comandos copiados de los
  scripts (dos lugares que mantener).
- **Pendiente:** no se ejecutó en Colab. Los tiempos en una T4 serán distintos (sm_75, 16 GB, CPU de 2 núcleos), por eso los números del
  informe son los de la máquina local.

### D130. Sesión de medición final: cómo se corrió y qué se acordó con la máquina (2026-12-17)
- **Decisión:** una sola sesión con la máquina ociosa (carga 0,5 a 1,2 al empezar cada grupo; la GPU en 0 %): primero se compiló todo
  (Release, `build-bench` sin CUDA y `build-bench-cuda` con `-DUSE_CUDA=ON`, las dos que usa `scripts/bench_ours.sh`), después se
  midió un grupo a la vez con `scripts/bench_ours.sh` sin argumentos (CPU-seq), `--sweep` (hilos 1, 2, 4, 6, 8, 12, 16) y `--gpu`
  (motor, muestreo, servidor, tokenizador y Hugging Face); luego `scripts/bench_torch.sh` y, al final, los perfiles. Nada se compiló ni
  se corrió en paralelo con una medición. La carga de cada grupo está en la primera y última línea de su `.log`
  (`load before` / `load after`); el promedio de 1 minuto que se ve (1,0) es el propio benchmark ocupando un núcleo.
- **Corridas:** 10 corridas tras 3 de calentamiento en todo salvo lo que el plan de `bench_ours.sh` recorta por tiempo (columna `runs`
  del CSV): los prefill de 512 a 2048 tokens de los modelos grandes en CPU-seq y CPU-mt de 1 a 4 hilos corren con 3 a 8 corridas y 1 de
  calentamiento (un prefill de 2048 tokens del 1024 x 12 tarda 130 s en CPU-seq); Hugging Face, 3 corridas en el entrenamiento; el servidor,
  10 corridas de 1 a 2 s. No hizo falta `--case-runs` en la GPU: el entrenamiento ingenuo de 768 fusiones sobre el corpus entero tarda
  0,28 s, así que las 10 corridas y las 3 de calentamiento caben.
- **Tiempo:** de 06:21 a 09:57 el script `bench_ours.sh`: CPU-seq 1 h 57 min, barrido de hilos 1 h 22 min, GPU 17 min (3 h 36 min en total, los prefill de 2048 tokens en CPU son casi todo); PyTorch unos 35 min; perfiles y mediciones adicionales unas 2 h.
- **Resultados:** `results/ours/{cpu_seq,cpu_mt,gpu_engine,gpu_sampling,server,gpu_tokenizer}/`, `results/torch/`, `results/scoreboard.csv`,
  `results/profiles/`, `results/environment.txt`. Los CSV preliminares de `results/ours/gpu_prelim/` siguen en su lugar porque
  `report/build.py` los usa para marcar "preliminar"; las filas finales ganan sobre las preliminares con el mismo escenario, caso y modo.
- **Lo que se midió fuera del script** (mismo programa y mismas opciones, la máquina ociosa): atención de prefill con N = 1024 (P70), S2 con 16 solicitudes a contexto 2048,
  el servidor con CPU de 8 hilos entre peticiones y los dos demos de 60 s (`results/ours/server/`), las fases del tokenizador de la GPU (`phases_*.log`), `bench_pair_counting`
  (`results/ours/cpu_mt/pair_counting.log`), el top-k, el greedy de vocabularios grandes y el barrido de E10 (`results/ours/gpu_sampling/extra_topk_greedy.log`, `e10_sweep.log`) y `compute-sanitizer`
  (`results/profiles/compute_sanitizer.log`). Las filas que son de un CSV están agregadas a los `all.csv` de su carpeta.
- **Después de la sesión:** las 580 filas de la GPU de `results/ours/gpu_engine/kernels.csv` se volvieron a medir el 2026-12-18 con el benchmark corregido y
  el mismo comando de `bench_ours.sh`, porque la sesión las había medido intercaladas con las referencias de CPU (P77); las filas CPU-seq son las de la sesión.

### D131. Cómo se arma el marcador S1 a S7 y qué se compara con qué (2026-12-17)
- **Decisión:** `scripts/make_scoreboard.py` lee los CSV de la sesión y escribe `results/scoreboard.csv`: una fila por caso, con "nuestro
  mejor" (el menor tiempo entre CPU-seq, CPU-mt con el mejor número de hilos, GPU ingenua y GPU optimizada), Torch-CPU con ese mismo número de
  hilos, Torch-GPU eager, Torch-compiled y la razón (mayor que 1 = nuestro motor es más rápido; en S7, tokens/s, es nuestro / Torch).
- **Composiciones que no son una búsqueda directa:**
  - S1 y S2 en la GPU: el paso de decode de `bench_gpu_engine` (de punta a punta, sin muestreo) más el kernel de top-p de `bench_sampling`
    para ese lote; PyTorch incluye el muestreo en cada paso y nuestro motor lo hace sobre los logits donde quedaron (D110). Es una suma de
    dos medianas, no una corrida de los dos juntos (el muestreo no está dentro del paso que mide `bench_gpu_engine`); la suma sobreestima un poco
    porque el decode de punta a punta ya incluye bajar los logits, que el muestreo de D110 no baja.
  - S2 con 16 solicitudes: corrida adicional de `bench_gpu_engine --part batch --batches 16 --batch-context 2048` (paso de 16 solicitudes, ms por
    paso); el motor de CPU no tiene paso por lotes, así que las columnas de CPU quedan vacías y la comparación con Torch es ms por paso de 16 tokens.
  - S4: nuestro kernel de atención de prefill (16 cabezas de 64, N consultas y N claves) con eventos contra `scaled_dot_product_attention`
    con q, K y V ya en la GPU; sin proyecciones de ningún lado. N = 1024 salió de la corrida adicional de P70.
  - S5: nuestro kernel de top-p con eventos contra la función de muestreo de PyTorch con los logits ya en la GPU; la fila de punta a punta
    del nuestro (con las copias de los logits) va aparte.
  - S6: Hugging Face `tokenizers` en la CPU (`results/torch/cuda.csv`, modo `cpu`, 3 corridas) en las columnas de PyTorch.
  - S7: el servidor con 16 clientes (prompts de 5 a 9 tokens, 32 tokens nuevos por petición, lote continuo) contra el lote estático de 16 de
    `bench_torch.py`. Como la carga no es la misma, `bench_torch.py` ahora acepta `--s7-prompt` y `--s7-new`: se midió con prompt 8 y 32 tokens
    nuevos (la carga igualada) y con 64 y 64 (la del marcador de `bench_torch.py`); el marcador trae las dos filas.
- **Alternativas:** comparar siempre de punta a punta con copias (S4 y S5 quedarían en contra del nuestro por una copia que PyTorch no hace);
  medir S1 como una sola corrida de motor más muestreo (habría exigido tocar `bench_gpu_engine`, fuera del alcance de la sesión).

### D132. Perfilado en WSL2: qué da cada herramienta y de dónde sale cada número del roofline (2026-12-17)
- **Decisión:** `scripts/profile_gpu.sh` (capturas) con `scripts/profile_summary.py` y `scripts/profile_nsys_report.py` (tablas y gráficos).
  - **Nsight Systems** con `--trace=cuda,nvtx`: de nuestro motor, `generate` con una solicitud (modelo entrenado, prompt de 64 tokens, 64 tokens
    nuevos, top-p) y `server_demo` con 16 clientes; de PyTorch, `reference/profile_torch.py` (el lazo de S7 con los mismos nombres de rango),
    eager y compilado, lote 1 y 16. En WSL2 no graba los kernels de la GPU (P71): quedan los rangos NVTX y las llamadas de la API de CUDA.
    Los tiempos de GPU de PyTorch salen de `torch.profiler` (CUPTI, que sí funciona) y los de nuestro motor de `ncu`.
  - **Nsight Compute** funciona en WSL2 sin cambios de permisos (`ncu --clock-control none`, para que las duraciones sean las reales y no las de
    reloj base): `generate --device gpu` con 542 tokens de prompt sobre el 1024 x 12 (un prefill y dos pasos de decode), ingenuo y optimizado, y sobre el
    modelo entrenado. Métricas: duración, bytes de DRAM leídos y escritos, FLOP (`fadd + fmul + 2 ffma`, instrucciones a nivel de hilo),
    ocupación lograda (`sm__warps_active`), registros, rejilla y bloque.
  - **Techos** (`results/profiles/roofline_ceilings.csv`): cómputo FP32 = 20 SM x 128 x 2 x 2,557 GHz (mediana del reloj de SM que vio `ncu`) =
    13,1 TFLOP/s (12,1 con el reloj de 2,355 GHz que declara CUDA); memoria: 192 GB/s de hoja (8001 MHz x 2 x bus de 96 bits / 8, atributos del
    dispositivo) y 169 GB/s medidos con una copia de 512 MiB de dispositivo a dispositivo (PyTorch, eventos, bytes leídos más escritos). El roofline
    usa el medido. El reloj máximo que informa `nvidia-smi` (3105 MHz) no se usa: no es el que sostiene la GPU bajo carga.
- **Gráfico:** `results/profiles/roofline.png` (kernels del 1024 x 12 con al menos 20 us por fase, prefill y decode, ingenuo y optimizado).
- **Alternativas:** abrir las capturas en Nsight Systems de Windows (la instalada es la 2022.4, más vieja que la 2025.1 de WSL; no se probó) o contar los FLOP
  y los bytes a mano (6.6 lo pide sólo si `ncu` falla; acá funciona y se usó).

### D133. Lo que se agregó del lado de PyTorch (2026-12-17)
- **Decisión:** `reference/bench_torch.py` ya cubría `torch.compile(mode="reduce-overhead")` (S1 a S5), `scaled_dot_product_attention` (S4), el prefill y el
  decode en los tamaños del marcador, el lote estático de 16 (S7) y Hugging Face (S6). Se agregó: (1) S3 con prompts de 32 y 128 (antes sólo 512 y 2048),
  para igualar los tamaños de 6.2; (2) S7 también compilado (el paso de decode con `torch.compile`; la posición de la caché es un entero que cambia en cada paso,
  así que se compila una especialización por posición y el calentamiento la paga: `cache_size_limit` sube a 2 x tokens nuevos); (3) `--s7-prompt` y `--s7-new`
  (D131). `scripts/bench_torch.sh` mide CPU con 1, 2, 4, 6, 8, 12 y 16 hilos (antes sin 6 y 12) para comparar con el mismo N que CPU-mt.
  `reference/profile_torch.py` es nuevo (D132). El formato del CSV no cambió.
- **Nota:** el decode compilado de S7 emite "skipping cudagraphs due to mutated inputs" (la caché se escribe en el lugar): `reduce-overhead` no usa grafos de CUDA ahí
  y el resultado compilado es menos que lo que da en S1 (E57).

### D134. Segunda sesión de medición: lo que faltaba para el informe (2026-12-19)
- **Decisión:** una sesión corta en la misma máquina para cerrar los huecos de datos que encontró la auditoría del informe: (1) el motor de GPU
  sobre los cinco modelos de escalado que no tenían filas de GPU (`scale_512x6`, `512x12`, `768x6`, `768x12`, `1024x6`; sólo `1024x12` estaba
  medido), con el mismo comando que el grupo `scale_1024x12` de `scripts/bench_ours.sh`; (2) PyTorch en GPU (S2 y S3, eager y compilado) sobre
  esos mismos cinco modelos; (3) el cruce GPU contra CPU del tokenizador en función del tamaño del corpus (prefijos de 0,25, 0,5, 1 y 2 MiB y el
  corpus entero); (4) la distribución de la latencia por petición del servidor, que `bench_server` medía pero sólo resumía en p50 y p95 (opción
  nueva `--latencies PATH`); (5) la salida de `./run_all_tests.sh --tsan` guardada como evidencia (`results/tests/tsan.log`).
- **Cómo se corrió:** una medición a la vez, nada compilando al lado; antes de cada corrida, espera hasta que el promedio de carga de 1 minuto
  baje de 1,0 y el de 5 minutos de 2,5 (más estricto que el 2,5 de `bench_ours.sh`, por P73 y la lección de medir después de una suite
  pesada); la carga antes y después queda en cada `.log`; los logs pasan por `scripts/sanitize_paths.sh`. Binarios Release de `build-cpumt-cuda`
  (con la corrección de P77) y `build-cpumt`. 10 corridas tras 3 de calentamiento en todo. Las filas nuevas del motor se agregaron al final
  de `results/ours/gpu_engine/all.csv` y `scripts/make_scoreboard.py` vuelve a dar `results/scoreboard.csv` idéntico byte a byte (los casos
  llevan el nombre del modelo y sólo `scale_1024x12` emite filas S2/S3). Los CSV de PyTorch de estos modelos llevan el nombre del modelo delante
  del caso (`scale_512x6: prompt 32`), como los del motor, para que nunca compartan clave con las filas de `results/torch/cuda.csv`, que el
  cargador de `report/build.py` lee sin `all.csv`. Las filas del tokenizador y del servidor quedan en carpetas con `all.csv` y no se agregaron
  a él: son una serie aparte (otro corpus y otro formato). Los casos de PyTorch que no entraron en la memoria de la GPU en un solo proceso
  (P78) se corrieron con dos ayudantes que ahora están en `reference/`: `s2_driver.py` (un caso de S2 en su propio proceso, con las mismas
  funciones de `bench_torch.py`) y `s2_fill_driver.py` (el mismo paso con la caché llenada al azar).
- **Por qué:** el informe citaba tendencias de escalado sólo con CPU, un cruce del tokenizador con un solo tamaño de corpus y latencias sin su
  distribución; cada hueco se cierra con el mismo programa y las mismas opciones que la sesión final, así las filas nuevas se pueden poner al
  lado de las viejas. Los problemas de esta sesión están en P78 a P80 y los resultados en E63 a E67.

### D135. Las mediciones de la segunda sesión pasan a los scripts y al notebook (2026-12-19)
- **Decisión:** lo que D134 corrió con comandos sueltos queda en los scripts que llama el notebook de Colab, para que el notebook
  reproduzca todas las tablas del informe (entregables de la consigna). `scripts/bench_ours.sh --gpu-engine` mide los seis modelos de
  escalado (antes sólo `scale_1024x12`) y el grupo `s2_batch16_ctx2048` (S2 con lote 16 del marcador, que `make_scoreboard.py` lee y que
  ningún script generaba); `--server` agrega `concurrency_cpu_across8` y `batching_cpu_across8` (las filas `cpu-across-8` del informe,
  que también se habían corrido a mano) y `latencies_gpu_summary` y `latencies_cpu_mt_summary`, que escriben
  `latencies_gpu.csv` y `latencies_cpu_mt.csv` con `--latencies` (el resumen va a `latencies_*_summary.csv`, porque `--latencies` y `--csv`
  no pueden ser el mismo archivo); el modo nuevo `--corpus-sweep` (incluido en `--gpu`) arma los prefijos de 0,25, 0,5, 1 y 2 MiB cortados
  en el último salto de línea (los mismos bytes que en D134: 261.970, 524.117, 1.048.489 y 2.097.095) y el corpus entero, mide GPU naive y
  optimizada, CPU con 1, 4 y 6 hilos (`CORPUS_SWEEP_THREADS`) y Hugging Face, y escribe `gpu_tokenizer/corpus_sweep.csv` y
  `cpu_mt/tokenizer_corpus_sweep.csv`. `scripts/bench_torch_scale.sh` (nuevo) mide PyTorch en la GPU sobre los otros cinco modelos, cada
  caso en su proceso (P78), con la caché al azar sólo si el lote 16 con prefill falla, y une las partes en `results/torch/scale_<cfg>_cuda.csv`
  con el nombre del modelo delante del caso. El notebook llama a `bench_torch_scale.sh` y a `profile_gpu.sh` (instala `nsight-systems-cli` si
  falta); `profile_gpu.sh` compila `generate` y `server_demo` en `build-bench-cuda` (antes suponía que ya estaban), y una captura de `ncu`
  que falla por permisos se omite con un aviso en vez de cortar el script (la consigna, sección 6.6, pide en ese caso calcular ancho de
  banda y FLOP/s con las cuentas propias).
- **Cambio de comportamiento:** cada grupo de `bench_ours.sh` reescribe sólo su CSV y su log, y `all.csv` une, en el orden de los grupos,
  los CSV de los grupos del modo que están en la carpeta (así una corrida con `BENCH_ONLY` no lo vacía), menos `kernels_cpu_mt` y
  `latencies_*`, que nunca estuvieron en él; antes cada modo borraba todos los `.csv` y `.log` de su carpeta y unía todos los CSV que
  encontraba, lo que borraba los archivos de otras series (`corpus_sweep.*`, `latencies_*`) al repetir un modo. Con esta regla, unir los CSV
  de grupo guardados da exactamente las mismas filas que los `all.csv` guardados de `gpu_engine` (1446), `gpu_sampling` (168), `server` (81)
  y `gpu_tokenizer` (33).
- **Verificación:** `--plan-only --gpu` lista los comandos de D134; `--smoke` de `--server`, `--corpus-sweep` y del grupo `scale_512x6` de
  `--gpu-engine` terminan con código 0 sin tocar `results/`; `bench_torch_scale.sh` sobre `scale_512x6` en una carpeta temporal da las mismas
  12 filas que `results/torch/scale_512x6_cuda.csv` (mismos casos y modos), con medianas a menos de un 13 % de las guardadas (la máquina no
  estaba en reposo: carga de hasta 1,9). Los números del informe no se volvieron a medir.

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

### P50. Un script de edición escribió finales de línea CRLF y una mutación de prueba "no aplicó" (2026-12-17)
- **Síntoma:** `diff` entre `server.cpp` y su copia mostraba el archivo entero distinto, y un `sed` con `$` al final de la expresión no
  encontraba nada: la mutación de la prueba de cancelación parecía "sobrevivir" (26 pruebas pasadas) cuando en realidad no se había
  aplicado.
- **Causa:** un script de Python corrido en Windows reescribió `server.cpp` y `server.h` con CRLF (`open(...).write` traduce `\n`).
  Es el mismo problema que P19 en otros archivos.
- **Solución:** `sed -i 's/\r$//'` sobre mis archivos; los scripts de edición ahora abren con `newline=''` y escriben con
  `newline='\n'`. Se verificó con `file src/server/* tests/test_server*.cpp` (ninguno con CRLF).
- **Cómo evitarlo:** después de cualquier edición con Python desde Windows, `file` sobre lo editado; y una mutación que "pasa" se
  vuelve a comprobar con `diff` antes de creer que la prueba no la ve.

### P51. `kvBytesPerSlot` contaba cosas distintas en la CPU y en la GPU (2026-12-17)
- **Síntoma:** `gpu->kvBytesPerSlot() == cpu->kvBytesPerSlot()` fallaba en `test_server_gpu` con CUDA.
- **Causa:** `CpuBackend` devolvía `KvCache::sizeInBytes()` (K, V y la historia de la convolución, 3,02 MiB) y `GpuEngine::kvBytesPerSlot`
  devuelve sólo K y V (3,00 MiB, la fórmula de D15).
- **Solución:** `CpuBackend::kvBytesPerSlot` usa `kvCacheBytes(config, capacidad)`: las dos columnas de "memoria de la KV cache" del
  informe miden lo mismo. La prueba de la CPU comprueba que es menor que `sizeInBytes()`.
- **Cómo evitarlo:** una cantidad que se compara entre implementaciones se define una vez; la prueba que las compara la encontró.

### P52. Las mediciones del servidor se tomaron con la máquina saturada (2026-12-17)
- **Síntoma:** `uptime` durante las corridas: load average 66 a 113 en 16 CPU lógicas (otras líneas de trabajo compilando y probando);
  un prefill de 10 tokens tardó 91 a 112 ms, cuando D30 mide fracciones de milisegundo por paso.
- **Causa:** varias compilaciones (incluida la de CUDA) y pruebas corriendo a la vez.
- **Consecuencia:** todos los números de E35 a E39 son preliminares, con las tablas rotuladas `prelim-`. Sirven para la forma de las
  curvas (flat en CPU secuencial, crece con el batch en GPU), no para el valor absoluto. Hay que repetirlos con la máquina quieta.
- **Cómo evitarlo:** como en P20, mirar `uptime` y `ps` antes de medir y guardar el load en el registro de la corrida.

### P30. Un `cudaMalloc` fallido dejaba su error pendiente y el siguiente lanzamiento lo informaba como suyo (2026-12-17)
- **Síntoma:** `bench_gpu_engine --part batch` con la configuración 1024 x 12 y 64 solicitudes imprimía "batch 64 skipped,
  cudaMalloc: out of memory" (bien) y la corrida siguiente moría con `error: kernel launch: out of memory` en el primer
  kernel de otro motor que sí cabía.
- **Causa:** `cudaMalloc` devuelve el error y además lo deja como "último error"; `launch_checked` pregunta con
  `cudaGetLastError()` después de lanzar y recibía ese error viejo.
- **Solución:** el constructor de `GpuEngine` llama a `cudaGetLastError()` al capturar la excepción, después de liberar lo ya
  reservado. Test: `an_engine_that_does_not_fit_in_the_device_fails_cleanly_and_the_next_one_works` (pide 100000 huecos, espera
  `std::runtime_error` y comprueba que otro motor hace un prefill); sin la corrección el programa de pruebas aborta.
- **Cómo evitarlo:** después de capturar un fallo de `cudaMalloc`, vaciar el error pendiente antes de seguir.

### P31. El benchmark de CPU guardaba referencias a un vector que crecía y terminaba en silencio (2026-12-17)
- **Síntoma:** `bench_gpu_engine --part kernels` escribía 4 filas del primer caso (embedding) y terminaba como si hubiera
  acabado, sin mensaje ni las otras 700 filas.
- **Causa:** `CpuBuffers::add` devolvía una referencia al último arreglo de un `std::vector<std::vector<float>>`; al agregar el
  siguiente, el vector reasignaba y las referencias anteriores (`tok`, `pos`) quedaban colgando: un acceso inválido en la
  corrida de la CPU.
- **Solución:** `arrays.reserve(16)` (nunca hay más de 6 por caso) con un comentario del porqué. Verificado: 705 filas del CSV de
  kernels.
- **Cómo evitarlo:** una función que devuelve una referencia a un elemento de un vector no puede dejarlo crecer después.

### P32. `compute-sanitizer --tool initcheck` encontró una copia desde memoria sin inicializar (2026-12-17)
- **Síntoma:** `test_gpu_ops` bajo initcheck: 384 errores "Uninitialized access ... on access by cudaMemcpy source" en
  `gpu_time_copy`; memcheck, racecheck y synccheck sin errores.
- **Causa:** `gpu_time_copy(..., to_device = false)` copiaba al host un buffer recién reservado con `cudaMalloc`, sin
  escribirlo antes (el tiempo medido no cambia, pero es una lectura de memoria sin inicializar).
- **Solución:** `cudaMemset(device, 0, bytes)` después de reservar. Verificado: 0 errores en las cuatro herramientas, en los
  dos programas de pruebas.

### P33. Las pruebas del motor no detectaban que faltara el reescalado del softmax en línea (2026-12-17)
- **Síntoma:** una mutación a propósito (quitar `accumulator *= rescale` del kernel de atención fusionado) hacía fallar 1 prueba de
  `test_gpu_ops` y 0 de `test_gpu_engine`. Otro problema del mismo ejercicio: mi primer script de mutaciones usaba un patrón con una `/`
  sin escapar para la LayerNorm, la sustitución no se aplicó, y "0 pruebas fallan" no significaba nada.
- **Causa:** el reescalado sólo actúa cuando hay más de un trozo de 256 claves y los modelos de prueba del motor no pasaban de 180
  posiciones. En el script, no verifiqué que el archivo hubiera cambiado.
- **Solución:** un caso del motor con 280 posiciones de prefill y 15 pasos de decode (contexto 300) y, en modo corto
  (`TINYLLM_GPU_TEST_SMALL=1`), uno de 280 posiciones; el script avisa si la mutación no cambió el archivo. Se volvieron a
  correr las siete mutaciones: todas detectadas (D52).
- **Cómo evitarlo:** una prueba que cubre un camino se valida cambiando el código; y el script que cambia el código comprueba
  que lo cambió.

### P34. Un error de uso se anunciaba después de errores de ejecución (2026-12-17)
- **Síntoma:** `tests/apps_error_paths.sh`: `generate --impl naive` (CPU) y `generate --device gpu --threads 2` salían con código 1 en lugar de 2.
- **Causa:** las combinaciones inválidas se comprobaban después de codificar el prompt, y el prompt por defecto (15 tokens) no cabe
  en el contexto de 4 del modelo de ceros de la prueba, así que el error de ejecución llegaba primero.
- **Solución:** esas comprobaciones corren justo después de leer la línea de comandos.

### P35. El test del motor sin CUDA tardaba más de una hora con la máquina cargada (2026-12-17)
- **Síntoma:** `test_gpu_ops` emulado tardó 4 min 26 s con una carga de 100 y la primera versión de `test_gpu_engine` más de 20 min sin
  terminar (como P25). Con los cambios de abajo: `test_gpu_engine` 15 min 36 s con carga de 70 a 100 (el CPU en `sys` pasa en barreras que
  giran) y `test_gpu_ops` 27 s con carga de 30.
- **Causa:** cada lanzamiento crea una hebra del sistema por hebra del bloque y cada barrera gira (`cuda_compat.h`); un paso de decode
  son unos 40 lanzamientos y el test hace cientos de pasos.
- **Solución:** bloque elemental de 32 hebras en la emulación, el greedy de 50 tokens con 1 capa y sólo la corrida libre, 5 pasos de
  decode en vez de 10, y los modelos de 300 posiciones, el entrenado y el greedy forzado sólo en una GPU real (`REAL_GPU`).
  `TINYLLM_GPU_TEST_SMALL=1` acorta también las pruebas en GPU para `compute-sanitizer` (20 a 100 veces más lento).

### P40. La prueba del tokenizador sin CUDA tardaba de 4 a 10 minutos y dejaba las 16 hebras de la máquina girando (2026-12-17)
- **Síntoma:** `test_gpu_bpe` sin CUDA: 132 s la primera vez, luego 605 s y 267 s con la máquina cargada (carga de 60 a 110
  en 16 hilos); `ps` mostraba el programa con 1650 % de CPU y `sys` de 26 minutos: casi todo era crear hilos y girar en las
  barreras.
- **Causa:** la emulación de `cuda_compat.h` crea un hilo del sistema por cada hilo CUDA en cada lanzamiento y cada barrera
  gira con `yield`; la primera versión de la prueba lanzaba una fusión por secuencia corta (más de 20 000 fusiones de 8 a
  12 lanzamientos con bloques de 64 hilos).
- **Solución:** (1) las secuencias cortas se unen con un token separador y se revisan en un solo lanzamiento (unas pocas
  fusiones comprueban todas las secuencias binarias de hasta 7 tokens y ternarias de hasta 4, con todas las alineaciones
  respecto de los tiles); (2) sin CUDA el bloque es de 32 hilos y el tile de 64 elementos, así que tres niveles del escaneo
  aparecen con 4 mil elementos (D76); (3) menos fusiones y un prefijo de 1500 bytes del corpus, con variables de entorno para
  subirlos. Resultado: 23 s con la máquina cargada.
- **Cómo evitarlo:** contar los lanzamientos antes de escribir una prueba para la emulación (cada uno crea tantos hilos del sistema como hilos CUDA
  tiene el bloque, y con la máquina cargada eso son decenas de milisegundos) y juntar casos pequeños en un lanzamiento. Además, un proceso de prueba lanzado en
  segundo plano con un `| tail` no muestra nada hasta terminar: se lanzó dos veces el mismo y hubo que matarlos con
  `kill -9` (el aviso normal no los detuvo). Mirar `ps` antes de volver a lanzar.

### P41. `cuda_compat.h` no trae `atomicMax` de 64 bits y los kernels compartían memoria entre bloques sin reiniciarla (2026-12-17)
- **Síntoma:** al compilar sin CUDA el kernel del mejor par daba "no matching function for call to atomicMax(unsigned long long*,
  unsigned long long)"; con CUDA compila.
- **Causa:** la emulación sólo define `atomicMax` para `int` y `unsigned`. Además `__shared__` es `static` en la emulación y los
  bloques se ejecutan uno tras otro con el mismo almacenamiento, así que un kernel que lea memoria compartida antes de
  escribirla ve el valor del bloque anterior (en la GPU vería basura).
- **Solución:** `atomic_max_key` usa `atomicMax` con CUDA y un bucle de comparar e intercambiar con `__atomic_compare_exchange_n`
  sin CUDA; todos los kernels de este módulo inicializan su memoria compartida (la tabla hash la llena de `EMPTY_SLOT` y la
  pone en cero antes de la primera barrera). `cuda_compat.h` no se tocó.
- **Cómo evitarlo:** inicializar siempre la memoria compartida dentro del kernel, y probar con `compute-sanitizer
  --tool initcheck`.

### P42. Dos pasos de `wsl.exe` que parecían fallar sin causa: el `$` se expande afuera y `/tmp` no es el mismo (2026-12-17)
- **Síntoma:** `wsl -- bash -c 'for p in $(pgrep ...); do kill $p; done'` daba "syntax error near unexpected token" y el
  programa seguía vivo; un archivo CSV escrito en `/tmp` "desaparecía"; `--impl $impl` llegaba vacío al programa.
- **Causa:** el intérprete de Windows expande `$(...)` y `$variable` antes de pasar el comando a `wsl`; y la `/tmp` de Git Bash y
  la `/tmp` de WSL son carpetas distintas.
- **Solución:** los comandos con variables van en un archivo `.sh` (con prefijo del trabajo) que se ejecuta con
  `wsl -- bash <archivo>`, y las salidas que hay que conservar se escriben en una carpeta del proyecto o de trabajo, no en `/tmp`.
- **Cómo evitarlo:** no poner `$` en la línea de comandos de `wsl`.

### P60. Las pruebas de GPU emuladas tardaban de 10 a 12 minutos cuando la máquina estaba cargada (2026-12-17)
- **Síntoma:** `test_gpu_engine` sin CUDA tardó 705 s la primera vez que lo corrí y no terminaba en 15 minutos con dos copias a la vez;
  con la máquina quieta, la misma prueba, ya recortada, 106 s. `uptime` mostraba un promedio de carga de 130 a 180 en 16 CPU lógicas
  (otras líneas de trabajo corriendo sus propias pruebas emuladas al mismo tiempo).
- **Causa:** la emulación (`common/cuda_compat.h`) lanza un hilo del sistema por hebra de CUDA y las barreras giran: cada prueba usa los 16
  núcleos por sí sola, y varias a la vez (o `ctest -j`) se quitan el procesador unas a otras mientras sus hebras esperan en la barrera. No
  es una fuga ni un fallo del motor: el tiempo crece más que lineal con la carga.
- **Solución:** (1) las pruebas con la etiqueta CMake `gpu` corren de a una (`ctest -L gpu`) y las demás en paralelo (D112); (2)
  `TINYLLM_GPU_TEST_SMALL=1` recorta los lazos de la emulación; (3) `test_framework.h` imprime lo que tarda cada prueba.
- **Cómo evitarlo:** mirar `uptime` y `ps` antes de medir una duración, y no lanzar dos pruebas emuladas a la vez. Una duración tomada con carga
  es una cota superior, no una medida (E46).

### P61. La corrida válida de `server_demo` en `apps_error_paths.sh` fallaba con exit 1 (2026-12-17)
- **Síntoma:** `FAIL: server_demo ... --clients 2 --max-batch 4 --tokens 2 --seconds 1 -> exit 1, expected 0`; a mano, el demo imprimía
  `request failed: the prompt is longer than the context of 4 tokens` y `0 answered, 0 failed, 190042 rejected` en un segundo.
- **Causa:** no era un fallo del servidor ni una carrera, sino una comprobación que dependía del modelo de prueba: el modelo de ceros del script
  tiene contexto 4 y el demo manda frases de unos 50 bytes (un token por byte, sin fusiones), así que el servidor las rechaza todas con razón
  (D93) y el demo sale con 1 porque hubo peticiones fallidas. Además, al rechazarse de inmediato, cada cliente reenviaba sin parar:
  190.000 rechazos en un segundo (arreglado con la espera de D115).
- **Solución:** un segundo modelo de ceros con contexto 128 para las corridas que deben salir bien; los casos de error siguen con el de contexto 4.
- **Cómo evitarlo:** una comprobación de "sale con 0" tiene que decir qué entrada necesita; y un cliente de prueba de carga que reintenta debe esperar.

### P62. Logits NaN en el muestreo de GPU: escritura fuera de la memoria compartida, empates inconsistentes y un token inválido (2026-12-17)
- **Síntoma:** (revisión de seguridad) con una fila de logits todos NaN y `top_k = 5`, `select_top_k` escribía `p[INT_MAX]` (corrupción
  silenciosa de memoria compartida) y devolvía el token 2147483647; con varias claves NaN, el orden `Naive` daba peligros de `racecheck` (las
  líneas del ordenamiento por enumeración) y un token distinto en cada corrida. En el servidor, una sola fila así hacía fallar todo el lote.
- **Causa:** `comes_first` con una clave NaN es falso en las dos direcciones, así que ningún elemento "viene antes" de otro: el orden de
  enumeración asigna el mismo puesto a dos elementos y se pisan; y el bloque de selección marca lo ya elegido con NaN y toma como "mejor"
  el índice `INT_MAX` cuando todo el resto es NaN, sin comprobar. La CPU no tiene el problema de memoria (no hay memoria compartida) pero tampoco
  da un resultado con sentido: la fila entera de NaN contamina la suma y el sorteo cae al último puesto con peso (token `vocab - 1`, y 12 en una
  fila con tres NaN en mi prueba); no hay un comportamiento de la CPU que igualar, sólo uno que no rompe nada.
- **Solución:** (a) `softmax_stats` guarda `-INFINITY` donde el logit escalado es NaN, así que las claves son un orden total; (b)
  `select_top_k` no escribe cuando el mejor índice es `INT_MAX`; (c) `GpuSampler::download` comprueba que cada token está en `[0, vocab)`
  y lanza `std::runtime_error` si no; (d) pruebas con filas todo NaN, con tres NaN, con `+inf`, todo `-inf` y normales, `Naive` y `Optimized`, `top_k` 0, 1, 5,
  32 (selección) y 33, 40 (orden completo), dos corridas iguales entre sí, el token nunca en una posición NaN si hay otra con peso, y las filas
  normales con el token de la CPU, y el lote con una fila NaN: las otras filas igual que la CPU. `racecheck` sobre `test_gpu_sampling`: sin peligros.
  Un NaN pasa a ser un logit que nunca sale mientras otro token tenga peso; una fila sin ningún logit utilizable contesta un token del vocabulario, siempre el mismo.
- **Cómo evitarlo:** cualquier clave que entre a una ordenación o a una selección tiene que ser un orden total: sanear en la entrada, no
  en cada comparación; y todo índice que sale de un `argmax` de bloque se comprueba contra su centinela antes de indexar.

### P70. La lista de atención de prefill de `bench_gpu_engine` no tenía N = 1024 (2026-12-17)
- **Síntoma:** al armar S4 (N de 512 a 2048) el CSV de `kernels` tenía 512 y 2048 pero no 1024; `make_scoreboard.py` falló con `KeyError` en
  `attention_prefill queries 1024, heads 16x64, context 1024, window 0`.
- **Causa:** la lista `{32, 128, 256, 512, 2048}` de las formas de `attention_prefill` en `bench/bench_gpu_engine.cpp`.
- **Solución:** se agregó 1024 a la lista (una línea del benchmark, no del motor), se recompiló `bench_gpu_engine` y se corrió una vez
  `--part kernels --ops attention_prefill` con las mismas opciones de la sesión (carga 0,9); las 20 filas de N = 1024 se agregaron a
  `results/ours/gpu_engine/kernels.csv` y `all.csv`. Las demás filas no se repitieron.
- **Cómo evitarlo:** contrastar las formas de un benchmark con los tamaños que pide el escenario (S4) antes de la sesión de medición.

### P71. Nsight Systems en WSL2 no graba los kernels de la GPU (2026-12-17)
- **Síntoma:** `nsys stats --report cuda_gpu_kern_sum` dice "SKIPPED: ... does not contain CUDA kernel data" en todas las capturas, con
  `--trace=cuda,nvtx`, con `--cuda-event-trace=false` y con `--cuda-graph-trace=node`; el `.sqlite` no tiene las tablas `CUPTI_ACTIVITY_KIND_KERNEL` ni
  `_MEMCPY`; sí tiene `NVTX_EVENTS` y `CUPTI_ACTIVITY_KIND_RUNTIME` (llamadas de la API).
- **Causa:** Nsight Systems 2025.1.3 con el controlador 576.80 bajo WSL2 sólo captura el lado de la CPU de CUDA. `torch.profiler` (CUPTI) y `ncu` sí ven la GPU.
  La versión de Nsight Systems de Windows es la 2022.4 (más vieja; no se probó con las capturas de WSL).
- **Solución:** los rangos NVTX y las llamadas de la API salen de `nsys`; el tiempo de GPU de PyTorch, de `torch.profiler` (`--chrome-trace` de
  `reference/profile_torch.py`); el de nuestro motor, de la suma de las duraciones de `ncu` (`ncu_metrics.csv`). El gráfico de línea de tiempo muestra
  rangos NVTX, lanzamientos, copias y sincronizaciones de la CPU; no hay carril de GPU para nuestro motor. Esto es una limitación, no un defecto del proyecto.
- **Cómo evitarlo:** en una sesión con Linux nativo o Colab el mismo `scripts/profile_gpu.sh` debería grabar los kernels.

### P72. `UnboundLocalError: cannot access local variable 'torch'` en el S7 compilado (2026-12-17)
- **Síntoma:** `bench_torch.py --only S7` terminaba con el error en `torch.randint`, justo después de los S3 que sí corrían.
- **Causa:** `import torch._dynamo` dentro de `serving_scenario` hace que `torch` sea una variable local de toda la función.
- **Solución:** `import torch._dynamo as dynamo` (mismo cambio en `profile_torch.py`). Se encontró con una corrida corta de prueba (1 corrida, 1 de calentamiento) antes de la sesión larga.
- **Cómo evitarlo:** probar con `--runs 1 --warmup 1` cada cambio de un script de medición antes de lanzarlo completo.

### P73. Una medición se lanzó con el promedio de carga alto después de una corrida de 16 hilos (2026-12-17)
- **Síntoma:** el primer S7 igualado de PyTorch (GPU) se corrió con `load average` de 11,9 (la corrida de PyTorch en CPU con 16 hilos acababa de terminar) y dio
  mínimo y máximo muy separados (4796 a 5430 tokens/s eager). También: en `scripts/bench_torch.sh` la corrida de 16 hilos empieza con carga 2,4 (el
  promedio de 1 minuto de la de 12 hilos), por debajo del umbral de 2,5 del script pero por encima de 1,5.
- **Causa:** el umbral del script es 2,5 y el PyTorch de CPU con muchos hilos deja un promedio de 1 minuto alto durante un par de minutos.
- **Solución:** se descartó y se repitió esperando carga menor que 1,2 (`wait_quiet` de los scripts de perfil y de las corridas manuales). Las filas de 16 hilos de
  PyTorch CPU se citan como inestables (E2, E58) en cualquier caso.
- **Cómo evitarlo:** los scripts de medición nuevos esperan carga < 1,2; el de `bench_ours.sh` y `bench_torch.sh` conservan 2,5 (para no cambiar la sesión a medias).

### P74. Cuatro tropiezos de herramientas al lanzar scripts en WSL desde Windows (2026-12-17)
- **Síntomas y causas:** (a) `wsl -e bash -c '... <<"EOF" ... $(date) ...'` creó el script en `/tmp` pero uno no se creó (comillas dentro de comillas): el comando
  contestó "started" y el archivo no estaba; (b) `pkill -f meas_san.sh` mató también el `bash -c` que lo ejecutaba porque su línea de comandos contiene el nombre; (c) el filtro
  `grep -i error` de la salida de `compute-sanitizer` dejó pasar "max error 0" de las pruebas y `head -5` cerró la tubería (exit 141, SIGPIPE); (d) dos compilaciones del mismo
  objetivo lanzadas a la vez chocaron (`gmake ... failed`) y dejaron sin compilar `test_gpu_engine` y `test_gpu_bpe`.
- **Solución:** escribir los scripts con la herramienta de archivos y copiarlos, matar por PID, filtrar por `ERROR SUMMARY|RACECHECK SUMMARY|tests, N failed`,
  una sola compilación a la vez. Ver también P42.

### P75. El gráfico de línea de tiempo del servidor no terminaba (2026-12-17)
- **Síntoma:** `profile_nsys_report.py` tardaba más de 8 minutos en `ours_b16` (6 s de servidor: 427 mil lanzamientos, 12 mil sincronizaciones).
- **Causa:** una llamada a `broken_barh` por evento y una ventana de 6 s; además la ventana de "toda la captura" incluía la carga del modelo, que no es parte de la solicitud.
- **Solución:** la ventana va del primer `prefill` al último `decode` o `sample`, y las capturas de más de 200 ms muestran 100 ms del medio y un recorte de 8 ms.

### P76. Los CSV nuevos de `results/` rompían el cargador de `report/build.py` (2026-12-17)
- **Síntoma:** (previsto antes de generar el informe, comprobado con una simulación del cargador) `load_results()` lee todo `results/**/*.csv` y espera las columnas `scenario`, `case`, `mode`; `results/scoreboard.csv`
  y los CSV de `results/profiles/` (métricas de `ncu`, resúmenes de `nsys`) tienen otras columnas: `KeyError`.
- **Solución:** una línea en `report/build.py`: se saltan `training`, `profiles` y `scoreboard.csv`. Con eso el cargador lee 2666 filas de la sesión final sin errores (comprobación con las mismas reglas del cargador, sin generar el informe).
- **Cómo evitarlo:** un CSV de otro formato va a una carpeta que el cargador ya excluye, o el cargador filtra por nombre desde el principio.

### P77. Las filas de la GPU de la tabla de kernels salían lentas detrás de un caso largo de CPU (2026-12-18)
- **Síntoma:** en el `kernels.csv` de la sesión final, el mismo `gpu_linear` optimizado con la misma forma (128 filas, 256 → 1024) tardaba
  0,11 ms en la fila `linear` y 1,07 ms en la fila `unembed`; una corrida de control de `--ops linear,unembed` daba el bloque del unembed unas
  5 veces más rápido que la tabla.
- **Causa:** `benchKernels` medía, caso por caso, las filas de la GPU y después la referencia CPU-seq del mismo caso. La referencia de los
  casos grandes tarda segundos (un linear 1024 → 4096 de 512 filas, unos 0,8 s por corrida); mientras tanto la GPU queda ociosa y baja sus
  relojes, y las 3 corridas de calentamiento del caso siguiente (microsegundos) no alcanzan para subirlos. `nvidia-smi -lms 200` durante una
  corrida con `--cpu 1` registró el reloj de SM bajando hasta 210 MHz (16 de 79 muestras por debajo de 1000 MHz), contra 2595 MHz a plena
  marcha; con `--cpu 0`, ninguna. Las filas de la GPU que seguían a un caso largo de CPU salían de 2 a 10 veces más lentas. Se reproduce a
  voluntad (`results/ours/gpu_engine/p77_check.log`, `--ops linear,unembed`): con el benchmark de antes, el unembed de 128 filas con
  d_model 256 da 1,0199 ms con `--cpu 1` y 0,1044 ms con `--cpu 0`; con el corregido, 0,1044 ms con `--cpu 1`.
- **Solución:** `benchKernels` hace dos pasadas: primero todas las filas de la GPU y después todas las de la CPU (comentario en
  `bench/bench_gpu_engine.cpp`). Las 580 filas de la GPU de `results/ours/gpu_engine/kernels.csv` (`gpu-*-kernel` y `gpu-*-e2e`) se volvieron a
  medir el 2026-12-18 con el binario corregido y la máquina ociosa (carga 0,00 al empezar y 0,66 al terminar, `kernels_gpu_rerun.log`; ese log
  trae también las filas CPU-seq de la repetición, que no se usan en el CSV), con el
  mismo comando de `scripts/bench_ours.sh` (`--runs 10 --warmup 3 --part kernels --cpu 1 --preliminary 0`). Las 145 filas CPU-seq siguen siendo
  las de la sesión final (`kernels.log`): el error no toca los tiempos de la CPU, y son las que usan como referencia el control de E62
  (`kernels_cpu_mt.csv`) y `results/ours/cpu_seq/`; la repetición también midió CPU-seq y dio una mediana 1,10 veces la de la sesión final, del
  orden de la diferencia entre sesiones que ya registró E62 (1,08); con esa CPU-seq, 3 de los 70 cruces contra CPU-seq de la tabla (35 familias, kernel y con
  copias) caerían en otro tamaño medido, todos casos cerca del empate (LayerNorm de 256 columnas, linear 1024 → 4096 y convolución de 1024 con copias). Se regeneraron `all.csv` y `results/scoreboard.csv`: sólo cambió S4, menos de un
  2 % en la columna del kernel (N = 2048 con atención causal completa, 24,43 → 24,88 ms; la razón sigue en 0,10; con ventana 128 y N = 2048 la razón pasa de
  1,66 a 1,65). Lo más afectado (mediana de la razón vieja / nueva en las filas de kernel de cada familia): unembed 6,1 veces, GELU 1,9, convolución de
  decode 1,4, el linear 1024 → 4096 con pocas filas hasta 7 veces, y algunos casos de la atención de decode con 4 cabezas hasta 2,7; la LayerNorm, la
  atención de prefill y el embedding casi no cambian. Las filas con copias se movieron por el ruido del host (mediana de la razón 0,91; 8 de cada 10
  entre 0,80 y 1,26), salvo las del unembed, que también estaban afectadas. Lo que cambió en las conclusiones: E62 (el unembed gana a CPU-mt
  con copias desde 16 filas con los dos d_model; antes, nunca con d_model 256 y desde 128 filas con 1024), E15 (el unembed ingenuo es 3,8 veces
  más lento que el optimizado con 128 filas, no 18; la LayerNorm optimizada gana 50 veces y no 48) y los tiempos de la atención de decode de E17 en el informe.
- **Cómo evitarlo:** no intercalar, en una misma corrida, referencias largas de CPU con mediciones cortas de GPU: medir cada dispositivo en su
  propia pasada. Dos filas que deberían coincidir (la misma función con la misma forma) son un control gratis; compararlas antes de cerrar
  una tabla habría encontrado esto en la sesión final.

### P78. PyTorch se quedó sin memoria de GPU en S2 con lote 16 (2026-12-19)
- **Síntoma:** `bench_torch.py --only S2,S3` sobre `scale_512x6` terminó con `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB.
  GPU 0 has a total capacity of 6.00 GiB of which 2.88 GiB is free` en el prefill de 16 x 2047 tokens que prepara la caché del caso de lote 16,
  después de medir el lote 1 eager y compilado. Lo mismo en los cinco modelos y, como control, en `scale_1024x12`, que en la sesión final (`cuda.csv`)
  sí había corrido.
- **Causa:** la GPU tenía menos memoria libre que en la sesión final: con la máquina quieta PyTorch veía 4,96 GiB libres de 6 y una prueba que reserva
  bloques de 256 MiB hasta fallar llegó a 4,0 a 4,25 GiB; el resto lo tienen las aplicaciones de Windows abiertas (WDDM). Encima, el caso compilado de
  lote 1 deja reservada su memoria en el mismo proceso. El fallo llega incluso con "2,4 GiB libres" según el mensaje: en WSL lo que se puede reservar
  es menos que lo que se informa libre.
- **Solución:** (1) `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (sólo el asignador, no los kernels): con eso `512x6`, `512x12` y `768x6`
  corrieron S2 y S3 enteros en un solo proceso, como la sesión final. (2) `768x12` y `1024x6` siguieron sin entrar: lote 1 y S3 se midieron cada uno en
  su proceso, y el lote 16 en su proceso con la caché llenada con valores al azar en vez del prefill (`reference/s2_fill_driver.py`, que importa `reference/bench_torch.py` y usa sus mismas
  funciones `decode_step`, `sample_top_p`, `median_ms` y `variants` de `bench_torch.py`; el tiempo de un paso de decode no depende de los valores de la caché).
  El caso queda marcado en el CSV (`batch 16, context 2048, cache filled at random`). Control del método sobre los modelos que sí corrieron con el
  prefill real: eager 11,40 contra 11,34 ms (`512x6`) y 14,24 contra 13,30 (`768x6`), alrededor de un 7 %; compilado 9,13 contra 10,34 y 14,98 contra
  13,29 (de -12 a +13 %, el compilado varía así también entre dos procesos con el prefill real, E64). `scale_1024x12` con lote 16 no entra ni así
  (necesita 3,8 GiB entre caché y pesos): ese caso sigue siendo el de `cuda.csv`.
- **Cómo evitarlo:** medir PyTorch en GPU con el resto de las aplicaciones de Windows cerradas, o cada caso grande en su propio proceso; mirar
  `torch.cuda.mem_get_info()` antes de empezar.

### P79. La máquina virtual de WSL se cerró dos veces en medio de una medición (2026-12-19)
- **Síntoma:** `wsl.exe` terminó con código 1 a la mitad de `bench_torch.py`, durante `torch.compile`; la siguiente llamada encontró WSL recién
  arrancado (`/tmp` vacío). En el registro de Windows, la red de la máquina virtual se borra a las 01:36:22 y 01:42:57, y a las 01:42:54
  `MSSQLSERVER` registra `There is insufficient system memory in resource pool 'internal'`. Memoria del anfitrión en ese momento: 15,7 GB de RAM,
  1,0 GB de compromiso libre de 28,8 (los procesos de Windows abiertos comprometían 17,5 GB: varias ventanas de VS Code, dos SQL Server, Chrome,
  Acrobat y otras aplicaciones).
- **Causa:** el anfitrión se quedó sin memoria comprometible; `torch.compile` abre un grupo de procesos compiladores (uno por CPU lógica), y la
  máquina virtual (hasta 10 GB por `.wslconfig`) creció hasta que Windows la cerró. No es un error del proyecto.
- **Solución:** `TORCHINDUCTOR_COMPILE_THREADS=1` (cambia cuánto tarda la compilación, no el código compilado) en todas las corridas de PyTorch de la
  sesión; las corridas interrumpidas se repitieron enteras. Antes de `run_all_tests.sh --tsan` se compilaron `build/` y `build-tsan/` con `-j 4`,
  para que el `-j 16` del script no tenga nada que hacer. Aparte: WSL apaga la máquina virtual a los 60 s sin procesos; una llamada que llega justo
  en ese momento falla con "Se ha forzado la interrupción de una conexión existente por el host remoto", y basta con repetirla.
- **Cómo evitarlo:** antes de medir, mirar la memoria libre del anfitrión (`Get-CimInstance Win32_OperatingSystem`, `FreeVirtualMemory`) además
  de la carga de WSL, y cerrar lo que no haga falta.

### P80. Dos líneas de comando llegaron a los logs con la ruta del usuario (2026-12-19)
- **Síntoma:** en los logs de PyTorch de la segunda pasada (`scale_768x12_cuda.log`, `scale_1024x6_cuda.log`, `scale_768x6_cuda_splitcheck.log`,
  `scale_1024x12_cuda_control.log`) la línea que repite el comando mostraba la ruta del venv dentro del directorio personal.
- **Causa:** el script de la sesión pasaba la salida del programa por `scripts/sanitize_paths.sh`, pero el `echo` del comando sólo por un `sed`
  que reemplazaba la carpeta temporal.
- **Solución:** los cuatro logs se filtraron con `scripts/sanitize_paths.sh` y los scripts siguientes (tokenizador) pasan también el `echo` por el
  filtro. Se comprobó con `grep` que ningún log de la sesión tiene `/home/`, `/mnt/c` ni el nombre del usuario.
- **Cómo evitarlo:** todo lo que va a un log de `results/` pasa por el filtro, no sólo la salida del programa.

### P81. `bench_torch_scale.sh` perdía filas compiladas de S3 (2026-12-19)
- **Síntoma:** la primera prueba sobre `scale_512x6` escribió 10 filas en vez de 12: faltaban S3 compilado con 128 y 512 tokens; el log
  decía `S3 compiled failed: CalledProcessError: Command '['/usr/bin/gcc', '/tmp/.../__triton_launcher.c', ...`.
- **Causa:** el mismo hueco de P4: `torch.compile` compila con gcc un lanzador de Triton que necesita `Python.h`, y el script nuevo no
  exportaba el `CPATH` a los encabezados de `scripts/fetch_python_headers.sh` que sí exporta `scripts/bench_torch.sh`. Con prompt 32 y
  2048 no falló porque esos lanzadores ya estaban en la caché de Triton. `bench_torch.py` atrapa la excepción y sigue, así que el script
  terminó con código 0.
- **Corrección:** el mismo bloque de `CPATH` de `bench_torch.sh` al principio de `bench_torch_scale.sh`.
- **Verificación:** la segunda prueba da las 12 filas (D135).
- **Lección:** un script nuevo que llama a `torch.compile` copia la preparación del entorno del script que ya funciona; y una prueba de
  humo no basta con el código de salida: hay que contar las filas contra las de referencia.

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
- **Medición final (2026-12-17, `results/ours/cpu_mt/all.csv`, 10 corridas, carga 1 al empezar; hilos 1/2/4/6/8/12/16):** entrenado, prefill de 256 tokens 408 / 218 / 119 / 92 / 96 / 79 / 77 ms (5,3 veces con 16); prefill de 32: 49,5 / 26,9 / 18,4 / 14,6 / 14,6 / 14,0 / 12,2; decode ctx 32: 1,75 / 1,86 / 1,67 / 2,55 / 2,15 / 2,04 / 2,04 ms (sin mejora, como se esperaba; el valor de 12 hilos de la serie preliminar no se repitió). 1024 x 12: prefill de 512 30582 / 15630 / 7987 / 5788 / 4943 / 4037 / 4114 ms (7,6 veces con 12); decode ctx 2048 73,8 / 41,3 / 23,3 / 20,1 / 26,5 / 25,0 / 27,0 ms: 609 MB en 73,8 ms son 8,3 GB/s con 1 hilo y 30 GB/s con 6 (el mejor); desde 8 hilos empeora (el i7 tiene 6 núcleos rápidos con 2 hilos cada uno y 4 eficientes). Tokenizador, entrenamiento de 768 fusiones: 2901 / 2311 / 1578 / 1699 / 1846 / 1926 / 1993 ms (1,84 veces con 4 hilos); codificación 1,83 / 2,01 / 3,36 / 3,48 / 3,43 / 3,35 / 3,21 M tokens/s. La hipótesis (límite de memoria, techo cerca de 6 hilos) se confirma; el techo de lectura de la CPU no se midió con un programa aparte.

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
- **Medición final (2026-12-17, `results/ours/cpu_mt/pair_counting.log`, 10 corridas, 3 de calentamiento, carga 1):** estado inicial (secuencial 5,06 ms): atómicos 26,6 / 23,7 / 18,8 / 17,2 ms con 2, 4, 8, 16 hilos; privadas con suma en 1 hilo 4,07 / 3,77 / 4,65 / 7,29; suma por rangos 3,20 / 2,20 / 2,57 / 3,66; suma y mejor par juntos 3,03 / 1,89 / 2,28 / 3,40. Estado de 700 fusiones (secuencial 2,18): atómicos 3,85 / 2,24 / 2,19 / 2,26; privadas con suma en 1 hilo 2,43 / 2,91 / 4,83 / 7,81; suma por rangos 1,62 / 1,29 / 1,51 / 1,47; juntos 1,36 / 1,00 / 1,85 / 3,98. El mejor punto sigue siendo 4 hilos con la suma y el mejor par juntos: 2,7 veces el secuencial al inicio y 2,2 veces en 700 fusiones (preliminar: 2,3 y 1,8).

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
- **Medición final (2026-12-17):** este experimento usó un programa de prueba que no forma parte de `bench_ours.sh`, así que no se repitió aparte. Lo que sí confirman las mediciones finales: con el modelo entrenado el decode no mejora con hilos (1,75 a 2,15 ms de 1 a 8 hilos, E3) y con el 1024 x 12 el decode de contexto 2048 baja de 73,8 a 20,1 ms con 6 hilos (3,7 veces); parte de esa mejora es la atención repartida por (fila, cabeza) de D30, que E5 midió.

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
- **Medición final (2026-12-17, `results/ours/cpu_mt/all.csv`, franja de 2^18 tokens, 10 corridas):** entrenamiento de 768 fusiones 2901 ms (1 hilo), 1578 (4), 1846 (8), 1993 (16): con la franja mayor el entrenamiento ya no empeora de 4 a 16 hilos tanto como con 2^14 (preliminar: 3537 ms con 16 hilos y 2^14) pero sube un 26 % de 4 a 16; codificación del corpus 3,36 M tokens/s con 4 hilos y 3,21 con 16 (1,83 con 1). Se confirma 2^18 como valor que no pierde; la ganancia máxima sobre CPU-seq es 1,84 veces en el entrenamiento y 1,9 en la codificación, como se estimó.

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
- **Medición final (2026-12-17, `results/ours/gpu_sampling/e10_sweep.log`, `TINYLLM_SWEEP_ROWS=200000 test_gpu_sampling`):** optimizada: vocabulario 10 y 100: 0 filas distintas de 200000; 1024: 4; 4096: 28; filas no explicadas por la tolerancia: 0 en todas. Igual que la serie preliminar (4 y 27/28).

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
- **Medición final (2026-12-17, `results/ours/gpu_sampling/steps.csv`, 30 corridas, carga 1):** ms ingenuo / optimizado, vocabulario 1024 lote 1, 1024 lote 64, 4096 lote 1, 4096 lote 64. Orden: 0,0520 / 0,0194; 0,1422 / 0,0430; 0,7506 / 0,0635; 2,169 / 0,1926. Fusionado: 0,0757 / 0,0215; 0,1679 / 0,0502; 1,0735 / 0,0727; 2,505 / 0,2181 (3,5 veces con 1024 y 15 veces con 4096 contra 3,4 y 12 a 15). Sorteo: 0,0123 / 0,0048 y 0,0358 / 0,0070. Argmax, softmax y scan siguen en el piso de 4 a 8 us. Se confirma que el orden manda (85,7 a 90,2 % del fusionado optimizado).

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
- **Medición final (2026-12-17, `results/ours/gpu_sampling/topp_*.csv` y `cpu_seq/sampling.csv`, vocabulario 1024, ms):** lote 1: CPU-seq 0,0232, GPU kernel 0,0205, de punta a punta 0,0764; lote 64: CPU-seq 2,709, kernel 0,0492 (55 veces), de punta a punta 0,1561 (17 veces). La columna de CPU con 8 hilos no se repitió (no está en el barrido de hilos). Con los logits ya en la GPU el muestreo conviene siempre (0,0205 contra 0,0232 ms con lote 1); de punta a punta pierde con lote 1 y gana desde lote 4 o 16 contra un hilo.

### E13. ¿Hasta qué `k` conviene seleccionar en vez de ordenar? (2026-12-17)
- **Pregunta:** la selección de los `k` mejores cuesta `k` rondas; el orden completo, un tiempo fijo. ¿Dónde se cruzan?
- **Método:** `bench_sampling --device gpu --impl optimized --top-k K --vocabs 1024 --batches 1,64 --runs 30`, kernel con
  eventos; con el umbral en 32 (con 16 se vieron `k = 17` y `k = 40` por el camino del orden completo).
- **Resultado (ms, lote 1 / lote 64):** `k = 1`: 0,0061 / 0,0102; 8: 0,0082 / 0,0174; 16: 0,0113 / 0,0246; 24: 0,0143 / 0,0317;
  32: 0,0171 / 0,0389; 33 (orden completo): 0,0225 / 0,0521; 40 y 64 (orden completo): 0,0215 / 0,0510 y 0,0215 / 0,0512.
- **Lectura:** la selección sube 0,0003 ms por ronda y el orden completo cuesta 0,0215 ms con lote 1 sin importar `k`: se
  cruzan cerca de `k = 48`. Con `k = 32` la selección ya ahorra un 24 % del kernel; D46 deja el umbral en 32.
- **Medición final (2026-12-17, `results/ours/gpu_sampling/extra_topk_greedy.log`, 30 corridas):** kernel, ms lote 1 / lote 64: k = 1 0,0080 / 0,0112; 8 0,0116 / 0,0174; 16 0,0123 / 0,0246; 24 0,0143 / 0,0317; 32 0,0178 / 0,0399; 33 (orden completo) 0,0224 / 0,0520; 40 y 64: 0,0225 / 0,0509 y 0,0225 / 0,0520. La selección sube unos 0,0003 ms por ronda y el orden completo cuesta 0,0225 ms: cruce cerca de k = 48 como antes; con k = 32 ahorra 21 % (lote 1) y 23 % (lote 64). D46 queda en 32.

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
- **Medición final (2026-12-17, `results/ours/gpu_sampling/extra_topk_greedy.log`, 30 corridas):** ms cpu-seq / kernel GPU / GPU de punta a punta: 1024 lote 1 0,0008 / 0,0051 / 0,0642; lote 64 0,0506 / 0,0051 / 0,0846; 16384 lote 1 0,0128 / 0,0061 / 0,0706; lote 64 0,8271 / 0,0092 / 0,4143; 65536 lote 1 0,0513 / 0,0102 / 0,0818; lote 64 3,319 / 0,0236 / 1,455. La conclusión no cambia: de punta a punta sólo gana la GPU contra un hilo con lote 64 y 16384 o más. La columna de 8 hilos no se repitió.

### E35. ¿Cuánto cuesta actualizar las métricas con atómicos y con un mutex? (2026-12-17, preliminar)
- **Pregunta:** el enunciado (6.2, punto 6) pide el costo de actualizar métricas con atómicos contra un mutex con 1, 4 y 16 hilos.
- **Diseño:** `bench_server --only metrics`: cada hilo hace 1.000.000 de actualizaciones de dos contadores (un paso y los tokens
  del lote, lo que hace el planificador por paso) sobre el mismo conjunto de contadores; se mide el tiempo de reloj desde que se
  suelta la compuerta (`shared_future`) hasta el último `join`, dividido por todas las actualizaciones. Tres variantes: `fetch_add`
  con el orden por defecto (`seq_cst`, como el servidor), `memory_order_relaxed`, y `lock_guard` sobre un `std::mutex`
  (`06_mutexes/example_32.cpp`). Al final se comprueba que no se perdió ninguna actualización. Mediana de 5 corridas.
- **Resultado (ns por actualización, todos los hilos):**

  | variante | 1 hilo | 4 hilos | 16 hilos |
  |---|---|---|---|
  | atómico seq_cst | 36,7 | 29,3 | 27,2 |
  | atómico relaxed | 27,1 | 20,6 | 32,0 |
  | mutex | 67,2 | 39,4 | 56,8 |

- **Lectura:** el mutex cuesta entre 1,3 y 2,5 veces lo que un atómico en las tres filas; el orden de memoria (seq_cst contra relaxed)
  no se distingue del ruido (con 16 hilos relaxed salió más lento). Con la máquina saturada (P52) no se interpreta el cambio entre
  1, 4 y 16 hilos (el tiempo por actualización baja de 1 a 4 hilos, lo que un contador compartido no debería hacer: es el arranque
  del primer núcleo y la carga), sólo la relación atómico < mutex. Es 30 a 70 ns en todos los casos: el planificador actualiza
  los contadores una vez por paso de decode (milisegundos o más, no medido aparte), unas 10 partes por millón o menos. La razón de usar atómicos no es esa
  diferencia sino que el informe en vivo lee sin tomar un lock que el planificador necesita.
- **Pendiente:** repetir con la máquina quieta.
- **Medición final (2026-12-17, `results/ours/server/metrics.csv`, 10 corridas, carga 1,0 al empezar; ns por actualización, todos los hilos; 1 / 4 / 16 hilos):** atómico seq_cst 7,9 / 19,4 / 26,2; atómico relaxed 7,4 / 26,5 / 31,0; mutex 11,0 / 36,1 / 56,3. El mutex cuesta 1,4 a 1,5 (1 hilo), 1,4 a 1,9 (4) y 1,8 a 2,1 veces (16) lo que un atómico; seq_cst y relaxed siguen sin distinguirse del ruido (relaxed es más lento con 4 y 16 hilos). Con la máquina quieta el tiempo por actualización sube con los hilos (7,9 a 26,2 ns), que es lo esperado de un contador compartido, y la relación atómico < mutex se mantiene. Son 8 a 56 ns por actualización, del orden de una parte en 10 000 de un paso de decode (0,5 ms).

### E36. Concurrencia: rendimiento y latencia con 1, 4 y 16 clientes (2026-12-17, preliminar)
- **Diseño:** `bench_server --only concurrency`, modelo entrenado, batch máximo 16, 32 tokens por petición, muestreo con temperatura 0,8
  y top-k 40, ciclo cerrado; 8, 8 y 32 peticiones por corrida para 1, 4 y 16 clientes. Mediana de 3 corridas tras 1 de calentamiento.
  Latencia = de `submit` a la promesa cumplida. Máquina saturada (P52).
- **Resultado:**

  | backend | clientes | tokens/s | p50 (ms) | p95 (ms) | batch medio |
  |---|---|---|---|---|---|
  | CPU secuencial | 1 | 67,4 | 490 | 640 | 1,0 |
  | CPU secuencial | 4 | 62,4 | 2048 | 2179 | 3,9 |
  | CPU secuencial | 16 | 64,3 | 7952 | 8559 | 15,5 |
  | CPU, 8 hilos entre peticiones | 1 | 67,3 | 476 | 526 | 1,0 |
  | CPU, 8 hilos entre peticiones | 4 | 152,5 | 839 | 1143 | 3,9 |
  | CPU, 8 hilos entre peticiones | 16 | 335,8 | 1503 | 1622 | 15,5 |
  | GPU (RTX 4050) | 1 | 214,9 | 134 | 201 | 1,0 |
  | GPU (RTX 4050) | 4 | 790,0 | 157 | 167 | 4,0 |
  | GPU (RTX 4050) | 16 | 3287,8 | 152 | 159 | 15,5 |

- **Lectura:** sin paralelismo en el cálculo (CPU secuencial) agregar clientes no agrega tokens por segundo: los 16 clientes reparten
  el mismo rendimiento y la latencia crece en proporción (p50 de 490 a 7952 ms, 16 veces). Con la GPU y con la CPU repartida entre
  peticiones el rendimiento crece con los clientes y la latencia se mantiene (GPU: p50 de 134 a 152 ms con 16 veces más clientes),
  porque un paso de decode sirve a todo el batch. S7 (16 clientes): 3288 tokens/s en la GPU, 336 en la CPU de 8 hilos, 64 en la CPU
  secuencial. Falta la comparación con `bench_torch.py` (no la corrí). El batch medio de 15,5 (no 16) es el arranque y el final de
  cada corrida, cuando todavía no hay 16 peticiones en vuelo.
- **Cuidado:** la GPU se midió con un `GpuEngine` cuyo propio test tenía fallas (D100); y la máquina estaba saturada.
- **Medición final (2026-12-17, `results/ours/server/concurrency_*.csv`, 10 corridas, 32 tokens por petición, batch máximo 16; tokens/s, p50 y p95 en ms, para 1 / 4 / 16 clientes):** CPU secuencial 444 / 449 / 440 tokens/s, p50 73 / 285 / 1157, p95 78 / 294 / 1195; CPU con 8 hilos entre peticiones 446 / 1344 / 2153 tokens/s, p50 72 / 95 / 235, p95 77 / 102 / 249; GPU 1737 / 6545 / 14485 tokens/s, p50 18,6 / 19,2 / 34,9, p95 22,3 / 21,1 / 38,6. S7 (16 clientes): 14485 tokens/s en la GPU (4,4 veces más que en la serie saturada), 2153 en la CPU de 8 hilos y 440 en la CPU secuencial. La conclusión se mantiene: la CPU secuencial no escala (latencia proporcional a los clientes: 73 a 1157 ms), la GPU y la CPU repartida sí. La comparación con `bench_torch.py` está en E55 (2,56 veces).

### E37. Batching: tokens por segundo con batch máximo 1, 4, 16 y 64, y la memoria de la KV cache (2026-12-17, preliminar)
- **Diseño:** `bench_server --only batching`: tantos clientes como el batch máximo (para llenarlo), 32 tokens por petición,
  `max(8, 2 × batch)` peticiones por corrida, mediana de 3 corridas. La memoria es `numSlots × kvBytesPerSlot` (K y V,
  `kvCacheBytes` de D15), el modelo entrenado: 6 capas, d_model 256, contexto 256.
- **Resultado:**

  | batch máximo | KV cache | CPU secuencial (tokens/s) | CPU 8 hilos entre peticiones | GPU |
  |---|---|---|---|---|
  | 1 | 3 MiB | 52,8 | 79,6 | 209,6 |
  | 4 | 12 MiB | 89,0 | 160,7 | 596,4 |
  | 16 | 48 MiB | 54,7 | 303,8 | 1665,6 |
  | 64 | 192 MiB | 59,2 | 399,1 | 5863,0 |

- **Lectura:** el batching no ayuda a la CPU secuencial (no hay un producto de matrices por lotes: el lote es un bucle; las
  variaciones entre 53 y 89 son ruido de la máquina saturada, con máximos y mínimos de hasta 2 veces entre corridas). Sí ayuda a la
  CPU repartida (5 veces de 1 a 64, saturándose por los 8 hilos) y mucho a la GPU: 28 veces de batch 1 a 64, porque los pesos se
  leen una vez para todo el batch (el paso de la GPU es de lectura de pesos, no de cuenta). El mínimo y el máximo de la GPU con batch
  64 (3552 a 6861) muestran cuánto ruido hay. La memoria crece lineal: 192 MiB con 64 peticiones es nada para la GPU (6 GB) y para
  la RAM del host; con un contexto ocho veces mayor (2048) serían ocho veces más.
- **Pendiente:** repetir con la máquina quieta.
- **Medición final (2026-12-17, `results/ours/server/batching_*.csv`, 10 corridas; tokens/s para batch máximo 1 / 4 / 16 / 64, KV 3 / 12 / 48 / 192 MiB):** CPU secuencial 445 / 447 / 448 / 446 (no mejora: el lote es un bucle); CPU 8 hilos entre peticiones 451 / 1354 / 2093 / 2604 (5,8 veces de 1 a 64); GPU 1932 / 6726 / 14844 / 23918 (12,4 veces; lote medio 62 con 64 clientes). La memoria crece lineal (3 MiB por petición). La forma de la curva de la serie preliminar se confirma; los valores absolutos de la GPU son 4 a 11 veces mayores que los saturados.

### E38. ¿Dónde pasa su tiempo una petición entre `submit` y `future.get()`? (2026-12-17, preliminar)
- **Pregunta:** la pregunta 7 de la sección 6.7. **Diseño:** el resumen de `server_demo` (cuatro clientes, 32 tokens por petición,
  máximo 8 en el batch): media de cada tramo de `Completion` y, medido por el cliente, el tiempo entre `finishedAt` y el retorno de
  `get()`. Una corrida corta por backend, con la máquina saturada.
- **Resultado (media por petición, ms):**

  | tramo | GPU, 156 peticiones | CPU secuencial, 12 peticiones |
  |---|---|---|
  | tokenizar y validar (en el hilo del cliente) | 0,02 | 0,02 |
  | esperar en la cola | 7,15 | 90,7 |
  | prefill (con el de las peticiones que entran en el mismo turno) | 5,69 | 518,0 |
  | decode (primer token hasta el último) | 141,1 | 1538,1 |
  | despertar al cliente (`finishedAt` a `get()`) | 0,53 | 0,29 |

- **Lectura:** en la GPU el 91 % de la latencia es decode (141 de 154,5 ms: 31 pasos de un batch de unas 4 peticiones), 4,6 % cola, 3,7 %
  prefill, 0,35 % despertar al cliente, 0,01 % tokenizar. El costo de la sincronización (cola, futures, variable de condición) es
  menos de un milisegundo: lo que cuesta es el modelo, no el servidor. En la CPU saturada el prefill pesa 24 % porque un prefill nuevo
  bloquea los pasos de las peticiones activas (el planificador hace los dos en el mismo hilo): es el costo de un batching donde el
  prefill y el decode comparten hilo, y una razón para medir un prefill por trozos más adelante.
- **Medición final (2026-12-17, `results/ours/server/demo_gpu.log` y `demo_cpu_mt.log`, 60 s, 4 clientes, 32 tokens por petición, batch hasta 16):** media por petición en ms: GPU (12216 peticiones, p50 18,2, p95 27,3): tokenizar 0,02 + cola 1,07 + prefill 1,51 + decode 17,0 + despertar 0,031 = 19,6; CPU con 8 hilos entre peticiones (1975 peticiones, p50 121, p95 145): tokenizar 0,01 + cola 11,07 + prefill 17,57 + decode 92,9 + despertar 0,038 = 121,6. En la GPU el decode es el 87 % de la latencia (preliminar 91 %), la cola 5,5 %, el prefill 7,7 %, y todo lo que no es el modelo (tokenizar, cola, despertar) suma 1,12 ms; en la CPU el decode es 76 %, prefill 14 %, cola 9 %. Los tokens/s del servidor con 4 clientes: 6513 (GPU) y 1052 (CPU, 8 hilos).

### E39. Reservar una caché por petición o reiniciar una del pool (2026-12-17, preliminar)
- **Diseño:** un programa de prueba (borrado después) con el modelo entrenado: mediana de 101 llamadas de `engine.newCache()` (reserva
  y relleno con ceros de 3,00 MiB) contra `cache.reset()`, y de 21 de `reset` más `prefill` de 10 tokens; dos corridas.
- **Resultado:** `newCache` 1,83 y 3,03 ms; `reset` 0,0002 ms; prefill de 10 tokens 91 y 112 ms (máquina saturada, P52).
- **Lectura:** el pool ahorra 2 a 3 ms por petición y evita reservar 3 MiB cada vez, pero con peticiones de cientos de milisegundos no
  es lo que domina (1 a 3 %). La razón fuerte del pool es D92 (memoria máxima fija y nada que reservar en el camino de servicio).
- **Medición final (2026-12-17):** el programa de prueba de una sola vez se descartó y no se repitió. Lo que se puede decir con las mediciones finales: el prefill de una petición corta en la GPU es 1,5 ms (demo de 60 s), contra 1,8 a 3,0 ms que costaba una reserva con `newCache` en la serie preliminar, así que el pool sigue ahorrando el equivalente a un prefill entero por petición.

### E15. Ingenuo contra optimizado, kernel por kernel, y cuándo gana la GPU a la CPU (2026-12-17)
- **Pregunta:** ¿cuánto gana cada kernel optimizado sobre el ingenuo y desde qué tamaño le gana la GPU a la CPU-seq, contando las
  copias (sección 6.2)?
- **Método:** `bench_gpu_engine --part kernels --cpu 1` (705 filas en `results/ours/gpu_prelim/gpu_kernels.csv`): mediana de 10
  corridas tras 3 de calentamiento, eventos de CUDA para `-kernel`, `steady_clock` para `-e2e` (copiar entradas, ejecutar, copiar
  el resultado) y `cpu-seq` con `cpu_ops.h`; RTX 4050 Laptop, CUDA 12.9, `RelWithDebInfo`. **Preliminar:** la carga de la máquina
  era de 60 a 110 hilos y la resolución de los eventos es de unos 5 µs, así que los casos de menos de 20 µs son ruido.
- **Resultado (ms, kernel ingenuo / kernel optimizado / veces):**
  - linear 1 fila, 1024 -> 256: 1,355 / 0,065 / 21; 16 filas 256 -> 768: 0,055 / 0,022 / 2,6; 128 filas 256 -> 1024: 0,423 / 0,115 /
    3,7; 512 filas 1024 -> 4096: 23,4 / 6,10 / 3,8 (unos 0,7 TFLOP/s: D51).
  - unembed 1 fila 1024: 1,12 / 0,150 / 7,5; 128 filas 1024: 13,5 / 0,44 / 31.
  - LayerNorm 512 filas de 1024: 0,592 / 0,014 / 41; 1 fila de 256: 0,026 / 0,009 / 2,8 (una hebra contra un bloque).
  - convolución 2048 tokens de 1024: 0,252 / 0,072 / 3,5; 1 a 16 tokens: empate (5 a 10 µs).
  - GELU 2048 x 4096: 4,42 / 0,526 / 8,4; suma residual, embedding, convolución del decode: empate (el ingenuo ya es coalescido:
    la fusión es lo que ahorra el lanzamiento).
  - atención de prefill, 512 consultas con 4 cabezas: 9,95 / 0,465 / 21; 2048 consultas con 16 cabezas: 68,6 / 25,8 / 2,7; con ventana
    128: 7,86 / 3,05 / 2,6.
- **Cruce con la CPU (punta a punta, contando copiar entradas y resultado):** con los pesos copiados en cada llamada la GPU pierde
  en 1 fila (0,32 contra 0,15 ms en 256 -> 1024) y gana desde 4 filas (0,27 contra 1,31 ms) hasta unas 240 veces con 512 filas
  (1024 -> 4096: 22 ms contra 5191 ms). Las operaciones por elemento y la LayerNorm pierden con pocas filas porque la copia es lo que
  cuesta: LayerNorm de 1024 columnas gana a la CPU desde unas 512 filas (0,63 contra 0,98 ms); la convolución empata con 2048 filas (1,57 contra 1,51 ms) y la suma
  residual pierde incluso con 2048 filas (2,6 contra 1,0 ms). En el motor los pesos y la caché ya están en el dispositivo y no hay copia por operación: lo que cuenta es el
  tiempo del kernel (columna `-kernel`), por eso el motor completo (E18) gana desde el primer token.
- **Lectura:** lo que cambia de la versión ingenua a la optimizada es coalescencia y reducción por warp en los productos y en la
  LayerNorm (una fila entera para un bloque y no para una hebra); en la atención, no materializar S. Lo elemental no gana nada.
- **Medición final (2026-12-17, `results/ours/gpu_engine/kernels.csv`, 10 corridas, carga 1, sin `-prelim`; las columnas de la GPU son las de la repetición del 2026-12-18 con el benchmark corregido, P77; ms, kernel ingenuo / kernel optimizado / punta a punta optimizado / CPU-seq):** linear 1 fila 1024 -> 256: 0,1099 / 0,0092 / 0,2070 / 0,1042; 16 filas 256 -> 768: 0,0522 / 0,0189 / 0,1882 / 0,9597; 128 filas 256 -> 1024: 0,3778 / 0,1024 / 0,4409 / 9,995; 512 filas 1024 -> 4096: 23,37 / 6,10 / 9,40 / 826 (unos 0,7 TFLOP/s, E56). Unembed 1 fila 1024: 0,111 / 0,0192 / 0,516 / 0,380; 128 filas: 1,50 / 0,398 / 1,07 / 49,65 (3,8 veces el kernel; las 18 veces de la sesión final eran P77). LayerNorm 512 x 1024: 0,581 / 0,0117 / 0,620 / 0,495 (50 veces el kernel); 1 fila de 256: 0,0174 / 0,0047. Convolución 2048 x 1024: 0,0540 / 0,0202 / 1,745 / 4,03. GELU 2048 x 1024: 0,0266 / 0,0184 (1,4 veces); 2048 x 4096: 0,392 / 0,393 (empate: memoria). Atención de prefill, 512 consultas con 4 cabezas: 1,072 / 0,422 (2,5 veces; las 21 veces de la serie preliminar no se repiten); 2048 consultas con 16 cabezas: 68,6 / 24,9 (2,8 veces); con ventana 128: 7,25 / 3,05 (2,4 veces). Con copias, la GPU pierde con 1 fila (0,21 contra 0,10 ms en 1024 -> 256) y gana desde 4 filas (E62), con 16 filas de 256 -> 768 por 5 veces (0,188 contra 0,96 ms) y con 512 filas de 1024 -> 4096 por 88 veces (9,40 contra 826 ms); LayerNorm de 1024 columnas con 512 filas pierde por poco contra la CPU (0,620 contra 0,495 ms); la convolución con 2048 filas ya gana (1,745 contra 4,03 ms).

### E16. ¿Hasta cuántas filas conviene el kernel de un warp por fila de W? (2026-12-17)
- **Pregunta:** para el decode por lotes, ¿qué kernel usa `gpu_linear` optimizado y hasta qué lote?
- **Método:** `bench_gpu_engine --part linear` (el mismo `gpu_linear` con el límite del despacho en 8 y en 0 filas, vía
  `gpu_set_linear_warp_rows`), cuatro formas del modelo, 1, 2, 3, 4, 6 y 8 filas, kernel con eventos, mediana de 10.
  Preliminar. Resultados en `gpu_linear_dispatch.csv`.
- **Resultado (ms, warp / mosaicos):** 1024 -> 4096: 1 fila 0,067 / 0,207, 4 filas 0,059 / 0,207, 8 filas 0,077 / 0,247; 1024 -> 256:
  1 fila 0,011 / 0,036, 4 filas 0,020 / 0,038, 8 filas 0,037 / 0,035; 256 -> 768: 1 fila 0,024 / 0,028, 8 filas 0,012 / 0,024.
- **Lectura:** el warp gana de 1 a 6 filas en todas las formas (hasta 4 veces) y a 8 filas sólo empata en la forma angosta (1024 -> 256:
  8 hebras de trabajo por salida con un kernel que lee la W entera por bloque); por eso el límite del despacho es 8 (que además es el
  tamaño del arreglo de acumuladores). Más de 8 filas usa el mosaico.
- **Medición final (2026-12-17, `results/ours/gpu_engine/linear_dispatch.csv`, 10 corridas; ms, warp / mosaicos):** 1024 -> 4096: 1 fila 0,0552 / 0,2047, 4 filas 0,0573 / 0,2042, 8 filas 0,0625 / 0,2048; 1024 -> 256: 1 fila 0,0082 / 0,0284, 4: 0,0092 / 0,0281, 8: 0,0113 / 0,0271; 256 -> 768: 1 fila 0,0063 / 0,0171, 8 filas 0,0093 / 0,0173. El warp gana de 1 a 8 filas en las tres formas anteriores (2,4 a 4 veces); en una cuarta forma del CSV, 256 -> 1024, con 8 filas el mosaico gana en mediana (0,0205 contra 0,0235 ms), dentro del ruido (el mínimo del warp es 0,0143) y a 8 filas ya no empata en la forma angosta, como en la serie preliminar: el límite de 8 se mantiene por el tamaño del arreglo de acumuladores.

### E17. Atención: costo contra el contexto con y sin ventana, y contra el tamaño del lote (2026-12-17)
- **Pregunta:** ¿cómo crece el costo de la atención de decode con el contexto, con y sin ventana (preguntas 3 y 4 de 6.7)?
- **Método:** `bench_gpu_engine --part kernels --ops attention,attention_prefill` (parte de E15); además el paso de decode completo
  de la configuración 1024 x 12 (`scale_1024x12`, `_w128`, `_w512`) en `gpu_engine_window.csv`.
- **Resultado, kernel optimizado, 1 solicitud, 16 cabezas (ms):** sin ventana, contexto 32: 0,0097; 256: 0,043; 1024: 0,156; 2048: 0,307
  (lineal con el contexto). Con ventana 128: 0,0246 (256), 0,0236 (1024), 0,0297 (2048): plano, 10 veces menos con contexto 2048. Con
  64 solicitudes y contexto 2048 sin ventana 6,82 ms (ingenuo 11,13) y con ventana 0,389 ms (ingenuo 0,630). Paso de decode
  completo de 1024 x 12 con contexto 2048, mejor corrida de 10: sin ventana 12,85 ms, ventana 512: 5,43 ms, ventana 128: 4,19 ms
  (con contexto 32: 3,89 ms; medianas 18,9 / 22,0 / 11,3 ms, muy dispersas por la carga).
- **Lectura:** con ventana el costo de la atención deja de depender del contexto: el kernel visita `w` claves. Sin ventana el
  paso de decode a contexto 2048 es tres veces el de contexto 32 y casi todo el aumento es atención: el kernel fusionado lanza 16 bloques
  (uno por cabeza) y no llena la GPU con una sola solicitud; con 16 o más solicitudes escala (E19). El ingenuo (miles de hebras con
  3 kernels) empata o gana con una solicitud y contexto grande: pendiente de D54 (partir las claves entre bloques).
- **Medición final (2026-12-17, `results/ours/gpu_engine/{scale_1024x12,window_w128,window_w512}.csv`, paso de decode completo del 1024 x 12, mediana de 10 con mínimo a 1 %):** sin ventana: contexto 32 / 128 / 512 / 2048 = 3,87 / 4,11 / 5,44 / 10,50 ms; ventana 512: 4,16 / 4,16 (ctx 128) / 5,40 / 5,42 (ctx 2048); ventana 128: 4,17 / 4,22 / 4,14 ms con contexto 128 / 512 / 2048 (plano). El costo de la atención deja de crecer con la ventana: 2,5 veces menos en el paso a contexto 2048 con ventana 128 y 1,9 con 512. Prefill 2048 con ventana: 851,6 ms (128) y 934,8 ms (512) contra 1085 ms sin ventana. Con un lote de 16 a contexto 2048 el paso cuesta 29,9 ms (E19, S2). Ingenuo: sin ventana 11,74 (ctx 32) a 15,72 ms (ctx 2048); con ventana 128 queda plano en 12,7 ms: el ingenuo también deja de crecer, pero parte de un piso mucho más alto (lanzamientos de miles de hebras).

### E18. Motor completo: ingenuo contra optimizado en prefill y decode (2026-12-17)
- **Pregunta:** ¿cuánto del tiempo de un token se va en cada fase y cuánto acelera el conjunto de optimizaciones (D51, D54, D56)?
- **Método:** `bench_gpu_engine --part prefill,decode,nokv` sobre `export/trained` y `export/scale_1024x12` (pesos aleatorios de
  la configuración grande), una solicitud, mediana de 10 con mínimo y máximo, `steady_clock` del paso (incluye subir el token y
  bajar los logits) y filas `-kernels` con eventos. Preliminar. Para comparar, el CPU-seq del modelo entrenado tarda 1,77 a 1,89 ms por
  token en decode con contexto 32 a 256 (medición final, `results/ours/cpu_seq/engine_trained.csv`; los 8,9 ms que anoté antes salían de
  `generate` con la máquina cargada y no sirven de referencia).
- **Resultado, modelo entrenado (ms, ingenuo / optimizado):** prefill de 32 tokens 7,85 (mejor 3,0) / 0,96; de 128: 40,7 (eventos 10,0)
  / 2,37; de 256: 28,8 (eventos 18,8) / 29,6 mediana (mejor 4,29; eventos 4,52). Decode con KV, contexto 32 / 128 / 256: 5,1 (mejor 1,65) /
  1,67 / 1,85 contra 0,52 / 0,56 / 0,61; sin caché, contexto 256: 42,2 (mejor 24,8) / 18,0 (mejor 4,7). El decode optimizado es unas 3 a 3,5 veces
  más rápido que el CPU-seq (0,52 a 0,61 ms contra 1,77 a 1,89 ms).
- **Resultado, 1024 x 12 con contexto 2048:** prefill de 512 tokens 834 / 232 ms, de 2048: 3825 / 1091 ms (3,5 veces; son los números
  estables: su mínimo está a 1 % de la mediana), de 32: 63,9 / 18,2 ms, de 128: 209 / 53,6 ms. Decode (mejor de 10): contexto 32
  11,9 / 3,89 ms, contexto 2048 15,8 / 12,85 ms. Los 3,89 ms son 618 MB de pesos (154,4 M de parámetros) leídos en una vez, unos 159 GB/s.
- **Lectura:** el prefill del modelo grande es de cómputo y el mosaico sin bloques de registros da unos 0,6 TFLOP/s (2 x 154 M x
  2048 / 1,09 s): ahí está lo que queda por ganar (D51). El decode del modelo chico no está limitado por memoria sino por lanzamientos
  (en decode el ingenuo lanza 16 kernels por capa, 96 en las 6 capas, de unos 5 µs cada uno; el optimizado lanza 10 por capa, 60, con la atención en uno y las sumas y la GELU fusionadas; en prefill cada versión lanza uno más por capa, la actualización del historial de la convolución, que en decode va dentro de `conv_decode_kernel`); el del modelo grande, sí por memoria,
  hasta que la atención sin ventana a contexto largo domina (E17). La mediana del decode grande varía entre 4 y 25 ms en
  corridas seguidas (GPU y CPU compartidas): hasta una medición con la máquina quieta, valen los mejores.
- **Medición final (2026-12-17, `results/ours/gpu_engine/{trained,scale_1024x12}.csv`, 10 corridas, mínimo a 1 % de la mediana; ms ingenuo / optimizado):** entrenado: prefill de 32: 2,90 / 0,853; de 128: 9,18 / 2,39; de 256: 18,13 / 4,61; decode ctx 32 / 128 / 256: 1,65 / 1,72 / 1,84 contra 0,419 / 0,476 / 0,605 (3,0 a 3,9 veces; el optimizado es unas 4 veces más rápido que el CPU-seq, cuyo decode con contexto 32 tarda 1,83 ms en `cpu_seq/all.csv`; el 1,75 que figuraba era CPU-mt con 1 hilo, de E3); sin caché, ctx 256: 18,15 / 4,60 ms (la mediana de 29,6 ms del prefill de 256 en la serie preliminar era ruido de la carga: su mínimo ya era 4,3). 1024 x 12: prefill de 32 / 128 / 512 / 2048: 57,1 / 209,6 / 839,4 / 3882 contra 14,55 / 53,67 / 222,8 / 1085 ms (3,6 a 3,9 veces); decode ctx 32 / 2048: 11,74 / 15,72 contra 3,87 / 10,50 ms. Sin caché, ctx 2048: 3882 contra 1087 ms (103 veces peor que con caché: 10,5 ms). Los 3,87 ms son 618 MB de pesos leídos: 160 GB/s; `ncu` mide 172 a 176 GB/s por kernel (E56). El prefill del modelo grande es 0,58 TFLOP/s (2 x 154 M x 2048 / 1,085 s).

### E19. Lote en decode: pasos por segundo y memoria de la caché KV (2026-12-17)
- **Pregunta:** ¿cómo escalan los tokens por segundo con el tamaño del lote (sección 6.2.4) y cuánto cuesta en memoria?
- **Método:** `bench_gpu_engine --part batch --batches 1,4,16,64`; B solicitudes con huecos distintos, cada una con contexto
  `--batch-context` (128 para el modelo entrenado, 2048 para el grande), `decodeBatch` completo (subida de 3 B enteros, kernels, bajada de B x
  1024 logits). Preliminar.
- **Resultado, modelo entrenado, contexto 128, optimizado (ms por paso, mediana / mejor; tokens por segundo con el mejor paso):**
  B = 1: 0,77 / 0,55 (1830 tok/s); B = 4: 0,77 / 0,72 (5590); B = 16: 1,04 / 0,95 (16900); B = 64: 12,25 / 2,12 (30300). Ingenuo, mejor
  paso: 1,76 / 1,19 / 2,27 / 15,7 ms. Memoria de la caché: 1,5 / 6 / 24 / 96 MiB.
- **Resultado, 1024 x 12, contexto 2048, optimizado:** B = 1: 25,2 (mejor 17,1) ms; B = 4: 12,2 (mejor 12,0); B = 16: 34,7 (mejor 29,9) ms = 461 tok/s
  (535 con el mejor); ingenuo B = 16: 73,1 ms (mejor 63,5), 219 tok/s. Memoria: 192 / 768 / 3072 MiB; B = 64 no entra (12 GiB, "skipped").
- **Lectura:** con el modelo chico el paso de un lote de 16 cuesta lo mismo que el de uno (la GPU está ociosa con una solicitud:
  lo que manda son los lanzamientos): el rendimiento por solicitud casi se multiplica por el lote hasta 16. Con el modelo
  grande el paso con 16 solicitudes cuesta 2 a 3 veces el de 4 y los pesos se leen una vez para todas (por eso de B = 1 a 4 el paso queda entre 12 y 17 ms, que es leer los 618 MB una vez): la atención sí crece con B porque cada solicitud lee su propia caché (6.7.2, "por qué el lote no ayuda a la
  atención"). A B = 64 la mediana del modelo chico es 6 veces el mejor paso: ruido de la máquina cargada, no del kernel.
- **Medición final (2026-12-17, `results/ours/gpu_engine/{trained,scale_1024x12,s2_batch16_ctx2048}.csv`, 10 corridas; ms por paso / tokens/s / MiB de KV, B = 1, 4, 16, 64):** entrenado, optimizado: 0,462 / 0,620 / 0,956 / 2,10 ms; 2162 / 6454 / 16741 / 30426 tokens/s; 1,5 / 6 / 24 / 96 MiB (14 veces de B = 1 a 64); ingenuo: 1,72 / 1,18 / 2,26 / 6,24 ms (581 a 10250 tokens/s). 1024 x 12, contexto 128: 4,15 / 4,29 / 9,95 / 31,51 ms; 241 / 932 / 1608 / 2031 tokens/s; 12 / 48 / 192 / 768 MiB; con contexto 2048 y B = 16: 29,89 ms por paso, 535 tokens/s, 3072 MiB (ingenuo: 63,1 ms, 253 tokens/s). En el 1024 x 12 el paso de 4 cuesta lo mismo que el de 1 (los pesos se leen una vez); de 4 a 16 sube 2,3 veces con contexto 128 y de 16 a 64, 3,2 veces: cada solicitud lee su propia caché y la atención no se reparte con el lote. El B = 64 del entrenado ya no tiene el ruido de la serie preliminar (6 veces entre mediana y mejor).

### E20. Copias por PCIe: pesos y logits (2026-12-17)
- **Pregunta:** ¿cuánto cuestan las copias que el motor hace (sección 6.2: tiempos de PCIe)?
- **Método:** `bench_gpu_engine --part pcie`: `cudaMemcpy` desde memoria paginable (no fijada) y la construcción del motor; mediana de 10
  (5 la construcción). Preliminar.
- **Resultado:** pesos del modelo entrenado, 19,3 MiB: 2,20 ms (9,2 GB/s; mejor 1,98 ms); de 1024 x 12, 589 MiB: mediana 590 ms (mejor
  232 ms, 2,7 GB/s: los números varían 8 veces por la contención de la memoria paginable); construir el motor completo (reservas, copia tensor
  por tensor, historial): 51 ms y 195 ms. Bajada de los logits (4, 16, 64 y 256 KB para 1, 4, 16 y 64 filas): 0,07 a 0,12 ms el modelo entrenado y 0,18 a
  0,20 ms el grande (mediana), sin depender del tamaño: es latencia (decenas de µs), no ancho de banda. Por paso de decode: subir el token 7 µs,
  bajar los logits de 1 fila 40 a 60 µs, contra 0,5 ms de kernels.
- **Lectura:** los pesos se copian una vez al arrancar (0,2 s a 2 s), y las copias por paso son menos del 15 % de un paso del modelo
  chico y menos del 1 % del grande. Memoria fijada y flujos para solaparlas con los kernels quedan pendientes.
- **Medición final (2026-12-17, `results/ours/gpu_engine/{trained,scale_1024x12}.csv`, pcie; ms):** pesos del modelo entrenado (19,3 MiB) 2,31 ms (8,8 GB/s, memoria paginable); del 1024 x 12 (589 MiB) 68,3 ms (9,0 GB/s; la serie preliminar daba 232 a 590 ms con la máquina cargada); construir el motor 6,6 ms y 81,2 ms (tensor por tensor 5,9 y 77,2 ms). Bajada de los logits de 1, 4, 16 y 64 filas: 0,057 / 0,063 / 0,096 / 0,112 ms (entrenado) y 0,064 / 0,077 / 0,079 / 0,114 ms (grande): sigue siendo latencia y no ancho de banda (4 KB a 256 KB). Construir el motor del modelo grande (81 ms) cuesta menos que los 195 ms de la serie preliminar.

### E25. Conteo de pares: ingenuo contra optimizado y tamaño de la tabla hash privada (2026-12-17, preliminar)
- **Pregunta:** ¿cuánto baja el histograma privado en memoria compartida (D74) el tiempo del conteo, y qué tamaños de bloque y de
  tabla conviene?
- **Hipótesis:** con 1M de bins no se puede privatizar un histograma denso, pero una tabla hash de 4096 ranuras por bloque de
  4096 posiciones evita casi todos los átomos globales; esperaba al menos 2 veces menos tiempo que un átomo global por posición.
- **Qué se midió:** `train_tokenizer --device gpu` con 768 fusiones sobre el corpus entero; el tiempo de la fase "conteo"
  (poner en cero la tabla de 4 MB y contar, sumado en las 768 rondas, con eventos de CUDA). Mediana de 5 corridas por variante
  (7 en la comparación final), con la máquina con carga de 30 a 80 por los otros trabajos (preliminar).
- **Resultado (ms en 768 rondas):**

  | Variante | Conteo |
  |---|---|
  | ingenuo (un átomo global por posición) | 116,2 |
  | optimizado, 4096 posiciones y 4096 ranuras (el elegido) | 98,4 |
  | 1024 posiciones por bloque, 4096 ranuras | 119,0 |
  | 16384 posiciones por bloque, 4096 ranuras | 149,6 |
  | 4096 posiciones, 2048 ranuras | 119,9 |
  | 4096 posiciones, 1024 ranuras | 124,2 |

  (las cinco variantes del optimizado se midieron en una serie, con otra carga que la comparación final de las dos primeras filas: la
  mediana del elegido en esa serie fue 114,8.)
- **Conclusión:** la hipótesis **no** se cumple: el optimizado es sólo 1,18 veces más rápido que el ingenuo (98,4 contra 116,2 ms).
  Cada ronda tarda unos 0,13 ms contando entre 1,3 y 3,9 millones de posiciones. La explicación probable (no se perfiló) es que la tabla
  de 4 MB recién puesta en cero queda en la caché L2 de la GPU, donde los átomos sobre la misma dirección ya son baratos; la tabla hash ahorra átomos pero agrega
  trabajo (sondeos, dos pasadas por la tabla del bloque, vaciado) y ocupa 32 KB de memoria compartida por bloque (menos bloques
  por SM). Con 16384 posiciones por bloque la tabla se llena (más pares distintos que ranuras) y los pares caen al camino
  global: es la peor variante. Quedó en 4096 y 4096, que gana en la serie, pero la diferencia con otras variantes está dentro del
  ruido de la carga. Pendiente: perfilar con `ncu` para ver si el límite son los átomos compartidos o la lectura de tokens.
- **Medición final (2026-12-17, `results/ours/gpu_tokenizer/phases_*.log`, una corrida de `train_tokenizer --device gpu` con 768 fusiones; la corrida incluye el arranque de CUDA, así que el total no es el del benchmark):** fase de conteo 110,0 ms (ingenuo) / 89,1 ms (optimizado): 1,23 veces (preliminar 1,18 veces); subida 9,8 / 7,9 ms, mejor par 10,7 / 8,4, fusión 91,7 / 49,5, bajada 1,0 / 1,0. La hipótesis de 2 veces menos sigue sin cumplirse; no se perfiló la tabla hash con `ncu`.

### E26. Mejor par: árbol y dos lanzamientos contra shuffles y un `atomicMax` por bloque (2026-12-17, preliminar)
- **Qué se midió:** igual que E25, fase "mejor par" (reducción de 1 048 576 claves, sumada en 768 rondas); mediana de 7.
- **Resultado:** ingenuo 10,0 ms; optimizado 8,4 ms (13 y 11 microsegundos por ronda).
- **Conclusión:** casi no hay diferencia: la reducción lee 4 MB que acaban de escribirse (están en la L2) y los dos tardan lo
  que tarda un lanzamiento más una lectura; la diferencia de 2 microsegundos por ronda es del orden de un lanzamiento (el ingenuo lanza dos kernels y el optimizado uno). Los 256 bloques
  hacen que ambos usen toda la GPU. La reducción no es donde está el tiempo del tokenizador (8 a 10 ms de 150 a 220).
- **Medición final (2026-12-17, mismas corridas de E25):** mejor par 10,7 ms (ingenuo) y 8,4 ms (optimizado) en 768 rondas: 14 y 11 microsegundos por ronda, igual que la serie preliminar (10,0 y 8,4).

### E27. Fusión: marcar, escanear y dispersar, ingenuo contra optimizado (2026-12-17, preliminar)
- **Qué se midió:** igual que E25, fase "fusión" (todos los kernels de la fusión, sumada en 768 rondas); mediana de 7.
- **Resultado:** ingenuo 97,3 ms (127 microsegundos por ronda); optimizado 59,6 ms (78 microsegundos): 1,63 veces menos.
  Con la primera versión (escaneo recursivo de 5 lanzamientos y el kernel de suma de desplazamientos también en el optimizado) una sola
  corrida con la máquina cargada dio 186 ms (ingenuo) y 100 ms (optimizado); no es comparable, pero la dirección es la que D75 espera.
- **Conclusión:** la fusión optimizada gana por tres cosas: no escribe ni lee el arreglo de banderas, el escaneo de
  tiles con shuffles no usa memoria compartida ni barreras, y no lanza el kernel que suma los desplazamientos (los suma el kernel
  de dispersión al leer). En la CPU la fusión tarda unos 0,8 ms por ronda al principio (D34); en la GPU 0,08 ms.
- **Medición final (2026-12-17, mismas corridas de E25):** fusión 91,7 ms (ingenuo, 119 microsegundos por ronda) y 49,5 ms (optimizado, 64 microsegundos): 1,85 veces menos (preliminar 1,63).

### E28. Entrenamiento del tokenizador con 256, 512 y 768 fusiones: CPU-seq, CPU-mt, GPU y Hugging Face (2026-12-17, preliminar)
- **Qué se midió:** `bench_tokenizer` (corpus entero, 3,9 MB) con `--device gpu --impl naive|optimized` (7 corridas, 3 de
  calentamiento; de punta a punta, con las copias, y sólo kernels) y `reference/bench_hf_tokenizer.py` (3 corridas). Las
  filas de la GPU se tomaron con carga de 7 a 13 (la máquina casi libre). Las de la CPU se tomaron con carga de 16 a 60
  y varían hasta 3 veces entre corridas (CPU-seq con 768 fusiones: de 6,3 a 23 s); para la CPU se citan también los valores de E6
  (carga de 3 a 5): CPU-seq 3,2 s y CPU-mt con 4 hilos 1,66 s con 768 fusiones.
- **Resultado (ms; 256 / 512 / 768 fusiones):**

  | Modo | 256 | 512 | 768 |
  |---|---|---|---|
  | GPU optimizado, de punta a punta | 84 | 163 | 214 |
  | GPU optimizado, sólo kernels | 58 | 113 | 153 |
  | GPU ingenuo, de punta a punta | 120 | 201 | 287 |
  | GPU ingenuo, sólo kernels | 91 | 147 | 218 |
  | CPU-mt 4 hilos (carga 16) | 383 | 822 | 1867 |
  | CPU-mt 16 hilos (carga 35) | 493 | 980 | 1965 |
  | CPU-seq (carga 16; en 768, E6) | 748 | no medido en calma | 3200 |
  | Hugging Face, ByteLevel con regex (carga 23) | 1134 | 1239 | 1422 |

- **Lectura:** con 768 fusiones la GPU optimizada tarda 214 ms de punta a punta: unas 15 veces menos que CPU-seq (3,2 s), 7,8 veces
  menos que CPU-mt con 4 hilos y 6,6 veces menos que la biblioteca de Hugging Face (que hace otro trabajo: fusiones
  que no cruzan palabras). Los tiempos de la GPU crecen con las fusiones porque la tabla de conteos crece (vocab^2) y la
  secuencia tarda en acortarse. E30 estima que una cuarta parte del tiempo de punta a punta es costo fijo de 768 rondas, no trabajo.
- **Qué falta:** repetir todo con la máquina quieta (final) y con `--runs` de 10; las filas de CPU de esta serie no son
  confiables.
- **Medición final (2026-12-17, `results/ours/gpu_tokenizer/all.csv`, `cpu_seq/all.csv`, `cpu_mt/all.csv`, 10 corridas; HF 3 corridas; ms para 256 / 512 / 768 fusiones):** GPU optimizado de punta a punta 78,1 / 143,8 / 232,9 (sólo kernels 54,7 / 103,2 / 160,3); GPU ingenuo 112,8 / 194,3 / 280,7 (sólo kernels 86,6 / 146,7 / 214,4); CPU-seq 712 / 1326 / 2920 (la fila S6 tiene la misma mediana, 2919,6; 3008 es su máximo); CPU-mt con el mejor N (4 hilos) 349 / 781 / 1578; Hugging Face ByteLevel con regex 1127 / 1262 / 1475 (`results/torch/cuda.csv`: 1576). Con 768 fusiones la GPU optimizada es 12,5 veces más rápida que CPU-seq, 6,8 veces que CPU-mt de 4 hilos y 6,3 veces que Hugging Face medido aquí (1475 ms); con los 1576 ms de `results/torch/cuda.csv`, que usa el marcador S6, son 6,8 veces. Las dos son la misma configuración medida en corridas distintas. Los valores de CPU preliminares de 6,3 a 23 s por la carga no se usan.

### E29. Codificación del corpus entero: tokens por segundo en CPU, GPU y Hugging Face (2026-12-17, preliminar)
- **Qué se midió:** las 768 fusiones de `data/tokenizer/merges.txt` aplicadas al corpus de 3,9 MB; mediana de 7 corridas en la GPU
  (de punta a punta: subida de los bytes, 768 pasadas con una lectura del largo por pasada, y bajada de los tokens), 5 en CPU.
- **Resultado:**

  | Modo | ms | MB/s | tokens/s |
  |---|---|---|---|
  | GPU optimizado, de punta a punta | 80 | 49 | 16,1 M |
  | GPU optimizado, sólo kernels | 50 | 78 | 25,6 M |
  | GPU ingenuo, de punta a punta | 134 | 29 | 9,5 M |
  | GPU ingenuo, sólo kernels | 96 | 41 | 13,3 M |
  | CPU-mt 8 hilos (E6, carga 3 a 5) | 373 | 10,6 | 3,4 M |
  | CPU-seq (E6) | 630 | 6,2 | 2,0 M |
  | Hugging Face, `ByteLevel` con regex | 1472 | 2,7 | 0,9 M |
  | Hugging Face con nuestras fusiones y sin regex | 1686 | 2,3 | 0,76 M |

  (tokens/s = 1,28 millones de tokens entre el tiempo; las filas de la CPU tomadas en una serie con carga de 16 a 60 dieron 437 a
  5151 ms según la carga: no se usan.)
- **Lectura:** la GPU optimizada codifica unas 8 veces más rápido que CPU-seq, 4,6 veces más que CPU-mt con 8 hilos y entre 18 y
  21 veces más que la biblioteca de Hugging Face. La comparación sin regex es la del mismo trabajo (una sola secuencia, las fusiones
  cruzan espacios) y además da los mismos ids que el nuestro (D78).
- **Qué falta:** el tiempo de la GPU incluye 768 lecturas del largo (una espera del procesador por pasada, E30); con el largo en
  el dispositivo y lanzamientos de tamaño fijo se podría quitar.
- **Medición final (2026-12-17, mismas fuentes; corpus de 3,9 MB, 1,28 M de tokens):** GPU optimizado de punta a punta 80,8 ms (48,8 MB/s, 15,9 M tokens/s), sólo kernels 51,0 ms (25,1 M tokens/s); GPU ingenuo 132,8 ms (9,7 M tokens/s) y kernels 94,7 ms (13,5 M); CPU-seq 732 ms (5,4 MB/s, 1,75 M tokens/s); CPU-mt con 6 hilos 3,48 M tokens/s (369 ms); Hugging Face con regex 1440 ms (0,97 M tokens/s) y sin regex 1610 ms (0,80 M). La GPU optimizada codifica 9,1 veces más rápido que CPU-seq, 4,6 que CPU-mt y 18 que Hugging Face (18 a 21 en la serie preliminar).

### E30. ¿Cuánto del tiempo de la GPU es costo fijo de lanzar y esperar? (2026-12-17, preliminar)
- **Pregunta:** el entrenamiento optimizado tarda 214 ms de punta a punta y 153 ms dentro de los kernels, y la codificación 80 y 50.
  ¿Dónde están los 61 y los 30 ms?
- **Qué se midió:** las diferencias entre las filas de punta a punta y de sólo kernels (E28 y E29), y el número de lanzamientos por
  ronda leído del código.
- **Resultado:** el entrenamiento hace 768 rondas con, en el caso común del optimizado, 5 kernels cada una (conteo, reducción, 2 del escaneo de
  las banderas, dispersión), 2 puestas en cero y dos esperas del procesador (el mejor par y el largo nuevo): 61 ms son
  80 microsegundos por ronda, que es el orden de 7 lanzamientos de pocos microsegundos más dos esperas (no se midió cada uno por separado). La subida del texto y la
  bajada de los tokens son 4 y 1 ms. En la codificación son 768 pasadas con 3 kernels y una espera: 30 ms = 39 microsegundos por
  pasada.
- **Conclusión:** una cuarta parte del tiempo de la GPU es costo fijo por ronda, no trabajo; D75 ya quitó dos lanzamientos por escaneo y
  uno por fusión. Lo que queda por hacer, y no se hizo, es dejar el largo y la regla en el dispositivo para lanzar las 768 rondas
  sin esperar (D70, alternativa a), o capturar la ronda en un grafo de CUDA; para el corpus de la Biblia ganaría a lo sumo unos 60 ms de 214.
- **Medición final (2026-12-17):** diferencia entre punta a punta y sólo kernels del entrenamiento optimizado con 768 fusiones: 232,9 - 160,3 = 72,6 ms (95 microsegundos por ronda, 31 % del total, preliminar 61 ms y 28 %). Esa resta incluye la subida (7,9 ms) y la bajada (1,0 ms), que `kernelMs` no cuenta (sólo suma conteo, mejor par y fusión); sin ellas quedan 63,7 ms, unos 83 microsegundos por ronda; de la ingenua 66,3 ms; de la codificación optimizada 29,7 ms (39 microsegundos por pasada, idéntico a la estimación). La fracción de costo fijo por ronda es una tercera parte, no una cuarta. Las fases (`phases_optimized.log`): subida 7,9, conteo 89,1, mejor par 8,4, fusión 49,5, bajada 1,0 ms.

### E45. Cuánto ahorra el muestreo de la GPU sobre los logits que ya están en el dispositivo (2026-12-17)
- **Pregunta:** ¿cuánto cuesta por paso el viaje de ida y vuelta de los logits de D100 y cuánto se gana con D110?
- **Método:** un programa de una sola vez (no se guarda en el repositorio) con el modelo entrenado (6 capas, d_model 256, vocabulario 1024),
  `GpuEngine` y `GpuSampler` optimizados, cada petición con temperatura 0,8, top-k 40 y top-p 0,95 y contexto 20; un paso es
  `decodeBatch` + `sampleRequests` (camino del host) o `decodeBatchDevice` + `sampleRequestsDevice` (camino nuevo), con `steady_clock` del paso
  completo, mediana de 50 pasos tras 10 de calentamiento, tres rondas alternadas de cada camino y la mediana de las rondas, lotes de 1, 4, 16 y 64
  peticiones. Dos corridas de seguido. **Preliminar:** otras líneas de trabajo usaban la máquina (carga de 5 a 15 en 16 CPU lógicas) y la GPU es
  compartida con el escritorio de Windows (WDDM).
- **Resultado (ms por paso, camino del host / camino nuevo / ahorro), corrida 1 y corrida 2:** lote 1: 0,556 / 0,518 / 0,038 y 0,473 / 0,452 / 0,021;
  lote 4: 0,584 / 0,536 / 0,048 y 0,513 / 0,481 / 0,032; lote 16: 0,842 / 0,787 / 0,055 y 0,955 / 0,752 / 0,203; lote 64: 1,537 / 1,394 / 0,143 y 1,512 / 1,414 /
  0,098. El ahorro es de 0,02 a 0,20 ms por paso (4 a 21 %, la mayoría entre 6 y 9 %).
- **Lectura:** el ahorro crece con el lote porque lo que se evita es una copia de `batch × 1024 × 4` bytes en cada sentido (4 KiB a 256 KiB), pero es
  chico frente al paso entero (decode + muestreo de 0,45 a 1,5 ms): casi todo el costo está en los kernels del motor y en la latencia fija de las
  copias y las sincronizaciones que quedan (subir los parámetros del muestreo, bajar los ids). Dos corridas anteriores con la máquina más cargada
  (y, una de ellas, con un proceso mío de prueba que quedó girando sin saberlo, ver el cierre de esta entrada) dieron 0,0 a 0,5 ms: el ahorro
  medido es del orden de la dispersión entre corridas, así que no se debe citar como una cifra, sólo como "unos pocos por ciento por paso".
  Hay que repetirlo con la máquina quieta (`bench_server --device gpu` antes y después de D110 mide el efecto sobre los tokens por segundo).
- **Un descuido mío:** una corrida de compute-sanitizer que corté a mano dejó su proceso de prueba (`test_gpu_sampling`) girando 26 minutos
  y consumiendo 5 núcleos; contaminó dos mediciones y la duración de `test_gpu_bpe` (317 s en lugar de 14 s) hasta que lo vi en `ps`. Se descartaron y se repitieron.
- **Medición final (2026-12-17):** el programa de una sola vez no se guarda en el repositorio y no se repitió. Con las mediciones finales: el paso con muestreo sobre los logits del dispositivo es decode de `bench_gpu_engine` más el kernel de top-p: 0,462 + 0,021 = 0,483 ms (lote 1), 0,620 + 0,021 = 0,64 (4), 0,956 + 0,023 = 0,98 (16), 2,10 + 0,049 = 2,15 ms (64), dentro de la dispersión de los 0,45 a 1,4 ms de la medición preliminar; el servidor con la GPU, que usa este camino, hace 1737 a 14485 tokens/s (E36). No se midió el camino del host de D100 aparte.

### E46. Cuánto tarda `run_all_tests.sh` en cada modo (2026-12-17)
- **Pregunta:** ¿la corrida por omisión, sin CUDA, termina en pocos minutos, como pide D112?
- **Método:** `./run_all_tests.sh --cuda --tsan --sanitizer` con los directorios de siempre (`build`, `build-cuda`, `build-tsan`), una sola vez; el tiempo
  de cada etapa lo imprime el propio script. RTX 4050 Laptop, 16 CPU lógicas, CUDA 12.9, otras líneas de trabajo compilando y probando al lado
  (carga de 10 a 60): **preliminar, cotas superiores**.
- **Resultado:** (1) por omisión, sin CUDA: 12 pruebas sin etiqueta `gpu` en paralelo, 22 s, y 6 pruebas emuladas de a una, 220 s (`test_gpu_engine` la mayor,
  de 100 a 190 s según la carga; `test_gpu_ops` 35 s; `test_gpu_sampling` 40 s; `test_gpu_bpe` 14 s; `test_server_gpu` menos de 1 s: sin CUDA sólo corre
  3 pruebas, las del backend en GPU son de la compilación con CUDA): unos 4 minutos de pruebas más la compilación. Antes de recortar, el mismo conjunto
  tardaba más de 10 minutos con la misma carga (P60). (2) `--cuda`: 23 s + 41 s, 18 pruebas, 0 fallidas, a tamaño completo. (3) `--tsan`: 13
  programas de prueba (`test_server` y `test_server_gpu` incluidos) sin una carrera; `test_gpu_*` quedan fuera por omisión (D112). (4) `--sanitizer`:
  24 corridas (memcheck con fugas, racecheck, initcheck y synccheck sobre 6 programas), 0 errores; la más larga, racecheck sobre `test_gpu_sampling`,
  168 s. Todo junto con las compilaciones: 1253 s (20 min 53 s). Salida: 0 si todo pasa, 1 si algún paso falla (probado con un directorio de build
  que no se puede configurar) y 2 con una opción desconocida.
- **Cuántas pruebas:** 18 de CTest por compilación (12 de CPU y 6 con la etiqueta `gpu`, `apps_error_paths` incluida) más las que se corren a mano bajo TSan y el sanitizador.

### E55. Marcador final S1 a S7: nuestro motor contra PyTorch (2026-12-17)
- **Pregunta:** el marcador de 6.3 con las dos columnas medidas en la misma sesión, la máquina ociosa y la GPU sincronizada de los dos lados.
- **Método:** D130, D131; `scripts/make_scoreboard.py`; salida `results/scoreboard.csv`. FP32 sin tensor cores en los dos lados.
- **Resultado** (medianas; razón = Torch-GPU eager / nuestro mejor, o nuestro / Torch en S7; mayor que 1 gana nuestro motor):

  | Escenario | Nuestro mejor | Torch-GPU eager | Torch-compiled | Razón |
  |---|---|---|---|---|
  | S1 decode entrenado, ctx 32 (ms/token) | 0,440 (GPU opt) | 3,211 | 1,471 | 7,3 |
  | S1 ctx 256 | 0,625 (GPU opt) | 2,721 | 1,561 | 4,4 |
  | S2 decode 1024 x 12, lote 1, ctx 2048 (ms/token) | 10,52 (GPU opt) | 7,548 | 8,559 | 0,72 |
  | S2 lote 16, ctx 2048 (ms por paso de 16) | 29,91 (GPU opt) | 34,24 | 34,85 | 1,15 |
  | S3 prefill 512 (ms) | 222,8 (GPU opt) | 28,31 | 29,24 | 0,13 |
  | S3 prefill 2048 (ms) | 1085 (GPU opt) | 154,97 | 154,65 | 0,14 |
  | S4 atención, N 512 / 1024 / 2048, causal completa (ms) | 1,561 / 6,082 / 24,88 | 0,272 / 0,731 / 2,531 | 0,315 / 0,874 / 2,858 | 0,17 / 0,12 / 0,10 |
  | S4 ventana 128, N 512 / 1024 / 2048 (ms) | 0,699 / 1,473 / 3,054 | 0,448 / 1,323 / 5,052 | 0,443 / 1,482 / 5,323 | 0,64 / 0,90 / 1,65 |
  | S5 top-p, vocab 1024, lote 1 / 64 (ms) | 0,0205 / 0,0492 (kernel) | 0,257 / 0,317 | 0,154 / 0,152 | 12,6 / 6,4 |
  | S6 BPE 768 fusiones (ms) | 232,9 (GPU opt) | 1576 (Hugging Face, CPU) | no aplica | 6,8 |
  | S7 servidor, 16 clientes (tokens/s), carga igualada | 14485 (GPU) | 5657 | 8587 | 2,56 |
  | S7, carga de `bench_torch.py` (prompt 64, 64 nuevos) | 14485 (GPU) | 5056 | 7160 | 2,87 |

  Referencias de CPU (nuestro mejor N de CPU-mt, con CPU-seq entre paréntesis / PyTorch CPU con el mismo N): S1 ctx 32: 1,85 ms con 6 hilos (CPU-seq 1,68) / 1,76; S2 ctx 2048: 20,5 ms con 6 hilos
  (74,5) / 17,7; S3 prompt 2048: 17360 ms con 16 hilos (131220) / 3301 (inestable; 2131 con 8 hilos); S6: 1578 ms con 4 hilos (2920) / HF 1576; S7: 2153 tokens/s con 8 hilos entre peticiones (440) / 3779
  con 8 hilos (carga de 64 y 64).
- **Lectura:** gana el motor propio donde el trabajo es de lanzamientos y sincronizaciones (S1 con 4 a 7 veces, S5, S6, S7); pierde donde manda el cómputo FP32 denso
  (S3 con 7 veces, S4 de atención completa con 5 a 10 veces) y empata o pierde por poco en S2 con lote 1 (lectura de pesos). Las causas con números están en E56 (roofline)
  y E57 (líneas de tiempo). `torch.compile` ayuda a S1 (2,2 y 1,7 veces menos tiempo), S5 (1,7 a 2,1 veces) y S7 (1,4 a 1,5 veces), no cambia S3 y empeora S2 con lote 1 un 13 % y S4 de 13 a 20 %.
- **Archivos:** `results/scoreboard.csv`, `results/torch/cuda.csv`, `results/ours/*`. Las celdas de S4 son las del `kernels.csv` repetido el 2026-12-18 (P77): se movieron menos de un 2 % (24,43 → 24,88 ms con N = 2048); las demás filas del marcador no cambiaron.

### E56. Roofline de la RTX 4050 Laptop: dónde caen los kernels (2026-12-17)
- **Pregunta:** pregunta 1 de 6.7: ¿qué kernels están limitados por memoria y qué tan cerca llegan del techo?
- **Método:** D132; `results/profiles/ncu_metrics.csv`, `roofline_ceilings.csv`, `roofline.png`. Techos: 13,1 TFLOP/s FP32; 169 GB/s medidos (192 de hoja); punto de equilibrio
  a unos 77 FLOP/byte.
- **Resultado (modelo 1024 x 12, kernel optimizado; un paso de decode con ctx 543 y un prefill de 542 tokens):**

  | Kernel | Fase | Intensidad (FLOP/byte) | GFLOP/s | GB/s | % de 13,1 TFLOP/s | % de 169 GB/s | Ocupación |
  |---|---|---|---|---|---|---|---|
  | linear (un warp por fila de W), rejilla de 1024 bloques (12 lanzamientos) | decode | 0,54 | 95 | 176 | 0,7 | 104 | 94 % |
  | linear, rejilla de 768 (12) | decode | 0,54 | 93 | 172 | 0,7 | 102 | 93 % |
  | linear, rejilla de 256 (25) | decode | 0,51 | 73 | 141 | 0,6 | 83 | 94 % |
  | atención fusionada (16 bloques) | decode | 0,87 | 24 | 27 | 0,2 | 16 | 8 % |
  | LayerNorm | decode | 0,57 | 3,3 | 5,9 | 0,03 | 3,5 | 8 % |
  | linear (mosaicos de 16 x 16), tres formas | prefill | 151 a 228 | 703 a 711 | 3 a 5 | 5,4 | 1,8 a 2,7 | 98 a 99 % |
  | atención fusionada | prefill | 159 | 612 | 3,9 | 4,7 | 2,3 | 98 % |
  | LayerNorm | prefill | 3,5 | 454 | 131 | 3,5 | 77 | 89 % |
  | convolución con ventana | prefill | 1,1 | 183 | 164 | 1,4 | 97 | 87 % |

  Suma de las duraciones de `ncu` en un paso de decode del 1024 x 12: 6,05 ms (123 lanzamientos; 3,85 ms son los linear y 1,98 la atención); ingenuo: 14,3 ms.
  Prefill de 542 tokens: 256 ms optimizado (233,6 ms los linear), 973 ms ingenuo. Modelo entrenado, un paso de decode: 0,456 ms (63 lanzamientos) contra 6,57 ms ingenuo.
- **Lectura:** (1) el decode de los linear está pegado al techo de memoria: 172 a 176 GB/s son el 102 a 104 % de la copia medida y el 90 a 92 % de los 192 de hoja (lee pesos una vez, sin reuso;
  la intensidad de 0,5 FLOP/byte es de GEMV); el kernel ya no tiene qué ganar, lo que baja el tiempo del decode es leer menos bytes. (2) el prefill es de cómputo en intensidad pero llega a 700 GFLOP/s,
  el 5,4 % del techo FP32: cada hebra calcula una sola salida (mosaico de 16 x 16 sin bloques de registros, ocupación 99 %, 37 registros), así que el límite es el ancho de banda de memoria compartida y de
  instrucciones, no el de DRAM; es lo que separa a nuestro S3 de cuBLAS (PyTorch hace 2 x 154 M x 2048 / 155 ms = 4,1 TFLOP/s de punta a punta con el mismo FP32, 7 veces más que nuestros 0,58). (3) la atención de decode
  con una solicitud usa 16 bloques en 20 SM (ocupación 8 %), la mitad de la GPU libre. (4) LayerNorm y convolución del prefill están limitados por memoria (77 a 97 % del techo).
- **Qué cambió respecto de lo preliminar (E18):** el decode del 1024 x 12 en E18 se estimó en 159 GB/s con la mejor corrida del paso entero; `ncu` da 172 a 176 GB/s en los kernels de linear (el resto del paso, atención y LayerNorm, está lejos del techo). El prefill de 0,6 TFLOP/s
  de D51 se confirma (0,70 con `ncu` en los linear y 0,62 de punta a punta en el prefill de 2048: 2 x 154 M x 2048 / 1,085 s = 0,58 TFLOP/s).

### E57. Líneas de tiempo: dónde pasa el tiempo una solicitud en nuestro motor y en PyTorch (2026-12-17)
- **Pregunta:** pregunta 5 de 6.7 con evidencia de `nsys`; ver P71 para el alcance (rangos NVTX y API de CUDA; no hay carril de GPU en `nsys`).
- **Método:** D132; `results/profiles/nsys_summary.csv`, `torch_gpu_summary.csv`, `timeline_*.png`. Modelo entrenado, prompt de 64 tokens, 64 tokens nuevos, top-p.
- **Resultado (una solicitud):** nuestro motor: ventana del primer prefill al último decode 55,3 ms: `prefill` 16,1 ms (29 %, la primera llamada incluye arranque de kernels), `decode` 63 x
  0,545 ms (62 %), `sample` 64 x 0,042 ms (4,8 %), `tokenize` 0,04 ms; 4038 lanzamientos (CPU 27 ms), la suma de duraciones de kernel de `ncu` en un decode es 0,456 ms de 0,545: la GPU está ocupada
  el 84 % del rango. PyTorch eager: `decode` 64 x 4,07 ms (89 %, con 209 lanzamientos por paso), `sample` 0,44 ms; en `torch.profiler` la GPU está ocupada 33,5 ms de 362 ms (9,2 %), ociosa 90,8 %:
  el paso está limitado por el despacho de Python y los lanzamientos, no por la GPU. Compilado: `decode` 2,19 ms, 6748 lanzamientos (105 por paso), GPU ocupada 8,4 %. Lote de 16 en PyTorch:
  eager 4,00 ms por paso y la GPU ocupada 17 % (la atención `fmha_cutlassF` es 21,5 de 52,9 ms de kernels); compilado 2,53 ms por paso, 16 %. Nuestro servidor con 16 clientes (6 s): `decode`
  0,837 ms de media en 5248 pasos (73 % de la ventana), `prefill` 0,766 ms en 1312 (17 %), sincronizaciones del lado de la CPU 61 % de la ventana (la CPU espera a la GPU, que es lo que se quiere), lanzamientos 27 %.
- **Lectura:** con un modelo chico PyTorch pierde 7 veces porque cada paso lanza unos 200 kernels desde Python mientras la GPU espera (90 % ociosa); nuestro motor lanza 63 por paso, con epílogos
  fusionados, y espera a la GPU. `torch.compile` baja los lanzamientos a la mitad y el paso a 2,2 ms, pero no usa grafos de CUDA ("skipping cudagraphs due to mutated inputs": la caché se escribe en el lugar):
  por eso en S7 sólo gana 1,4 veces. Lo que a nuestro motor le falta es el GEMM de cuBLAS (S3) y la atención de prefill con mosaicos de K y V compartidos (S4).
- **Rangos:** el servidor sólo abre `prefill` y `decode` (vía el motor); `tokenize` y `sample` aparecen en `generate`. `server.cpp` tokeniza en el hilo del cliente sin NVTX, y el muestreo del servidor (`GpuSampler`)
  no abre el rango; no se tocó código (regla de la sesión).

### E58. CPU-mt contra PyTorch CPU con el mismo número de hilos, y E2 repetido (2026-12-17)
- **Pregunta:** ¿se repite el efecto de 16 hilos (E2) y quién gana en CPU con el mismo N?
- **Método:** `results/ours/cpu_mt/all.csv` y `results/torch/cpu_threads_N.csv` (N = 1, 2, 4, 6, 8, 12, 16), 10 corridas.
- **Resultado (ms, S1 ctx 32 / S2 ctx 2048 / S3 2048):** PyTorch 8 hilos: 1,59 / 18,8 / 2131; 16 hilos: 5,44 (mín 3,9, máx 73,8) / 77,3 (29,7 a 273) / 3301 (2396 a 3611) y S7 568 tokens/s contra 3779 con 8 hilos.
  Nuestro motor: S1 ctx 32 de 1,87 a 2,05 ms de 1 a 16 hilos (sin explosión); S2 de 73,5 ms (1 hilo) a 20,5 (6 hilos), 24,4 (8), 25,7 (16).
- **Conclusión:** el efecto de E2 se repite en PyTorch (16 hilos: 3 a 7 veces peor que con 8 y máximos de hasta 20 veces el mínimo) y no aparece en nuestro pool: se espera al hilo más lento una vez por operación y
  el reparto mínimo de franja (D28) evita que el decode pequeño lo pague. Con el mejor N, nuestro decode del modelo grande (20,5 ms con 6 hilos) está al nivel de PyTorch (17,7 ms con 6 hilos); el prefill de PyTorch
  CPU es 5 a 10 veces más rápido según el N (por ejemplo 2131 ms con 8 hilos contra 21984 ms de nuestro CPU-mt en 2048 tokens), porque su producto de matrices usa bloques de registros y vectores (no se perfiló) y el nuestro no.

### E59. CPU contra GPU de punta a punta: cruce y razón a 2048 tokens (2026-12-17)
- **Pregunta:** pregunta 6 de 6.7.
- **Resultado (ms; CPU-mt con el mejor N / GPU opt / razón):** modelo 1024 x 12, prefill de 32: 277 (12) / 14,6 / 19; 128: 962 (16) / 53,7 / 18; 512: 4037 (12) / 222,8 / 18; 2048: 17360 (16) / 1085 / 16.
  Modelo entrenado: prefill 32: 12,2 (16) / 0,85 / 14; 256: 76,6 (16) / 4,61 / 17. Decode ctx 32: 1,67 (4 hilos) / 0,42 / 4,0; modelo grande ctx 2048: 20,1 (6) / 10,50 / 1,9. Contra CPU-seq a 2048 tokens: 130 s / 1,085 s = 120 veces.
  Atención de prefill (kernel opt contra CPU-seq, 16 cabezas, N = 2048): 24,9 ms contra 784 ms (32 veces; kernel de la repetición de P77).
- **Lectura:** la GPU gana desde el primer token para el motor completo (los pesos están en el dispositivo): con un prompt de 32 tokens el modelo entrenado ya es 14 veces más rápido que CPU-mt. Las operaciones sueltas
  con copias (E15) sí pierden con pocas filas. A 2048 tokens: 16 veces contra el mejor CPU-mt y 120 contra CPU-seq. El decode del modelo grande, que es de lectura de pesos, gana sólo 1,9 veces contra
  6 hilos: el decode es de lectura de pesos y la GPU lee 5 veces más rápido (160 contra 30 GB/s), pero a contexto 2048 el paso de la GPU sube de 3,9 a 10,5 ms por la atención de una sola solicitud (16 bloques en 20 SM, E56), mientras que la CPU reparte la atención entre sus hilos (17,1 a 20,1 ms).

### E60. Servidor: rendimiento, latencia y batching con la máquina ociosa (2026-12-17)
- **Resultado (`results/ours/server/*.csv`, 10 corridas; carga 1,0 a 1,3):** ver las líneas "Medición final" de E35 a E39. Demos de 60 s con 4 clientes (`demo_gpu.log`, `demo_cpu_mt.log`): GPU 6513 tokens/s,
  p50 18,2 ms, p95 27,3 ms, lote medio 3,9, 12216 peticiones sin fallas; CPU de 8 hilos entre peticiones 1052 tokens/s, p50 121 ms, p95 145 ms, 1975 peticiones.
- **Lectura:** con 4 clientes la GPU entrega 6,2 veces la CPU de 8 hilos y la latencia p50 es 6,7 veces menor; el servidor agrega menos de 1,2 ms por petición (cola 1,07 ms más despertar 0,03 ms de 19,6 ms).

### E61. compute-sanitizer sobre las pruebas de la GPU (2026-12-17)
- **Pregunta:** 6.6 pide `compute-sanitizer` en las pruebas de GPU con los kernels finales; ¿hay errores de memoria o carreras?
- **Método:** `compute-sanitizer --tool memcheck|racecheck --error-exitcode 9` sobre `build-bench-cuda/test_gpu_ops`, `test_gpu_sampling`, `test_gpu_engine`, `test_gpu_bpe` (Release); límite de 600 s
  (900 s para engine y bpe). Resultado completo en `results/profiles/compute_sanitizer.log`.
- **Resultado:** memcheck: `test_gpu_ops` 19 pruebas, 0 errores; `test_gpu_sampling` 31, 0 errores; `test_gpu_bpe` 21, 0 errores; `test_gpu_engine` 17 pruebas con 2 "errores" que son el
  `cudaErrorMemoryAllocation` que la prueba `an_engine_that_does_not_fit_in_the_device_fails_cleanly_and_the_next_one_works` provoca a propósito (P30). racecheck: `test_gpu_ops` y `test_gpu_engine` 0 riesgos;
  en `test_gpu_sampling` y `test_gpu_bpe` no terminó dentro del límite (el modo de carreras es mucho más lento con muchas filas y rondas; no se midió cuánto): sin resultado.
- **Lo que no se hizo:** ThreadSanitizer del servidor no se corrió en esta sesión.

### E62. ¿Desde qué tamaño le gana la GPU a CPU-mt, kernel por kernel? (2026-12-17; filas de la GPU repetidas el 2026-12-18, P77)
- **Pregunta:** 6.2 pide, por kernel, el tamaño de cruce desde el que la GPU le gana a CPU-mt; la tabla de kernels (E15 y la medición final
  de `kernels.csv`) sólo tenía CPU-seq. Esperaba que el cruce subiera bastante en las familias que CPU-mt reparte bien (los productos de
  muchas filas, la atención de prefill) y que no cambiara en las que el motor CPU-mt deja secuenciales.
- **Método:** `bench_gpu_engine --part kernels --impl none --cpu 1 --cpu-mt 2,4,6,8,12,16 --preliminary 0`
  (`results/ours/gpu_engine/kernels_cpu_mt.csv`), mediana de 10 corridas tras 1 de calentamiento, como las filas CPU-seq de la tabla de kernels (3 corridas
  en los casos de más de 5e8 multiplicaciones-sumas), la máquina ociosa (carga de WSL leída a mano: 0,89 al empezar y 1,68 al
  terminar; la corrida no pasó por `bench_ours.sh`, así que el `.log` no la registra). Sólo tienen fila CPU-mt los kernels con versión
  paralela en `cpu_ops_mt.h`: linear, unembed (el producto sin sesgo, como su fila CPU-seq) y la atención de decode y de prefill. Los
  demás (embedding, layer_norm, conv, gelu, residual_add) son secuenciales también en el motor CPU-mt, así que para ellos CPU-mt es CPU-seq.
  Antes de medir, cada caso comprueba que la salida de CPU-mt sea idéntica bit a bit a la de CPU-seq. Las filas CPU-seq son las de la
  sesión final (`kernels.csv`); como control, la misma corrida repite CPU-seq: la mediana de la razón contra la
  sesión final es 1,08 (0,63 a 1,60 en los 124 casos de más de 0,01 ms; los extremos son casos de menos de 0,1 ms), así que las dos
  sesiones son comparables dentro de un 10 %. Las filas de la GPU de `kernels.csv` son las que se volvieron a medir el 2026-12-18 con el benchmark
  corregido (P77): en las de la sesión final, los casos que seguían a una referencia larga de CPU se midieron con los relojes de la GPU bajos, y con ellas el unembed de d_model 256 no ganaba nunca con copias.
  `scripts/bench_ours.sh` corre esta parte con `--cpu 0`: CPU-seq ya está en `kernels.csv`
  y, como el script junta todos los CSV de la carpeta en `all.csv`, las filas de control quedarían repetidas. Para cada caso se toma el número de hilos más rápido; el cruce es el menor tamaño desde el
  que la GPU gana en ese tamaño y en todos los mayores. Los cruces y los rangos de abajo salen de un script sobre los dos CSV completos.
- **Resultado (ms: mejor CPU-mt / GPU-opt, kernel / GPU-opt, con copias):**
  - linear, las cinco formas medidas: el kernel gana desde 1 fila; con las copias, desde 16 filas en todas. 1024 → 4096: 1 fila 0,386 /
    0,0536 / 1,70; 4 filas 1,05 / 0,0573 / 1,94; 16 filas 3,73 / 0,204 / 2,13; 512 filas 105,8 / 6,10 / 9,40. Contra CPU-seq el cruce con
    copias es de 4 filas (1024 → 4096 con 4 filas: 6,47 ms en CPU-seq).
  - unembed: el kernel gana desde 1 fila; con las copias, desde 16 filas con los dos d_model, igual que contra CPU-seq. d_model 256: 1 fila
    0,0694 / 0,0082 / 0,236 (pierde); 16 filas 0,333 / 0,0209 / 0,245; 128 filas 1,66 / 0,103 / 0,427. d_model 1024: 1 fila 0,186 / 0,0192 /
    0,516 (pierde); 16 filas 1,01 / 0,0696 / 0,669; 128 filas 7,92 / 0,398 / 1,07. Con las filas de la sesión final el unembed de 256 no ganaba
    en ningún tamaño y el de 1024 recién con 128 filas (128 filas de 256: 1,07 ms el kernel y 2,29 con copias): era el error de P77.
  - atención de prefill: el kernel gana desde el tamaño más chico medido (32 consultas sin ventana, 256 con ventana 128); con las copias,
    desde 128 consultas sin ventana (16 × 64: 0,755 / 0,119 / 0,526) y desde 256 con ventana, el mismo cruce que contra CPU-seq. Con
    2048 consultas y 16 × 64: 159,5 / 24,9 / 29,1 sin ventana y 16,4 / 3,05 / 7,02 con ventana.
  - atención de decode: con las copias la GPU no gana en ningún tamaño, porque cada llamada copia la caché de K y V entera (16 × 64,
    contexto 2048, lote 64: 27,6 / 5,99 / 110,9). El kernel gana desde contexto 32 con lotes de 16 y 64 sin ventana y desde 256 con
    ventana; con lote 1 y sin ventana no gana en ningún contexto (16 × 64 con 2048: 0,251 / 0,305; 4 × 64 con 2048: 0,121 / 0,297).
- **Lectura:** en los linear de 128 filas o más el mejor CPU-mt (12 a 16 hilos) es 6 a 8 veces CPU-seq (5,5 en el unembed de 128 filas con d_model 256), y las copias de los pesos (de 0,75 a 16
  MiB) fijan en la GPU un piso de 0,16 a 1,70 ms (lo que tarda con copias una sola fila, del linear 256 → 768 al 1024 → 4096) que un producto de 4 filas ya no alcanza a pagar contra CPU-mt; por eso el cruce con copias
  del linear sube de 4 a 16 filas. El unembed se midió con 1, 16 y 128 filas: cruza en 16 contra los dos. La atención de prefill crece con el cuadrado de N y el cruce no se movió. La atención de decode de una
  sola consulta lanza un bloque por cabeza (4 o 16), muy poco para llenar la GPU, mientras CPU-mt reparte esas mismas cabezas entre
  hilos: con lote 1 empatan o gana la CPU; con lote 16 o 64 el kernel gana entre 3,3 y 125 veces (los 28 casos). Las copias de la atención de decode miden
  un uso que el motor no tiene: en `GpuEngine` la caché vive en la GPU y nunca se copia, así que para el motor la comparación que vale es
  la del kernel. Que CPU-mt sea más lento que CPU-seq en los casos más chicos (la atención de decode con ventana, por ejemplo) es el
  costo de despertar a los hilos (D28).
- **Conclusión:** contando las copias, la GPU le gana a CPU-mt en el prefill desde unas 16 filas en los productos (linear y unembed) y 128 consultas en la
  atención. En el decode de una sola petición el producto gana sólo porque los pesos ya están en la GPU, y la atención de una consulta
  empata o pierde: lo que hace ganar al decode en la GPU es el lote (E37) y no un kernel más rápido.

### E63. Motor de GPU sobre los seis modelos de escalado (2026-12-19)
- **Pregunta:** ¿cómo crecen el prefill, el decode y el lote del motor de GPU con el ancho (d_model 512, 768, 1024) y la profundidad (6 y 12
  capas)? Hasta ahora sólo `scale_1024x12` tenía filas de GPU; las tendencias de escalado del informe salían de la CPU.
- **Qué cambió:** nada en el código; se midieron los cinco modelos que faltaban.
- **Método:** `build-cpumt-cuda/bench_gpu_engine --runs 10 --warmup 3 --export export/scale_<cfg> --part prefill,decode,nokv,batch,pcie --lengths 32,128,512,2048
  --preliminary 0`, el comando del grupo `scale_1024x12` de `scripts/bench_ours.sh`, un modelo a la vez (`results/ours/gpu_engine/scale_<cfg>.{csv,log}`,
  87 filas cada uno, agregadas a `all.csv`). Carga de 1 minuto entre 0,05 y 0,99 al empezar cada modelo (la del final de uno es la del comienzo
  del siguiente); la GPU a 2580 MHz. Todos los lotes (hasta 64 con contexto 128) entraron en los 6 GB. 383 s en total.
- **Resultado (ms; gpu-opt de punta a punta salvo que se diga; `scale_1024x12` es el de la sesión final):**

  | Modelo | Parámetros | Prefill 2048 opt | Prefill 2048 ingenuo | Decode, contexto 2048 opt / ingenuo | Decode, contexto 32 | Lote 64 (contexto 128), tokens/s | KV del lote 64 |
  |---|---|---|---|---|---|---|---|
  | 512 x 6 | 20,5 M | 184,1 | 636,8 | 4,03 / 4,83 | 0,70 | 12428 | 192 MiB |
  | 512 x 12 | 39,4 M | 340,5 | 1203,2 | 8,92 / 9,10 | 1,64 | 5720 | 384 MiB |
  | 768 x 6 | 44,9 M | 332,9 | 1192,3 | 4,56 / 6,45 | 1,19 | 6075 | 288 MiB |
  | 768 x 12 | 87,5 M | 721,2 | 2482,3 | 9,15 / 11,61 | 2,54 | 3358 | 576 MiB |
  | 1024 x 6 | 78,8 M | 573,9 | 2040,7 | 5,61 / 8,47 | 2,07 | 3824 | 384 MiB |
  | 1024 x 12 | 154,4 M | 1085,0 | 3882,5 | 10,50 / 15,72 | 3,87 | 2031 | 768 MiB |

- **Lectura:** el prefill de 2048 tokens crece con los parámetros: de 7,0 a 9,0 ms por millón de parámetros en los seis modelos, y el
  optimizado es de 3,44 a 3,58 veces más rápido que el ingenuo en todos (el producto de matrices domina en todos los tamaños). El decode con
  contexto 2048 crece con la cantidad de capas y casi nada con el ancho: de 0,67 a 0,94 ms por capa (512: 0,67 y 0,74; 768: 0,76 y 0,76; 1024:
  0,94 y 0,87); 12 capas cuestan de 1,87 a 2,21 veces lo que 6 con el mismo ancho. La atención de decode lanza un bloque por cabeza (8, 12 o 16)
  y recorre las 2047 claves: con pocas cabezas la GPU queda medio vacía y el ancho no se nota (E62 vio lo mismo con lote 1). La ventaja del
  optimizado en decode es mayor cuanto más ancho (1,20 y 1,02 veces con 512 x 6 y 512 x 12, 1,41 y 1,27 con 768, 1,51 y 1,50 con 1024), porque lo que
  mejora es el producto de matrices, y con 512 x 12 el paso lo domina la atención. Control de consistencia: `1024x6` tarda 0,53 veces lo de
  `1024x12` en prefill y en decode, que es la proporción de capas (6/12) más la parte fija (embedding y unembed).
- **Conclusión:** en la GPU el prefill escala con los parámetros (el producto de matrices) y el decode de una sola petición con la profundidad
  (la atención por capa); para el decode, duplicar el ancho cuesta mucho menos que duplicar las capas. El lote crece de 2031 a 12428 tokens/s
  del modelo más grande al más chico.

### E64. PyTorch en GPU sobre los mismos modelos: prefill y decode contra nuestro motor (2026-12-19)
- **Pregunta:** ¿la distancia con PyTorch que mide el marcador en `scale_1024x12` (S2 y S3) se mantiene en los modelos más chicos?
- **Qué cambió:** nada en `reference/bench_torch.py`. Por P78 y P79 las corridas usaron `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` y
  `TORCHINDUCTOR_COMPILE_THREADS=1`.
- **Método:** `reference/bench_torch.py --scale export/scale_<cfg>/model.pt --device cuda --only S2,S3 --runs 10 --warmup 3` (el `model.pt` del mismo export que
  usó el motor; eager y `torch.compile(mode="reduce-overhead")`), `results/torch/scale_<cfg>_cuda.{csv,log}`. `512x6`, `512x12` y `768x6` en un
  solo proceso, como la sesión final; `768x12` y `1024x6` con cada caso en su proceso (`reference/s2_driver.py` para S2) y el lote 16 con la caché
  llenada al azar (P78, `reference/s2_fill_driver.py`). S4 no se corrió:
  la atención sola depende del número de cabezas y no de la profundidad, y para d_model 1024 ya está en `cuda.csv`. Carga de 1 minuto de 0,08 a 0,99 al
  empezar cada corrida. Controles: `scale_1024x12` repetido (`scale_1024x12_cuda_control.log`, sin CSV) contra `cuda.csv`: S2 lote 1 eager 7,71 contra
  7,55 ms (+2 %), compilado 7,93 contra 8,56 (-7 %); S3 de 2048 eager 152,0 contra 155,0 (-2 %), compilado 163,4 contra 154,7 (+6 %); en los prefill
  de menos de 10 ms la diferencia llega al 19 % en eager y al 61 % en compilado (prompt 32: 8,14 contra 5,05). El lote 16 de `1024x12` no entró ni
  con la caché al azar. Valores atípicos repetidos antes de aceptarlos: el S3 de prompt 32 compilado de `512x12` dio 29,2 ms (mínimo 7,3) y repetido
  6,83 (el CSV trae la repetición de todo el S3 de ese modelo; la primera corrida queda en el log); el S2 lote 1 compilado de `768x6` dio 19,98 ms en un
  proceso aparte contra 2,98 en el original, y dos repeticiones de cada forma dieron de 3,16 a 3,43 (`scale_768x6_cuda_splitcheck.log`); en una de ellas
  el lote 16 compilado dio 19,6 contra 13,3 eager. Unas 36 min con los intentos fallidos (corridas útiles: 289 s, 280 s, 140 s y 2 min).
- **Resultado (ms; nuestro gpu-opt de E63; PyTorch eager / compilado; en S2 PyTorch incluye el top-p y nuestro decode no):**

  | Modelo | Prefill 2048: nuestro | PyTorch | PyTorch / nuestro | Decode, contexto 2048: nuestro | PyTorch | PyTorch eager / nuestro | PyTorch lote 16 |
  |---|---|---|---|---|---|---|---|
  | 512 x 6 | 184,1 | 29,5 / 28,6 | 0,16 | 4,03 | 3,56 / 2,89 | 0,88 | 11,3 / 10,3 |
  | 512 x 12 | 340,5 | 59,3 / 61,1 | 0,17 | 8,92 | 6,56 / 5,12 | 0,74 | 18,8 / 21,6 |
  | 768 x 6 | 332,9 | 50,5 / 52,1 | 0,15 | 4,56 | 3,80 / 2,98 | 0,83 | 13,3 / 13,3 |
  | 768 x 12 | 721,2 | 115,6 / 104,1 | 0,16 | 9,15 | 6,61 / 6,46 | 0,72 | 28,4 / 28,6 (caché al azar) |
  | 1024 x 6 | 573,9 | 85,6 / 79,1 | 0,15 | 5,61 | 4,10 / 4,11 | 0,73 | 20,1 / 18,7 (caché al azar) |
  | 1024 x 12 (`cuda.csv`) | 1085,0 | 155,0 / 154,7 | 0,14 | 10,50 | 7,55 / 8,56 | 0,72 | 34,2 / 34,9 |

  Prefill corto (prompt 32, ms, nuestro / PyTorch eager): 2,49 / 2,89 y 5,01 / 5,63 en los de 512 (gana el nuestro), 4,27 / 2,73, 9,09 / 5,56,
  7,78 / 2,98 y 14,55 / 6,69 en los demás.
- **Lectura:** el prefill de 2048 de PyTorch eager es de 5,7 a 7,0 veces más rápido que el nuestro en los seis modelos, casi la misma razón en todos:
  es el GEMM de cuBLAS contra nuestro producto (E57, D132), y no depende del tamaño. En decode con contexto 2048 PyTorch eager es de 1,13 a 1,39
  veces más rápido aun contando su muestreo: 1,13 y 1,20 en los de 6 capas de 512 y 768, y de 1,36 a 1,39 en los otros cuatro. Con prompts de
  32 tokens nuestro motor gana en los dos modelos de 512 (lanzamientos fijos de PyTorch contra un producto chico). El compilado no ayuda de forma
  estable: entre procesos el mismo caso cambia de -12 a +13 % y a veces cae en un estado lento (de 1,5 a 6 veces); no se citan diferencias entre eager y
  compilado menores que eso.
- **Conclusión:** la distancia del marcador en `scale_1024x12` no es un efecto del modelo grande: el prefill queda de 5,7 a 7 veces detrás en todos los
  tamaños y el decode de una petición entre 1,13 y 1,39 veces detrás.

### E65. ¿Desde qué tamaño de corpus le gana la GPU a CPU-mt en el tokenizador? (2026-12-19)
- **Pregunta:** E28 y E29 compararon con el corpus entero (3,9 MB). ¿Desde qué tamaño de corpus la GPU optimizada (de punta a punta, con copias)
  le gana al mejor CPU-mt, en el entrenamiento de 768 fusiones y en la codificación?
- **Qué cambió:** nada en el código. Prefijos del corpus cortados en el último salto de línea antes de 0,25, 0,5, 1 y 2 MiB: 261970, 524117, 1048489 y
  2097095 bytes, y el corpus entero, 3940820 bytes (en `/tmp`, fuera del repositorio).
- **Método:** `bench_tokenizer --runs 10 --warmup 3 --corpus <prefijo>` con `--device gpu --impl naive|optimized` (`build-cpumt-cuda`), `--threads 1`, `4`
  (el mejor para entrenar, E28) y `6` (el mejor para codificar, E29) (`build-cpumt`), y `reference/bench_hf_tokenizer.py --runs 10 --warmup 3 --skip-noregex`
  (el chequeo sin regex compara con los tokens del corpus entero, así que no aplica a un prefijo; el entrenamiento de Hugging Face corre 3 veces).
  Cada dispositivo y tamaño en su propio proceso, primero toda la GPU y después la CPU (P77). La codificación usa las 768 fusiones de
  `data/tokenizer/merges.txt`. Filas: `results/ours/gpu_tokenizer/corpus_sweep.{csv,log}` (GPU y Hugging Face) y `results/ours/cpu_mt/tokenizer_corpus_sweep.{csv,log}`
  (CPU). Carga de 1 minuto de 0,69 a 0,99 y de 5 minutos de 0,35 a 1,04 al empezar cada corrida; 926 s. Repetición de control de la GPU optimizada en
  0,25, 0,5 y 1 MiB y el corpus entero y de CPU-mt de 6 hilos en 0,25 y 0,5 MiB (`corpus_sweep_recheck.log`).
- **Resultado (ms, mediana de 10; el mejor CPU-mt es el menor de 4 y 6 hilos):**

  | Corpus | Entrenar 768: CPU-seq | mejor CPU-mt | GPU ingenua | GPU opt | HF | Codificar: CPU-seq | mejor CPU-mt | GPU opt | HF |
  |---|---|---|---|---|---|---|---|---|---|
  | 0,26 MB | 1171 | 489 (6 h) | 157 | 125,5 | 538 | 45,8 | 44,8 (6 h) | 60,0 | 69,7 |
  | 0,52 MB | 1257 | 646 (6 h) | 171 | 134,3 | 537 | 99,7 | 82,5 (6 h) | 75,0 | 139,8 |
  | 1,05 MB | 1502 | 884 (4 h) | 196 | 171,6 | 753 | 187,0 | 174,8 (6 h) | 66,1 | 328,8 |
  | 2,10 MB | 2117 | 1289 (6 h) | 219 | 211,7 | 1054 | 378,7 | 302,6 (6 h) | 91,6 | 757,9 |
  | 3,94 MB | 3084 | 1676 (4 h) | 280 | 234,4 | 1482 | 729,6 | 377,8 (6 h) | 95,1 | 1573 |

  Repetición: GPU opt entrenar 768 134,7 / 155,1 / 164,6 / 211,1 y codificar 56,2 / 54,1 / 73,4 / 93,9 (0,26 / 0,52 / 1,05 / 3,94 MB); CPU-mt de 6 hilos codificar 44,1 y 86,9.
- **Lectura:** entrenando, la GPU optimizada gana en todos los tamaños medidos: 3,9 veces al mejor CPU-mt con 0,26 MB y 7,2 con el corpus entero;
  el cruce está por debajo de 0,25 MiB. Con 0,26 MB su tiempo (125 ms) es casi todo costo fijo de las 768 rondas (E30), mientras que el de la CPU
  no baja de 489 ms porque cada ronda recorre la secuencia. Codificando, el cruce está entre 0,25 y 0,5 MiB: con 0,26 MB gana CPU-mt (44,8 contra 60,0;
  en la repetición 44,1 contra 56,2), con 0,52 MB ya gana la GPU (82,5 contra 75,0; en la repetición 86,9 contra 54,1) y con el corpus entero 4,0 veces.
  La codificación en la GPU tarda de 54 a 75 ms en todos los tamaños hasta 1 MB, con una dispersión de un 20 % entre corridas (mínimo y máximo de
  45 a 83 ms con 0,26 MB): son las 768 pasadas con una lectura del largo cada una (E29, E30). El corpus entero codificado en la GPU da 94 a 95 ms en
  esta sesión contra 80,8 ms en la final (con los mínimos 78,5 y 75,8), una diferencia entre sesiones; el entrenamiento coincide (234 y 211 contra
  233). CPU-seq y CPU-mt del corpus entero quedan dentro de un 6 % de la sesión final (3084 contra 2920 y 1676 contra 1578).
- **Conclusión:** con 768 fusiones la GPU optimizada conviene para entrenar desde el corpus más chico medido (0,25 MiB) y para codificar desde unos
  0,5 MiB; por debajo de eso, codificar en la CPU con 6 hilos es más rápido porque la GPU paga un costo fijo de unos 50 ms.

### E66. Distribución de la latencia por petición del servidor (2026-12-19)
- **Pregunta:** E36 y E60 dan p50 y p95 de la latencia con 1, 4 y 16 clientes. ¿Cómo es la distribución entera y de qué partes está hecha?
- **Qué cambió:** `bench_server --latencies PATH` escribe una fila por petición de cada corrida medida (sin las de calentamiento): modo, clientes,
  corrida, índice de la petición, total y sus partes (tokenizar, cola, prefill, decode, de `Completion` en `src/server/request.h`); se valida como las
  demás opciones (un nombre vacío, `--only batching|metrics` o la misma ruta que `--csv` son errores de uso, código 2; una ruta que no se
  puede escribir falla con código 1 antes de medir) y lo prueba `tests/apps_error_paths.sh` (cuatro errores de uso, la ruta no escribible y una corrida que debe escribir el encabezado y 96 filas; la prueba falló antes del cambio con "unknown option --latencies" y pasa después).
- **Método:** `bench_server --runs 10 --warmup 3 --only concurrency --preliminary 0 --latencies ...` con `--device gpu` y con `--device cpu --threads 8
  --cpu-mode across` (las opciones de `concurrency_gpu` y `concurrency_cpu_across8` de la sesión final), `results/ours/server/latencies_{gpu,cpu_mt}.{csv,log}`,
  480 filas cada uno (8, 8 y 32 peticiones por corrida para 1, 4 y 16 clientes, 10 corridas). Carga de 1 minuto 0,74 al empezar las dos. 4 s y 17 s.
  Control: la mediana sobre las corridas del p50 y el p95 de cada corrida, calculada desde las filas con la misma interpolación que `percentile()`
  de `src/server/metrics.cpp`, coincide con lo que imprime el programa en los seis casos (diferencia máxima 0,0001 ms, el redondeo de las filas);
  en cada fila las cuatro partes suman el total con una diferencia de 0,0002 ms como máximo.
- **Resultado (ms; todas las peticiones de las 10 corridas juntas; las partes son medias):**

  | Modo, clientes | p10 | p50 | p90 | p95 | p99 | máx. | cola | prefill | decode |
  |---|---|---|---|---|---|---|---|---|---|
  | GPU, 1 | 15,1 | 16,6 | 23,2 | 24,4 | 27,3 | 27,7 | 0,03 | 0,81 | 17,1 |
  | GPU, 4 | 17,9 | 21,4 | 29,1 | 29,4 | 31,6 | 31,6 | 0,68 | 2,07 | 19,7 |
  | GPU, 16 | 32,8 | 38,2 | 41,8 | 43,6 | 44,4 | 48,5 | 1,80 | 7,61 | 28,6 |
  | CPU 8 hilos entre peticiones, 1 | 61,4 | 70,7 | 75,0 | 75,8 | 77,4 | 79,1 | 0,04 | 14,3 | 55,6 |
  | CPU 8 hilos entre peticiones, 4 | 78,0 | 96,2 | 114,6 | 116,6 | 121,7 | 121,7 | 8,56 | 18,1 | 67,5 |
  | CPU 8 hilos entre peticiones, 16 | 242,9 | 254,9 | 268,6 | 269,2 | 270,3 | 271,0 | 11,97 | 38,3 | 204,4 |

  Lo que imprime el programa (mediana de las 10 corridas): GPU p50 16,9 / 22,2 / 38,4 y p95 22,9 / 24,9 / 40,5; CPU p50 70,8 / 93,3 / 254,3 y p95 74,6 /
  102,6 / 263,5; GPU 1768 / 5717 / 13150 tokens/s y CPU 461 / 1360 / 1994. Tokenizar cuesta de 0,007 a 0,034 ms por petición.
- **Lectura:** la distribución es estrecha: el p99 queda a menos de 1,7 veces el p50 en los seis casos, y con 16 clientes a 1,16 veces en la GPU y 1,06 en la CPU
  (todas las peticiones esperan lo mismo en un lote lleno). La cola larga relativa está con 1 y 4 clientes en la GPU (p90 1,4 veces el p50): son corridas
  enteras más lentas, no peticiones sueltas (el p50 por corrida va de 15,4 a 21,1 ms con 1 cliente). El decode es de 72 a 95 % del total; con 16
  clientes la cola y el prefill suben (en la GPU 1,8 y 7,6 ms: las peticiones que llegan esperan que el lote termine su paso y su prefill comparte
  pasos con los decode de las demás). Frente a la sesión final (E36), la GPU dio p50 16,9 / 22,2 / 38,4 contra 18,6 / 19,2 / 34,9 y 13150 contra 14485
  tokens/s con 16 clientes (-9 %), la CPU p50 254 contra 235 con 16 clientes (+8 %): la misma forma, con esta sesión un poco más lenta en la carga alta
  (la memoria del anfitrión estaba casi agotada, P79).
- **Conclusión:** el servidor no tiene colas largas: con 16 clientes el p99 está a 1,16 veces la mediana en la GPU; la latencia la decide el decode y, con
  muchos clientes, la espera al lote.

### E67. ThreadSanitizer: la salida completa guardada como evidencia (2026-12-19)
- **Pregunta:** E46 registró que `./run_all_tests.sh --tsan` pasa sin carreras, pero la salida no estaba guardada. ¿Sigue pasando con el código de
  hoy (incluida la opción `--latencies` de `bench_server` y la prueba nueva de `apps_error_paths`)?
- **Qué cambió:** nada; es una corrida de pruebas, no de tiempos.
- **Método:** `./run_all_tests.sh --tsan` (compilación de CPU en `build/` con todas sus pruebas, y después `build-tsan/` con `ENABLE_TSAN=ON`, cada
  programa `test_*` bajo TSan con `halt_on_error=1` y `setarch -R`; `test_gpu_*` quedan fuera por omisión, D112), la salida entera por
  `scripts/sanitize_paths.sh` en `results/tests/tsan.log` (con `environment.txt`). Por P79, `build/` y `build-tsan/` se compilaron antes con `-j 4`
  (unos 90 s); la máquina con carga 0,91 al empezar.
- **Resultado:** código de salida 0, 1001 s en total (16 min 41 s). Compilación de CPU: 12 pruebas sin etiqueta `gpu` pasan en 23 s (`apps_error_paths`
  incluida, ahora con `bench_server`) y las 6 emuladas en 310 s (`test_gpu_engine` 169 s). Bajo TSan, 13 programas, todos con "0 failed" y sin ningún
  aviso de ThreadSanitizer: `test_bench_common` 12 pruebas, `test_bpe_tokenizer` 30, `test_bpe_tokenizer_mt` 17, `test_build_smoke` 2, `test_cpu_engine` 22,
  `test_cpu_ops` 27, `test_cpu_ops_mt` 6, `test_cuda_compat_smoke` 1, `test_sampling` 45, `test_server` 27, `test_server_gpu` 3, `test_thread_pool` 8,
  `test_weights` 11 (211 pruebas); `test_gpu_bpe`, `test_gpu_engine`, `test_gpu_ops` y `test_gpu_sampling` saltadas por `TINYLLM_TSAN_SKIP`.
- **Conclusión:** el código multihilo (pools, servidor, métricas) corre sin una carrera bajo TSan, y ahora hay un log que lo muestra.

## Pendientes de diseño

- **Estado del muestreo por petición (servidor), resuelto en D40, D92 y D98:** `sample_requests` y
  `GpuSampler::sampleRequests` toman una fila por petición con el `Sampler` de esa petición (D40); el servidor crea un
  `Sampler` por petición con la semilla que ella trae y lo que una petición produce no depende de con quién comparte el
  lote (D92, D98). `sampleBatch` (un solo `Sampler` para todo el lote) sigue existiendo para los benchmarks y las apps
  de una sola petición.
- **Muestreo en la GPU:** memoria compartida dinámica del tamaño de la fila (más bloques por SM con vocabularios
  chicos, D47), vocabularios mayores de 4096 (hoy lanza `std::invalid_argument`), memoria del host fijada
  (`cudaMallocHost`) y flujos para solapar las copias con el kernel, y las mediciones finales de E11 a E14 con la
  máquina quieta.
- **Memoria de trabajo y caché para el lote (resuelto en D55, D92 y D111):** `GpuEngine` reserva buffers de trabajo y un pool
  de huecos de KV una sola vez (D55); el servidor tiene un pool de slots de KV reservado al arrancar (D92); y `CpuEngine` ya no
  pide memoria en cada paso: un juego de buffers por hilo (D111). Queda abierto, y es chico: cada `Sampler` reserva sus
  vectores de trabajo la primera vez que muestrea (una vez por petición) y `decodeStep` devuelve los logits por valor (una
  reserva por paso).
- **Comparación greedy con casi empates para CUDA (resuelto en D53):** la regla está en `tests/test_gpu_engine.cu`; falta
  usarla en la comparación con las salidas de PyTorch (`reference.json`) si se compara la GPU contra ellas directamente.
- **Motor de GPU (D51, D54, D55):** mosaico de registros para el producto (4 x 4 salidas por hebra: el prefill de 1024 x 12 da
  0,6 TFLOP/s), atención de decode con las claves partidas entre bloques para una sola solicitud ("flash decoding", E17),
  atención de prefill con mosaicos de K y V compartidos entre consultas, memoria del host fijada y flujos para solapar las
  copias (E20), un anillo de `window` posiciones en la caché con ventana (D15), y las mediciones finales de E15 a E20 con la
  máquina quieta (`--preliminary 0`; los comandos están en `scripts/bench_ours.sh --gpu-engine`, D114). El muestreo de `GpuSampler`
  directo sobre `deviceLogits()` sin pasar por el host ya está hecho (D110).

## Ideas de experimentos (para la bitácora)
- Tamaño del catálogo: 512, 1024 y 2048.
- Compresión del tokenizador: bytes por token en la Biblia y en el Quijote; tokens por palabra en un
  texto muy distinto (inglés).
