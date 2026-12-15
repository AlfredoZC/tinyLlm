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

### D5. Regla de parada del entrenamiento de BPE (2026-12-14, implementada)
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
  configuración (todo positivo y ≤ 100.000, `d_model` divisible por `n_heads`, ventana ≥ 0) y exige que el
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

## Ideas de experimentos (para la bitácora)
- Tamaño del catálogo: 512, 1024 y 2048.
- Compresión del tokenizador: bytes por token en la Biblia y en el Quijote; tokens por palabra en un
  texto muy distinto (inglés).
