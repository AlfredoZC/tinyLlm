# 2. Diseño

Este capítulo describe cómo está organizado el sistema: sus piezas, dónde vive cada dato y qué hilo toca qué. Las decisiones se citan por su identificador del registro del proyecto (D1 a D133, en `docs/decisiones.md`); los problemas, por el suyo (P1 a P76), y los experimentos, por E1 a E61. El capítulo 8 recorre los problemas y el capítulo 10 la bitácora completa.

## 2.1 Entorno y alcance

Todo el proyecto se desarrolló, entrenó y midió en una sola máquina local, no en Colab. El docente autorizó trabajar sin Colab a quien tuviera una GPU propia (D6). La máquina es:

{{tab environment | Entorno de todas las mediciones del informe, leído de `results/environment.txt` al empezar la sesión de medición final (D130).}}

| Componente | Valor |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6 GB (6141 MiB), arquitectura Ada, sm_89, 20 SM |
| Driver y CUDA | driver 576.80; CUDA 12.9 (nvcc y versión máxima del driver) |
| CPU | Intel Core i7-13620H: 6 núcleos de rendimiento con 2 hilos cada uno y 4 núcleos eficientes, 16 hilos lógicos |
| Sistema | WSL2, Ubuntu 24.04, núcleo 6.6.87.2-microsoft-standard-WSL2 |
| Compilador | g++ 13.3.0, `-O3 -DNDEBUG` (Release) para las mediciones |
| PyTorch | 2.11.0+cu128 (runtime CUDA 12.8), con `torch.compile` funcionando tras P4; `tokenizers` 0.23.3 |
| Perfiladores | Nsight Systems 2025.1.3, Nsight Compute 2025.2.1, compute-sanitizer 2025.2.1 |

Dos consecuencias de trabajar en local. Primero, la CPU de la laptop tiene 16 hilos lógicos en vez de los 2 núcleos virtuales de Colab, así que el barrido de CPU-mt va de 1 a 16 hilos (D29) y Torch-CPU se mide con los mismos valores. Segundo, el enunciado formula el roofline sobre la T4; en este informe el roofline se construye con los techos medidos de la RTX 4050 (sección 6.1), y la T4 no se midió. CMake compila además para sm_75, la arquitectura de la T4, por si hiciera falta reproducir en Colab (D7).

El código CUDA compila y pasa sus pruebas también sin GPU: sin `-DUSE_CUDA=ON` los `.cu` se compilan como C++ a través de `common/cuda_compat.h`, que emula cada lanzamiento con hilos del sistema (D7, P1). Las pruebas usan una cabecera propia (`tests/test_framework.h`, D8) para no depender de nada que se descargue.

## 2.2 Arquitectura

La figura {{ref diag_architecture}} muestra las cuatro partes del enunciado y cómo se conectan. Los hilos cliente sólo tokenizan su prompt y lo dejan en una cola; un único hilo planificador es dueño del modelo y decide, entre dos pasos de decode, qué peticiones entran al lote y cuáles salen.

{{fig diag_architecture | Arquitectura del sistema. Las flechas continuas son llamadas; las discontinuas, la respuesta que vuelve al cliente por su `std::future`. El recuadro discontinuo es la interfaz `InferenceBackend`, la única parte que cambia entre CPU y GPU.}}

{{tab components | Componentes, archivos y decisiones que los definen.}}

| Parte | Archivos | Qué hace | Decisiones |
|---|---|---|---|
| A. Tokenizador | `src/tokenizer/bpe_tokenizer.*`, `gpu_bpe.*` | BPE a nivel de byte: aprende 768 fusiones (vocabulario 1024), codifica y decodifica; versiones CPU-seq, CPU-mt y GPU con las mismas fusiones | D3 a D5, D9 a D12, D31 a D36, D70 a D78 |
| B. Motor | `src/model/cpu_engine.*`, `cpu_ops*.*`, `gpu_engine.*`, `kernels/gpu_ops.*` | Embedding, LayerNorm, convolución causal, atención con ventana opcional, MLP, un-embedding; prefill y decode con KV cache | D13 a D16, D27 a D30, D50 a D59 |
| C. Muestreo | `src/sampling/sampler.*`, `gpu_sampling.*` | Greedy, temperatura, top-k y top-p, un generador por petición | D21 a D24, D40 a D49 |
| D. Servidor | `src/server/*` | Cola con capacidad, hilo planificador, batching continuo, métricas y apagado | D90 a D101 |
| Medición | `bench/*.cpp`, `reference/bench_torch.py` | Mediana de 10 corridas tras 3 de calentamiento, mínimo y máximo, CSV común | D25, D26, D29, D49, D58 |

Cada operación del motor existe en cuatro implementaciones que producen el mismo resultado dentro de la tolerancia declarada (capítulo 4):

- **CPU-seq**: una función suelta por operación, con la forma de los programas del curso, sobre punteros a `float` en orden de filas (`layer_norm_sequential`, `linear_sequential`, `attention_sequential`...). El sufijo `_sequential` indica que existe un kernel con la misma firma (D13).
- **CPU-mt**: las mismas funciones repartidas por salidas entre los hilos de un `ThreadPool` creado una sola vez (el del ejemplo 55 del curso) con `parallelFor`; cada franja llama a la función secuencial sobre su porción, de modo que el resultado es idéntico bit a bit con cualquier número de hilos (D27). Una franja nunca tiene menos de 32.768 multiplicaciones-sumas (D28), y la atención se reparte por pares (fila, cabeza) sólo por encima de 1.048.576 multiplicaciones-sumas por capa (D30).
- **GPU-naive**: la primera versión correcta de cada kernel, una hebra por salida, como lo enseña primero el curso (D50).
- **GPU-opt**: coalescencia, mosaicos en memoria compartida, reducciones por warp, fusión de epílogos y una atención fusionada con softmax en línea (D51, D54, D56). Las dos versiones de GPU se conservan y pasan los mismos tests (D45).

El motor de CPU y el de GPU comparten la estructura: `runLayers` procesa `n` tokens que empiezan en la posición `cache.length`; el prefill lo llama con `n` igual al largo del prompt y el decode con `n` = 1, y sólo cambia la forma del producto (matriz por matriz o vector por matriz, D13).

## 2.3 Organización de los datos

### 2.3.1 Pesos

`reference/export.py` escribe `weights.bin`: la magia `TLLM`, la versión 1, siete enteros de configuración y los tensores FP32 en orden de filas, little-endian, en un orden fijo (`tok_emb`, `pos_emb`, ocho tensores por capa y `ln_f`). `loadWeights` valida la configuración y exige que el archivo mida exactamente 36 + 4 × parámetros bytes antes de leer un solo tensor; un archivo truncado daría logits basura sin ningún error, que es el peor fallo posible en un motor de inferencia (D16). Cada tensor es un `std::vector<float>` plano. En la GPU todos los pesos van en una sola reserva, con cada tensor alineado a 256 B, y se copian una sola vez al construir el motor (D55). Los pesos del embedding se reutilizan como matriz del un-embedding (pesos atados).

{{tab weights | Tensores del modelo entrenado (configuración de `results/training/config_steps1500.json`). La tabla se calcula en `build.py` a partir de la configuración.}}

{{gen weights_table}}

Las configuraciones de escalado usan cabezas de 64 componentes (d<sub>model</sub> / 64 cabezas) para que entre una y otra sólo cambien el ancho y la profundidad; la mayor, 1024 × 12 con contexto 2048, tiene 154,39 M de parámetros, 617,6 MB en FP32 (D20). Cada configuración se exporta una vez y la usan el motor (`weights.bin`) y PyTorch (`model.pt`): los dos lados corren siempre los mismos pesos.

### 2.3.2 KV cache

Por cada capa hay un arreglo de K y otro de V con forma `[cabeza][posición][componente]` (D15). Un paso de decode lee, para cada cabeza, todas las K y luego todas las V; con esta disposición cada lectura es un bloque contiguo de `posiciones × head_dim` floats, mientras que con `[posición][cabeza][componente]` cada posición saltaría `d_model` floats. Es además la forma de `new_cache` en `model.py` (`[batch, heads, context, head_dim]`), lo que hace directa la comparación con PyTorch.

La memoria por secuencia es 2 × capas × capacidad × d<sub>model</sub> × 4 bytes, la fórmula 2·l·h<sub>q</sub>·d·p·N del curso con N = capacidad. Para el modelo entrenado son 2 × 6 × 256 × 256 × 4 = 3 MiB, más 18 KiB de historia de la convolución (las últimas `conv_width − 1` filas normalizadas por capa). Una función (`kvCacheBytes`) y un test comprueban la fórmula (D15, P51).

En la GPU la caché es un pool: `[capa][hueco][cabeza][capacidad][head_dim]` (figura {{ref diag_kv_layout}}). Dentro de un hueco la disposición es la de D15 y un kernel llega al hueco de una solicitud con un desplazamiento `hueco × cabezas × capacidad × head_dim`. El pool tiene `numSlots + 1` huecos: el último es del propio motor, para `forward` y `generateGreedy`, sin quitarle uno a las solicitudes. La historia de la convolución es `[hueco][capa][conv_width − 1][d_model]`, de modo que un solo `cudaMemset` reinicia un hueco (D55).

{{fig diag_kv_layout | Disposición de K (V es igual) en el pool de la GPU para una capa. Las posiciones de una cabeza son contiguas, y cada posición son `head_dim` floats contiguos.}}

{{tab kv_memory | Memoria de la KV cache (sólo K y V) según el modelo y el número de solicitudes, con la fórmula de D15.}}

| Modelo | Contexto | Por solicitud | 4 solicitudes | 16 solicitudes | 64 solicitudes |
|---|---|---|---|---|---|
| entrenado (6 × 256) | 256 | 3 MiB | 12 MiB | 48 MiB | 192 MiB |
| entrenado, capacidad 128 | 128 | 1,5 MiB | 6 MiB | 24 MiB | 96 MiB |
| 1024 × 12 | 2048 | 192 MiB | 768 MiB | 3072 MiB | 12 GiB (no entra en 6 GB) |

Con ventana deslizante la caché guarda todas las posiciones, igual que `model.py`, y la atención lee sólo las últimas `w`. Un anillo de `w` posiciones ahorraría memoria pero cambiaría el índice de cada kernel; quedó como trabajo futuro (D15, capítulo 9).

### 2.3.3 Lote y slots

El servidor no reserva memoria de caché por petición. El backend crea `numSlots` cachés al construirse y el servidor mantiene una lista de slots libres: al admitir una petición saca un número, al terminar o fallar lo devuelve, y `prefill` reinicia el slot (longitud 0 e historia de la convolución en cero; P5 mostró por qué esto último es necesario). Reservar y llenar de ceros 3 MiB por petición costaba 1,8 a 3,0 ms contra 0,0002 ms del reinicio (E39, medición preliminar que no se repitió), pero la razón principal del pool es que fija la memoria máxima desde el arranque: `maxBatch` × 3 MiB, sin fallos de memoria a mitad del servicio (D92).

En la GPU, `GpuEngine` reserva una sola vez los buffers de trabajo para `max(maxBatch, maxPrefillTokens)` filas (flujo residual, normalizadas, salida de la convolución, qkv, atención, capa oculta de 4 d<sub>model</sub>, logits). Un paso de `decodeBatch` no reserva nada: copia `tokens | huecos | posiciones` en una sola `cudaMemcpy` de 3·B enteros, y un test con `cudaMemGetInfo` comprueba que la memoria libre no cambia en 10 pasos (D55). Los logits del último paso quedan en `[maxBatch, vocab]` en la GPU (`deviceLogits()`).

### 2.3.4 Datos del tokenizador

Cada token es un `uint16_t` (D12). El conteo de pares usa un arreglo plano de `vocab × vocab` contadores indexado por `izquierda × vocab + derecha`: 1.048.576 entradas, 4 MB para vocabulario 1024 (D9). En la GPU la secuencia de tokens se queda en el dispositivo durante las 768 rondas del entrenamiento: el texto sube una vez, dos buffers se alternan en cada ronda y por ronda sólo vuelven al procesador el mejor par (8 bytes) y el largo nuevo (4 bytes) (D70).

## 2.4 Muestreo

`Sampler` encadena una función por paso en el orden temperatura, softmax estable, orden de mayor a menor, corte top-k, renormalización, corte top-p y sorteo por función de distribución inversa (D21). El orden se hace sobre el logit dividido por la temperatura, con empates por id menor (D22, D42). Cada petición del servidor tiene su propio `Sampler` con su generador `std::mt19937` y su semilla (D40), así que lo que produce una petición no depende de con quién comparte el lote (D98).

En la GPU un bloque de 256 hilos procesa una fila de logits: una fila de 1024 son 4 KB y, con los ids, 8 KB, que caben en memoria compartida, de modo que las reducciones, el scan y el orden no necesitan sincronización entre bloques (D41, D48). El número aleatorio `u` de cada fila lo genera la CPU con el generador de la petición y la GPU sólo lo recibe; así CPU y GPU pueden compararse token contra token (D43).

## 2.5 Modelo de hilos del servidor

El diseño sigue el servidor de ejemplo del enunciado (`reference/server_example/tiny_server.cpp`) y los ejemplos del curso que lo sostienen (D90). Hay tres clases de hilos y una regla: sólo el planificador llama al backend.

{{tab threads | Hilos del servidor y lo que cada uno puede tocar.}}

| Hilo | Cuántos | Qué hace | Cómo espera |
|---|---|---|---|
| Cliente | los que la aplicación cree | `submit`: valida, tokeniza (`BpeTokenizer::encode` es `const`), crea la `std::promise`, encola y devuelve el `std::future<Completion>` | `future.get()` |
| Planificador | 1, creado en el constructor de `Server` | toma peticiones para los slots libres, hace prefill, un paso de decode para todo el lote, saca las terminadas y cumple sus promesas | variable de condición de la cola, sólo con el lote vacío |
| Informe en vivo | 0 o 1 (`MetricsReporter`) | lee una instantánea de las métricas cada `--metrics-ms` | espera con tiempo límite sobre una variable de condición |
| Trabajadores del pool | N, sólo con CPU-mt | ejecutan franjas de una operación (`IntraOp`) o una petición entera del lote (`AcrossRequests`) por encargo del planificador | cola del `ThreadPool` |

La cola (`RequestQueue`) es un monitor: el mutex vive dentro de la clase junto con el `deque` que protege, y el planificador espera en la variable de condición **sólo cuando el lote está vacío**; con trabajo en curso toma lo que haya, sin esperar, y sigue con el siguiente paso (D90). Nadie hace espera activa ni duerme para esperar: las dos esperas del servidor son esperas con variable de condición, y `main` del demo espera `--seconds` con `wait_for` (D101).

La cola tiene capacidad (1024 por defecto): llena, `submit` devuelve un future con `ServerBusy` en lugar de bloquear al cliente (D94). `submit` nunca lanza; todo fallo llega como excepción en el future (`RequestRejected`, `ServerBusy`, `ServerStopped`, `InternalError`), y cada promesa se cumple en un único lugar por camino, porque una petición pasa de la cola al lote moviendo su `unique_ptr` (D95). El apagado tiene dos modos: `Drain` atiende todo lo aceptado y `Cancel` lo falla con `ServerStopped`; el `join` del hilo va dentro de un mutex porque llamar a `std::thread::join` desde dos hilos a la vez es comportamiento indefinido (D95).

Las métricas son `std::atomic` actualizados con `fetch_add` (peticiones aceptadas, terminadas, fallidas, tokens, pasos, suma de tamaños de lote, profundidad de la cola); la lista de latencias, que crece, está detrás de un mutex y se escribe una vez por petición. Los contadores se actualizan antes de cumplir la promesa, así un cliente que recibe su respuesta ya la ve contada (D96). El costo de un atómico frente a un mutex se mide en E35.

Cada `Completion` lleva cinco marcas de tiempo de `steady_clock` (figura {{ref diag_request_timeline}}); sus diferencias reparten el tiempo de una petición entre tokenizar, esperar en la cola, prefill y decode, y suman exactamente el total (D97). El cliente toma una sexta marca al volver de `get()`, que mide el costo de despertarlo.

{{fig diag_request_timeline | Vida de una petición y sus cinco marcas de tiempo. El prefill de una petición nueva se hace en el hilo del planificador, entre dos pasos de decode del lote.}}

Las pruebas del servidor verifican las reglas, no sólo los resultados: `only_the_scheduler_thread_calls_the_backend` registra qué hilos llaman al backend (exactamente uno, distinto de los clientes), y `run_all_tests.sh --tsan` ejecuta `test_server` y `test_server_gpu` bajo ThreadSanitizer (D37; el resultado de esa corrida se registra en el capítulo 4).
