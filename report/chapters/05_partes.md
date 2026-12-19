# 5. Las cuatro partes: ideas del curso, optimizaciones y comparación

Este capítulo tiene una sección por parte de la sección 1 del enunciado. Cada sección sigue el mismo orden: (1) las ideas del curso que se reconocieron y el archivo del curso que imita cada pieza; (2) los pasos de optimización, uno por uno, con su efecto medido; (3) la comparación de CPU-seq, CPU-mt, GPU-naive, GPU-opt y PyTorch, con el cruce. Todas las cifras son de la sesión de medición final (D130): 10 corridas tras 3 de calentamiento, con la máquina ociosa, salvo donde se indica. Las series de la segunda sesión (D134, 19 de diciembre: los modelos de escalado en la GPU, el tokenizador con corpus más chicos y la latencia por petición del servidor) lo dicen en su texto. Las figuras se dibujan en `build.py` directamente desde los CSV de `results/`, y cada punto lleva una barra vertical del mínimo al máximo de sus corridas (en casi todos los casos de la GPU la barra no sale del marcador). Para CPU-mt se toma en cada punto el número de hilos con la menor mediana; el barrido completo está en la figura {{ref threads_sweep}}.

{{fig threads_sweep | Aceleración de CPU-mt sobre 1 hilo con 1, 2, 4, 6, 8, 12 y 16 hilos (`results/ours/cpu_mt/all.csv`). La línea punteada es la aceleración ideal. El i7-13620H tiene 6 núcleos de rendimiento con 2 hilos cada uno y 4 núcleos eficientes. Barras: la aceleración calculada con el máximo y con el mínimo de las corridas de cada número de hilos (la barra del decode del modelo entrenado con 8 hilos llega abajo del eje por una corrida lenta).}}

## 5.1 Parte A: tokenizador

**Ideas del curso.** Histograma con tablas privadas (ejemplo 61; `07_histogram/04_private_shared.cu`), reducción de máximo con un orden total (ejemplo 56; `08_reduction`), escaneo y filtro con banderas (ejemplo 54; `09_scan`, `10_filter/04_flags_scan_scatter.cu`). Lo nuevo respecto del curso: la paridad de las corridas en la fusión sin solapamiento (D34, D73), la clave de 64 bits con el desempate (D72) y la tabla hash en memoria compartida (D74).

**Pasos de optimización.** La tabla {{ref tok_steps}} da el efecto de cada paso. Los tiempos por fase de la GPU salen de una corrida de `train_tokenizer --device gpu` por versión (`results/ours/gpu_tokenizer/phases_*.log`), sumados en las 768 rondas con eventos de CUDA; el resto, de los CSV con 10 corridas.

{{tab tok_steps | Pasos de optimización del tokenizador y su efecto medido.}}

| Paso | Decisión | Antes | Después |
|---|---|---|---|
| CPU-mt: tablas privadas por franja con suma por rangos de bins (4 hilos, una ronda del texto inicial) | D32, E4 | 5,06 ms (secuencial) | 2,20 ms (2,3 veces) |
| CPU-mt: franja mínima de 2<sup>18</sup> tokens (entrenar 768 fusiones) | D36, E6 | 2901 ms (1 hilo) | 1578 ms con 4 hilos (1,84 veces) |
| GPU: conteo con tabla hash privada por bloque | D74, E25 | 110,0 ms | 89,1 ms (1,23 veces) |
| GPU: mejor par con shuffles y un `atomicMax` por bloque | D72, E26 | 10,7 ms | 8,4 ms |
| GPU: fusión sin arreglo de banderas, escaneo con shuffles | D75, E27 | 91,7 ms | 49,5 ms (1,85 veces) |
| GPU: secuencia residente; 12 bytes por ronda al procesador | D70, E30 | — | costo fijo de 72,6 ms de 232,9 (31 %) |

El histograma privado de la GPU no llegó a las 2 veces que se esperaban: 1,23 veces. La fusión es el paso que más ganó. Y casi un tercio del entrenamiento en la GPU no es cómputo: es lanzar 5 kernels y 2 puestas en cero por ronda y esperar dos veces al procesador. La tabla {{ref tok_fixed}} lo separa con la diferencia entre el tiempo de punta a punta y la suma de los kernels.

{{tab tok_fixed | Tiempo de punta a punta y sólo de kernels en la GPU (ms, 768 fusiones o 768 pasadas de codificación). La diferencia es el costo fijo de lanzar y esperar.}}

| Caso | Punta a punta | Sólo kernels | Diferencia | Por ronda |
|---|---|---|---|---|
| Entrenar, GPU-opt | 232,9 | 160,3 | 72,6 (31 %) | 95 µs |
| Entrenar, GPU-naive | 280,7 | 214,4 | 66,3 (24 %) | 86 µs |
| Codificar el corpus, GPU-opt | 80,8 | 51,0 | 29,7 (37 %) | 39 µs |

**Comparación.** La figura {{ref tokenizer_final}} reúne las cinco implementaciones. Con 768 fusiones, la GPU optimizada entrena en 232,9 ms: 12,5 veces menos que CPU-seq (2920 ms), 6,8 veces menos que CPU-mt con 4 hilos (1578 ms) y 6,3 veces menos que Hugging Face (1475 ms en la corrida de `bench_hf_tokenizer.py`; 1576 ms en la de `bench_torch.py`, que es la del marcador). Codifica el corpus entero (1,28 M de tokens) a 15,9 M tokens/s, 9,1 veces más que CPU-seq (1,75 M) y 4,6 veces más que CPU-mt con 6 hilos (3,48 M). Hugging Face tarda 1440 ms con su expresión regular y 1610 ms con nuestras fusiones y sin ella, que es el mismo trabajo y da los mismos ids (D78): 20 veces más que la GPU. En la CPU, el tokenizador sólo escala hasta 4 hilos (figura {{ref threads_sweep}}): cada ronda reparte poco trabajo y suma 4 MB de tablas privadas por hilo.

{{fig tokenizer_final | Tokenizador. Izquierda: tiempo de entrenamiento según el número de fusiones (CPU-mt con 4 hilos, el mejor). Derecha: codificación del corpus de 3,9 MB con 768 fusiones; las barras claras son la GPU sin las copias ni las esperas y Hugging Face con nuestras fusiones. Barras finas: mínimo y máximo de las corridas.}}

**Cruce según el tamaño del corpus.** Con el corpus entero la GPU gana todo, pero el corpus del proyecto es uno solo. La segunda sesión repitió el entrenamiento y la codificación con prefijos de 0,26, 0,52, 1,05 y 2,10 MB (cortados en un salto de línea) y el corpus entero (E65; figura {{ref tokenizer_corpus}} y tabla {{ref tokenizer_corpus_table}}). Entrenando 768 fusiones, la GPU optimizada gana en todos los tamaños: 125,5 contra 489 ms del mejor CPU-mt con 0,26 MB (3,9 veces) y 234,4 contra 1676 ms con el corpus entero (7,2 veces), así que el cruce está por debajo de 0,26 MB. Con el corpus chico el tiempo de la GPU es casi todo el costo fijo de las 768 rondas (tabla {{ref tok_fixed}}), mientras que la CPU no baja de 489 ms porque cada ronda recorre la secuencia entera. Codificando, el cruce está entre 0,26 y 0,52 MB: con 0,26 MB gana CPU-mt con 6 hilos (44,8 contra 60,0 ms; en una repetición de control, 44,1 contra 56,2), con 0,52 MB ya gana la GPU (82,5 contra 75,0 ms; repetido, 86,9 contra 54,1) y con el corpus entero, 4,0 veces (377,8 contra 95,1 ms). La codificación en la GPU tarda de 54 a 95 ms en todos los tamaños (medianas de las dos corridas), con mínimos y máximos muy separados (de 45 a 83 ms con 0,26 MB): son las 768 pasadas con una lectura del largo cada una, un costo fijo que no depende del corpus. Dos salvedades de sesión: la codificación del corpus entero en la GPU dio 95,1 ms contra 80,8 ms de la sesión final, y CPU-seq y CPU-mt salieron un 6 % más lentos que en ella; el entrenamiento en la GPU coincide (234,4 contra 232,9 ms).

{{fig tokenizer_corpus | Tokenizador según el tamaño del corpus (prefijos de `data/corpus.txt`, ambos ejes logarítmicos; `results/ours/gpu_tokenizer/corpus_sweep.csv` y `results/ours/cpu_mt/tokenizer_corpus_sweep.csv`, segunda sesión). CPU-mt es, en cada tamaño, el más rápido de 4 y 6 hilos; la GPU incluye las copias. Hugging Face entrena con 3 corridas y codifica con su expresión regular. Barras verticales: mínimo y máximo de las corridas de cada punto.}}

{{tab tokenizer_corpus_table | Tokenizador según el tamaño del corpus, ms (medianas de 10 corridas; Hugging Face entrena con 3). Entre paréntesis, los hilos del mejor CPU-mt. La razón mayor que 1 significa que gana la GPU optimizada.}}

{{gen tokenizer_corpus_table}}

## 5.2 Parte B: motor de inferencia

**Ideas del curso.** Producto matriz por matriz en prefill y vector por matriz en decode (`07_matmul.cu`, `12_matvec.cu`, `04_tiled_matmul_boundary.cu`, `03_corner_turning.cu`, `05_bank_conflicts_padding.cu`), reducción por warp para LayerNorm (`05_warp_reduce.cu`), softmax en línea y atención fusionada (`04_online_softmax.cu`, `05_flash_attention.cu`), convolución con halo (`05_conv/01_conv1d.cu`, `04_conv2d_tiled.cu`), KV cache (`06_kv_cache.cu`, `07_kv_cache_size.cu`), pool de hilos y reparto por franjas (ejemplos 55 y 58).

**Pasos de optimización.** La tabla {{ref engine_steps}} da el efecto de cada paso con los tiempos de kernel (eventos de CUDA) de `results/ours/gpu_engine/kernels.csv` (las filas de la GPU, repetidas el 18 de diciembre por P77) y los del motor completo de `trained.csv` y `scale_1024x12.csv`.

{{tab engine_steps | Pasos de optimización del motor y su efecto medido (ms).}}

| Paso | Decisión | Caso | Antes | Después |
|---|---|---|---|---|
| CPU-seq: atención con un `exp` por puntaje y P·V por posición | P8 | decode del modelo entrenado (revisión de P8) | 1,89 | 1,57 |
| CPU-mt: reparto por salidas, franja mínima de 32.768 multiplicaciones-sumas | D27, D28 | prefill de 256 tokens, entrenado | 408 (1 hilo) | 77 (16 hilos) |
| CPU-mt: lo mismo en el modelo grande | D27, D28 | prefill de 512 tokens, 1024 × 12 | 30.582 (1 hilo) | 4037 (12 hilos) |
| CPU-mt: atención por pares (fila, cabeza) sobre un umbral | D30 | decode del 1024 × 12, contexto 2048 | 73,8 (1 hilo) | 20,1 (6 hilos) |
| GPU: linear con un warp por fila de W hasta 8 filas | D51, E16 | 1024 → 4096, 1 fila, contra mosaicos | 0,2047 | 0,0552 |
| GPU: linear con mosaicos de 16 × 16 | D51, E15 | 512 filas, 1024 → 4096, contra el ingenuo | 23,37 | 6,10 |
| GPU: LayerNorm con un bloque por fila y reducción por warp | D51, E15 | 512 filas de 1024 | 0,581 | 0,0117 |
| GPU: atención fusionada con softmax en línea | D54, E15 | prefill, 512 consultas, 4 cabezas | 1,072 | 0,422 |
| GPU: lo mismo con el contexto largo | D54, E15 | prefill, 2048 consultas, 16 cabezas | 68,6 | 24,9 |
| GPU: convolución con ventana deslizante en registros | D56, E15 | 2048 tokens de 1024 | 0,0540 | 0,0202 |
| GPU: epílogos fusionados (GELU, suma residual) | D51 | no se midió aislado | — | — |
| GPU: pool de KV y decode por lotes | D55, E19 | 16 solicitudes contra 1, entrenado | 2162 tokens/s | 16.741 tokens/s |

La atención fusionada gana 2,3 a 2,8 veces sobre la versión de tres kernels en el prefill (los 20 casos medidos, con 4 y 16 cabezas, con y sin ventana). El motor optimizado lanza 10 kernels por capa en un paso de decode y el ingenuo 16 (epílogos fusionados y una sola atención en vez de puntajes, softmax y P·V); el prefill lanza uno más por capa en cada versión, el que guarda la historia de la convolución. Con las 6 capas del modelo entrenado y 3 lanzamientos fuera de las capas (embedding, LayerNorm final y un-embedding) son 63 y 99 lanzamientos por paso, que es lo que cuenta `ncu`. El motor completo optimizado es 3,4 a 3,9 veces más rápido que el ingenuo en el prefill (3882 contra 1085 ms con 2048 tokens del 1024 × 12) y 3,0 a 3,9 veces en el decode con contexto corto (1,65 contra 0,419 ms en el modelo entrenado con contexto 32; 11,74 contra 3,87 ms en el 1024 × 12). Con contexto 2048 la ventaja del decode baja a 1,5 veces (15,72 contra 10,50 ms), porque la atención de una sola solicitud no llena la GPU (sección 6.4). El cruce contra CPU-mt, kernel por kernel (en el prefill desde unas 16 filas en los productos, linear y unembed, y 128 consultas en la atención, contando las copias), está en la sección 6.6 (figura {{ref kernel_crossover_mt}} y tabla {{ref crossover_mt}}), y el de las demás familias (LayerNorm, convolución, GELU, suma residual, embedding y unembed) en la figura {{ref kernel_families}} y la tabla {{ref family_crossover}}.

**Prefill.** La figura {{ref prefill_cpu_gpu}} muestra el tiempo hasta el primer token. En el 1024 × 12, GPU-opt es 16 a 19 veces más rápido que el mejor CPU-mt y 121 a 138 veces más rápido que CPU-seq en todos los largos medidos; PyTorch en la GPU es 2,2 a 7,9 veces más rápido que GPU-opt (6,69 contra 14,6 ms con 32 tokens; 155 contra 1085 ms con 2048). Torch-CPU con su mejor número de hilos (1915 ms con 2048 tokens) le gana a nuestro CPU-mt (17.360 ms) por 9 veces: su producto de matrices usa bloques de registros y vectores y el nuestro no (E58).

{{fig prefill_cpu_gpu | Tiempo hasta el primer token contra el largo del prompt. El modelo entrenado tiene contexto 256; las filas de PyTorch existen sólo para el 1024 × 12 (escenario S3; los otros modelos de escalado están en la figura {{ref scale_models}}). CPU-mt y Torch-CPU con el número de hilos de menor mediana en cada punto. Barras verticales: mínimo y máximo de las corridas de cada punto.}}

**Decode.** La figura {{ref decode_cpu_gpu}} muestra el costo por token con lote 1. En el modelo entrenado, GPU-opt tarda 0,42 a 0,60 ms contra 1,77 a 1,89 ms de CPU-seq: 3 a 4 veces, no más, porque el paso tiene muy poco trabajo por kernel (capítulo 6). CPU-mt no mejora el decode del modelo entrenado con ningún número de hilos (1,67 a 2,55 ms de 1 a 16 hilos, figura {{ref threads_sweep}}). En el 1024 × 12 la GPU gana 16 veces a CPU-seq con contexto 32 (3,87 contra 61,9 ms) y 7 veces con contexto 2048 (10,50 contra 73,2 ms), y 1,9 veces al mejor CPU-mt (20,1 ms con 6 hilos). Los puntos de PyTorch de esta figura son S1 y S2 e incluyen el muestreo top-p; los nuestros no (en la GPU el top-p suma 0,021 ms).

{{fig decode_cpu_gpu | Milisegundos por token en decode, lote 1, contra el contexto. Los puntos de PyTorch (S1 y S2) incluyen el muestreo top-p en cada paso. Barras verticales: mínimo y máximo de las corridas de cada punto. La barra larga de Torch-compiled con contexto 2048 es una corrida de 56 ms (mediana 8,56).}}

La KV cache es lo que hace posible ese decode. Sin ella cada token repite el prefill entero: en el modelo entrenado con contexto 256, 409 ms por token en CPU-seq contra 1,89 ms con caché, y 4,60 contra 0,605 ms en GPU-opt; en el 1024 × 12 con contexto 2048, 1087 contra 10,50 ms en GPU-opt (103 veces).

Con ventana deslizante el paso de decode del 1024 × 12 deja de crecer con el contexto: con contexto 2048 cuesta 4,14 ms con ventana 128 y 5,42 ms con ventana 512, contra 10,50 ms sin ventana y 3,87 ms con contexto 32 (`window_w128.csv`, `window_w512.csv`; sección 6.4). En la CPU la ventana se nota menos, porque allí manda la lectura de los pesos: el decode de CPU-seq con contexto 2048 baja de 73,2 a 63,1 ms con ventana 128, y el prefill de 2048 tokens de 131.220 a 122.068 ms. La figura {{ref decode_variants}} reúne las cuatro variantes que pide la sección 6.2 del enunciado: decode con y sin KV cache en los dos modelos, y decode y prefill del 1024 × 12 con y sin ventana.

{{fig decode_variants | Decode con y sin KV cache (arriba; sin caché, cada token repite el prefill de todo el contexto) y decode y prefill del 1024 × 12 sin ventana y con ventanas de 512 y 128 (abajo). CPU-seq sin caché del 1024 × 12 se midió hasta contexto 512, y con ventana la GPU desde 128 tokens (`results/ours/cpu_seq/all.csv`, `results/ours/gpu_engine/all.csv`). Barras verticales: mínimo y máximo de las corridas de cada punto.}}

**Tamaño del modelo.** La segunda sesión midió el motor de GPU y PyTorch en la GPU sobre los otros cinco modelos de escalado (D134, E63, E64; figura {{ref scale_models}} y tabla {{ref scale_table}}). El prefill de 2048 tokens de GPU-opt crece con los parámetros, de 184 ms en el 512 × 6 (20,5 M) a 1085 ms en el 1024 × 12 (154 M): de 7,0 a 9,0 ms por millón de parámetros, y el optimizado es de 3,44 a 3,58 veces más rápido que el ingenuo en los seis, porque en todos domina el producto de matrices. El decode con contexto 2048 crece con las capas y casi nada con el ancho: de 0,67 a 0,94 ms por capa, y 12 capas cuestan de 1,87 a 2,21 veces lo que 6 con el mismo ancho; la atención de decode lanza un bloque por cabeza (8, 12 o 16) y con pocas cabezas deja la GPU medio vacía. PyTorch eager hace el prefill de 2048 tokens de 5,7 a 7,0 veces más rápido que GPU-opt en los seis modelos (casi la misma razón en todos: es su GEMM de cuBLAS contra nuestro mosaico) y el decode de 1,13 a 1,39 veces más rápido aun contando su top-p; con prompts de 32 tokens nuestro motor gana en los dos modelos de 512 (2,49 contra 2,89 ms y 5,01 contra 5,63 ms) y pierde en los demás. Todos los lotes, hasta 64 con contexto 128, entraron en la memoria de la GPU para nuestro motor.

Estas filas tienen tres salvedades. (1) PyTorch se quedó sin memoria de GPU en el lote 16 de S2 (P78): las aplicaciones de Windows abiertas dejaban unos 4 GiB reservables de 6. En 512 × 6, 512 × 12 y 768 × 6 alcanzó con el asignador de segmentos expandibles; en 768 × 12 y 1024 × 6 cada caso corrió en su propio proceso y el lote 16 con la caché llenada al azar en lugar del prefill (`reference/s2_fill_driver.py`; el tiempo de un paso no depende de los valores de la caché, y sobre dos modelos que sí corrieron con el prefill el método dio el mismo eager dentro de un 7 %); el lote 16 del 1024 × 12 no entró ni así y sigue siendo el de la sesión final. (2) La compilación de `torch.compile` cerró dos veces la máquina virtual de WSL por falta de memoria del anfitrión (P79); todas las corridas de PyTorch de la sesión usaron `TORCHINDUCTOR_COMPILE_THREADS=1`, que cambia lo que tarda la compilación y no el código compilado, y las interrumpidas se repitieron enteras. El modo compilado varió de −12 a +13 % entre procesos y a veces cayó en un estado lento de 1,5 a 6 veces (E64), así que no se citan diferencias entre eager y compilado menores que eso. (3) La sesión corrió algo más lenta que la final donde las dos coinciden: el control de PyTorch sobre el 1024 × 12 quedó entre −7 y +6 % de `cuda.csv` en el decode con contexto 2048 y en los prefill de 512 y 2048 tokens (en los prefill de menos de 10 ms, hasta +19 % en eager y +61 % en compilado), y el servidor sobre la GPU dio un 9 % menos de tokens por segundo con 16 clientes (E66).

{{fig scale_models | Prefill de 2048 tokens y decode con contexto 2048 en los seis modelos de escalado, ordenados por parámetros (`results/ours/gpu_engine/scale_*.csv`, `results/torch/scale_*_cuda.csv` de la segunda sesión; 1024 × 12 de la sesión final). En la GPU, nuestro motor de punta a punta; PyTorch en S2 incluye el top-p y nuestro decode no. CPU-mt se midió sólo en el 1024 × 12. Barras verticales: mínimo y máximo de las corridas de cada punto. Las barras largas de Torch-compiled en el decode son corridas de 56 y 58 ms.}}

{{tab scale_table | Modelos de escalado: prefill de 2048 tokens y decode con contexto 2048 (ms), con las razones de CPU-seq y de PyTorch eager sobre GPU-opt. Entre paréntesis, GPU-naive. La última columna es S2 con lote 16 en PyTorch (ms por paso de 16 tokens); en 768 × 12 y 1024 × 6, con la caché llenada al azar (P78). El prefill de 2048 de CPU-seq es la mediana de 3 corridas (8 en el 512 × 6), por lo que tarda cada una; el resto, de 10.}}

{{gen scale_table}}

**Lote y copias.** La figura {{ref batching_final}} (izquierda) muestra el decode por lotes: con el modelo entrenado, 16 solicitudes cuestan 0,956 ms por paso contra 0,462 ms de una, 7,7 veces más tokens por segundo; con 64, 2,10 ms y 30.426 tokens/s (14 veces). La memoria de la KV cache crece lineal con el lote: 1,5 MiB por solicitud con capacidad 128 y 192 MiB por solicitud en el 1024 × 12 con contexto 2048, donde 16 solicitudes ocupan 3072 MiB y 64 no entran en los 6 GB. Las copias por PCIe pesan poco en el paso: subir los pesos del modelo entrenado (19,3 MiB) tarda 2,31 ms (8,8 GB/s, memoria paginable) y los del 1024 × 12 (589 MiB) 68,3 ms; bajar los logits de 1 a 64 filas cuesta 0,057 a 0,114 ms, sin depender del tamaño (E20).

{{fig batching_final | Batching. Izquierda: tokens/s del decode por lotes del motor, contexto 128; marcadores llenos para el modelo entrenado y huecos para el 1024 × 12. Derecha: tokens/s del servidor con tantos clientes como el lote máximo, 32 tokens por petición. Barras verticales: mínimo y máximo de las corridas de cada punto.}}

## 5.3 Parte C: muestreo

**Ideas del curso.** Reducción de máximo y de suma en el bloque (`08_reduction/04_shared_memory_kernel.cu`, `05/06_warp_*`), argmax con coarsening (`11_coarsened_max_kernel.cu`), scan con coarsening (`09_scan/05_coarsened_scan.cu`), merge sort estable (`ec2/11_merge`). Lo nuevo: el orden por enumeración y la red bitónica (D45), y la selección de los k mejores para k ≤ 32 (D46).

**Pasos de optimización.** Con vocabulario 1024 el orden es lo que cuesta: 0,0194 de 0,0215 ms del kernel fusionado optimizado con lote 1, el 90 % (`gpu_sampling/steps.csv`, 30 corridas). La red bitónica con las n/2 parejas repartidas entre todos los hilos (E11) baja el orden de 0,0520 a 0,0194 ms con lote 1 y de 0,1422 a 0,0430 ms con lote 64, y deja el kernel fusionado 3,5 veces más rápido que el ingenuo (0,0757 contra 0,0215 ms); con vocabulario 4096 la diferencia es de 15 veces con lote 1 (1,0735 contra 0,0727 ms). Argmax, softmax y scan están en el piso de 4 a 6 µs de cualquier kernel. Con top-k de hasta 32, seleccionar los k mejores en lugar de ordenar ahorra un 21 a 23 % del kernel (E13, D46); la configuración de cada fila viaja en una sola copia de 16 bytes (E14), sin una medición aislada.

**Comparación.** La figura {{ref sampling_final}} es S5. Con los logits ya en la GPU, el kernel optimizado tarda 0,0205 ms con lote 1 y 0,0492 ms con lote 64, contra 0,0232 y 2,709 ms de CPU-seq (55 veces con lote 64) y contra 0,257 y 0,317 ms de PyTorch eager (12,6 y 6,4 veces). Si los logits están en la CPU hay que copiarlos: el camino de punta a punta tarda 0,0764 ms con lote 1, más que un hilo de CPU, y 0,156 ms con lote 64, todavía 17 veces menos que CPU-seq. Por eso el muestreo vive en el backend, junto a los logits (D91, D110).

{{fig sampling_final | S5: top-p 0,9 con vocabulario 1024 contra el número de filas. La línea discontinua de GPU-opt incluye copiar los logits y la configuración desde el host y bajar los tokens. CPU-seq se midió con lotes 1 y 64. Barras verticales: mínimo y máximo de las corridas de cada punto.}}

## 5.4 Parte D: servidor

**Ideas del curso.** Promesas y futuros (`04_tasks_futures_promises`, ejemplos 20 y 22), monitor con variable de condición (`07_condition_variables_queue`, ejemplos 39, 41 y 42), atómicos frente a mutex (`08_atomics_memory_model`, ejemplo 43; `06_mutexes`, ejemplo 32), pool de tareas (`09_task_parallelism`, ejemplos 50 y 55).

**Pasos de diseño con efecto medible:** batching continuo con un solo dueño del backend (D90), pool de slots (D92, E39), reparto `AcrossRequests` en la CPU (D99), decode por lotes y muestreo sobre los logits del dispositivo en la GPU (D100, D110).

**Concurrencia.** La figura {{ref server_final}} da el rendimiento y la latencia con 1, 4 y 16 clientes en ciclo cerrado (32 tokens por petición, lote máximo 16). La CPU secuencial no escala: 444, 449 y 440 tokens/s, y la latencia p50 crece en proporción a los clientes (73, 285 y 1157 ms). La CPU con 8 hilos repartidos entre peticiones llega a 2153 tokens/s con 16 clientes (p50 235 ms), y la GPU a 14.485 tokens/s (p50 34,9 ms), 6,7 veces la CPU repartida.

{{fig server_final | Servidor con el modelo entrenado. Izquierda: tokens/s según los clientes. Derecha: latencia p50 (marcadores llenos) y p95 (huecos) de `submit` a la promesa cumplida. Barras verticales: mínimo y máximo sobre las 10 corridas del valor de cada corrida (tokens/s, p50 o p95). La distribución entera está en la figura {{ref server_latency}}.}}

**Distribución de la latencia.** El p50 y el p95 resumen la latencia en dos números; la segunda sesión guardó, con la opción nueva `bench_server --latencies`, una fila por petición de las 10 corridas medidas (E66; figura {{ref server_latency}} y tabla {{ref latency_table}}). La distribución es estrecha: el p99 queda a menos de 1,7 veces la mediana en los seis casos, y con 16 clientes a 1,16 veces en la GPU y a 1,06 en la CPU, porque con el lote lleno todas las peticiones esperan lo mismo. La cola relativa más larga está con 1 y 4 clientes en la GPU (el p90 a 1,4 veces la mediana): son corridas enteras más lentas, no peticiones sueltas. El decode es la mayor parte de la latencia en todos los casos; con 16 clientes en la GPU la cola y el prefill suben a 1,8 y 7,6 ms de media, porque una petición nueva espera a que el lote termine su paso y su prefill comparte pasos con los decode de las demás. Esta sesión dio con 16 clientes 13.150 tokens/s en la GPU contra 14.485 de la sesión final (un 9 % menos) y un p50 en la CPU de 254 contra 235 ms (un 8 % más): la misma forma, con la máquina un poco más lenta (P79).

{{fig server_latency | Distribución acumulada de la latencia por petición del servidor con el modelo entrenado, de `submit` a la promesa cumplida (eje logarítmico): todas las peticiones de las 10 corridas medidas, 80 con 1 y 4 clientes y 320 con 16 (`results/ours/server/latencies_gpu.csv` y `latencies_cpu_mt.csv`, segunda sesión). El número junto a cada curva es la cantidad de clientes.}}

{{tab latency_table | Percentiles de la latencia por petición (ms) sobre todas las peticiones de las 10 corridas, y la media de sus partes (`Completion`, D97). Tokenizar cuesta de 0,007 a 0,034 ms por petición.}}

{{gen latency_table}}

**Batching.** Con tantos clientes como el lote máximo (figura {{ref batching_final}}, derecha), la CPU secuencial queda en 445 a 448 tokens/s con cualquier lote: el lote es un bucle sobre las peticiones. La CPU con 8 hilos pasa de 451 a 2604 tokens/s de lote 1 a 64 (5,8 veces) y la GPU de 1932 a 23.918 tokens/s (12,4 veces), con una KV cache de 3 MiB por slot (192 MiB con 64).

**Métricas.** Actualizar dos contadores compartidos cuesta, con 1, 4 y 16 hilos, 7,9, 19,4 y 26,2 ns con un atómico `seq_cst`; 7,4, 26,5 y 31,0 ns con `relaxed`; y 11,0, 36,1 y 56,3 ns con un mutex (`server/metrics.csv`, E35). El mutex cuesta 1,4 a 2,1 veces un atómico, y el orden de memoria no se distingue del ruido. Todo es del orden de una parte en 10.000 de un paso de decode.

**Vida de una petición.** La tabla {{ref request_breakdown}} reparte la latencia media de los demos de 60 s con 4 clientes entre los tramos de `Completion` (D97). En la GPU el 87 % de la latencia es decode; lo que agrega el servidor (tokenizar, la cola y despertar al cliente) suma 1,12 ms de 19,6.

{{tab request_breakdown | Media por petición de cada tramo, con su parte de la suma, en los demos de 60 s con 4 clientes, 32 tokens por petición y lote máximo 16 (`results/ours/server/demo_gpu.log` y `demo_cpu_mt.log`).}}

{{gen request_breakdown}}

**S7 contra PyTorch.** Con 16 clientes el servidor sobre la GPU entrega 14.485 tokens/s. `bench_torch.py` genera con un lote estático de 16: con la carga igualada (prompt de 8 tokens y 32 nuevos) hace 5657 tokens/s en eager y 8587 compilado, y con su carga original (64 y 64), 5056 y 7160 (E55). El motor propio entrega 2,56 veces lo de PyTorch eager con la misma carga, aunque el servidor además mantiene la cola, las métricas y un muestreador por petición.
