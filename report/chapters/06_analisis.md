# 6. Análisis

Este capítulo responde, una por una, las siete preguntas de la sección 6.7 del enunciado con los números de la sesión final. Las herramientas: Nsight Compute (`ncu`) para las métricas por kernel y el roofline, Nsight Systems (`nsys`) para los rangos NVTX y las llamadas de la API de CUDA, y `torch.profiler` para el tiempo de GPU de PyTorch (D132). En WSL2, `nsys` no graba los kernels de la GPU (P71): el tiempo de GPU de nuestro motor sale de la suma de las duraciones de `ncu`.

## 6.1 Roofline

**Pregunta.** ¿Dónde caen los kernels principales en el roofline, en prefill y en decode? ¿Cuáles están limitados por memoria y qué tan cerca llegan del límite?

**Techos.** El de cómputo FP32 es 20 SM × 128 núcleos × 2 FLOP × 2,557 GHz = 13,1 TFLOP/s, con la mediana del reloj de SM que vio `ncu` bajo carga (12,1 TFLOP/s con el reloj de 2,355 GHz que declara CUDA). El de memoria es el de una copia de 512 MiB de dispositivo a dispositivo, 169 GB/s, contra 192 GB/s de la hoja de datos (8001 MHz × 2 × 96 bits / 8). El punto de equilibrio queda en 13.091 / 169,3 = 77 FLOP por byte (`results/profiles/roofline_ceilings.csv`, D132). Los FLOP de cada kernel son instrucciones FP32 contadas por `ncu` (`fadd + fmul + 2 ffma`) y los bytes, los leídos y escritos en DRAM.

{{fig roofline | Roofline de la RTX 4050 Laptop con los kernels del modelo 1024 × 12 medidos con `ncu` (un prefill de 542 tokens y dos pasos de decode; kernels con al menos 20 µs por fase; `results/profiles/ncu_metrics.csv`). Círculos llenos: versión optimizada; cuadrados huecos: ingenua. Quedan fuera los kernels sin operaciones de punto flotante (separar q, k y v; guardar la historia de la convolución).}}

{{tab roofline_kernels | Kernels optimizados principales del modelo 1024 × 12 (`ncu_metrics.csv`). Los porcentajes son sobre 13,1 TFLOP/s y sobre 169 GB/s.}}

| Kernel | Fase | FLOP/byte | GFLOP/s | GB/s | % del pico FP32 | % del techo de memoria | Ocupación |
|---|---|---|---|---|---|---|---|
| linear, un warp por fila de W (rejillas de 1024 y 768 bloques) | decode | 0,54 | 93 a 95 | 172 a 176 | 0,7 | 102 a 104 | 93 a 94 % |
| linear, un warp por fila de W (rejilla de 256) | decode | 0,51 | 73 | 141 | 0,6 | 83 | 94 % |
| atención fusionada (16 bloques) | decode | 0,87 | 24 | 27 | 0,2 | 16 | 8 % |
| linear con mosaicos de 16 × 16, tres formas | prefill | 151 a 228 | 703 a 711 | 3 a 5 | 5,4 | 2 a 3 | 98 a 99 % |
| atención fusionada | prefill | 159 | 612 | 3,9 | 4,7 | 2,3 | 98 % |
| LayerNorm | prefill | 3,5 | 454 | 131 | 3,5 | 77 | 89 % |
| convolución con ventana | prefill | 1,1 | 183 | 164 | 1,4 | 97 | 87 % |

**Respuesta.** Los productos lineales del decode están en el techo de memoria: con intensidad de 0,5 FLOP/byte (un GEMV lee cada peso una vez y hace una multiplicación-suma con él) mueven 172 a 176 GB/s, el 102 a 104 % de la copia medida y el 90 a 92 % de la hoja de datos. Ese kernel ya no tiene qué ganar; lo que bajaría el decode es leer menos bytes (pesos en FP16 o cuantizados, fuera del alcance). LayerNorm y la convolución del prefill también son de memoria y llegan al 77 y al 97 % del techo. El prefill de los lineales está del lado del cómputo (151 a 228 FLOP/byte, por encima de 77) pero llega a 0,70 TFLOP/s, el 5,4 % del pico: cada hebra calcula una sola salida del mosaico, con 37 registros y ocupación del 99 %, así que el límite son las lecturas de memoria compartida y las instrucciones por FLOP, no la DRAM. Un mosaico con 4 × 4 salidas por hebra es el paso siguiente (capítulo 9). La atención de decode con una sola solicitud lanza un bloque por cabeza, 16 bloques en 20 SM: ocupación del 8 % y 16 % del techo de memoria.

Sumando las duraciones de `ncu`, un paso de decode del 1024 × 12 con contexto 543 cuesta 6,05 ms en 123 lanzamientos (3,85 ms de lineales y 1,98 ms de atención), contra 14,3 ms de la versión ingenua; el prefill de 542 tokens, 256 ms (234 ms de lineales) contra 973 ms. El paso de decode del modelo entrenado son 0,456 ms en 63 lanzamientos contra 6,57 ms de la versión ingenua. Para el decode completo de `bench_gpu_engine`, 618 MB de pesos en 3,87 ms son 160 GB/s; para el prefill de 2048 tokens, 2 × 154,4 M parámetros × 2048 tokens / 1,085 s = 0,58 TFLOP/s de punta a punta.

## 6.2 Prefill contra decode y batching

**Pregunta.** ¿Por qué uno aprovecha la GPU mucho mejor que el otro, cómo lo cambia el batching y por qué el batching no ayuda a la atención como a las capas lineales?

**Respuesta.** El prefill multiplica cada peso por todos los tokens del prompt: con 2048 tokens el 1024 × 12 tarda 1085 ms, 0,53 ms por token, mientras que un token de decode con contexto 32 tarda 3,87 ms, 7 veces más. La razón es la intensidad aritmética de la tabla {{ref roofline_kernels}}: 151 a 228 FLOP por byte en el prefill contra 0,5 en el decode. En decode la GPU espera a la memoria; en prefill la memoria espera a la GPU.

El batching sube la intensidad del decode porque los pesos se leen una vez para todo el lote. En el 1024 × 12 con contexto 128 (figura {{ref batching_final}}), el paso de 4 solicitudes cuesta lo mismo que el de 1 (4,29 contra 4,15 ms): los 4 tokens salen casi gratis. Pero de 4 a 16 el paso sube 2,3 veces (9,95 ms) y de 16 a 64 otras 3,2 veces (31,51 ms), y los tokens/s pasan de 241 con 1 solicitud a 2031 con 64, 8,4 veces y no 64. Lo que crece es la atención: cada solicitud lee su propia KV cache, así que los bytes de la atención son proporcionales al lote y no se comparten. Con contexto 2048 y 16 solicitudes, el paso tarda 29,9 ms y lee 3072 MiB de caché, contra 10,50 ms de una solicitud: 5,6 veces más tokens por segundo (535 contra 95). En el modelo entrenado el efecto es más fuerte porque con una solicitud la GPU está casi vacía: el paso pasa de 0,462 ms con 1 solicitud a 0,956 ms con 16, 7,7 veces más tokens por segundo.

## 6.3 Atención fusionada

**Pregunta.** ¿Qué ahorró fusionar los pasos de la atención, en bytes y en tiempo, y desde qué largo de prompt importa?

**Respuesta.** La versión ingenua escribe la matriz de puntajes S en memoria global y la vuelve a leer en el softmax y en P·V: N × N × cabezas × 4 bytes por capa, 268 MB con N = 2048 y 16 cabezas, y 16,8 MB con N = 512 (fórmula de D54). El kernel fusionado mantiene los puntajes de cada consulta en registros con el softmax en línea y nunca los escribe. La figura {{ref attention_final}} da el tiempo: con 16 cabezas, el fusionado es 2,6 veces más rápido con N = 32 (0,0169 contra 0,0440 ms, kernels cerca del piso de un lanzamiento), 2,4 veces con 512 y 2,8 veces con 2048 (24,9 contra 68,6 ms); con 4 cabezas y 512 consultas, 2,5 veces (0,422 contra 1,072 ms). De 256 a 2048 consultas la ganancia sube de 2,4 a 2,8 veces porque los bytes de S crecen con N<sup>2</sup>, pero no pasa de ahí (2,3 a 2,8 veces en los 20 casos de prefill, con y sin ventana): el fusionado procesa una consulta por bloque y relee K y V desde la caché para cada una, sin mosaicos de K y V compartidos entre consultas como `05_flash_attention.cu`. Eso es lo que separa al kernel propio de `scaled_dot_product_attention` de PyTorch, 10 veces más rápido con N = 2048 (2,53 ms).

En decode, con una sola consulta por cabeza, la matriz S es una fila por cabeza y casi no hay nada que ahorrar: con contexto 2048 el fusionado tarda 0,305 ms contra 0,330 ms del ingenuo, un 7 % menos. Con contexto 32 la diferencia es de 2,3 veces (0,0092 contra 0,0209 ms), pero son kernels de 10 a 20 µs, cerca del piso de un lanzamiento.

{{fig attention_final | Atención de prefill (N consultas sobre N claves, 16 cabezas de 64) contra N: CPU-seq, los kernels de la GPU con eventos de CUDA y `scaled_dot_product_attention` de PyTorch sobre q, K y V ya en la GPU (S4, sólo N de 512 a 2048).}}

## 6.4 Ventana deslizante y convolución

**Pregunta.** ¿Cómo crece el costo de la atención con N con y sin ventana, cuál es el costo de halo de los mosaicos, y conviene un kernel propio para la convolución o fusionarla?

**Respuesta.** Sin ventana, la atención de prefill crece con N<sup>2</sup>: de 6,08 a 24,9 ms al duplicar N de 1024 a 2048 (4,1 veces). Con ventana de 128 crece con N: de 1,47 a 3,05 ms (2,1 veces), y a N = 2048 es 8 veces más barata que sin ventana. En decode el paso completo del 1024 × 12 pasa de 3,87 ms con contexto 32 a 10,50 ms con contexto 2048 sin ventana, y queda plano con ventana: 4,14 ms con ventana 128 y 5,42 ms con 512, a contexto 2048. El prefill de 2048 tokens baja de 1085 ms a 852 ms (ventana 128) y 935 ms (ventana 512): la atención es una parte menor del prefill, que dominan los lineales.

La convolución causal de ancho 4 lee, por cada mosaico de 16 tokens, 3 filas de más: un halo del 19 % de las lecturas (D56). Pesa poco en el modelo: en el prefill de 542 tokens del 1024 × 12 el kernel de convolución suma 0,33 ms de 256 ms (0,13 %), y en un paso de decode 0,039 ms de 6,05 ms (0,6 %). Además ya corre al 97 % del techo de memoria (tabla {{ref roofline_kernels}}). Fusionarla con la LayerNorm anterior ahorraría escribir y leer una vez las activaciones, a lo sumo esos 0,13 a 0,6 %; un kernel propio, que se prueba solo contra su función de CPU, es la opción que se mantuvo.

## 6.5 Contra PyTorch

**Pregunta.** Recorrer el marcador: dónde gana PyTorch y qué le falta al motor; dónde gana el motor y qué hace que PyTorch no hace; qué cambió `torch.compile`.

**Dónde gana el motor.** En S1, por 7,3 veces con contexto 32 y 4,4 con contexto 256 (tabla {{ref scoreboard}}). La figura {{ref gpu_busy}} da la causa con las capturas de `nsys` y `torch.profiler` del mismo lazo (modelo entrenado, prompt de 64 tokens, 64 nuevos, top-p): PyTorch eager tarda 4,07 ms por paso de decode, lanza unos 209 kernels por paso y la GPU está ocupada el 9,2 % de la ventana; el paso está limitado por el despacho de Python, no por la GPU. Nuestro paso tarda 0,545 ms, con unos 64 lanzamientos por paso en la captura (63 del motor según `ncu`), y la GPU está ocupada el 84 % del rango `decode` (0,456 ms de kernels): el procesador ya no es el cuello. Por la misma razón ganamos S5 (12,6 y 6,4 veces: el muestreo de PyTorch encadena orden, suma acumulada y sorteo en varios kernels, y el nuestro es uno) y S7, donde el servidor con batching continuo tarda 0,837 ms por paso con 16 clientes contra 4,00 ms del lote estático de PyTorch, que tiene la GPU ocupada el 17 %. En S6 la comparación es con Hugging Face en la CPU, que hace otro trabajo (6,8 veces).

**Dónde gana PyTorch.** En S3, por 7 veces (razón 0,13 a 0,14): su prefill de 2048 tokens tarda 155 ms, unos 4,1 TFLOP/s de punta a punta (2 × 154,4 M × 2048 / 0,155 s, calculado con la misma fórmula que el nuestro), contra nuestros 0,70 TFLOP/s del mosaico sin bloques de registros. Su producto es el SGEMM de cuBLAS: en el perfil de `torch.profiler` del lazo de generación aparecen los kernels `ampere_sgemm_*` (el perfil de S3 no se tomó). En S4 con atención causal completa, por 5,7 a 10 veces: en el mismo perfil, `scaled_dot_product_attention` corre el kernel de atención eficiente en memoria de CUTLASS (`fmha_cutlassF_f32`), que comparte mosaicos de K y V entre consultas. En S2 con lote 1 y contexto 2048, por poco (razón 0,72): nuestro paso es de lectura de pesos y atención, y la atención de una solicitud ocupa 16 de 20 SM; con 16 solicitudes la relación se invierte (29,9 contra 34,2 ms por paso, 1,15 veces). Con ventana de 128 y N = 2048 ganamos S4 por 1,65 veces: PyTorch con una máscara explícita tarda más que sin ella (5,05 contra 2,53 ms), porque recorre todas las claves.

**Qué cambió `torch.compile`.** Baja los lanzamientos a la mitad (unos 105 por paso) y el paso de S1 de 3,21 a 1,47 ms, pero no usa grafos de CUDA: «skipping cudagraphs due to mutated inputs», porque la caché se escribe en el lugar (D133). La GPU sigue ocupada el 8,4 % del tiempo con lote 1. En S7 sube de 5657 a 8587 tokens/s, 1,5 veces; no cambia S3 (154,97 contra 154,65 ms) y empeora S2 con lote 1 un 13 % y la atención de S4 un 13 a 20 %.

{{fig gpu_busy | Tiempo por paso de decode (media del rango NVTX `decode` de `nsys`), lanzamientos por paso (lanzamientos de la captura divididos por los pasos de decode) y porcentaje de la ventana con la GPU ocupada (`torch.profiler` para PyTorch; para nuestro motor, la suma de `ncu` de un paso sobre el rango `decode`). Nsight Systems en WSL2 no graba kernels (P71), así que el servidor con 16 clientes no tiene el tercer dato.}}

## 6.6 CPU contra GPU de punta a punta

**Pregunta.** Para un prompt corto, ¿gana la GPU una vez contadas las copias y los lanzamientos? ¿Desde qué largo de prompt, tamaño de modelo o lote gana, y por cuánto a 2048 tokens?

**Respuesta.** Para el motor completo la GPU gana desde el primer token, porque los pesos y la caché ya están en el dispositivo y por paso sólo viajan los ids y los logits (tabla {{ref cpu_gpu}}). Con un prompt de 32 tokens el modelo entrenado tarda 0,853 ms en GPU-opt contra 12,2 ms del mejor CPU-mt: 14 veces. Las operaciones sueltas que copian sus datos en cada llamada sí pierden con pocas filas: un linear de 1024 → 256 con una fila tarda 0,207 ms de punta a punta en la GPU contra 0,104 ms en la CPU, mientras que uno de 256 → 768 con 16 filas ya gana (0,188 contra 0,960 ms); la LayerNorm de 512 filas de 1024 todavía pierde por poco (0,620 contra 0,495 ms) (E15); el cruce contra CPU-mt, kernel por kernel, está más abajo (figura {{ref kernel_crossover_mt}} y tabla {{ref crossover_mt}}). A 2048 tokens del 1024 × 12 la GPU es 16 veces más rápida que CPU-mt con 16 hilos y 121 veces más que CPU-seq. El decode gana menos: 4 veces en el modelo entrenado y 1,9 veces en el 1024 × 12 con contexto 2048, donde la GPU lee los pesos 5 veces más rápido que la CPU (160 contra 30 GB/s con 6 hilos) pero la atención de una sola solicitud no la llena. Con lote, el decode de la GPU gana más (sección 6.2); el motor de CPU no tiene paso por lotes. El tamaño de modelo no se pudo barrer en la GPU: sólo el modelo entrenado y el 1024 × 12 tienen filas de GPU; las otras configuraciones de escalado se midieron sólo en CPU-seq.

{{tab cpu_gpu | Motor completo, mejor CPU-mt contra GPU-opt (ms y razón). Entre paréntesis, los hilos de menor mediana.}}

| Modelo | Caso | CPU-seq | CPU-mt | GPU-opt | CPU-mt / GPU-opt | CPU-seq / GPU-opt |
|---|---|---|---|---|---|---|
| entrenado | prefill de 32 | 50,6 | 12,2 (16) | 0,853 | 14 | 59 |
| entrenado | prefill de 256 | 409 | 76,6 (16) | 4,61 | 17 | 89 |
| entrenado | decode, contexto 32 | 1,83 | 1,67 (4) | 0,419 | 4,0 | 4,4 |
| 1024 × 12 | prefill de 32 | 1856 | 277 (12) | 14,6 | 19 | 128 |
| 1024 × 12 | prefill de 128 | 7421 | 962 (16) | 53,7 | 18 | 138 |
| 1024 × 12 | prefill de 512 | 30.182 | 4037 (12) | 223 | 18 | 135 |
| 1024 × 12 | prefill de 2048 | 131.220 | 17.360 (16) | 1085 | 16 | 121 |
| 1024 × 12 | decode, contexto 32 | 61,9 | 17,1 (6) | 3,87 | 4,4 | 16 |
| 1024 × 12 | decode, contexto 2048 | 73,2 | 20,1 (6) | 10,50 | 1,9 | 7,0 |

**Cruce kernel por kernel contra CPU-mt.** El enunciado pide, para cada kernel, el tamaño desde el cual la GPU le gana a CPU-mt, no sólo a CPU-seq. La figura {{ref kernel_crossover_mt}} lo muestra en tres kernels (CPU-mt con el número de hilos de menor mediana en cada punto) y la tabla {{ref crossover_mt}} lo da para todas las familias que tienen versión paralela en CPU-mt (linear, unembed y la atención de prefill y de decode); el resto de los kernels son secuenciales también en CPU-mt, así que para ellos el cruce es el de CPU-seq (E15). El cruce es el menor tamaño desde el cual la GPU gana en ese tamaño y en todos los mayores medidos (E62).

{{fig kernel_crossover_mt | Cruce contra CPU-mt, en milisegundos y con ambos ejes logarítmicos. CPU-seq, de la sesión final de `kernels.csv`; la GPU, de la repetición de sus filas del 18 de diciembre (P77); CPU-mt, de `kernels_cpu_mt.csv`. La línea discontinua de la GPU incluye copiar al dispositivo las entradas, los pesos o la caché en cada llamada.}}

{{tab crossover_mt | Tamaño de cruce de GPU-opt contra CPU-seq y contra el mejor CPU-mt, sólo el kernel y con las copias de cada llamada. El tamaño es filas en linear y unembed, consultas en la atención de prefill y contexto en la de decode. «ninguno» significa que no gana en ningún tamaño medido; 256 con ventana de 128 es el menor tamaño medido, y 32 el menor sin ventana.}}

| Kernel | Contra CPU-seq: kernel | Contra CPU-seq: con copias | Contra CPU-mt: kernel | Contra CPU-mt: con copias |
|---|---|---|---|---|
| linear, las cinco formas medidas (1 a 512 filas) | 1 | 4 | 1 | 16 |
| unembed, d<sub>model</sub> 256 (1 a 128 filas) | 1 | 16 | 1 | 16 |
| unembed, d<sub>model</sub> 1024 (1 a 128 filas) | 1 | 16 | 1 | 16 |
| atención de prefill, 4 o 16 cabezas, sin ventana | 32 | 128 | 32 | 128 |
| atención de prefill, 4 o 16 cabezas, ventana 128 | 256 | 256 | 256 | 256 |
| atención de decode, lote 1, 16 cabezas, sin ventana | 32 | ninguno | ninguno | ninguno |
| atención de decode, lote 1, 4 cabezas, sin ventana | ninguno | ninguno | ninguno | ninguno |
| atención de decode, lote 1, 16 cabezas, ventana 128 | 256 | ninguno | 256 | ninguno |
| atención de decode, lote 1, 4 cabezas, ventana 128 | ninguno | ninguno | 256 | ninguno |
| atención de decode, lotes 16 y 64, sin ventana | 32 | ninguno | 32 | ninguno |
| atención de decode, lotes 16 y 64, ventana 128 | 256 | ninguno | 256 | ninguno |

En los linear de 128 filas o más el mejor CPU-mt (12 a 16 hilos) es 6 a 8 veces más rápido que CPU-seq (5,5 veces en el unembed de 128 filas con d<sub>model</sub> 256), y las copias de los pesos fijan en la GPU un piso de 0,16 a 1,70 ms (lo que tarda con copias una sola fila) que un producto de 4 filas ya no alcanza a pagar: por eso el cruce con copias del linear sube de 4 a 16 filas. El unembed, medido con 1, 16 y 128 filas, cruza en 16 contra los dos; con las filas de la GPU de la sesión final, el de d<sub>model</sub> 256 no ganaba en ningún tamaño, pero era un error de medición (P77, capítulo 8). La atención de prefill crece con el cuadrado de N y su cruce no cambia. En el decode de una sola petición el kernel lanza un bloque por cabeza (4 o 16), muy poco para llenar la GPU, mientras CPU-mt reparte esas cabezas entre hilos: con lote 1 empatan o gana la CPU, y con lote 16 o 64 el kernel gana entre 3,3 y 125 veces. Con copias la atención de decode no gana nunca, pero ese caso no es el del motor, que deja la caché en la GPU y no la copia; para el motor vale la columna del kernel, y lo que hace ganar al decode en la GPU es el lote y no un kernel más rápido (E62).

## 6.7 Tokenizador y servidor

**Pregunta.** ¿Qué partes del entrenamiento y la codificación de BPE vale la pena hacer en la GPU, y dónde pasa su tiempo una petición entre `submit` y `future.get()`?

**Tokenizador.** Todas, siempre que la secuencia se quede en el dispositivo. Por fases, en 768 rondas (una corrida de `train_tokenizer --device gpu`): subir el texto 7,9 ms, contar pares 89,1 ms, buscar el mejor par 8,4 ms, fusionar 49,5 ms y bajar los tokens 1,0 ms. El conteo es lo más caro y lo que menos ganó con la optimización (1,23 veces); la fusión ganó 1,85 veces. El costo fijo de lanzar y esperar es el 31 % del entrenamiento (tabla {{ref tok_fixed}}): dejar el largo y la regla en el dispositivo o capturar la ronda en un grafo de CUDA ahorraría a lo sumo esos 72,6 ms. Aun así, la GPU entrena 6,8 veces más rápido que el mejor CPU-mt y codifica 4,6 veces más rápido (sección 5.1).

**Servidor.** La tabla {{ref request_breakdown}} reparte una petición de 19,6 ms en la GPU: decode 17,0 ms (87 %), prefill 1,51 ms (7,7 %), cola 1,07 ms (5,5 %), tokenizar 0,02 ms y despertar al cliente 0,031 ms. Todo lo que agrega el servidor suma 1,12 ms, y la cola es casi todo eso: una petición que llega con un paso de decode en curso espera en la cola a que ese paso termine, porque el planificador admite peticiones sólo entre dos pasos (D90). En la CPU con 8 hilos la petición tarda 121,6 ms: decode 76 %, prefill 14 % y cola 9 %; el prefill pesa más porque un prefill nuevo detiene los pasos de las peticiones activas mientras corre. Actualizar las métricas cuesta de 8 a 56 ns por actualización (sección 5.4), nada frente a un paso de 0,5 ms. Lo que multiplica el rendimiento no es la sincronización sino el batching: 12,4 veces en la GPU de lote 1 a 64.
