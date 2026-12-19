# 1. Resumen y marcador

El proyecto construye las cuatro partes del enunciado sobre un modelo de lenguaje propio entrenado con la Biblia Reina-Valera 1909: un tokenizador BPE de 1024 tokens (parte A), un motor de inferencia con KV cache, convolución causal y atención con ventana (parte B), el muestreo greedy, top-k y top-p (parte C) y un servidor con batching continuo (parte D). Cada operación existe en cuatro versiones que producen el mismo resultado dentro de una tolerancia declarada: CPU secuencial (CPU-seq), CPU con un pool de hilos (CPU-mt), GPU ingenua (GPU-naive) y GPU optimizada (GPU-opt). Todo se midió en una sola máquina, una RTX 4050 Laptop con un i7-13620H bajo WSL2 (sección 2.1), en una sesión con la máquina ociosa el 17 de diciembre (D130), más una sesión corta el 19 de diciembre (D134) para los cinco modelos de escalado que faltaban en la GPU y en PyTorch, el cruce del tokenizador según el tamaño del corpus y la distribución de la latencia del servidor: mediana de 10 corridas tras 3 de calentamiento, FP32 sin tensor cores y la GPU sincronizada antes de detener el reloj en los dos lados. Las figuras muestran la dispersión de las corridas con una barra del mínimo al máximo. La pregunta del informe es cuándo vale la pena la GPU, por cuánto y por qué.

## 1.1 Marcador contra PyTorch

La tabla {{ref scoreboard}} es el marcador de la sección 6.3 del enunciado, generado desde `results/scoreboard.csv` (D131, E55). La razón es Torch-GPU eager dividido por nuestro mejor tiempo; en S7, cuya unidad es tokens/s, es nuestro valor dividido por el de PyTorch. En los dos casos, mayor que 1 significa que el motor propio es más rápido.

{{tab scoreboard | Marcador S1 a S7 (medianas). «Nuestro mejor» es el menor tiempo entre CPU-seq, CPU-mt con su mejor número de hilos, GPU-naive y GPU-opt. S1 y S2 en la GPU son la suma de dos medianas: el paso de decode de `bench_gpu_engine` más el kernel de top-p para ese lote (D131). S4 y S5 comparan nuestro kernel, medido con eventos de CUDA, con la función de PyTorch sobre datos que ya están en la GPU. En S6 la referencia es Hugging Face `tokenizers` en la CPU. En S7 nuestro servidor hace batching continuo con 16 clientes y PyTorch un lote estático de 16.}}

{{gen scoreboard}}

La figura {{ref scoreboard_bars}} dibuja las razones de la tabla {{ref scoreboard}} en escala logarítmica: a la derecha de 1 gana el motor propio y a la izquierda PyTorch.

{{fig scoreboard_bars | Razones del marcador (`results/scoreboard.csv`). Las barras son la razón contra Torch-GPU eager, la columna «Razón» de la tabla {{ref scoreboard}}; los rombos huecos, la misma razón contra Torch-compiled (S6 no tiene versión compilada).}}

## 1.2 Tabla principal

La tabla {{ref main_table}} pone lado a lado las seis implementaciones en los escenarios que todas pueden correr. Entre paréntesis va el número de hilos con la menor mediana; Torch-CPU usa el mismo número que CPU-mt (D131).

{{tab main_table | Prefill, decode, tokenizador y servidor por implementación (medianas; «—» indica que esa implementación no tiene ese caso). La fila S7 usa la carga de `bench_torch.py` (prompt de 64 tokens y 64 nuevos) en las columnas de PyTorch y la carga de 32 tokens nuevos por petición en las nuestras.}}

{{gen main_table}}

Las dos cifras de Torch-CPU para el prefill de 2048 tokens que aparecen en el informe no se contradicen. La tabla {{ref main_table}} usa la regla de D131, el mismo número de hilos que el mejor CPU-mt (16 hilos: 3301 ms); con 16 hilos lógicos ocupados PyTorch sufre el efecto de E2 y E58. Con su propio mejor número de hilos, 12, tarda 1915 ms (`results/torch/cpu_threads_12.csv`), que es la cifra de las secciones 5.2 y 9.6 y la que usa la figura {{ref prefill_cpu_gpu}}.

## 1.3 Veredicto

- **La GPU gana en todo el motor, pero por cuánto depende de la intensidad aritmética.** El prefill de 2048 tokens del modelo 1024 × 12 tarda 1085 ms en GPU-opt, contra 17.360 ms en CPU-mt con 16 hilos (16 veces) y 131.220 ms en CPU-seq (121 veces). El decode del modelo entrenado, en cambio, gana sólo 3 a 4 veces: 0,42 a 0,60 ms por token contra 1,77 a 1,89 ms de CPU-seq, porque un paso lee sólo 19 MiB de pesos repartidos en 63 kernels de unos 7 µs de media (0,456 ms en total según `ncu`, E56): hay muy poco trabajo por lanzamiento para llenar la GPU.
- **El decode está pegado al techo de memoria.** Los productos lineales del decode del 1024 × 12 leen 172 a 176 GB/s, el 102 a 104 % de los 169 GB/s que alcanza una copia de dispositivo a dispositivo y el 90 a 92 % de los 192 GB/s de la hoja de datos (E56). Lo único que bajaría ese tiempo es leer menos bytes.
- **El prefill queda lejos del techo de cómputo.** El producto con mosaicos de 16 × 16 llega a 0,70 TFLOP/s, el 5,4 % de los 13,1 TFLOP/s FP32 de la GPU, porque cada hebra calcula una sola salida. PyTorch, con cuBLAS, hace el mismo prefill a unos 4,1 TFLOP/s; por eso perdemos S3 por 7 veces (razón 0,13 a 0,14).
- **Ganamos donde manda el costo de lanzar y sincronizar.** En S1 el motor propio es 7,3 y 4,4 veces más rápido: PyTorch eager lanza unos 209 kernels por paso desde Python y mantiene la GPU ocupada el 9,2 % del tiempo, mientras que nuestro paso lanza 63 kernels y la tiene ocupada el 84 % (E57). Lo mismo explica S5 (12,6 y 6,4 veces) y, con el batching continuo, S7 (14.485 contra 5657 tokens/s con la carga igualada, 2,56 veces).
- **Perdemos la atención densa.** La atención causal completa de PyTorch (`scaled_dot_product_attention`, un kernel de CUTLASS) es 5,7 a 10 veces más rápida que nuestro kernel fusionado (2,53 contra 24,9 ms con N = 2048). Con ventana de 128 la relación se invierte a N = 2048 (3,05 contra 5,05 ms), porque nuestro kernel sólo lee las claves de la ventana y PyTorch con una máscara las recorre todas.
- **La distancia con PyTorch no depende del tamaño del modelo; la ventaja sobre la CPU sí.** En los seis modelos de escalado (de 20,5 M a 154 M parámetros, tabla {{ref scale_table}}), el prefill de 2048 tokens de PyTorch eager es de 5,7 a 7,0 veces más rápido que el nuestro y su decode con contexto 2048, de 1,13 a 1,39 veces. Contra CPU-seq, GPU-opt gana el prefill de 2048 tokens por 88 a 121 veces y el decode por 2,3 a 7,0 veces, más cuanto más ancho es el modelo (E63, E64).
- **`torch.compile` reduce los lanzamientos a la mitad, pero no usa grafos de CUDA** («skipping cudagraphs due to mutated inputs», porque la caché se escribe en el lugar): baja S1 de 3,21 a 1,47 ms y no cambia S3 (155 ms en los dos modos).
- **El tokenizador y el servidor sí aprovechan la GPU.** Entrenar 768 fusiones tarda 233 ms en la GPU contra 2920 ms en CPU-seq (12,5 veces) y 1576 ms en Hugging Face (6,8 veces); la GPU ya le gana a CPU-mt entrenando con el corpus más chico medido (0,26 MB) y codificando desde unos 0,5 MB (E65). En el servidor, la sincronización (cola, despertar al cliente) suma 1,1 ms de los 19,6 ms de una petición; el resto es el modelo (E38), y la distribución de la latencia es estrecha: con 16 clientes en la GPU el p99 está a 1,16 veces la mediana (E66).
