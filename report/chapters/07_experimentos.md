# 7. Experimentos propios

La sección 6.4 del enunciado pide discutir en el cuerpo del informe los experimentos que más enseñaron; la bitácora completa, con los que no confirmaron la hipótesis y las cifras preliminares, está en el capítulo 10. Para cada etapa: la pregunta, el número final que la responde y qué decisión cambió.

## 7.1 Datos y entrenamiento

**E1. ¿Cuántos pasos de entrenamiento?** La pérdida de validación fue 3,820; 3,669; 3,655; 3,870 y 4,747 nats con 750, 1000, 1500, 2000 y 3000 pasos (figura {{ref loss_sweep}}). Con 1,15 M de tokens de entrenamiento, 3000 pasos son unas 21 pasadas por el corpus y el modelo lo memoriza: el límite es el texto, no el modelo. Se entrenó con 1500 pasos (D19).

## 7.2 CPU-mt

**E2 y E58. ¿Por qué PyTorch con 16 hilos es tan lento?** En la sesión final, PyTorch en la CPU tardó 5,44 ms por token en S1 con 16 hilos (mínimo 3,9, máximo 73,8) contra 1,59 ms con 8, y 77,3 contra 18,8 ms en S2: con los 16 hilos lógicos ocupados, cuando el sistema usa uno, todos esperan a ese hilo en cada sincronización. Nuestro pool no muestra el efecto (el decode del modelo entrenado queda entre 1,67 y 2,55 ms de 1 a 16 hilos) porque la franja mínima de D28 evita repartir trabajos chicos. La comparación de CPU usa el mejor número de hilos de cada lado.

**E3. ¿Hasta dónde escala CPU-mt?** La figura {{ref threads_sweep}} confirma la hipótesis del ancho de banda: el decode del 1024 × 12 con contexto 2048 lee 609 MB de pesos en 73,8 ms con 1 hilo (8,3 GB/s) y en 20,1 ms con 6 hilos (30 GB/s), y desde 8 hilos empeora; el prefill, que reutiliza cada peso para muchos tokens, escala 7,6 veces con 12 hilos (30.582 a 4037 ms con 512 tokens). El decode del modelo entrenado no mejora con hilos: sus regiones paralelas son tan cortas como su sincronización.

**E4 y E6. Contar pares con un millón de bins.** Los atómicos compartidos son 3,4 a 5,3 veces más lentos que el secuencial (17,2 a 26,6 ms contra 5,06 ms); las tablas privadas con la suma repartida por rangos de bins llegan a 2,20 ms con 4 hilos (2,3 veces), y con más hilos empeoran porque cada uno suma una tabla de 4 MB. Con una franja mínima de 2<sup>18</sup> tokens el entrenamiento llega a 1,84 veces con 4 hilos. El reparto óptimo depende del tamaño del trabajo por franja, no del número de núcleos.

## 7.3 Muestreo en GPU

**E11 a E14. ¿Qué cuesta en el muestreo?** El orden: 90 % del kernel fusionado optimizado con vocabulario 1024. La red bitónica deja el kernel 3,5 veces más rápido que el ingenuo con 1024 y 15 veces con 4096; seleccionar en vez de ordenar ahorra un 21 a 23 % con top-k de hasta 32 (D46). Pero si los logits están en la CPU, la copia pesa más que el kernel: de punta a punta el muestreo con lote 1 tarda 0,0764 ms contra 0,0205 ms del kernel y 0,0232 ms de un hilo de CPU. Esa es la razón por la que el muestreo lee los logits donde el motor los dejó (D110).

## 7.4 Motor en GPU

**E15 a E20. ¿Qué ganó cada optimización?** La LayerNorm con un bloque por fila ganó 50 veces; la atención fusionada 2,3 a 2,8 veces en el prefill (la serie preliminar daba 21 veces con 512 consultas y 4 cabezas, un número de la máquina cargada que no se repitió); el linear con un warp por fila de W 2,4 a 4 veces sobre los mosaicos con 1 a 8 filas (D51); la GELU de 2048 × 4096 empata (0,392 contra 0,393 ms), porque sólo lee y escribe memoria, aunque con 2048 × 1024 la optimizada es 1,4 veces más rápida (0,0184 contra 0,0266 ms). El decode por lotes hace que 16 solicitudes del modelo entrenado cuesten 2,1 veces el paso de una (E19), y la ventana deja plano el paso del 1024 × 12 en 4,14 ms con contexto 2048 (E17). El roofline (E56) mostró que el decode ya está en el techo de memoria y que el prefill está al 5,4 % del de cómputo: el siguiente paso de optimización es el mosaico de registros del producto, no más trabajo sobre el decode.

## 7.5 Tokenizador en GPU

**E25 a E30.** La hipótesis del histograma privado con tabla hash no se cumplió: el conteo bajó de 110,0 a 89,1 ms, 1,23 veces y no 2. La explicación probable, sin perfilar con `ncu`, es que la tabla global de 4 MB recién puesta en cero queda en la caché L2, donde los atómicos ya son baratos. La fusión ganó 1,85 veces, y casi un tercio del tiempo (72,6 de 232,9 ms) es costo fijo de lanzar y esperar en cada ronda. Aun así, la GPU entrena 12,5 veces más rápido que CPU-seq y 6,3 a 6,8 veces más rápido que Hugging Face.

## 7.6 Servidor

**E35 a E39 y E60.** La sincronización del servidor cuesta poco: un atómico de 8 a 31 ns, un mutex de 11 a 56 ns, y todo lo que no es el modelo suma 1,12 ms de 19,6 en una petición sobre la GPU. Lo que multiplica el rendimiento es el batching: 12,4 veces en la GPU de lote 1 a 64. Con 4 clientes, la GPU entrega 6,2 veces lo que la CPU con 8 hilos (6513 contra 1052 tokens/s) con una latencia p50 6,7 veces menor (18,2 contra 121 ms).

## 7.7 Contra PyTorch

**E55 a E57.** El marcador (tabla {{ref scoreboard}}) se explica con dos números: los lanzamientos por paso y la ocupación de la GPU (figura {{ref gpu_busy}}). Con un modelo chico PyTorch eager deja la GPU ociosa el 91 % del tiempo y pierde 7,3 veces; con prefill largo y atención densa, cuBLAS y CUTLASS hacen el cómputo FP32 mucho mejor que nuestros mosaicos y PyTorch gana de 5,7 a 10 veces. `torch.compile` no cierra la brecha del decode porque no puede usar grafos de CUDA con una caché que se escribe en el lugar.

## 7.8 Segunda sesión: tamaño del modelo, corpus y latencias

**E63 y E64. ¿La distancia con PyTorch es un efecto del modelo grande?** No. Con los seis modelos de escalado en la GPU, el prefill de 2048 tokens de PyTorch eager queda de 5,7 a 7,0 veces por delante en todos y el decode con contexto 2048, de 1,13 a 1,39 veces (tabla {{ref scale_table}}). Lo que sí enseñó el barrido es que el decode de una petición en la GPU crece con las capas (0,67 a 0,94 ms por capa) y casi nada con el ancho: la atención de cada capa, con un bloque por cabeza, es lo que lo marca, y es el mismo hallazgo que E62 vio kernel por kernel.

**E65. ¿Desde qué corpus conviene la GPU en el tokenizador?** Entrenar, desde el más chico medido (0,26 MB, 3,9 veces más rápido que CPU-mt); codificar, recién desde unos 0,5 MB, porque las 768 pasadas cuestan unos 50 ms fijos en la GPU (figura {{ref tokenizer_corpus}}).

**E66. ¿Tiene el servidor colas largas?** No: el p99 está a 1,16 veces la mediana con 16 clientes en la GPU (figura {{ref server_latency}}); con el lote lleno todas las peticiones esperan lo mismo.
