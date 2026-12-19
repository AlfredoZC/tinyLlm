# 10. Bitácora de experimentos

Esta es la bitácora completa de la sección 6.4: cada experimento ejecutado, incluidos los que no confirmaron la hipótesis. Cada entrada da la pregunta y lo que se esperaba, qué se cambió con todo lo demás fijo, cómo se midió, el resultado, la conclusión y lo que llevó a probar después. Los números son los del registro del proyecto (`docs/decisiones.md`); los gráficos se dibujan desde `results/` o, cuando el experimento no dejó un CSV en el repositorio, desde una transcripción de las cifras del registro en `report/data/log_*.csv`.

**Orden.** E1 y E2 son del 15 de diciembre. Los demás son del 17 y se numeraron por línea de trabajo: E3 a E6 (CPU-mt), E10 a E14 (muestreo en GPU), E15 a E20 (motor en GPU), E25 a E30 (tokenizador en GPU), E35 a E39 (servidor), E45 y E46 (muestreo sobre el dispositivo y duración de las pruebas) y E55 a E61 (sesión de medición final, D130) y E62 (cruce por kernel contra CPU-mt, medido después). E63 a E67 son de la segunda sesión de medición, el 19 de diciembre (D134), en ese orden. Dentro de cada línea el número sigue el orden de ejecución; el orden exacto entre líneas, que avanzaron en paralelo, no quedó registrado.

**Estado.** «Preliminar» marca los experimentos medidos con otra carga en la máquina (P20, P52, D58). Se dejan como se registraron, porque fueron los que llevaron a cada decisión, y cada uno termina con una línea «Medición final» con los números de la sesión con la máquina ociosa (D130), que son los que usan los capítulos 1, 5 y 6. Las figuras de este capítulo que dicen «datos preliminares» son las de la serie original; la versión final de cada una está en el capítulo 5 o 6.

## E1. ¿Cuántos pasos de entrenamiento?

- **Estado:** final (15 de diciembre; una corrida por valor).
- **Pregunta y expectativa:** con 1,15 M de tokens de entrenamiento, ¿qué presupuesto da la menor pérdida de validación? Se esperaba que los 3000 pasos por defecto sobreentrenaran, por el tamaño del corpus.
- **Qué se cambió:** sólo `--steps` (750, 1000, 1500, 2000, 3000). Fijos: configuración inicial, lote 32 × 256, tasa 10<sup>−3</sup> con calentamiento de 100 pasos y caída coseno hasta 10<sup>−4</sup>, semilla 1337. La caída coseno se estira hasta el último paso, así que cada corrida es un entrenamiento completo.
- **Cómo se midió:** pérdida de validación sobre 20 lotes fijos de `val.bin`, RTX 4050 Laptop.
- **Resultado:** tabla {{ref e1}} y figura {{ref loss_sweep}} (capítulo 3): validación 3,820; 3,669; **3,655**; 3,870 y 4,747 nats.
- **Conclusión:** 1500 pasos (D19). Desde 2000 el modelo memoriza; la brecha entrenamiento-validación (2,47 contra 3,65) dice que el límite es el texto, no el modelo.
- **Qué llevó a probar:** las muestras greedy entran en bucles, lo que motivó el muestreo con temperatura y top-p; un prompt que termina en «los» sin espacio se continúa «lostarán» porque «los » con espacio es un token frecuente.

## E2. ¿PyTorch en CPU con 16 hilos es realmente tan lento?

- **Estado:** final (15 de diciembre).
- **Pregunta y expectativa:** en la primera medición, PyTorch con 16 hilos tardó 213 ms por token en S1, contra 1,65 ms con 1 hilo. ¿Fue ruido de otro programa?
- **Qué se cambió:** nada del código; se repitió dos veces sólo el caso de 16 hilos con la máquina quieta (carga 0,56), separadas por un minuto.
- **Cómo se midió:** `bench_torch.py --device cpu --threads N`, S1 con contexto 32; mediana, mínimo y máximo (`results/torch/cpu_threads_*.csv`).
- **Resultado:** con 8 hilos 1,77 ms (1,43 a 2,30); con 16, 213 ms (72 a 295) y en las repeticiones 17,5 ms (1,7 a 29,3) y 72,8 ms (3,0 a 162). El prefill de 2048 tokens (S3) no empeora con 16 hilos: unos 2,5 s, cerca de los 2,1 s de 8 hilos.
- **Conclusión:** no fue ruido. Con 16 hilos lógicos ocupados no queda núcleo libre; cuando el sistema o WSL usan uno, todos los demás esperan a ese hilo en cada sincronización. Con poco trabajo por sincronización (un token del modelo chico) esa espera domina.
- **Qué cambió:** la comparación con CPU-mt usa la mejor cantidad de hilos de cada lado, y el barrido propio incluye 16 para mostrar el mismo efecto (D29).
- **Medición final** (E58, `results/torch/cpu_threads_*.csv`): con 16 hilos PyTorch tardó 5,44 ms por token en S1 (mínimo 3,9, máximo 73,8) contra 1,59 ms con 8: el efecto se repite, con menos magnitud y la misma dispersión.

{{fig e2_torch_threads | E2: ms por token de Torch-CPU en S1 (modelo entrenado, contexto 32) contra los hilos, con la dispersión de cada corrida. Las cruces huecas son las dos repeticiones con 16 hilos.}}

## E3. ¿Cómo escala CPU-mt con la cantidad de hilos?

- **Estado:** preliminar (carga de 1 a 6 por otra carga; la primera corrida del tokenizador y del modelo grande se descartó por P20). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** el decode lee unos 20 MB de pesos por token en 1,9 ms, unos 10 GB/s: se esperaba que dejara de escalar mucho antes de 16 hilos, por ancho de banda. El prefill reutiliza cada peso para muchos tokens y debería escalar hasta que lo frene la sincronización. Con 16 hilos se esperaba el efecto de E2.
- **Qué se cambió:** `--threads` en 1, 2, 4, 6, 8, 12 y 16.
- **Cómo se midió:** `bench_engine` sobre `export/trained` (9 corridas, 3 de calentamiento) y `export/scale_1024x12` (3 corridas, 1, 2, 4, 8 y 16 hilos); `bench_tokenizer` (3 corridas).
- **Resultado:** figura {{ref e3_threads}}. El prefill escala 4,9 veces con 16 hilos en el modelo entrenado (417 a 85 ms con 256 tokens, antes del tamaño mínimo de franja) y 8,3 veces en el 1024 × 12 (30,9 a 3,7 s con 512 tokens). El decode del modelo entrenado empeoraba hasta 2,1 veces antes de D28 (P17) y con D28 queda en 1,8 a 2,3 ms con cualquier número de hilos. El decode del 1024 × 12 pasa de 9,5 GB/s con 1 hilo a 30 GB/s con 4 y 35 con 16. El tokenizador sólo escala hasta 4 hilos (entrenamiento 2977 a 1640 ms; codificación 622 a 385 ms).
- **Conclusión:** la hipótesis del ancho de banda se ve en el modelo grande (la curva se aplana desde 4 hilos); en el modelo entrenado no se puede separar del costo de sincronizar. El valor de 12 hilos (4,6 ms) es un caso aislado parecido al de E2.
- **Qué cambió:** el tamaño mínimo de franja (D28) y la franja de 262.144 tokens del tokenizador (D36). Pendiente: repetir con la máquina libre y medir el ancho de banda de lectura de la máquina.
- **Medición final** (`results/ours/cpu_mt/all.csv`, 10 corridas; hilos 1 / 2 / 4 / 6 / 8 / 12 / 16): entrenado, prefill de 256 tokens 408 / 218 / 119 / 92 / 96 / 79 / 77 ms (5,3 veces con 16); decode con contexto 32 1,75 / 1,86 / 1,67 / 2,55 / 2,15 / 2,04 / 2,04 ms, sin mejora (el valor aislado de 12 hilos no se repitió). 1024 × 12: prefill de 512 tokens 30.582 / 15.630 / 7987 / 5788 / 4943 / 4037 / 4114 ms (7,6 veces con 12); decode con contexto 2048 73,8 / 41,3 / 23,3 / 20,1 / 26,5 / 25,0 / 27,0 ms: de 8,3 GB/s con 1 hilo a 30 GB/s con 6, y peor desde 8. Tokenizador: entrenar 768 fusiones 2901 ms con 1 hilo y 1578 con 4 (1,84 veces); codificar, de 1,83 a 3,48 M tokens/s. La hipótesis del ancho de banda se confirma, con el techo cerca de 6 hilos, los núcleos de rendimiento del i7. Versión final: figura {{ref threads_sweep}}.

{{fig e3_threads | E3: aceleración de CPU-mt sobre 1 hilo. Modelo entrenado con el tamaño mínimo de franja (D28); 1024 × 12 en la segunda corrida. La línea punteada es la aceleración ideal. Serie preliminar; la versión final está en la figura {{ref threads_sweep}}.}}

## E4. ¿Qué diseño cuenta los pares más rápido?

- **Estado:** final en su forma (carga cerca de 1; mediana de 5 corridas, 2 de calentamiento), con franjas de 16.384 tokens que D36 cambió después.
- **Pregunta y expectativa:** el ejemplo 61 del curso mide 750 ms con mutex, 1200 ms con atómicos y 3 ms con tablas privadas, con 32 bins. Con un millón de bins (4 MB) se esperaba que las tablas privadas ganaran, pero que sumarlas (16 tablas de 4 MB por ronda, 768 rondas) costara tanto como contar y hubiera que repartir la suma.
- **Qué se cambió:** el diseño (atómicos compartidos; tablas privadas con suma en un hilo; tablas privadas con suma por rangos de bins; suma y mejor par juntos) y los hilos (2, 4, 8, 16).
- **Cómo se midió:** `bench/bench_pair_counting`, una ronda completa (poner en cero, contar, buscar el mejor par) con el texto después de 0, 300 y 700 fusiones; el programa comprueba que todos los diseños eligen el mismo par.
- **Resultado:** figura {{ref e4_pair_counting}} (estado inicial; secuencial 4,81 ms). Los atómicos son 3,6 a 5,4 veces más lentos que el secuencial en el estado inicial (17,5 a 26 ms); la suma en un hilo empeora con los hilos (7,30 ms con 16); la suma por rangos llega a 2,12 ms con 4 hilos (2,3 veces); la versión fusionada gana hasta un 25 % más (0,95 contra 1,26 ms con 4 hilos tras 700 fusiones).
- **Conclusión:** se cumple la hipótesis; se eligió la suma por rangos (D32) y no la fusionada, para que cada operación siga siendo el reemplazo de una función secuencial que la GPU también reemplaza.
- **Qué llevó a probar:** E6 (el tamaño de franja) y la idea, no realizada, de sumar sólo las filas usadas de la tabla.
- **Medición final** (`results/ours/cpu_mt/pair_counting.log`, 10 corridas, 3 de calentamiento; estado inicial, secuencial 5,06 ms): atómicos 26,6 / 23,7 / 18,8 / 17,2 ms con 2, 4, 8 y 16 hilos; suma en un hilo 4,07 / 3,77 / 4,65 / 7,29; suma por rangos 3,20 / 2,20 / 2,57 / 3,66; suma y mejor par juntos 3,03 / 1,89 / 2,28 / 3,40. El mejor punto sigue en 4 hilos: 2,3 veces el secuencial con la suma por rangos y 2,7 con la versión fusionada.

{{fig e4_pair_counting | E4: ms por ronda de conteo de pares con el texto inicial (3,94 M tokens), según el diseño y los hilos. La línea horizontal es el secuencial.}}

## E5. ¿Vale la pena paralelizar la atención?

- **Estado:** final en proporciones; las cifras absolutas del modelo grande se midieron con otra carga.
- **Pregunta y expectativa:** ¿cuánto pesa la atención en un paso y cuánto se gana repartiéndola por (fila, cabeza)? Se esperaba poco en el decode del modelo entrenado y bastante en el prefill largo y el decode con contexto largo.
- **Qué se cambió:** `attention_sequential` contra `attention_parallel` con 2 a 16 hilos.
- **Cómo se midió:** (a) la fracción de la atención en el motor secuencial, con un programa que cronometra el motor y la función sola; (b) las dos versiones sobre todas las capas, mediana de 30 corridas (3 en prefill).
- **Resultado:** tabla {{ref e5}}.
- **Conclusión:** se cumple: en el decode corto la versión paralela es 15 veces más lenta con contexto 32 (pura sincronización, 25 a 40 µs por llamada); en el prefill y el decode largo gana 2,8 a 4 veces. La atención paralela se usa sólo sobre 1.048.576 multiplicaciones-sumas por capa (D30).
- **Medición final:** el programa de E5 no forma parte de `bench_ours.sh` y no se repitió. Las mediciones finales lo respaldan: el decode del modelo entrenado no mejora con hilos (E3) y el del 1024 × 12 con contexto 2048 baja de 73,8 a 20,1 ms con 6 hilos, con la atención repartida por (fila, cabeza).

{{tab e5 | E5: fracción de la atención en el motor secuencial y tiempo de la atención de todas las capas, secuencial y con hilos (ms).}}

| Caso | Paso total | Atención | Fracción | Paralela, 4 hilos | Paralela, 16 hilos |
|---|---|---|---|---|---|
| entrenado, decode, contexto 32 | 1,87 ms | 0,016 ms | 0,9 % | 0,263 | 0,201 |
| entrenado, decode, contexto 255 | 2,39 ms | 0,125 ms | 5,2 % | 0,304 | 0,259 |
| entrenado, prefill 255 o 256 tokens | 422 ms | 16,1 ms | 3,8 % | 7,62 | 4,40 |
| 1024 × 12, decode, contexto 2047 | 74,7 ms | 11,2 ms | 15,0 % | 3,89 | 4,10 |
| 1024 × 12, prefill 2047 tokens (b: 512) | 132 s | 9,4 s | 7,1 % | 242 (b) | 134 (b) |

## E6. ¿Cuántos tokens por franja en el tokenizador?

- **Estado:** preliminar (carga de 3 a 5). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** la primera versión usaba franjas de al menos 16.384 tokens. Se esperaba que una franja así (unos 3 µs de fusión) costara menos que su sincronización (unos 6 µs) y que las 16 tablas privadas del conteo (64 MB) empeoraran con muchos hilos.
- **Qué se cambió:** la franja mínima: 2<sup>14</sup>, 2<sup>16</sup>, 2<sup>17</sup>, 2<sup>18</sup>, 2<sup>19</sup> y 2<sup>30</sup> tokens (este último no reparte ni el conteo ni la fusión), con 4, 8 y 16 hilos.
- **Cómo se midió:** codificar el corpus con las 768 fusiones y entrenar 768 fusiones; mínimo de 3 corridas.
- **Resultado:** figura {{ref e6_strips}}. Con 4 hilos todos los valores hasta 2<sup>18</sup> dan lo mismo; con 16, las franjas chicas llevan el entrenamiento a 3,54 s contra 1,97 s con 2<sup>18</sup>. Con 2<sup>19</sup> la codificación sube a 510 ms porque en las pasadas tardías quedan 2 o 3 franjas.
- **Conclusión:** 2<sup>18</sup> es el valor que no pierde en ningún caso (D36). Aun así, el entrenamiento no pasa de 2 veces sobre CPU-seq (1,66 s contra unos 3,2 s) ni la codificación de 1,7.
- **Medición final** (franja de 2<sup>18</sup>, 10 corridas): entrenar 768 fusiones 2901 ms con 1 hilo, 1578 con 4, 1846 con 8 y 1993 con 16; codificar 3,36 M tokens/s con 4 hilos y 3,21 con 16 (1,83 con 1). 2<sup>18</sup> se confirma como el valor que no pierde; la ganancia máxima sobre un hilo es 1,84 veces al entrenar y 1,9 al codificar.

{{fig e6_strips | E6: tiempo de entrenar 768 fusiones según la franja mínima de CPU-mt, para 4, 8 y 16 hilos. Serie preliminar.}}

## E10. ¿Cuántas veces la GPU elige otro token que la CPU con los mismos logits y el mismo número?

- **Estado:** final (es un conteo, no un tiempo).
- **Pregunta y expectativa:** D43 acepta que otro orden de sumas cambie el token cuando el sorteo cae cerca de un límite acumulado. ¿Con qué frecuencia, y depende del vocabulario?
- **Qué se cambió:** el vocabulario (2, 10, 100, 1024, 4096) y la versión del kernel.
- **Cómo se midió:** `TINYLLM_SWEEP_ROWS=200000 test_gpu_sampling`: 200.000 filas de logits normales (desviación 2) por vocabulario, con temperaturas {0; 0,3; 0,7; 1; 1,5}, top-k {0, 1, 3, 8, 16, 17, 32, 33, 40, 5000}, top-p {0,05; 0,5; 0,9; 1} y un `u` al azar por fila.
- **Resultado:** tabla {{ref e10}}.
- **Conclusión:** la tasa crece con el vocabulario porque las probabilidades de la cola caen por debajo del error de redondeo de una suma cercana a 1 (2·10<sup>−6</sup> medido). Ninguna diferencia queda sin explicar por la tolerancia de D44, que es lo que exige el test.
- **Medición final** (`results/ours/gpu_sampling/e10_sweep.log`): versión optimizada, 0 filas distintas de 200.000 con vocabulario 10 y 100, 4 con 1024 y 28 con 4096; 0 sin explicar por la tolerancia.

{{tab e10 | E10: filas con otro token en la GPU, sobre 200.000 por vocabulario (ingenua / optimizada).}}

| Vocabulario | Filas distintas | Por fila | No explicadas por la tolerancia |
|---|---|---|---|
| 2, 10 y 100 | 0 / 0 | 0 | 0 |
| 1024 | 4 / 4 | 2·10<sup>−5</sup> | 0 |
| 4096 | 27 / 28 | 1,4·10<sup>−4</sup> | 0 |

## E11. Ingenuo contra optimizado en el muestreo, paso por paso

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** ¿qué paso del muestreo cuesta, y cuánto gana cada optimización?
- **Qué se cambió:** la versión de cada kernel (ingenua u optimizada), con vocabulario 256, 1024 y 4096 y lote 1 y 64.
- **Cómo se midió:** `bench_sampling --device gpu --sampling steps`; kernel con eventos de CUDA, mediana de 10 tras 3 de calentamiento, Release.
- **Resultado:** figura {{ref e11_sampling_steps}}. El orden es el 85 a 88 % del kernel fusionado optimizado. El orden por enumeración crece con V<sup>2</sup> (de 1024 a 4096: 0,055 a 0,82 ms, 15 veces) y la red bitónica casi con V·log<sub>2</sub><sup>2</sup>V (3,4 veces). El fusionado optimizado es 3,4 veces más rápido que el ingenuo con 1024 y 12 a 15 veces con 4096. Argmax, softmax y scan están en el piso de 4 a 6 µs de un kernel de una fila. La primera versión de la red bitónica usaba sólo la mitad de los hilos en cada etapa; repartir las n/2 parejas entre todos la aceleró 1,6 a 1,7 veces.
- **Conclusión:** con vocabulario 1024 lo que hay que optimizar es el orden; las reducciones por warp no se notan con 256 hilos.
- **Qué llevó a probar:** E13 (evitar el orden cuando el top-k es chico).
- **Medición final** (`gpu_sampling/steps.csv`, 30 corridas; ms ingenuo / optimizado): orden con vocabulario 1024, lote 1: 0,0520 / 0,0194; lote 64: 0,1422 / 0,0430; con 4096, lote 1: 0,7506 / 0,0635; lote 64: 2,169 / 0,1926. Kernel fusionado: 0,0757 / 0,0215 y 0,1679 / 0,0502 con 1024 (3,5 y 3,3 veces); 1,0735 / 0,0727 y 2,505 / 0,2181 con 4096 (15 y 11 veces). El orden es el 85,7 a 90,2 % del fusionado optimizado. Comparación final con la CPU y PyTorch: figura {{ref sampling_final}}.

{{fig e11_sampling_steps | E11: tiempo de cada kernel del muestreo, vocabulario 1024 y lote 64, en escala logarítmica. El fusionado encadena todos los pasos en memoria compartida. Serie preliminar.}}

## E12. ¿Desde qué tamaño le gana la GPU a la CPU en el muestreo, contando las copias?

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** la sección 6.2 pide el tiempo del kernel, el de punta a punta y el cruce. ¿Cuándo conviene muestrear en la GPU si los logits están en la CPU?
- **Qué se cambió:** el vocabulario (16 a 4096), el lote (1 a 256) y la implementación.
- **Cómo se midió:** `bench_sampling --device cpu|cpu-mt|gpu`, top-p 0,9, mediana de 10; CPU-mt con 8 hilos repartiendo filas; punta a punta incluye generar los `u`, copiar logits y configuración, el kernel y la copia de los tokens.
- **Resultado:** figura {{ref e12_sampling_crossover}} (vocabulario 1024). El piso de la GPU de punta a punta es de 0,06 a 0,13 ms, unas 5 veces el kernel. Con vocabulario 1024 la GPU gana desde 4 filas contra un hilo (0,131 contra 0,149 ms) y desde 16 contra 8 hilos; con 4096 gana ya con 1 fila. El kernel solo, con los logits ya en la GPU, es unas 50 veces más rápido que un hilo con lote 64 (0,0485 contra 2,57 ms).
- **Conclusión:** con los logits ya en la GPU el muestreo conviene siempre (0,0215 contra 0,0318 ms con lote 1); copiarlos sólo compensa desde 4 filas. Por eso el muestreo vive en el backend (D91).
- **Medición final** (vocabulario 1024, ms): lote 1: CPU-seq 0,0232, kernel 0,0205, punta a punta 0,0764; lote 64: CPU-seq 2,709, kernel 0,0492 (55 veces), punta a punta 0,1561 (17 veces). La columna de 8 hilos no se repitió, y CPU-seq se midió sólo con lotes 1 y 64. Con los logits en la GPU el muestreo conviene siempre; copiándolos, pierde con lote 1 y gana con lote 64.

{{fig e12_sampling_crossover | E12: top-p 0,9 con vocabulario 1024, ms por llamada contra el número de filas, de punta a punta. Serie preliminar; la versión final está en la figura {{ref sampling_final}}.}}

## E13. ¿Hasta qué k conviene seleccionar en vez de ordenar?

- **Estado:** medido con 30 corridas; la máquina no estaba ociosa (D49).
- **Pregunta y expectativa:** la selección de los k mejores cuesta k rondas de argmax; el orden completo, un tiempo fijo. ¿Dónde se cruzan?
- **Qué se cambió:** k (1 a 64) con el umbral de selección en 32.
- **Cómo se midió:** `bench_sampling --device gpu --impl optimized --top-k K --vocabs 1024 --batches 1,64 --runs 30`, kernel con eventos.
- **Resultado:** figura {{ref e13_topk}}: la selección sube unos 0,0003 ms por ronda; el orden completo cuesta 0,0215 ms con lote 1 sin importar k. Se cruzan cerca de k = 48; con k = 32 la selección ahorra un 24 %.
- **Conclusión:** umbral 32 (D46), una potencia de dos por debajo del cruce, que además fija el tamaño de los arreglos compartidos de los elegidos.
- **Medición final** (`gpu_sampling/extra_topk_greedy.log`, 30 corridas; ms con lote 1 / lote 64): k = 1: 0,0080 / 0,0112; 8: 0,0116 / 0,0174; 16: 0,0123 / 0,0246; 32: 0,0178 / 0,0399; orden completo (k = 33): 0,0224 / 0,0520. Con k = 32 la selección ahorra un 21 % con lote 1 y un 23 % con lote 64; el cruce sigue cerca de k = 48 y el umbral queda en 32.

{{fig e13_topk | E13: tiempo del kernel fusionado según k. Marcadores llenos: selección de los k mejores; huecos: orden completo (k > 32).}}

## E14. Greedy con vocabulario grande: ¿pesa más el kernel o las copias?

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** el greedy es una sola reducción. ¿Vale la pena en la GPU con los logits en la CPU, con vocabularios de 16.384 o 65.536?
- **Qué se cambió:** el vocabulario (1024, 16.384, 65.536), el lote (1, 64) y la implementación.
- **Cómo se midió:** `bench_sampling --sampling greedy`.
- **Resultado:** tabla {{ref e14}}.
- **Conclusión:** con los logits en la CPU, el greedy en la GPU sólo gana a un hilo con lote 64 y vocabulario de 16.384 o más: copiar 16,8 MB de logits es la mayor parte de 1,47 ms, 60 veces el kernel. La razón para muestrear en la GPU es no sacar los logits. Como cambio lateral, la configuración de cada fila pasó de cuatro copias pequeñas a una de 16 bytes; la ganancia no se aisló.
- **Medición final** (30 corridas; ms CPU-seq / kernel / punta a punta): 1024, lote 1: 0,0008 / 0,0051 / 0,0642; lote 64: 0,0506 / 0,0051 / 0,0846. 16.384, lote 1: 0,0128 / 0,0061 / 0,0706; lote 64: 0,8271 / 0,0092 / 0,4143. 65.536, lote 1: 0,0513 / 0,0102 / 0,0818; lote 64: 3,319 / 0,0236 / 1,455. La columna de 8 hilos no se repitió; la conclusión no cambia.

{{tab e14 | E14: greedy, ms (cpu-seq / cpu-mt con 8 hilos / kernel de la GPU / GPU de punta a punta).}}

| Vocabulario | Lote 1 | Lote 64 |
|---|---|---|
| 1024 | 0,0008 / 0,0096 / 0,0041 / 0,1285 | 0,0516 / 0,0983 / 0,0051 / 0,1412 |
| 16.384 | 0,0126 / 0,0363 / 0,0059 / 0,1199 | 0,8345 / 0,2947 / 0,0102 / 0,4387 |
| 65.536 | 0,0529 / 0,0860 / 0,0102 / 0,0936 | 3,4068 / 0,5739 / 0,0240 / 1,4727 |

## E15. Ingenuo contra optimizado, kernel por kernel, y cruce con la CPU

- **Estado:** preliminar (carga de 60 a 110; la resolución de los eventos es de unos 5 µs, así que los casos de menos de 20 µs son ruido). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** ¿cuánto gana cada kernel optimizado sobre el ingenuo y desde qué tamaño la GPU le gana a CPU-seq contando las copias?
- **Qué se cambió:** la versión de cada kernel y el tamaño (de una fila hasta 2048 filas, lotes de hasta 64, contexto 32 a 2048, ventana 0 y 128).
- **Cómo se midió:** `bench_gpu_engine --part kernels --cpu 1`, 705 filas en `results/ours/gpu_prelim/gpu_kernels.csv`; eventos de CUDA para el kernel, `steady_clock` de punta a punta (copiar entradas, ejecutar, copiar el resultado) y `cpu-seq` con `cpu_ops.h`.
- **Resultado:** tabla {{ref e15}} y figura {{ref e15_linear_crossover}}. Con los pesos copiados en cada llamada, el linear pierde con 1 fila (0,32 contra 0,15 ms en 256 → 1024) y gana desde 4 filas, hasta unas 240 veces con 512 filas (1024 → 4096: 22 ms contra 5191 ms). Las operaciones por elemento pierden con pocas filas porque lo que cuesta es la copia: la LayerNorm de 1024 columnas gana desde unas 512 filas, la convolución empata con 2048 y la suma residual pierde incluso con 2048.
- **Conclusión:** lo que gana la versión optimizada es coalescencia y reducción por warp (productos y LayerNorm con una fila por bloque y no por hebra) y no materializar S en la atención; lo elemental no gana nada. En el motor los pesos y la caché ya están en la GPU, así que lo que cuenta es la columna del kernel.
- **Medición final** (`results/ours/gpu_engine/kernels.csv`, 10 corridas, carga 1; las filas de la GPU son las de la repetición del 18 de diciembre, P77): columnas finales de la tabla {{ref e15}}. Las 21 veces de la atención con 512 consultas y 4 cabezas no se repiten: el ingenuo tarda 1,072 ms y no 9,95, así que el fusionado gana 2,5 veces; con 2048 consultas y 16 cabezas, 2,8 veces. La GELU de 2048 × 4096 empata, porque sólo mueve memoria; con 2048 × 1024 la optimizada gana 1,4 veces. El unembed ingenuo con 128 filas era 18 veces más lento que el optimizado en la sesión final y es 3,8 veces en la repetición: las 18 veces eran el error de P77. Con copias, la GPU pierde con 1 fila (0,21 contra 0,10 ms en 1024 → 256), gana con 16 filas en 256 → 768 (0,188 contra 0,96 ms) y por 88 veces con 512 filas en 1024 → 4096 (9,40 contra 826 ms); la LayerNorm de 512 filas de 1024 todavía pierde por poco (0,620 contra 0,495 ms) y la convolución con 2048 filas ya gana (1,745 contra 4,03 ms).

{{tab e15 | E15: kernel ingenuo y optimizado (ms) y factor, en la serie preliminar y en la medición final (filas de la GPU repetidas por P77). Los factores preliminares de 21 veces no se repitieron.}}

| Kernel y tamaño | Preliminar: ingenuo / optimizado | Factor | Final: ingenuo / optimizado | Factor |
|---|---|---|---|---|
| linear, 1 fila, 1024 → 256 | 1,355 / 0,065 | 21 | 0,1099 / 0,0092 | 12 |
| linear, 128 filas, 256 → 1024 | 0,423 / 0,115 | 3,7 | 0,3778 / 0,1024 | 3,7 |
| linear, 512 filas, 1024 → 4096 | 23,4 / 6,10 | 3,8 | 23,37 / 6,10 | 3,8 |
| unembed, 128 filas, d<sub>model</sub> 1024 | 13,5 / 0,44 | 31 | 1,50 / 0,398 | 3,8 |
| LayerNorm, 512 filas de 1024 | 0,592 / 0,014 | 41 | 0,581 / 0,0117 | 50 |
| convolución, 2048 tokens de 1024 | 0,252 / 0,072 | 3,5 | 0,0540 / 0,0202 | 2,7 |
| GELU, 2048 × 4096 | 4,42 / 0,526 | 8,4 | 0,392 / 0,393 | 1,0 |
| atención de prefill, 512 consultas, 4 cabezas | 9,95 / 0,465 | 21 | 1,072 / 0,422 | 2,5 |
| atención de prefill, 2048 consultas, 16 cabezas | 68,6 / 25,8 | 2,7 | 68,6 / 24,9 | 2,8 |
| atención de prefill, 2048 consultas, ventana 128 | 7,86 / 3,05 | 2,6 | 7,25 / 3,05 | 2,4 |

{{fig e15_linear_crossover | E15: linear 1024 → 4096 contra el número de filas (`results/ours/gpu_prelim/gpu_kernels.csv`). La línea discontinua de la GPU incluye copiar al dispositivo los pesos y la entrada en cada llamada. Serie preliminar.}}

## E16. ¿Hasta cuántas filas conviene un warp por fila de W?

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** para el decode por lotes, ¿qué kernel debe usar el linear optimizado y hasta qué lote?
- **Qué se cambió:** el límite del despacho (8 o 0 filas) en cuatro formas del modelo, con 1, 2, 3, 4, 6 y 8 filas.
- **Cómo se midió:** `bench_gpu_engine --part linear`, kernel con eventos, mediana de 10 (`gpu_linear_dispatch.csv`).
- **Resultado:** figura {{ref e16_linear_dispatch}}. El warp gana de 1 a 6 filas en todas las formas (hasta 4 veces) y a 8 filas sólo empata en la forma angosta 1024 → 256 (0,0370 contra 0,0348 ms).
- **Conclusión:** límite de 8 filas (D51), que es también el tamaño del arreglo de acumuladores; más de 8 filas usan los mosaicos.
- **Medición final** (`linear_dispatch.csv`; ms, warp / mosaicos): 1024 → 4096 con 1, 4 y 8 filas: 0,0552 / 0,2047, 0,0573 / 0,2042, 0,0625 / 0,2048; 1024 → 256: 0,0082 / 0,0284, 0,0092 / 0,0281, 0,0113 / 0,0271; 256 → 768 con 1 y 8 filas: 0,0063 / 0,0171 y 0,0093 / 0,0173. El warp gana de 1 a 8 filas en las tres formas (2,4 a 4 veces), también a 8 filas en la forma angosta; el límite de 8 se mantiene por el tamaño del arreglo de acumuladores.

{{fig e16_linear_dispatch | E16: linear 1024 → 4096 con 1 a 8 filas, un warp por fila de W contra mosaicos de 16 × 16. Serie preliminar.}}

## E17. Atención: costo contra el contexto con y sin ventana

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** ¿cómo crece el costo de la atención de decode con el contexto, con y sin ventana (preguntas 3 y 4 de 6.7)? Se esperaba un crecimiento lineal sin ventana y un costo plano con ventana.
- **Qué se cambió:** contexto (32 a 2048), ventana (0, 128), lote (1, 16, 64) y versión.
- **Cómo se midió:** parte de E15, más el paso de decode completo del 1024 × 12 con ventanas 128 y 512 (`gpu_engine_window.csv`).
- **Resultado:** figura {{ref e17_attention_window}}. Con una solicitud y 16 cabezas, el kernel optimizado sin ventana va de 0,0097 ms (contexto 32) a 0,307 ms (2048), lineal; con ventana 128 queda en 0,024 a 0,030 ms. El paso completo del 1024 × 12 a contexto 2048 (mejor de 10): 12,85 ms sin ventana, 5,43 con ventana 512 y 4,19 con 128, frente a 3,89 ms con contexto 32.
- **Conclusión:** con ventana el costo deja de depender del contexto. Sin ventana, casi todo el aumento del paso es atención, y el kernel fusionado lanza un bloque por cabeza (16), que no llena la GPU con una sola solicitud: el ingenuo empata o gana ahí. Queda como trabajo futuro partir las claves entre bloques.
- **Medición final** (paso de decode completo del 1024 × 12, mediana de 10): sin ventana, contexto 32 / 128 / 512 / 2048: 3,87 / 4,11 / 5,44 / 10,50 ms; ventana 512: 4,16 / 5,40 / 5,42 ms con contexto 128 / 512 / 2048; ventana 128: 4,17 / 4,22 / 4,14 ms. A contexto 2048 el paso cuesta 2,5 veces menos con ventana 128 y 1,9 con 512. El kernel de atención de decode con una solicitud tarda 0,0092 ms con contexto 32 y 0,305 ms con 2048, contra 0,330 ms del ingenuo: el fusionado gana un 7 %, no empata. Versión final: figura {{ref attention_final}} y sección 6.4.

{{fig e17_attention_window | E17: kernel de atención de decode, una solicitud, 16 cabezas de 64, contra el contexto. Serie preliminar; la versión final está en la figura {{ref attention_final}}.}}

## E18. Motor completo: ingenuo contra optimizado en prefill y decode

- **Estado:** preliminar (las medianas del decode grande variaron de 4 a 25 ms entre corridas seguidas; valen los mejores). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** ¿cuánto del tiempo de un token va a cada fase y cuánto acelera el conjunto de optimizaciones?
- **Qué se cambió:** la versión del motor completo (ingenua u optimizada).
- **Cómo se midió:** `bench_gpu_engine --part prefill,decode,nokv` sobre `export/trained` y `export/scale_1024x12`, una solicitud, mediana de 10 con mínimo y máximo; `steady_clock` del paso (con la subida del token y la bajada de los logits) y filas con eventos.
- **Resultado:** tabla {{ref e18}}.
- **Conclusión:** el prefill del modelo grande es de cómputo y el mosaico sin bloques de registros da unos 0,6 TFLOP/s (2 × 154 M × 2048 / 1,09 s); ahí está lo que queda por ganar. El decode del modelo chico está limitado por lanzamientos (102 lanzamientos de unos 5 µs en el ingenuo, 60 en el optimizado); el del modelo grande, por memoria (618 MB en 3,89 ms, unos 159 GB/s), hasta que la atención sin ventana domina a contexto largo.
- **Medición final** (`trained.csv` y `scale_1024x12.csv`, 10 corridas; ms ingenuo / optimizado): entrenado, prefill de 32 / 128 / 256 tokens: 2,90 / 0,853; 9,18 / 2,39; 18,13 / 4,61; decode con contexto 32 / 128 / 256: 1,65 / 0,419; 1,72 / 0,476; 1,84 / 0,605; sin caché con contexto 256: 18,15 / 4,60. 1024 × 12, prefill de 32 / 128 / 512 / 2048: 57,1 / 14,55; 209,6 / 53,67; 839,4 / 222,8; 3882 / 1085; decode con contexto 32 y 2048: 11,74 / 3,87 y 15,72 / 10,50. Las medianas de 42,2 y 18,0 ms sin caché de la tabla preliminar eran ruido de la carga. `ncu` cuenta 99 lanzamientos por paso de decode del modelo entrenado en la versión ingenua y 63 en la optimizada (16 y 10 por capa, más 3 fuera de las capas), no 102 y 60 como se estimó; el prefill lanza uno más por capa. El decode del 1024 × 12 con contexto 32 lee 160 GB/s de punta a punta y 172 a 176 GB/s en los kernels de linear (E56); el prefill de 2048 tokens hace 0,58 TFLOP/s de punta a punta y 0,70 en los kernels de linear.

{{tab e18 | E18: motor completo en la GPU, ms (ingenuo / optimizado). Una solicitud. Serie preliminar; los valores finales están en la línea «Medición final».}}

| Modelo | Caso | Ingenuo | Optimizado |
|---|---|---|---|
| entrenado | prefill de 32 tokens | 7,85 (mejor 3,0) | 0,96 |
| entrenado | prefill de 128 tokens | 40,7 (eventos 10,0) | 2,37 |
| entrenado | decode, contexto 32 / 128 / 256 | 5,1 (mejor 1,65) / 1,67 / 1,85 | 0,52 / 0,56 / 0,61 |
| entrenado | sin KV cache, contexto 256 | 42,2 (mejor 24,8) | 18,0 (mejor 4,7) |
| 1024 × 12 | prefill de 512 / 2048 tokens | 834 / 3825 | 232 / 1091 |
| 1024 × 12 | decode, contexto 32 / 2048 (mejor de 10) | 11,9 / 15,8 | 3,89 / 12,85 |

## E19. Lote en decode: tokens por segundo y memoria de la caché

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** ¿cómo escalan los tokens por segundo con el lote (6.2.4) y cuánto cuesta en memoria?
- **Qué se cambió:** el lote B = 1, 4, 16, 64.
- **Cómo se midió:** `bench_gpu_engine --part batch`; B solicitudes con huecos distintos, contexto 128 (entrenado) o 2048 (1024 × 12); `decodeBatch` completo.
- **Resultado:** figura {{ref e19_batch_trained}}. Modelo entrenado, optimizado, mejor paso: 0,55 / 0,72 / 0,95 / 2,12 ms para B = 1, 4, 16, 64 (1830 a 30.300 tokens/s); caché de 1,5 a 96 MiB. 1024 × 12: 17,1 ms con B = 1, 12,0 con 4 y 29,9 con 16 (535 tokens/s); caché de 192 MiB por solicitud; B = 64 no entra en 6 GB.
- **Conclusión:** con el modelo chico el paso de un lote de 16 cuesta lo mismo que el de uno, porque la GPU está ociosa con una solicitud. Con el grande, los pesos se leen una vez para todo el lote, pero la atención crece con B porque cada solicitud lee su propia caché: es la respuesta a «por qué el batching no ayuda a la atención».
- **Medición final** (`trained.csv`, `scale_1024x12.csv` y `s2_batch16_ctx2048.csv`; B = 1, 4, 16, 64): entrenado, optimizado: 0,462 / 0,620 / 0,956 / 2,10 ms por paso, 2162 / 6454 / 16.741 / 30.426 tokens/s, con 1,5 / 6 / 24 / 96 MiB de caché; ingenuo, de 581 a 10.250 tokens/s. 1024 × 12 con contexto 128: 4,15 / 4,29 / 9,95 / 31,51 ms, 241 / 932 / 1608 / 2031 tokens/s; con contexto 2048 y B = 16, 29,89 ms por paso (535 tokens/s, 3072 MiB). El paso de 4 solicitudes cuesta lo mismo que el de 1, y desde ahí crece con la atención de cada solicitud. Versión final: figura {{ref batching_final}}.

{{fig e19_batch_trained | E19: tokens/s del decode por lotes del modelo entrenado (contexto 128) según el lote (`results/ours/gpu_prelim/gpu_engine_trained.csv`). Serie preliminar; la versión final está en la figura {{ref batching_final}}.}}

## E20. Copias por PCIe: pesos y logits

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** ¿cuánto cuestan las copias que hace el motor?
- **Cómo se midió:** `bench_gpu_engine --part pcie`, `cudaMemcpy` desde memoria paginable y construcción del motor; mediana de 10 (5 la construcción).
- **Resultado:** pesos del modelo entrenado (19,3 MiB) en 2,20 ms (9,2 GB/s); los 589 MiB del 1024 × 12 en 590 ms de mediana y 232 ms en la mejor corrida (variación de 8 veces por la contención de la memoria paginable); construir el motor, 51 y 195 ms. Bajar los logits de 1 a 64 filas cuesta 0,07 a 0,20 ms sin depender del tamaño: es latencia, no ancho de banda. Por paso de decode, subir el token cuesta 7 µs y bajar los logits de una fila 40 a 60 µs, contra 0,5 ms de kernels.
- **Conclusión:** las copias por paso son menos del 15 % de un paso del modelo chico y menos del 1 % del grande. Memoria fijada y flujos quedan pendientes.
- **Medición final** (ms): pesos del modelo entrenado (19,3 MiB) 2,31 ms (8,8 GB/s, memoria paginable); del 1024 × 12 (589 MiB) 68,3 ms (9,0 GB/s), contra 232 a 590 ms de la serie cargada; construir el motor, 6,6 y 81,2 ms. Bajar los logits de 1 a 64 filas cuesta 0,057 a 0,114 ms: es latencia, no ancho de banda.

## E25. Conteo de pares en la GPU: ingenuo, optimizado y tamaño de la tabla hash

- **Estado:** preliminar (carga de 30 a 80). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta y expectativa:** con un millón de bins no cabe un histograma denso privado, pero una tabla hash de 4096 ranuras por bloque de 4096 posiciones evita casi todos los átomos globales. Se esperaba al menos 2 veces menos tiempo que un átomo global por posición.
- **Qué se cambió:** la versión, las posiciones por bloque (1024, 4096, 16.384) y las ranuras (1024, 2048, 4096).
- **Cómo se midió:** `train_tokenizer --device gpu`, 768 fusiones; la fase de conteo sumada en las 768 rondas, con eventos de CUDA; mediana de 5 (7 en la comparación final).
- **Resultado:** figura {{ref e25_gpu_bpe_phases}}: ingenuo 116,2 ms, optimizado 98,4 ms. En la serie de variantes: 4096 posiciones y 4096 ranuras 114,8 ms; 1024 posiciones 119,0; 16.384 posiciones 149,6 (la tabla se llena y los pares caen al camino global); 2048 ranuras 119,9; 1024 ranuras 124,2.
- **Conclusión:** la hipótesis **no** se cumple: 1,18 veces. La explicación probable, no comprobada con un perfilador, es que la tabla de 4 MB recién puesta en cero queda en la L2, donde los átomos ya son baratos, mientras la tabla hash agrega sondeos, dos pasadas y 32 KB de memoria compartida por bloque. Pendiente: perfilar con `ncu`.
- **Medición final** (`gpu_tokenizer/phases_*.log`, una corrida de `train_tokenizer --device gpu` por versión): conteo 110,0 ms (ingenuo) y 89,1 ms (optimizado), 1,23 veces. La hipótesis de 2 veces sigue sin cumplirse, y la tabla hash sigue sin perfilarse con `ncu`.

{{fig e25_gpu_bpe_phases | E25 a E27: tiempo de cada fase del entrenamiento en la GPU, sumado en 768 rondas, versión ingenua y optimizada. Serie preliminar.}}

## E26. Mejor par en la GPU: árbol y dos lanzamientos contra shuffles y un atomicMax

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** ¿cuánto gana la reducción por warp con un solo lanzamiento (D72) sobre el árbol en memoria compartida en dos lanzamientos?
- **Cómo se midió:** como E25, fase «mejor par» (reducción de 1.048.576 claves), mediana de 7.
- **Resultado:** ingenuo 10,0 ms, optimizado 8,4 ms en 768 rondas (13 y 11 µs por ronda).
- **Conclusión:** casi no hay diferencia: la reducción lee 4 MB recién escritos (en la L2) y los dos tardan lo que tarda un lanzamiento más una lectura; los 2 µs de diferencia son del orden de un lanzamiento. Esta fase es 8 a 10 ms de 150 a 220: no es donde está el tiempo.
- **Medición final:** 10,7 ms (ingenuo) y 8,4 ms (optimizado) en 768 rondas, 14 y 11 µs por ronda.

## E27. Fusión en la GPU: marcar, escanear y dispersar

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** ¿cuánto ahorran las tres decisiones de D75 en la fusión?
- **Cómo se midió:** como E25, todos los kernels de la fusión sumados en 768 rondas, mediana de 7.
- **Resultado:** ingenuo 97,3 ms (127 µs por ronda), optimizado 59,6 ms (78 µs), 1,63 veces. Una primera versión con escaneo recursivo de 5 lanzamientos dio 186 y 100 ms en una corrida con la máquina cargada (no comparable, pero en la misma dirección).
- **Conclusión:** gana por no escribir ni leer el arreglo de banderas, por escanear los tiles con shuffles sin memoria compartida ni barreras, y por no lanzar el kernel que suma los desplazamientos. En la CPU una fusión tarda unos 0,8 ms por ronda al principio; en la GPU, 0,08 ms.
- **Medición final:** 91,7 ms (ingenuo, 119 µs por ronda) y 49,5 ms (optimizado, 64 µs): 1,85 veces.

## E28. Entrenamiento del tokenizador con 256, 512 y 768 fusiones

- **Estado:** preliminar; las filas de la CPU de esta serie variaron hasta 3 veces (carga de 16 a 60) y para la CPU se citan los valores de E6. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** ¿cuánto tarda cada implementación en aprender 256, 512 y 768 fusiones, contra Hugging Face?
- **Cómo se midió:** `bench_tokenizer --device gpu --impl naive|optimized` (7 corridas, de punta a punta y sólo kernels) y `reference/bench_hf_tokenizer.py` (3 corridas).
- **Resultado:** figura {{ref e28_bpe_training}}. Con 768 fusiones: GPU optimizada 214 ms de punta a punta (153 ms de kernels), GPU ingenua 287 ms, CPU-mt con 4 hilos 1867 ms (1,66 s en E6), CPU-seq unos 3,2 s, Hugging Face 1422 ms.
- **Conclusión:** la GPU optimizada es unas 15 veces más rápida que CPU-seq, 7,8 veces que CPU-mt con 4 hilos y 6,6 veces que Hugging Face, que hace otro trabajo (fusiones que no cruzan palabras). Una cuarta parte del tiempo de la GPU es costo fijo por ronda (E30).
- **Medición final** (10 corridas; Hugging Face 3; ms con 256 / 512 / 768 fusiones): GPU-opt 78,1 / 143,8 / 232,9 (kernels 54,7 / 103,2 / 160,3); GPU-naive 112,8 / 194,3 / 280,7; CPU-seq 712 / 1326 / 2920; CPU-mt con 4 hilos 349 / 781 / 1578; Hugging Face 1127 / 1262 / 1475. Con 768 fusiones la GPU optimizada es 12,5 veces más rápida que CPU-seq, 6,8 veces que CPU-mt y 6,3 veces que Hugging Face; el costo fijo es casi un tercio del tiempo de la GPU, no una cuarta parte (E30). Versión final: figura {{ref tokenizer_final}}.

{{fig e28_bpe_training | E28: tiempo de entrenamiento del tokenizador según el número de fusiones. CPU-seq con 512 fusiones no se midió en calma. Serie preliminar; la versión final está en la figura {{ref tokenizer_final}}.}}

## E29. Codificación del corpus entero

- **Estado:** preliminar. Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** ¿cuántos tokens por segundo codifica cada implementación con las 768 fusiones?
- **Cómo se midió:** mediana de 7 corridas en la GPU (de punta a punta: subir los bytes, 768 pasadas con una lectura del largo por pasada, bajar los tokens) y 5 en la CPU (valores de E6).
- **Resultado:** figura {{ref e29_bpe_encoding}}: GPU optimizada 80 ms (16,1 M tokens/s; 50 ms y 25,6 M tokens/s sólo kernels), CPU-mt con 8 hilos 373 ms, CPU-seq 630 ms, Hugging Face con su expresión regular 1472 ms y con nuestras fusiones sin expresión regular 1686 ms.
- **Conclusión:** la GPU codifica unas 8 veces más rápido que CPU-seq, 4,6 veces más que CPU-mt y 18 a 21 veces más que Hugging Face. La comparación sin expresión regular es la del mismo trabajo y da los mismos ids (D78).
- **Medición final** (corpus de 3,9 MB, 1,28 M de tokens): GPU-opt 80,8 ms de punta a punta (15,9 M tokens/s) y 51,0 ms de kernels (25,1 M); GPU-naive 132,8 ms (9,66 M); CPU-seq 732 ms (1,75 M); CPU-mt con 6 hilos 368 ms (3,48 M); Hugging Face 1440 ms con su expresión regular y 1610 ms con nuestras fusiones sin ella. La GPU codifica 9,1 veces más rápido que CPU-seq, 4,6 veces más que CPU-mt y en 18 a 20 veces menos tiempo que Hugging Face.

{{fig e29_bpe_encoding | E29: millones de tokens por segundo al codificar el corpus de 3,9 MB con 768 fusiones. Serie preliminar; la versión final está en la figura {{ref tokenizer_final}}.}}

## E30. ¿Cuánto del tiempo de la GPU es costo fijo de lanzar y esperar?

- **Estado:** preliminar (derivado de E28 y E29). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** el entrenamiento optimizado tarda 214 ms de punta a punta y 153 ms en kernels; la codificación, 80 y 50 ms. ¿Dónde están los 61 y los 30 ms?
- **Cómo se midió:** diferencia entre las dos filas y número de lanzamientos por ronda leído del código.
- **Resultado:** cada ronda del entrenamiento lanza 5 kernels y 2 puestas en cero y espera dos veces al procesador: 61 ms son 80 µs por ronda. La subida del texto y la bajada de los tokens son 4 y 1 ms. En la codificación, 30 ms son 39 µs por pasada.
- **Conclusión:** una cuarta parte del tiempo de la GPU es costo fijo por ronda. Lo que queda (no hecho) es dejar el largo y la regla en el dispositivo o capturar la ronda en un grafo de CUDA: a lo sumo 60 ms de 214.
- **Medición final:** el entrenamiento optimizado tarda 232,9 ms de punta a punta y 160,3 ms en kernels: 72,6 ms de costo fijo, 95 µs por ronda, el 31 % del total; en el ingenuo, 66,3 ms; en la codificación, 29,7 ms (39 µs por pasada). La fracción es casi un tercio, no una cuarta parte.

## E35. Costo de actualizar las métricas con atómicos y con un mutex

- **Estado:** preliminar (máquina saturada, P52). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** el enunciado (6.2, punto 6) pide el costo de actualizar métricas con atómicos frente a un mutex con 1, 4 y 16 hilos.
- **Qué se cambió:** la variante (`fetch_add` con orden `seq_cst`, con `memory_order_relaxed`, y `lock_guard` sobre un `std::mutex`) y los hilos.
- **Cómo se midió:** `bench_server --only metrics`: cada hilo hace 1.000.000 de actualizaciones de dos contadores; tiempo de reloj desde que se suelta la compuerta hasta el último `join`, dividido por todas las actualizaciones; se comprueba que no se pierde ninguna; mediana de 5.
- **Resultado:** figura {{ref e35_metrics}}: atómico `seq_cst` 36,7 / 29,3 / 27,2 ns; `relaxed` 27,1 / 20,6 / 32,0 ns; mutex 67,2 / 39,4 / 56,8 ns con 1 / 4 / 16 hilos.
- **Conclusión:** el mutex cuesta 1,3 a 2,5 veces un atómico; el orden de memoria no se distingue del ruido. Con la máquina saturada no se interpreta el cambio con los hilos. 30 a 70 ns por actualización, una vez por paso de milisegundos, es despreciable: la razón de usar atómicos es que el informe en vivo lee sin tomar un lock que el planificador necesita.
- **Medición final** (`server/metrics.csv`, 10 corridas, carga 1; ns con 1 / 4 / 16 hilos): `seq_cst` 7,9 / 19,4 / 26,2; `relaxed` 7,4 / 26,5 / 31,0; mutex 11,0 / 36,1 / 56,3. Con la máquina quieta el costo sube con los hilos, como se espera de un contador compartido; el mutex cuesta 1,4 a 2,1 veces un atómico y el orden de memoria sigue sin distinguirse del ruido.

{{fig e35_metrics | E35: ns por actualización de dos contadores compartidos según la variante y los hilos. Serie preliminar.}}

## E36. Concurrencia: rendimiento y latencia con 1, 4 y 16 clientes

- **Estado:** preliminar (máquina saturada; la GPU se midió con un motor cuyo test tenía fallos en ese momento, D100). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** ¿cómo cambian el rendimiento y la latencia del servidor con 1, 4 y 16 hilos cliente (6.2.6, S7)?
- **Qué se cambió:** los clientes y el backend (CPU secuencial, CPU con 8 hilos repartidos entre peticiones, GPU).
- **Cómo se midió:** `bench_server --only concurrency`, modelo entrenado, lote máximo 16, 32 tokens por petición, temperatura 0,8 y top-k 40, ciclo cerrado; 8, 8 y 32 peticiones por corrida; mediana de 3 tras 1 de calentamiento; latencia de `submit` a la promesa cumplida.
- **Resultado:** figura {{ref e36_concurrency}} y tabla {{ref e36}}.
- **Conclusión:** sin paralelismo en el cálculo, más clientes no dan más tokens por segundo y la latencia crece en proporción (p50 de 490 a 7952 ms). Con la GPU, el rendimiento crece con los clientes y la latencia casi no cambia (p50 de 134 a 152 ms con 16 veces más clientes), porque un paso de decode sirve a todo el lote. S7: 3288 tokens/s en la GPU, 336 en la CPU con 8 hilos y 64 en la secuencial. Falta la comparación con `bench_torch.py`.
- **Medición final** (`server/concurrency_*.csv`, 10 corridas; 1 / 4 / 16 clientes): CPU secuencial 444 / 449 / 440 tokens/s, p50 73 / 285 / 1157 ms; CPU con 8 hilos 446 / 1344 / 2153 tokens/s, p50 72 / 95 / 235 ms; GPU 1737 / 6545 / 14.485 tokens/s, p50 18,6 / 19,2 / 34,9 ms. S7 en la GPU es 4,4 veces el valor de la máquina saturada, y la comparación con `bench_torch.py` ya se hizo (E55: 2,56 veces). Versión final: figura {{ref server_final}}.

{{fig e36_concurrency | E36: tokens por segundo del servidor según los clientes y el backend. Serie preliminar; la versión final está en la figura {{ref server_final}}.}}

{{tab e36 | E36: rendimiento, latencia y lote medio (serie preliminar, máquina saturada).}}

| Backend | Clientes | tokens/s | p50 (ms) | p95 (ms) | Lote medio |
|---|---|---|---|---|---|
| CPU secuencial | 1 | 67,4 | 490 | 640 | 1,0 |
| CPU secuencial | 4 | 62,4 | 2048 | 2179 | 3,9 |
| CPU secuencial | 16 | 64,3 | 7952 | 8559 | 15,5 |
| CPU, 8 hilos entre peticiones | 1 | 67,3 | 476 | 526 | 1,0 |
| CPU, 8 hilos entre peticiones | 4 | 152,5 | 839 | 1143 | 3,9 |
| CPU, 8 hilos entre peticiones | 16 | 335,8 | 1503 | 1622 | 15,5 |
| GPU | 1 | 214,9 | 134 | 201 | 1,0 |
| GPU | 4 | 790,0 | 157 | 167 | 4,0 |
| GPU | 16 | 3287,8 | 152 | 159 | 15,5 |

## E37. Batching: tokens por segundo con lote máximo 1, 4, 16 y 64

- **Estado:** preliminar (máquina saturada). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** ¿cuánto rinde el servidor según el lote máximo y cuánta memoria de KV cache usa (6.2.4)?
- **Cómo se midió:** `bench_server --only batching`, tantos clientes como el lote máximo, 32 tokens por petición, `max(8, 2 × lote)` peticiones por corrida, mediana de 3; memoria = slots × `kvBytesPerSlot`.
- **Resultado:** figura {{ref e37_batching}}. Con lote 1, 4, 16 y 64 (3, 12, 48 y 192 MiB de caché): CPU secuencial 52,8 / 89,0 / 54,7 / 59,2 tokens/s; CPU con 8 hilos 79,6 / 160,7 / 303,8 / 399,1; GPU 209,6 / 596,4 / 1665,6 / 5863,0.
- **Conclusión:** el batching no ayuda a la CPU secuencial (el lote es un bucle; las variaciones entre 53 y 89 son ruido), ayuda 5 veces a la CPU repartida, limitada por sus 8 hilos, y 28 veces a la GPU, porque los pesos se leen una vez para todo el lote. 192 MiB con 64 peticiones es poco para 6 GB.
- **Medición final** (`server/batching_*.csv`, 10 corridas; lote máximo 1 / 4 / 16 / 64): CPU secuencial 445 / 447 / 448 / 446 tokens/s; CPU con 8 hilos 451 / 1354 / 2093 / 2604 (5,8 veces); GPU 1932 / 6726 / 14.844 / 23.918 (12,4 veces; la serie saturada daba 28). Versión final: figura {{ref batching_final}}.

{{fig e37_batching | E37: tokens por segundo del servidor según el lote máximo. Serie preliminar; la versión final está en la figura {{ref batching_final}}.}}

## E38. ¿Dónde pasa su tiempo una petición entre submit y future.get()?

- **Estado:** preliminar (una corrida corta por backend, máquina saturada). Repetido con la máquina ociosa: ver «Medición final».
- **Pregunta:** la pregunta 7 de la sección 6.7.
- **Cómo se midió:** el resumen de `server_demo` (4 clientes, 32 tokens por petición, lote máximo 8): media de cada tramo de `Completion` (D97) y, medido por el cliente, el tiempo entre `finishedAt` y el retorno de `get()`.
- **Resultado:** tabla {{ref e38}}.
- **Conclusión:** en la GPU el 91 % de la latencia es decode, 4,6 % cola, 3,7 % prefill, 0,35 % despertar al cliente y 0,01 % tokenizar: la sincronización del servidor cuesta menos de un milisegundo; lo que cuesta es el modelo. En la CPU saturada el prefill pesa el 24 % porque un prefill nuevo bloquea los pasos de las peticiones activas, lo que sugiere probar un prefill por trozos.
- **Medición final** (demos de 60 s, 4 clientes, lote máximo 16, `server/demo_gpu.log` y `demo_cpu_mt.log`): tabla {{ref request_breakdown}}. En la GPU el decode es el 87 % de la latencia (preliminar 91 %), el prefill el 7,7 % y la cola el 5,5 %; lo que no es el modelo suma 1,12 ms de 19,6. La serie final mide la CPU con 8 hilos entre peticiones y no la secuencial: decode 76 %, prefill 14 %, cola 9 %.

{{tab e38 | E38: media por petición de cada tramo, ms (serie preliminar, lote máximo 8).}}

| Tramo | GPU (156 peticiones) | CPU secuencial (12 peticiones) |
|---|---|---|
| tokenizar y validar (hilo del cliente) | 0,02 | 0,02 |
| esperar en la cola | 7,15 | 90,7 |
| prefill (con los de las peticiones del mismo turno) | 5,69 | 518,0 |
| decode (del primer al último token) | 141,1 | 1538,1 |
| despertar al cliente (`finishedAt` a `get()`) | 0,53 | 0,29 |

## E39. Reservar una caché por petición o reiniciar una del pool

- **Estado:** preliminar (máquina saturada); el programa no se repitió (ver «Medición final»).
- **Pregunta:** ¿cuánto ahorra el pool de slots frente a reservar una caché por petición?
- **Cómo se midió:** un programa de prueba (borrado después) con el modelo entrenado: mediana de 101 llamadas de `engine.newCache()` (reserva y relleno con ceros de 3 MiB) contra `cache.reset()`, y de 21 de `reset` más un prefill de 10 tokens; dos corridas.
- **Resultado:** `newCache` 1,83 y 3,03 ms; `reset` 0,0002 ms; prefill de 10 tokens 91 y 112 ms.
- **Conclusión:** el pool ahorra 2 a 3 ms por petición (1 a 3 % de una petición de cientos de milisegundos). La razón fuerte del pool es fijar la memoria máxima y no reservar nada en el camino de servicio (D92).
- **Medición final:** el programa se descartó y no se repitió. El prefill de una petición corta en la GPU es 1,51 ms en el demo de 60 s, del orden de lo que costaba una reserva con `newCache` en la serie preliminar (1,8 a 3,0 ms).

## E45. Cuánto ahorra el muestreo de la GPU sobre los logits que ya están en el dispositivo

- **Estado:** preliminar (carga de 5 a 15); no se repitió.
- **Pregunta y expectativa:** ¿cuánto cuesta por paso el viaje de ida y vuelta de los logits de D100 y cuánto se gana con D110?
- **Cómo se midió:** un programa de una sola vez con el modelo entrenado, `GpuEngine` y `GpuSampler` optimizados; un paso es decode más muestreo por el camino del host o sobre el dispositivo, mediana de 50 pasos, lotes de 1 a 64.
- **Resultado:** un ahorro de 0,02 a 0,20 ms por paso (4 a 21 %), del orden de la dispersión entre corridas.
- **Conclusión:** casi todo el costo del paso está en los kernels del motor y en la latencia fija de las copias que quedan; el ahorro se cita como «unos pocos por ciento», no como una cifra.
- **Medición final:** el programa no se guardó y no se repitió. Con las mediciones finales, el paso con muestreo sobre el dispositivo es el decode de `bench_gpu_engine` más el kernel de top-p: 0,462 + 0,021 = 0,483 ms con lote 1 y 2,10 + 0,049 = 2,15 ms con lote 64.

## E46. Cuánto tarda `run_all_tests.sh` en cada modo

- **Estado:** cotas superiores (otras compilaciones y pruebas al lado, carga de 10 a 60).
- **Pregunta:** ¿la corrida por omisión, sin CUDA, termina en pocos minutos, como pide D112?
- **Resultado:** sin CUDA, 22 s para las 12 pruebas de CPU en paralelo y unos 220 s para las 6 emuladas de a una, unos 4 minutos más la compilación; `--cuda`, 18 pruebas a tamaño completo, 0 fallidas; `--tsan`, 13 programas sin carreras; `--sanitizer`, 24 corridas, 0 errores. Todo junto, `--cuda --tsan --sanitizer`: 1253 s y código de salida 0.
- **Conclusión:** la corrida por omisión cumple D112; la completa es la que se cita en el capítulo 4.
- **Medición final:** la etapa `--tsan` se repitió sola el 19 de diciembre con la salida completa guardada (`results/tests/tsan.log`, E67): 13 programas, 211 pruebas, 0 fallidas, sin avisos de ThreadSanitizer, 1001 s.

## E55. Marcador final S1 a S7

- **Estado:** final (D130, D131).
- **Pregunta:** el marcador de la sección 6.3 con los dos lados medidos en la misma sesión y la GPU sincronizada en ambos.
- **Resultado:** tabla {{ref scoreboard}}.
- **Conclusión:** el motor propio gana donde el trabajo es de lanzamientos y sincronizaciones (S1, S5, S6, S7) y pierde donde manda el cómputo FP32 denso (S3, S4 con atención completa); en S2 con lote 1 pierde por poco. `torch.compile` ayuda a S1, S5 y S7 y no cambia S3.

## E56. Roofline de la RTX 4050 Laptop

- **Estado:** final (D132).
- **Pregunta:** pregunta 1 de la sección 6.7.
- **Resultado:** figura {{ref roofline}} y tabla {{ref roofline_kernels}}: los lineales del decode a 172 a 176 GB/s, en el techo de memoria; el prefill a 0,70 TFLOP/s, el 5,4 % del pico.
- **Qué cambió respecto de lo preliminar:** E18 estimaba el decode en 159 GB/s con la mejor corrida del paso entero; `ncu` mide los kernels de linear por separado. Los 0,6 TFLOP/s del prefill (D51) se confirman.

## E57. Líneas de tiempo: nuestro motor contra PyTorch

- **Estado:** final, con el alcance de P71 (sin carril de GPU en `nsys`).
- **Pregunta:** pregunta 5 de la sección 6.7 con evidencia de perfiles.
- **Resultado:** figura {{ref gpu_busy}}: PyTorch eager, 4,07 ms por paso, unos 209 lanzamientos y la GPU ocupada el 9,2 %; compilado, 2,19 ms, unos 105 lanzamientos y 8,4 %; nuestro motor, 0,545 ms y la GPU ocupada el 84 % del rango `decode`.
- **Conclusión:** con un modelo chico PyTorch está limitado por el despacho desde Python; `torch.compile` no usa grafos de CUDA porque la caché se escribe en el lugar.

## E58. CPU-mt contra PyTorch en la CPU con el mismo número de hilos

- **Estado:** final.
- **Resultado:** PyTorch con 16 hilos repite el efecto de E2 (S1: 5,44 ms, con un máximo de 73,8, contra 1,59 ms con 8 hilos); nuestro pool no. Con el mejor número de hilos, nuestro decode del 1024 × 12 (20,5 ms con 6 hilos) está al nivel del de PyTorch (17,7 ms), y su prefill es 9 veces más rápido que el nuestro (1915 contra 17.360 ms con 2048 tokens).

## E59. CPU contra GPU de punta a punta

- **Estado:** final.
- **Pregunta:** pregunta 6 de la sección 6.7.
- **Resultado:** tabla {{ref cpu_gpu}}: la GPU gana desde el primer token para el motor completo (14 veces con un prompt de 32 tokens del modelo entrenado); a 2048 tokens del 1024 × 12, 16 veces contra el mejor CPU-mt y 121 contra CPU-seq. El decode gana 4 veces en el modelo entrenado y 1,9 veces en el 1024 × 12 con contexto 2048.

## E60. Servidor con la máquina ociosa

- **Estado:** final.
- **Resultado:** las líneas «Medición final» de E35 a E39; en los demos de 60 s con 4 clientes, la GPU entrega 6513 tokens/s (p50 18,2 ms, 12.216 peticiones sin fallas) y la CPU con 8 hilos 1052 tokens/s (p50 121 ms).

## E61. compute-sanitizer sobre las pruebas de la GPU

- **Estado:** final.
- **Cómo se midió:** memcheck y racecheck sobre `test_gpu_ops`, `test_gpu_sampling`, `test_gpu_engine` y `test_gpu_bpe` compilados en Release, a tamaño completo, con un límite de 600 s (900 s para el motor y el tokenizador).
- **Resultado:** memcheck, 0 errores en los cuatro, salvo los 2 `cudaErrorMemoryAllocation` que una prueba provoca a propósito (P30); racecheck, 0 riesgos en `test_gpu_ops` y `test_gpu_engine`; en `test_gpu_sampling` y `test_gpu_bpe` no terminó dentro del límite.
- **Conclusión:** queda sin resultado el racecheck a tamaño completo de esos dos programas (capítulo 9); en el tamaño reducido de `run_all_tests.sh --sanitizer` pasaron (E46).

## E62. ¿Desde qué tamaño le gana la GPU a CPU-mt, kernel por kernel?

- **Estado:** final (17 de diciembre; máquina ociosa, carga de WSL leída a mano: 0,89 al empezar y 1,68 al terminar). Las filas de la GPU con las que se compara se volvieron a medir el 18 de diciembre (P77).
- **Pregunta y expectativa:** la sección 6.2 del enunciado pide, por kernel, el tamaño de cruce contra CPU-mt, y la tabla de E15 sólo tenía CPU-seq. Se esperaba que el cruce subiera bastante en las familias que CPU-mt reparte bien (los productos de muchas filas, la atención de prefill) y que no cambiara en las que el motor CPU-mt deja secuenciales.
- **Qué se cambió:** se agregaron filas CPU-mt con 2, 4, 6, 8, 12 y 16 hilos a los mismos casos de `kernels.csv`; la GPU no se midió en esta corrida.
- **Cómo se midió:** `bench_gpu_engine --part kernels --impl none --cpu 1 --cpu-mt 2,4,6,8,12,16 --preliminary 0` (`results/ours/gpu_engine/kernels_cpu_mt.csv`), mediana de 10 corridas tras 1 de calentamiento, como las filas CPU-seq de la tabla de kernels (3 corridas en los casos de más de 5·10<sup>8</sup> multiplicaciones-sumas, como CPU-seq). Sólo tienen fila CPU-mt los kernels con versión paralela en `cpu_ops_mt.h`: linear, unembed (el producto sin sesgo) y la atención de decode y de prefill; los demás son secuenciales también en el motor CPU-mt. Antes de medir, cada caso comprueba que la salida de CPU-mt sea idéntica bit a bit a la de CPU-seq. Las filas de CPU-seq son las de la sesión final y las de la GPU, las de la repetición de P77; como control, la misma corrida repite CPU-seq: la mediana de la razón contra la sesión final es 1,08 (0,63 a 1,60 en 124 casos de más de 0,01 ms; los extremos son casos de menos de 0,1 ms). Para cada caso se toma el número de hilos más rápido; el cruce es el menor tamaño desde el que la GPU gana en ese tamaño y en todos los mayores.
- **Resultado:** figura {{ref kernel_crossover_mt}} y tabla {{ref crossover_mt}} (sección 6.6). Linear: el kernel gana desde 1 fila y, con copias, desde 16 filas en las cinco formas (1024 → 4096: 1 fila 0,386 ms en CPU-mt contra 0,0536 en el kernel y 1,70 con copias; 512 filas, 105,8 / 6,10 / 9,40); contra CPU-seq el cruce con copias es de 4 filas. Unembed: el kernel gana desde 1 fila y, con copias, desde 16 filas con los dos d<sub>model</sub>, como contra CPU-seq (d<sub>model</sub> 256 con 16 filas: 0,333 / 0,0209 / 0,245; d<sub>model</sub> 1024 con 128 filas: 7,92 / 0,398 / 1,07). Con las filas de la GPU de la sesión final el de d<sub>model</sub> 256 no ganaba en ningún tamaño y el de 1024 recién con 128 filas: era el error de P77. Atención de prefill: el cruce con copias es 128 consultas sin ventana (16 × 64: 0,755 / 0,119 / 0,526) y 256 con ventana, el mismo que contra CPU-seq. Atención de decode: con copias no gana en ningún tamaño, porque cada llamada copia la caché entera (contexto 2048, lote 64: 27,6 / 5,99 / 110,9); el kernel gana desde contexto 32 con lotes de 16 y 64 sin ventana y desde 256 con ventana, y con lote 1 sin ventana no gana en ningún contexto (16 × 64 con 2048: 0,251 / 0,305).
- **Conclusión:** contando las copias, la GPU le gana a CPU-mt en el prefill desde unas 16 filas en los productos (linear y unembed) y 128 consultas en la atención. En el decode de una sola petición el producto gana sólo porque los pesos ya están en la GPU, y la atención de una consulta empata o pierde, porque lanza un bloque por cabeza (4 o 16) y CPU-mt reparte esas mismas cabezas entre hilos: lo que hace ganar al decode en la GPU es el lote (E37) y no un kernel más rápido. Las copias de la atención de decode miden un uso que el motor no tiene, porque en `GpuEngine` la caché vive en la GPU y no se copia.

## E63. Motor de GPU sobre los seis modelos de escalado

- **Estado:** final (19 de diciembre, segunda sesión, D134; carga de 1 minuto de 0,05 a 0,99 al empezar cada modelo; 383 s).
- **Pregunta:** ¿cómo crecen el prefill, el decode y el lote del motor de GPU con el ancho (d<sub>model</sub> 512, 768 y 1024) y la profundidad (6 y 12 capas)? Hasta entonces sólo el 1024 × 12 tenía filas de GPU y las tendencias de escalado salían de la CPU.
- **Qué se cambió:** nada en el código; se midieron los cinco modelos que faltaban.
- **Cómo se midió:** `bench_gpu_engine --runs 10 --warmup 3 --export export/scale_<cfg> --part prefill,decode,nokv,batch,pcie --lengths 32,128,512,2048 --preliminary 0`, el comando del grupo `scale_1024x12` de `scripts/bench_ours.sh`, un modelo a la vez (`results/ours/gpu_engine/scale_<cfg>.csv`, 87 filas cada uno, agregadas al final de `all.csv`; el marcador regenerado salió idéntico byte a byte).
- **Resultado:** tabla {{ref scale_table}} y figura {{ref scale_models}}. Prefill de 2048 tokens de GPU-opt: 184,1 / 340,5 / 332,9 / 573,9 / 721,2 / 1085,0 ms (512 × 6, 512 × 12, 768 × 6, 1024 × 6, 768 × 12, 1024 × 12), de 7,0 a 9,0 ms por millón de parámetros, y de 3,44 a 3,58 veces más rápido que el ingenuo en los seis. Decode con contexto 2048: de 4,03 a 10,50 ms, de 0,67 a 0,94 ms por capa; 12 capas cuestan de 1,87 a 2,21 veces lo que 6 con el mismo ancho. Lote 64 con contexto 128: de 2031 tokens/s (1024 × 12) a 12.428 (512 × 6). Control de consistencia: el 1024 × 6 tarda 0,53 veces lo del 1024 × 12 en prefill y en decode.
- **Conclusión:** en la GPU el prefill escala con los parámetros (el producto de matrices) y el decode de una petición con contexto largo crece con la cantidad de capas y casi nada con el ancho, porque lo domina la atención de cada capa, que lanza un bloque por cabeza y deja la GPU medio vacía (E62). Para el decode, duplicar el ancho cuesta mucho menos que duplicar las capas.
- **Qué llevó a probar:** comparar los mismos modelos con PyTorch (E64).

## E64. PyTorch en GPU sobre los mismos modelos

- **Estado:** final, con las salvedades de P78 y P79 (19 de diciembre; carga de 1 minuto de 0,08 a 0,99 al empezar cada corrida).
- **Pregunta:** ¿la distancia con PyTorch que mide el marcador en el 1024 × 12 (S2 y S3) se mantiene en los modelos más chicos?
- **Qué se cambió:** nada en `reference/bench_torch.py`; las corridas usaron `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` y `TORCHINDUCTOR_COMPILE_THREADS=1`.
- **Cómo se midió:** `reference/bench_torch.py --scale export/scale_<cfg>/model.pt --device cuda --only S2,S3 --runs 10 --warmup 3` sobre el mismo export que usó el motor (`results/torch/scale_<cfg>_cuda.csv`); 512 × 6, 512 × 12 y 768 × 6 en un solo proceso; 768 × 12 y 1024 × 6 con cada caso en su proceso (`reference/s2_driver.py`) y el lote 16 con la caché llenada al azar (`reference/s2_fill_driver.py`, P78). Control sobre el 1024 × 12 contra `cuda.csv` (`scale_1024x12_cuda_control.log`): S2 con lote 1, +2 % en eager y −7 % compilado; S3 de 2048, −2 % y +6 %. Los valores atípicos del modo compilado se repitieron antes de aceptarlos.
- **Resultado:** tabla {{ref scale_table}} y figura {{ref scale_models}}. El prefill de 2048 tokens de PyTorch eager es de 5,7 a 7,0 veces más rápido que GPU-opt en los seis modelos (razón 0,14 a 0,17); el decode con contexto 2048, de 1,13 a 1,39 veces más rápido aun contando su top-p (1,13 y 1,20 en los modelos de 6 capas de 512 y 768). Con prompts de 32 tokens nuestro motor gana en los dos modelos de 512 (2,49 contra 2,89 ms y 5,01 contra 5,63 ms). El modo compilado cambió de −12 a +13 % entre procesos y a veces cayó en un estado lento de 1,5 a 6 veces.
- **Conclusión:** la distancia del marcador en el 1024 × 12 no es un efecto del modelo grande: en el prefill es casi la misma en todos los tamaños, porque es el GEMM de cuBLAS contra nuestro mosaico (E56). En el decode PyTorch también queda adelante en todos. No se citan diferencias entre eager y compilado menores que la variación entre procesos.

## E65. ¿Desde qué tamaño de corpus le gana la GPU a CPU-mt en el tokenizador?

- **Estado:** final (19 de diciembre; carga de 1 minuto de 0,69 a 0,99 al empezar cada corrida; 926 s, más una repetición de control).
- **Pregunta:** E28 y E29 compararon con el corpus entero (3,9 MB). ¿Desde qué tamaño la GPU optimizada, con copias, le gana al mejor CPU-mt?
- **Qué se cambió:** sólo el corpus: prefijos cortados en el último salto de línea antes de 0,25, 0,5, 1 y 2 MiB (261.970, 524.117, 1.048.489 y 2.097.095 bytes) y el corpus entero (3.940.820 bytes).
- **Cómo se midió:** `bench_tokenizer --runs 10 --warmup 3 --corpus <prefijo>` con `--device gpu --impl naive|optimized`, `--threads 1`, `4` y `6`, y `reference/bench_hf_tokenizer.py --runs 10 --warmup 3 --skip-noregex` (el entrenamiento de Hugging Face corre 3 veces); cada dispositivo y tamaño en su proceso, primero la GPU y después la CPU (P77). `results/ours/gpu_tokenizer/corpus_sweep.csv` y `results/ours/cpu_mt/tokenizer_corpus_sweep.csv`.
- **Resultado:** figura {{ref tokenizer_corpus}} y tabla {{ref tokenizer_corpus_table}}. Entrenar 768 fusiones: la GPU optimizada gana en todos los tamaños, de 3,9 veces con 0,26 MB (125,5 contra 489 ms) a 7,2 veces con el corpus entero (234,4 contra 1676 ms). Codificar: con 0,26 MB gana CPU-mt con 6 hilos (44,8 contra 60,0 ms; repetido, 44,1 contra 56,2), con 0,52 MB la GPU (82,5 contra 75,0; repetido, 86,9 contra 54,1), y con el corpus entero la GPU por 4,0 veces. La codificación en la GPU tarda de 54 a 95 ms en todos los tamaños.
- **Conclusión:** con 768 fusiones la GPU conviene para entrenar desde el corpus más chico medido y para codificar desde unos 0,5 MB; por debajo, codificar en la CPU es más rápido porque la GPU paga unos 50 ms fijos por las 768 pasadas (E30). El corpus entero codificado en la GPU dio 95,1 ms contra 80,8 ms en la sesión final: una diferencia entre sesiones.

## E66. Distribución de la latencia por petición del servidor

- **Estado:** final (19 de diciembre; carga de 1 minuto 0,74 al empezar; 4 s en la GPU y 17 s en la CPU).
- **Pregunta:** E36 y E60 dan el p50 y el p95 con 1, 4 y 16 clientes. ¿Cómo es la distribución entera y de qué partes está hecha?
- **Qué se cambió:** `bench_server --latencies PATH` escribe una fila por petición de cada corrida medida (sin las de calentamiento) con el total y sus partes de `Completion`; se valida como las demás opciones y lo prueba `tests/apps_error_paths.sh`, que falló antes del cambio («unknown option --latencies») y pasa después.
- **Cómo se midió:** `bench_server --runs 10 --warmup 3 --only concurrency --preliminary 0 --latencies ...` en la GPU y en la CPU con 8 hilos entre peticiones (`results/ours/server/latencies_{gpu,cpu_mt}.csv`, 480 filas cada uno). Control: el p50 y el p95 que imprime el programa se reproducen desde las filas en los seis casos (diferencia máxima 0,0001 ms) y en cada fila las cuatro partes suman el total.
- **Resultado:** figura {{ref server_latency}} y tabla {{ref latency_table}}. El p99 queda a menos de 1,7 veces la mediana en los seis casos; con 16 clientes, a 1,16 veces en la GPU (p50 38,2 ms, p99 44,4) y a 1,06 en la CPU (254,9 y 270,3 ms). Con 16 clientes en la GPU, cola y prefill suben a 1,8 y 7,6 ms de media. Frente a la sesión final, la GPU dio 13.150 contra 14.485 tokens/s con 16 clientes (−9 %) y la CPU un p50 de 254 contra 235 ms.
- **Conclusión:** el servidor no tiene colas largas, porque con el lote lleno todas las peticiones esperan lo mismo; la latencia la decide el decode y, con muchos clientes, la espera al lote.

## E67. ThreadSanitizer con la salida completa guardada

- **Estado:** final (19 de diciembre; carga 0,91 al empezar).
- **Pregunta:** E46 registró que `./run_all_tests.sh --tsan` pasaba sin carreras, pero no guardó la salida. ¿Sigue pasando con el código de la segunda sesión (incluida la opción `--latencies`)?
- **Qué se cambió:** nada; es una corrida de pruebas, no de tiempos. Por P79, `build/` y `build-tsan/` se compilaron antes con `-j 4`.
- **Cómo se midió:** `./run_all_tests.sh --tsan`, con la salida entera filtrada por `scripts/sanitize_paths.sh` en `results/tests/tsan.log` (y `environment.txt`).
- **Resultado:** código de salida 0 en 1001 s. La compilación de CPU pasa sus 12 pruebas y las 6 emuladas; bajo TSan, 13 programas con «0 failed» y ningún aviso: `test_bench_common` 12 pruebas, `test_bpe_tokenizer` 30, `test_bpe_tokenizer_mt` 17, `test_build_smoke` 2, `test_cpu_engine` 22, `test_cpu_ops` 27, `test_cpu_ops_mt` 6, `test_cuda_compat_smoke` 1, `test_sampling` 45, `test_server` 27, `test_server_gpu` 3, `test_thread_pool` 8 y `test_weights` 11 (211 pruebas); las `test_gpu_*` quedan fuera por omisión (D112).
- **Conclusión:** el código multihilo (pools, servidor, métricas) corre sin carreras bajo TSan, y ahora hay un registro que lo muestra (capítulo 4).
