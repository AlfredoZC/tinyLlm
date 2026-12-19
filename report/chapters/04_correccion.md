# 4. Corrección

La regla del proyecto es la del enunciado: primero la corrección. Cada número de velocidad de este informe corresponde a una implementación que reproduce los logits de PyTorch dentro de una tolerancia declarada, y cada kernel de GPU tiene una versión de CPU y una prueba que las compara. Este capítulo da las tolerancias, los errores medidos y el inventario de pruebas.

## 4.1 Tolerancias declaradas

{{tab tolerances | Tolerancias y por qué tienen ese valor.}}

| Qué se compara | Tolerancia | Medido (peor caso) | Decisión |
|---|---|---|---|
| Logits del último token, motor CPU contra PyTorch | error absoluto ≤ 10<sup>−3</sup> y relativo ≤ 10<sup>−3</sup>, con el relativo definido como \|motor − PyTorch\| / max(\|PyTorch\|, 1) | 1,5·10<sup>−5</sup> | D14 |
| Tokens greedy, motor contra PyTorch | idénticos (50 tokens o hasta llenar el contexto) | idénticos en los 30 prompts de los seis modelos | D14 |
| Cada kernel de GPU contra su función de CPU | \|gpu − cpu\| ≤ 10<sup>−4</sup> · max(1, \|cpu\|); índices y copias exactos | 7,6·10<sup>−6</sup> (linear) | D52 |
| Motor GPU contra motor CPU | la de D14 | 5,6·10<sup>−6</sup> | D52 |
| Greedy GPU contra CPU | idénticos, o la primera diferencia en un paso cuyos dos mejores logits de la CPU difieren menos de 10<sup>−3</sup> | 0 casi empates | D53 |
| Probabilidades del muestreo en GPU | 10<sup>−6</sup> absoluto | 1,3·10<sup>−7</sup> | D44 |
| Suma acumulada del muestreo en GPU | 10<sup>−5</sup> × total | 1,8·10<sup>−6</sup> | D44 |
| Tokenizador CPU-mt y GPU contra CPU-seq | fusiones, conteos y tokens idénticos (`==`) | idénticos | D31, D70 |

El valor de 10<sup>−3</sup> para los logits deja un margen de unas 60 veces sobre lo medido y, a la vez, es mucho menor que el efecto de cualquier error de lógica: cambiar la ventana en uno, quitar la escala 1/√d, usar la GELU aproximada con `tanh` o la varianza con n − 1 producen diferencias que superan 10<sup>−3</sup>, y los tests fallan cuando se introducen esos cambios a propósito (D13, D14). Una tolerancia de 10<sup>−5</sup>, justo encima de lo medido, se rompería con cualquier cambio en el orden de las sumas, como el de una reducción en paralelo en la GPU; 10<sup>−6</sup> es imposible en FP32 con 6 capas (D14). El piso de 1 en el error relativo evita que un logit cercano a 0 produzca un error relativo enorme con una diferencia absoluta mínima.

Las diferencias que sí existen vienen del orden de las sumas. PyTorch suma un producto punto en bloques vectorizados y por árbol; el motor de CPU suma de izquierda a derecha; la GPU, por warps. El épsilon de FP32 es 1,2·10<sup>−7</sup> y una suma de 256 o 1024 términos acumula unas pocas unidades de él. También difieren las implementaciones de `exp` y `erf`, y PyTorch calcula la atención con `scaled_dot_product_attention` en lugar de en tres pasadas (D14). No se midió cuánto aporta cada capa al error final.

## 4.2 Motor de CPU contra PyTorch

`tests/test_cpu_engine.cpp` lee las salidas de referencia que escribió `reference/export.py` (convertidas a texto con 9 cifras significativas, que reproducen exactamente un `float`, D17) y compara los logits de la última posición y los tokens greedy para cada prompt. La tabla {{ref error_summary}} resume los seis modelos; la tabla {{ref error_trained}} detalla el modelo entrenado. Las cifras provienen de la corrida de `report/collect.sh` (`report/data/cpu_engine_vs_pytorch.txt`), con `TINYLLM_REQUIRE_REFERENCES=1` para que una exportación faltante sea un fallo y no una prueba omitida (P11).

{{tab error_summary | Error del motor de CPU contra PyTorch por modelo exportado: máximo sobre los prompts del modelo. El número de tokens greedy comparados es 50 o lo que quede de contexto.}}

{{gen error_summary}}

{{tab error_trained | Modelo entrenado, por prompt. Con el prompt de 256 tokens el contexto está lleno y sólo se compara un token.}}

{{gen error_trained}}

Los modelos de prueba no son redundantes (D18). Con la inicialización de entrenamiento (desviación 0,02, `tiny_full`) los puntajes de atención son casi 0 y el softmax reparte pesos iguales: una máscara, una ventana o una escala equivocadas apenas cambian los logits, y el test pasaría con el código mal; por eso el error de `tiny_full` es del orden de 10<sup>−7</sup>. `tiny_peaky` usa pesos de desviación 0,3 para que el softmax quede marcado, `tiny_window` ejercita la ventana de 16 posiciones, y `tiny_odd` usa tamaños que no son potencias de dos (d<sub>model</sub> 48, 3 cabezas, ancho de convolución 3, ventana 5, vocabulario 100) para detectar errores de índices. `scale_1024x12_w128` cubre el modelo grande con ventana con prompts cortos, porque leer sus 617 MB de pesos desde el disco montado de WSL lleva unos 15 s (P11).

## 4.3 Motor de GPU contra el motor de CPU

Los kernels se prueban contra las funciones de `cpu_ops.h` y el motor de GPU contra `CpuEngine`, no directamente contra PyTorch (D52, D53). La tabla {{ref gpu_errors}} da los errores medidos en la RTX 4050.

{{tab gpu_errors | Error máximo medido de la GPU contra la CPU (D52), con la tolerancia de 10<sup>−4</sup> por elemento.}}

| Comparación | Error máximo |
|---|---|
| linear (el peor kernel) | 7,6·10<sup>−6</sup> |
| unembed | 3,4·10<sup>−6</sup> |
| LayerNorm | 7,8·10<sup>−7</sup> |
| atención | 4,2·10<sup>−7</sup> |
| convolución causal | 3,3·10<sup>−7</sup> |
| GELU y suma residual | 1,2·10<sup>−7</sup> |
| motor completo, pesos aleatorios, hasta 3 capas y 300 posiciones | 5,6·10<sup>−6</sup> |
| motor completo, modelo entrenado (6 capas) | 4,2·10<sup>−6</sup> |

Como el motor de CPU está a 1,5·10<sup>−5</sup> de PyTorch y el de GPU a 4,2·10<sup>−6</sup> del de CPU con el modelo entrenado, la desigualdad triangular acota la distancia entre la GPU y PyTorch en 1,9·10<sup>−5</sup>, dentro de la tolerancia de D14. La comparación directa de la GPU contra `reference.json` no se hizo (capítulo 9).

Para los tokens greedy la regla es la de D53. En cada paso, con forzado del maestro, el argmax de la GPU debe ser el de la CPU o la diferencia entre los dos mejores logits de la CPU debe ser menor que 10<sup>−3</sup>; en la corrida libre de 50 tokens, la primera diferencia, si la hay, debe ocurrir en un paso así. Resultado: 0 casi empates en todos los casos medidos (dos configuraciones chicas, dos medianas con contexto 300 con y sin ventana, y cuatro prompts del modelo entrenado), en las versiones ingenua y optimizada.

Los tests detectan errores reales. Siete mutaciones introducidas a propósito (desplazar la ventana en uno, quitar el reescalado del softmax en línea, usar la fila equivocada de W en el mosaico, no desplazar la historia de la convolución, cambiar la GELU, la varianza con n − 1 y no sumar al flujo residual) hacen fallar entre 1 y 11 pruebas cada una (D52). Esa lista existe porque la primera vez una mutación sobrevivió: el reescalado del softmax en línea sólo actúa cuando hay más de un trozo de 256 claves, y los modelos de prueba no pasaban de 180 posiciones (P33).

## 4.4 Muestreo

El muestreo en la GPU recibe el mismo número aleatorio `u` que la CPU (D43), así que puede compararse token contra token. Con los mismos logits, parámetros y `u`, la GPU elige el token de la CPU salvo cuando una suma en otro orden mueve un valor acumulado al otro lado de `u × total` o del umbral `top_p`. E10 midió cuántas veces pasa sobre 200.000 filas aleatorias por vocabulario (temperaturas de 0 a 1,5, top-k de 0 a 5000, top-p de 0,05 a 1): ninguna diferencia con vocabularios de 2, 10 y 100; 4 con 1024 (2·10<sup>−5</sup> por fila) y 27 a 28 con 4096; todas explicadas por la tolerancia de D44 y ninguna sin explicar. Los casos donde las sumas son exactas (logits iguales, probabilidades potencias de dos, `u` justo en un límite) deben coincidir siempre, y coinciden (D43).

Contra PyTorch, el muestreo no puede compararse token a token porque `torch.multinomial` usa otro generador; `top_p_09_matches_the_torch_sampler_of_the_benchmark` comprueba por frecuencias que, con probabilidades {0,5; 0,3; 0,15; 0,05} y p = 0,9, sobreviven los tres primeros tokens en proporción 0,5 : 0,3 : 0,15, que es lo que hace `sample_top_p` de `bench_torch.py` antes de `torch.multinomial` (D21, D23).

## 4.5 Tokenizador

Las tres implementaciones aprenden exactamente las mismas fusiones. CPU-mt da las mismas fusiones, conteos y tokens que CPU-seq con cualquier número de hilos, comprobado con `==` sobre todas las secuencias binarias de hasta 10 tokens, las ternarias de hasta 6, textos con corridas de hasta 70.000 tokens y el corpus real (D31). La GPU, en sus dos versiones, aprende con 256, 512 y 768 fusiones sobre el corpus entero exactamente lo mismo que `trainBpe`, y `train_tokenizer --device gpu` escribe `merges.txt`, `train.bin` y `val.bin` idénticos byte a byte a los de la CPU (D70). Hugging Face `tokenizers` con nuestras fusiones da los mismos ids (D78).

## 4.6 Servidor

La propiedad que se prueba es que el texto de una petición no depende de con quién comparte el lote (D98): sus tokens son los del bucle de `apps/generate.cpp` con la misma semilla, cualquiera que sea el tamaño del lote, el orden de llegada o el número de hilos. Se comprueba con greedy en lotes de 1, 3 y 8, con muestreo (temperatura, top-k, top-p) en lotes de 1 y 4, con 16 clientes × 5 peticiones mezclando ambos, y con los dos modos del backend de CPU. Con la GPU el resultado no es idéntico bit a bit al de la CPU, y `test_server_gpu` acepta una diferencia de token sólo si los dos logits de la referencia difieren menos de 10<sup>−3</sup>; la prueba pasa, pero no registra cuántas diferencias aceptó (D98).

Las mutaciones del servidor también se probaron a mano: con el muestreo por defecto en lugar del de la petición fallan varias pruebas; con el límite de contexto desfasado en uno fallan 2; si no se libera el slot tras un fallo de decode la suite se cuelga y la corta el límite de tiempo. Una mutación sobrevivió: quitar `releaseAll()` del camino de cancelación, porque `schedulerMain` repite esa liberación al salir; es una redundancia deliberada y no cuenta como prueba de ese renglón (D95).

## 4.7 Inventario de pruebas

Cada archivo `tests/test_*.cpp` o `tests/test_*.cu` es un programa de CTest. La columna «Pruebas» cuenta las macros `TEST(` de cada archivo y la calcula `build.py` al armar el informe, así que se mantiene al día con el código.

{{tab test_inventory | Programas de prueba, número de pruebas y qué demuestra cada uno.}}

{{gen test_inventory}}

`run_all_tests.sh` compila y ejecuta todo sin CUDA (las pruebas de GPU corren emuladas y en tamaño reducido); `--cuda` las repite en la GPU en tamaño completo, `--tsan` ejecuta cada programa bajo ThreadSanitizer envuelto en `setarch x86_64 -R` (sin eso TSan muere al arrancar en WSL2, P16), y `--sanitizer` pasa las pruebas de GPU por `compute-sanitizer` con memcheck, racecheck, initcheck y synccheck.

## 4.8 Herramientas de verificación y estado

{{tab tools | Herramientas obligatorias de la sección 6.6 aplicadas a la corrección.}}

| Herramienta | Sobre qué | Resultado registrado |
|---|---|---|
| ThreadSanitizer, durante el desarrollo | pool de hilos, operaciones CPU-mt, motor y tokenizador CPU-mt | «no data race reported»; `test_cpu_engine` (20 pruebas) y `test_bpe_tokenizer_mt` (17) sin avisos; `test_thread_pool` y `test_cpu_ops_mt` repetidos 5 veces (D37) |
| ThreadSanitizer, `run_all_tests.sh --tsan` | 13 programas de prueba, `test_server` y `test_server_gpu` incluidos | sin carreras (E46); repetido el 19 de diciembre con la salida completa guardada en `results/tests/tsan.log` (E67): 13 programas, 211 pruebas, 0 fallidas, ningún aviso de ThreadSanitizer, código de salida 0 en 1001 s; las pruebas `test_gpu_*` emuladas quedan fuera porque bajo TSan tardan horas (D112) |
| compute-sanitizer, `run_all_tests.sh --sanitizer` | memcheck con fugas, racecheck, initcheck y synccheck sobre 6 programas, en tamaño reducido | 24 corridas, 0 errores (E46); antes, una copia desde memoria sin inicializar que corrigió P32 |
| compute-sanitizer en tamaño completo (Release) | memcheck y racecheck sobre `test_gpu_ops`, `test_gpu_sampling`, `test_gpu_engine` y `test_gpu_bpe` | memcheck: 0 errores en los cuatro, salvo los 2 `cudaErrorMemoryAllocation` que una prueba de `test_gpu_engine` provoca a propósito (P30); racecheck: 0 riesgos en `test_gpu_ops` y `test_gpu_engine`; en `test_gpu_sampling` y `test_gpu_bpe` no terminó dentro de 600 y 900 s y no dio resultado (E61) |
| compute-sanitizer racecheck | conteo de pares con tabla hash en memoria compartida | 0 peligros (D74) |
| Mutaciones a mano | desempate, fusión paralela, kernels, servidor | detectadas, salvo la redundancia de D95 (D10, D34, D52, D72, D73, D98) |

La última corrida completa de la suite fue `./run_all_tests.sh --cuda --tsan --sanitizer`: terminó con código de salida 0 en 1253 s (20 min 53 s, compilaciones incluidas), con otras líneas de trabajo compilando al lado, así que los tiempos son cotas superiores (E46). En ella, la compilación con CUDA pasó sus 18 programas de CTest a tamaño completo (12 de CPU y 6 con la etiqueta `gpu`, `apps_error_paths` incluido), sin fallos; ThreadSanitizer no informó carreras en los 13 programas que corre; y las 24 corridas de compute-sanitizer dieron 0 errores. La corrida por omisión, sin CUDA, tarda unos 4 minutos de pruebas más la compilación: 22 s para las 12 pruebas de CPU en paralelo y unos 220 s para las 6 de GPU emuladas, de a una (D112). La salida completa de la última corrida de compute-sanitizer en tamaño completo está en `results/profiles/compute_sanitizer.log`.

La etapa de ThreadSanitizer se volvió a correr sola el 19 de diciembre, con el código de la segunda sesión (incluida la opción `--latencies` de `bench_server`), y esta vez la salida entera quedó guardada: `results/tests/tsan.log` muestra, programa por programa, las 211 pruebas de los 13 programas con «0 failed», ninguna línea `WARNING: ThreadSanitizer` y el código de salida 0 al cabo de 1001 s, que incluyen también las 18 pruebas de la compilación de CPU (12 de CPU y 6 de GPU emuladas), todas aprobadas (E67).

Dos huecos quedan abiertos y se repiten en el capítulo 9. El racecheck de compute-sanitizer en tamaño completo no terminó para `test_gpu_sampling` ni para `test_gpu_bpe`; esos dos programas sí pasaron racecheck en el tamaño reducido de `--sanitizer`. Y el 17 de diciembre a las 03:00, con el motor de GPU todavía en edición, `test_gpu_engine` dio 10 fallos de 15 (D100); la corrida completa posterior pasó, pero lo que se registró de ella son los totales por etapa (E46), no la salida prueba por prueba; sólo la etapa de ThreadSanitizer tiene hoy su salida completa (E67).
