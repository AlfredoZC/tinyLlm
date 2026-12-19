# 9. Limitaciones y trabajo futuro

Este capítulo reúne lo que el registro del proyecto deja como no hecho, no resuelto o dudoso (las entradas «No resuelto», «Lo que no se hizo», «Pendiente» y «Qué falta» de cada decisión y experimento) y su sección «Pendientes de diseño». Cada punto dice qué falta, por qué importa y qué se haría.

## 9.1 Limitaciones de la medición

- **Una sola máquina, dos sesiones.** Todo se midió en una RTX 4050 Laptop bajo WSL2, no en la T4 del enunciado (D6): la sesión final con la máquina ociosa (D130) y una segunda sesión corta el 19 de diciembre (D134) para los modelos de escalado en la GPU, el tokenizador con corpus más chicos y la latencia por petición del servidor. La segunda corrió con la memoria del anfitrión casi agotada (P79) y salió igual o algo más lenta en los casos que se repitieron: el entrenamiento del tokenizador en la GPU igual (234,4 contra 232,9 ms), CPU-seq y CPU-mt del tokenizador un 6 % más lentos, el servidor sobre la GPU un 9 % más lento con 16 clientes y la codificación del corpus en la GPU un 18 % (95,1 contra 80,8 ms); por eso las cifras de las dos sesiones se comparan sólo dentro de cada serie. El código compila para sm_75, pero no se ejecutó en una T4. La GPU es la del escritorio de Windows (WDDM), así que comparte el dispositivo con la pantalla y, en la segunda sesión, su memoria con las aplicaciones abiertas (P78).
- **Nsight Systems en WSL2 no graba los kernels de la GPU** (P71). Las capturas de `nsys` tienen los rangos NVTX y las llamadas de la API de CUDA del lado del procesador, pero no un carril de GPU. El tiempo de GPU de PyTorch sale de `torch.profiler` y el de nuestro motor de la suma de las duraciones de `ncu` de un paso, dividida por el rango NVTX de ese paso medido en otra corrida (figura {{ref gpu_busy}}). Por eso el servidor con 16 clientes no tiene porcentaje de GPU ocupada, y el 84 % del motor con una solicitud combina dos herramientas. En Linux nativo o en Colab el mismo `scripts/profile_gpu.sh` debería grabar los kernels.
- **S1 y S2 en la GPU son una suma de medianas.** El marcador suma la mediana del paso de decode de `bench_gpu_engine` y la del kernel de top-p de `bench_sampling` (D131); no es una corrida de los dos juntos. La suma sobrestima un poco, porque el paso de decode de punta a punta ya incluye bajar los logits, que el muestreo sobre el dispositivo (D110) no necesita.
- **S7 no compara la misma forma de servir.** Nuestro servidor hace batching continuo con clientes en ciclo cerrado; `bench_torch.py` hace un lote estático de 16. Se igualó la carga (prompt de 8 tokens y 32 nuevos) y se midió también la original de `bench_torch.py`, pero no la forma de servir.
- **La tabla de kernels mezcla dos días.** Sus filas de la GPU son de la repetición del 18 de diciembre (P77) y las de CPU-seq, de la sesión final. La repetición también midió CPU-seq y dio una mediana 1,10 veces la de la sesión final, así que las razones entre GPU y CPU de esa tabla tienen un margen de ese orden: con la CPU-seq de la repetición, 3 de los 70 cruces contra CPU-seq (35 familias de casos, kernel y con copias) caerían en otro tamaño medido, todos casos cerca del empate (LayerNorm de 256 columnas, el linear 1024 → 4096 con copias y la convolución de 1024 con copias).
- **Algunas cifras se tomaron una sola vez.** Los tiempos por fase del tokenizador en la GPU (`phases_*.log`) son una corrida, con el arranque de CUDA incluido en el total; E5 y E39 usaron programas de una sola vez que no se repitieron con la máquina ociosa; E45 tampoco se repitió.
- **Ancho de banda de la CPU sin medir.** E3 interpreta el aplanamiento del decode del 1024 × 12 desde 6 hilos (30 GB/s) como el límite de memoria, pero el techo real de lectura de la máquina bajo WSL2 no se midió con un programa que sólo lea.
- **Tamaños elegidos por razonamiento, no por barrido.** La franja mínima de CPU-mt de 32.768 multiplicaciones-sumas (D28; 16.384 y 65.536 quedaron por probar), los bloques de 256 hilos del muestreo (D48) y los tamaños de bloque del motor (D50) se razonaron; sólo el despacho del linear (E16) y los parámetros de la tabla hash del tokenizador (E25) se midieron.
- **Variación entre semillas del entrenamiento.** E1 hizo una corrida por presupuesto; la diferencia entre 1000 y 1500 pasos (0,014 nats) no se comparó con la que produce otra semilla.
- **El reparto del error por capa** frente a PyTorch no se midió (D14).

## 9.2 Corrección

- **Racecheck incompleto en tamaño completo.** compute-sanitizer racecheck sobre `test_gpu_sampling` y `test_gpu_bpe` en Release y tamaño completo no terminó dentro del límite de 600 y 900 s (E61): no hay resultado para esos dos programas en ese tamaño. En el tamaño reducido de `run_all_tests.sh --sanitizer` sí pasaron, con 0 errores (E46).
- **Salida de la última corrida completa.** `./run_all_tests.sh --cuda --tsan --sanitizer` terminó con código 0 en 1253 s, pero se registraron sus totales por etapa, no la salida prueba por prueba (capítulo 4); la corrida se hizo con otras compilaciones al lado. La etapa de ThreadSanitizer se repitió sola el 19 de diciembre y su salida completa está en `results/tests/tsan.log` (E67); las etapas de CUDA y de compute-sanitizer en tamaño reducido siguen registradas sólo por sus totales.
- **Comparación directa de la GPU con PyTorch.** La GPU se compara con el motor de CPU y éste con PyTorch; la regla de casi empates de D53 no se aplica todavía contra `reference.json` (pendientes de diseño).
- **Diferencias aceptadas en el servidor con GPU.** `test_server_gpu` acepta una diferencia de token por casi empate pero no cuenta cuántas aceptó (D98).
- **NaN en los logits.** El muestreo de la GPU sanea las claves NaN desde P62; el de la CPU no tiene un comportamiento definido con una fila de NaN, sólo uno que no rompe nada (D24, P62). El motor no produce NaN, pero la entrada del muestreo de CPU no lo comprueba.

## 9.3 Motor de GPU

- **Producto con mosaicos de registros.** El mosaico de 16 × 16 calcula una salida por hebra y llega a 0,70 TFLOP/s, el 5,4 % del pico FP32 (E56); es la causa de perder S3 por 7 veces. El paso siguiente es un mosaico con 4 × 4 salidas por hebra, y después compararlo con cuBLAS.
- **Atención de decode con las claves partidas entre bloques** («flash decoding»). Con una sola solicitud el kernel fusionado lanza un bloque por cabeza, 16 bloques en 20 SM, con una ocupación del 8 % (E56); con contexto 2048 el paso de decode sube de 3,87 a 10,50 ms y el kernel apenas gana un 7 % sobre el ingenuo (E17, D54).
- **Atención de prefill con mosaicos de K y V compartidos entre consultas**, como `05_flash_attention.cu`: hoy cada bloque procesa una consulta y relee K y V desde la caché, y por eso `scaled_dot_product_attention` es 10 veces más rápida con N = 2048 (D54, S4).
- **Memoria del host fijada y flujos** para solapar las copias con los kernels (E20).
- **Caché en anillo de `w` posiciones** cuando hay ventana: ahorraría memoria a cambio de cambiar el índice de cada kernel (D15).
- **El prefill del servidor sigue pasando los logits por el host.** El decode muestrea sobre los logits del dispositivo (D110); el prefill, una vez por petición, todavía los baja y los vuelve a subir. El ahorro del camino nuevo en el decode no se midió aislado con la máquina ociosa (E45).
- **Efecto aislado de la fusión de epílogos.** E18 compara la versión ingenua completa con la optimizada; la ganancia de fusionar GELU y la suma residual no se separó (D51).

## 9.4 Muestreo en GPU

- Memoria compartida dinámica del tamaño exacto de la fila, que daría más bloques por SM con vocabularios chicos; hoy los arreglos tienen el tamaño máximo (D47). Requiere ampliar `cuda_compat.h`, que no tiene el tercer parámetro del lanzamiento.
- Vocabularios de más de 4096 tokens fuera del greedy: hoy son un error explícito; harían falta varios bloques por fila o un radix sort (D47).
- La ganancia de mandar la configuración de cada fila en una sola copia de 16 bytes no se midió aislada (E14).

## 9.5 Tokenizador

- **Costo fijo por ronda en la GPU.** Casi un tercio del entrenamiento en la GPU (72,6 de 232,9 ms, 31 %) es lanzar y esperar: dos lecturas del procesador por ronda. Dejar la regla y el largo en el dispositivo, o capturar la ronda en un grafo de CUDA, ganaría a lo sumo esos 72,6 ms (E30, D70).
- **El histograma privado no rindió lo esperado** (1,23 veces contra la hipótesis de 2, E25) y no se perfiló con `ncu` para saber si el límite son los atómicos en memoria compartida o la lectura de tokens.
- **Conteo incremental** (contar sólo los pares que cambiaron en la ronda anterior) y **sumar sólo las filas usadas** de la tabla (en la ronda k hay 256 + k ids): se descartaron porque cambiarían también la línea base secuencial (D70, E4).
- **Tamaño del catálogo.** El experimento de 512, 1024 y 2048 tokens (largo del corpus en tokens y pérdida del modelo) no se hizo; 1024 es un valor razonado, no demostrado óptimo (D4). Tampoco se midió la compresión en otro texto (bytes por token en *Don Quijote* y en inglés).

## 9.6 CPU-mt y servidor

- **El decode del modelo entrenado no escala con hilos** (1,67 a 2,55 ms con 1 a 16 hilos, E3): las regiones paralelas son tan cortas como su sincronización. Un trabajador por hilo que tome trabajo de un contador atómico (ejemplo 60) bajaría el costo por franja; no se probó para mantener la estructura del curso (D28).
- **El producto de matrices de la CPU no usa bloques de registros ni vectores.** PyTorch en la CPU hace el prefill de 2048 tokens 9 veces más rápido que nuestro CPU-mt (1915 contra 17.360 ms, E58); no se perfiló su implementación.
- **El prefill bloquea el decode.** El planificador hace los prefills de las peticiones nuevas y los pasos de decode en el mismo hilo, así que un prefill largo detiene a las peticiones activas; en la CPU con 8 hilos el prefill es el 14 % de la latencia (E38). Un prefill por trozos lo repartiría entre pasos.
- **Semilla por conexión.** Cada petición tiene su `Sampler`, pero si el cliente no da una semilla todas usan la 0 (pendientes de diseño).
- **`IntraOp` dentro del servidor** no se midió; sólo se comprobó que da los mismos tokens que `AcrossRequests` (D99).
- **Rangos NVTX del servidor.** El servidor abre `prefill` y `decode` a través del motor, pero no `tokenize` (se tokeniza en el hilo del cliente) ni `sample`; esos dos rangos sólo aparecen en `generate` (E57).

## 9.7 Entregables y reproducibilidad

- **El notebook de Colab no se ejecutó en Colab.** `notebooks/tinyllm_colab.ipynb` lo genera `scripts/make_colab.py` (D116): clona el repositorio, compila con y sin CUDA para sm_75, rearma corpus, tokenizador y modelo, corre las pruebas, las mediciones (también las de la segunda sesión, D135) y los perfiles de `nsys` y `ncu`, y copia `results/` a Drive. No se corrió en una T4; sus tiempos serán distintos de los de este informe (sm_75, 16 GB, CPU de 2 núcleos).
- **CPU-mt y Torch-CPU sólo en dos tamaños de modelo.** Los seis modelos de escalado tienen filas de CPU-seq, de nuestro motor en la GPU y de PyTorch en la GPU (E63, E64), pero CPU-mt y PyTorch en la CPU se midieron sólo con el modelo entrenado y el 1024 × 12: la comparación con la mejor CPU contra el tamaño del modelo tiene los dos extremos y no los intermedios (sección 6.6). Las filas de PyTorch de los modelos intermedios llevan las salvedades de P78 (el lote 16 de 768 × 12 y 1024 × 6 con la caché llenada al azar; el del 1024 × 12 no se pudo repetir) y de P79, y la segunda sesión corrió algo más lenta que la final (sección 9.1). Lo que sí está medido contra CPU-mt es el cruce por kernel (E62): la GPU de esa serie no se volvió a medir, y se comparó con una repetición de CPU-seq que salió 1,08 veces la de la sesión final (de 0,63 a 1,60 veces), así que las dos sesiones son comparables dentro de un 10 %.
- **Las corridas de PyTorch de la segunda sesión necesitaron dos ayudantes.** Los casos que no entraron en la memoria de la GPU en un solo proceso se midieron con `reference/s2_driver.py` y `reference/s2_fill_driver.py` (apéndice A), que llaman a las mismas funciones de `bench_torch.py`. `scripts/bench_torch_scale.sh` los llama (D135): mide cada caso en su proceso y usa la caché llenada al azar sólo si el lote 16 con prefill no entra en la memoria, así que en una GPU con más memoria las filas de 768 × 12 y 1024 × 6 saldrían con la caché real.
- **La demo.** El video de tres minutos (`demo/server_demo.mp4`) muestra `server_demo` en la GPU con cuatro clientes a la vez, las respuestas a medida que llegan y las métricas en vivo una vez por segundo.
