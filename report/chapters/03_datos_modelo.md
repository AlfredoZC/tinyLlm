# 3. Los datos y el modelo

## 3.1 Corpus: la Biblia Reina-Valera 1909

El tokenizador y el modelo se entrenan con la Biblia completa en español, versión Reina-Valera 1909, de eBible.org (`spaRV1909_readaloud.zip`), y no con *Don Quijote* (D1). Se consideraron tres alternativas:

{{tab corpus_options | Corpus considerados (D1).}}

| Corpus | Tamaño | Licencia | Decisión |
|---|---|---|---|
| Reina-Valera 1909 (eBible.org) | 3,94 MB limpio | dominio público | elegido |
| *Don Quijote* (Project Gutenberg) | 2,1 MB | dominio público | descartado: la mitad de texto |
| Nuevo Testamento (Project Gutenberg) | 186 kB | dominio público | descartado: por debajo del mínimo de 1 MB del enunciado |
| Reina-Valera 1960 | — | con derechos de autor | descartado: no es público |

La razón de preferir más texto es el presupuesto fijo de entrenamiento: con pasos de 32 × 256 tokens, un corpus más largo se recorre menos veces y se memoriza menos (D1). La versión de 1960 es la más leída hoy, pero tiene derechos de autor vigentes, y el enunciado pide un texto público; la de 1909 lo es, y la edición de eBible ya viene sin números de versículo ni notas.

La limpieza (`scripts/get_corpus.sh`, D2) deja el nombre de cada libro una vez, como título antes de su primer capítulo; quita las líneas con el número de capítulo, la marca BOM, los retornos de carro y los espacios sobrantes, y separa los capítulos con una línea en blanco. Los números de capítulo no son texto del libro y el modelo gastaría capacidad en aprenderlos; los 66 títulos sí aportan estructura. El script verifica el SHA-256 del archivo descargado y se detiene si cambió, salvo que se fuerce con `ALLOW_CHECKSUM_MISMATCH=1` (P12).

{{tab corpus_stats | Cifras del corpus limpio, calculadas con `scripts/corpus_stats.py` (D2, D4). Una palabra es una racha máxima de letras en minúscula, tildes incluidas.}}

| Medida | Valor |
|---|---|
| Bytes / caracteres | 3.940.820 / 3.813.563 |
| Capítulos | 1189 |
| Palabras / palabras distintas | 704.374 / 28.113 |
| Palabras que aparecen una sola vez | 12.786 |
| Palabras que aparecen menos de 5 veces | 20.557 |
| Fracción del texto cubierta por las 1024 palabras más comunes | 81,9 % |
| Caracteres de 2 bytes en UTF-8 (á, é, ñ, ¿, ...) | 127.257 (sólo «á»: 47.946) |

## 3.2 Tokenizador

El tokenizador es BPE a nivel de byte: el catálogo empieza con los 256 valores posibles de un byte y el texto se lee como los bytes UTF-8 del archivo (D3). Así ningún prompt, en ningún idioma, trae un símbolo desconocido, y el tamaño inicial no depende del corpus. La consecuencia es que un token puede contener media letra: al decodificar se juntan primero todos los bytes y recién después se interpretan como UTF-8 (D3, D12). Los pares de bytes de las letras con tilde son tan frecuentes que BPE los fusiona en las primeras rondas.

El catálogo tiene 1024 tokens, es decir 768 fusiones (D4). Un token por palabra serían 28.113 tokens, la mayoría con muy pocos ejemplos (12.786 palabras aparecen una sola vez), y la tabla de embeddings tendría 28.113 × 256 = 7.196.928 números, más que el modelo entero. Con 1024 tokens la tabla son 262.144 números, y cada paso de decode calcula 1024 logits. BPE fusiona de mayor a menor frecuencia, así que cada fusión nueva ahorra menos tokens que la anterior mientras su costo (una fila de embeddings y un logit por paso) es constante; la palabra más común aparece 48.446 veces, la número 100 aparece 824, la número 1000 aparece 59 y la número 10.000 aparece 3. 1024 no está demostrado como óptimo: el barrido de 512, 1024 y 2048 queda pendiente (capítulo 9).

Las reglas del entrenamiento se eligieron para que las tres implementaciones (CPU-seq, CPU-mt y GPU) aprendan exactamente las mismas fusiones:

- **Conteo con solapamiento (D9).** En cada ronda se cuentan todas las posiciones de pares adyacentes en un arreglo plano de `vocab × vocab` contadores; en «a a a» el par (a, a) cuenta 2. El resultado no depende del orden en que se recorre el texto, que es lo que permite repartirlo entre hilos o bloques.
- **Desempate por el par menor (D10).** Gana el par de mayor conteo y, ante un empate, el de menor (izquierda, derecha). «El primero que aparece en el texto» daría resultados distintos según el orden en que una reducción paralela vea los pares.
- **Fusión de una pasada, sin solapamiento (D11).** De izquierda a derecha: «a a a» queda «[aa] a». Codificar un texto nuevo aplica las fusiones en el orden aprendido, cada una como una pasada completa con la misma función, así que codificar el texto de entrenamiento reproduce exactamente la secuencia final del entrenamiento.
- **Parada (D5).** El entrenamiento se detiene si el par más frecuente aparece una sola vez. Con la Biblia no se activa: la última fusión, el token 1023, aparece 422 veces (D12).

{{tab tokenizer_result | Resultado del tokenizador sobre el corpus (D12, build Release, WSL2).}}

| Medida | Valor |
|---|---|
| Tiempo de entrenamiento, 768 fusiones, CPU-seq | 3,1 s (3,09 a 3,18 s en tres corridas) |
| Tiempo de codificación del corpus, CPU-seq | 0,69 s |
| Tokens del corpus | 1.282.848 |
| Entrenamiento / validación | 1.154.564 / 128.284 (último 10 %) |
| Bytes por token | 3,0719 |
| Archivos | `merges.txt` (una fusión por línea), `vocab.txt`, `train.bin` y `val.bin` (`uint16` little-endian) |

Los `.bin` decodificados con `merges.txt` reproducen `corpus.txt` byte por byte (D12). Como comprobación externa, la biblioteca `tokenizers` de Hugging Face, cargada con nuestras 768 fusiones y sin su expresión regular de pre-tokenización, produce exactamente los mismos ids en los 1,28 millones de tokens del corpus (D78). La biblioteca aplica las fusiones por rango y la nuestra una pasada por fusión, así que en general podrían diferir en corridas como «aaaa»; en este corpus no lo hacen. Las versiones CPU-mt y GPU del tokenizador y su rendimiento se tratan en el capítulo 5 y en la bitácora (E4, E6, E25 a E30).

## 3.3 Arquitectura del modelo

El modelo es el transformer *decoder-only* de la sección 2 del enunciado, especificado por `reference/model.py`. Cada una de las l capas calcula, para la matriz X de N tokens:

```
h = X + CausalConv1d(LayerNorm1(X))     depthwise, ancho 4, un filtro por canal
h = h + Attention(LayerNorm2(h))        4 cabezas de 64, máscara causal, escala 1/sqrt(64),
                                        ventana deslizante opcional de w tokens
X = h + MLP(LayerNorm3(h))              256 -> 1024 -> 256, GELU exacta (con erf)
```

La entrada es el embedding del token más un embedding de posición aprendido; la salida, una LayerNorm final y el un-embedding con los pesos atados al embedding (logits = X · W<sub>emb</sub><sup>T</sup>). La LayerNorm usa ε = 10<sup>−5</sup> y la varianza poblacional (dividida por n).

{{tab model_config | Configuración inicial del enunciado, la que se entrenó.}}

| Vocabulario | d<sub>model</sub> | Capas | Cabezas | Dim. de cabeza | Contexto | Ancho conv. | Ventana | Parámetros |
|---|---|---|---|---|---|---|---|---|
| 1024 | 256 | 6 | 4 | 64 | 256 | 4 | desactivada | 5.077.504 (5,08 M) |

La tabla {{ref weights}} del capítulo 2 desglosa los parámetros por tensor.

## 3.4 Entrenamiento

El entrenamiento usa `reference/train.py` sin cambios, con los tokens de nuestro tokenizador, a través de `scripts/train_model.sh`, que después exporta los pesos y las salidas de referencia (`export/trained/`). La configuración, leída de `results/training/config_steps1500.json` y del código de `train.py`:

{{tab train_config | Configuración del entrenamiento final.}}

| Parámetro | Valor |
|---|---|
| Pasos | 1500 (el valor por defecto es 3000; ver E1) |
| Lote | 32 secuencias de 256 tokens, posiciones de inicio al azar |
| Optimizador | AdamW, β = (0,9; 0,95), decaimiento de pesos 0,1, recorte del gradiente a norma 1 |
| Tasa de aprendizaje | 10<sup>−3</sup>, calentamiento lineal de 100 pasos y caída coseno hasta 10<sup>−4</sup> en el último paso |
| Precisión | FP32 (sin `--amp`) |
| Semilla | 1337 |
| Evaluación | cada 250 pasos, 20 lotes fijos de `val.bin` |
| Duración | 136 s en la RTX 4050 Laptop |

El primer entrenamiento, con los 3000 pasos por defecto, memorizó el corpus: la pérdida de validación bajó hasta 3,68 en el paso 1000 y después subió hasta 4,75 en el paso 3000, mientras la de entrenamiento seguía bajando hasta 1,27 (P2). 3000 pasos de 32 × 256 tokens son 24,6 M de tokens vistos, unas 21 pasadas por 1,15 M de tokens de entrenamiento. El barrido E1 entrenó desde cero con 750, 1000, 1500, 2000 y 3000 pasos, cada uno con su propia caída coseno hasta el último paso, de modo que cada corrida es un entrenamiento completo y no un corte de la de 3000 (figura {{ref loss_sweep}}).

{{fig loss_sweep | Pérdida de validación de los cinco entrenamientos de E1 (`results/training/losses_steps*.csv`). Más oscuro, más pasos. Con 2000 y 3000 pasos la curva sube después del paso 1000: el modelo memoriza el corpus.}}

{{tab e1 | Resultado de E1: pérdida final de cada presupuesto (una corrida por valor).}}

| Pasos | Pasadas por el corpus | Pérdida de entrenamiento | Pérdida de validación | Tiempo |
|---|---|---|---|---|
| 750 | 5,3 | 3,288 | 3,820 | 67 s |
| 1000 | 7,1 | 2,955 | 3,669 | 92 s |
| **1500** | **10,6** | **2,470** | **3,655** | **136 s** |
| 2000 | 14,2 | 2,035 | 3,870 | 182 s |
| 3000 | 21,3 | 1,266 | 4,747 | 268 s |

Se eligieron 1500 pasos (D19): la menor pérdida de validación final. Entre 1000 y 1500 la diferencia es de 0,014 nats con una sola corrida por valor (no se midió la variación entre semillas), así que lo defendible es «entre 1000 y 1500 la diferencia es chica; desde 2000 el modelo memoriza». La brecha entre entrenamiento y validación (2,47 contra 3,65) dice que el límite es la cantidad de texto y no el tamaño del modelo. La figura {{ref loss_1500}} muestra el entrenamiento elegido; el primer punto de entrenamiento (5,66) es alto porque cada valor de entrenamiento es el promedio de los 250 pasos anteriores, que incluyen el arranque desde ln 1024 = 6,93.

{{fig loss_1500 | Pérdida de entrenamiento y de validación del modelo final (`results/training/losses_steps1500.csv`). La pérdida de entrenamiento es el promedio de los 250 pasos que terminan en cada punto; la de validación, la de 20 lotes fijos de `val.bin`.}}

Con los pesos de 1500 pasos se repitió la comparación del motor contra PyTorch (D14, capítulo 4): error máximo 1,5·10<sup>−5</sup> y 50 tokens greedy idénticos.

## 3.5 Muestras generadas

Las muestras siguientes las produce el motor de C++ en la CPU (`apps/generate`, una sola hebra) con los pesos de `export/trained/`. Se generaron con `report/collect.sh`, que compila en `build-rep/` y guarda la salida en `report/data/samples.txt`; cada bloque muestra el comando exacto. Una barra («/») marca un salto de línea del texto generado.

{{gen samples}}

Tres observaciones, que coinciden con las de E1 sobre las muestras de PyTorch (`results/training/samples_greedy.txt`):

1. **El estilo se aprendió; el sentido no.** El vocabulario, la ortografía de 1909 («fué», «á») y la puntuación son los del corpus, pero las frases no tienen coherencia más allá de unas pocas palabras, lo esperable de 5 M de parámetros y una pérdida de validación de 3,65 nats.
2. **Greedy entra en bucles.** «Pedro fué Pedro», «á mi señor», «los escribas, los escribas»: tomar siempre el token más probable vuelve a un ciclo de alta probabilidad. Con temperatura 0,8 y top-p 0,9, o top-k 40, el texto deja de repetirse a cambio de palabras inventadas («Egipcuo», «peleía»). Esto motivó implementar el muestreo completo (parte C).
3. **El tokenizador condiciona el prompt.** Con «Bienaventurados los» sin espacio final, PyTorch continúa «lostarán»: el tokenizador aprendió «los » con espacio como un token frecuente, y un prompt que termina en «los» se parte de una forma que el modelo vio poco (E1). Con el espacio final («Bienaventurados los ») el motor continúa «hombres».

## 3.6 Lo que dio forma a los datos y al modelo

Las decisiones de esta parte salieron de números del corpus (D1, D4) y de un experimento (E1). Quedaron sin hacer dos experimentos de la lista de ideas del registro: comparar catálogos de 512, 1024 y 2048 tokens (largo del corpus en tokens y pérdida del modelo) y medir la compresión del tokenizador en otro texto (bytes por token en *Don Quijote* y en inglés). Ambos figuran en el capítulo 9.
