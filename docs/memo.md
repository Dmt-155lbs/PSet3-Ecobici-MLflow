# PSet #3 — Experimentación y selección del modelo: Ecobici CDMX

<p class="sub">Parra · Changotasig · Aguiar · López · Martínez — Fundamentos de Ciencia de Datos, USFQ — 29 de noviembre de 2026 · Repositorio: <a href="https://github.com/Dmt-155lbs/PSet3-Ecobici-MLflow/tree/v2">github.com/Dmt-155lbs/PSet3-Ecobici-MLflow</a> (rama <code>v2</code>)</p>

**Problema.** Predecir las **salidas de bicicletas de cada estación en los próximos 60 minutos** (`y_salidas_prox_60m`, regresión) al cierre de cada franja de 15 min, para las 682 estaciones. Es la pieza central del rebalanceo predictivo del PSet #1: inventario proyectado = bicis en vivo (GBFS) + llegadas − salidas predichas; si cae bajo 10 % o sube sobre 90 % de la capacidad, la estación se marca para un camión. Datos: la OBT del PSet #2 (`ECOBICI.OBT.OBT_ESTACION_VENTANA`, 27,9 M filas, sep-2025 → oct-2026, 21,9 M viajes), reconstruida en una cuenta nueva de Snowflake con el mismo pipeline (dbt 70 PASS / 1 WARN, 4 validaciones de Spark OK).

**Versión.** Este documento reporta la **v2**: el mismo código y los mismos notebooks que una primera corrida en laptop (v1, tag `v1`, con muestras del 4 % y 20 % de las filas), ahora con el **100 % del train** en un servidor de la universidad. Antes de correrla se fijó que la v2 sería la entrega **saliera mejor o peor** en el test; la v1 aparece solo como comparación (sección 8).

## 1. EDA

| Hallazgo | Dato | Consecuencia |
|---|---|---|
| Target de conteo, sesgado | 35,8 % ceros; media 3,14, mediana 2, p99 20, máx. 295; asimetría 3,75 | MAE (robusto) como métrica técnica; Spearman en vez de Pearson |
| Atípicos reales, no errores | IQR: 4,0 % sobre 12,5; Z ≥ 3: 1,8 % (y ≥ 16,6), 78 % en Tarde/Mañana, en 571 estaciones | No se eliminan: son la demanda pico que el rebalanceo debe anticipar |
| Concentración | El 10 % de estaciones genera el 23,9 % de las salidas | La identidad de la estación importa (perfil por estación) |
| Señal temporal fuerte | Spearman con el target: salidas última hora 0,68, llegadas última hora 0,66; perfil histórico estación×día×hora 0,82 | El perfil estacional es una línea base exigente (MAE 1,53 vs 2,97 de predecir 0) |
| Censura | 42,8 % de franjas con la estación vacía en algún momento; 22,2 % en estado crítico estando en servicio | Las salidas observadas subestiman la demanda en estaciones vacías (limitación) |
| GBFS solo 6 días | La VM captura 95,7 % de los snapshots esperados (laptop 38,0 %; 94,5 % de coincidencia exacta en 4.586 pares ±60 s); con viajes publicados solo se cruzan 26–31 oct (1,4 % de la OBT) | Inventario fuera de las features; se usa solo para la métrica operativa |

![](img/eda_target.png){width=100%}

## 2. Features

25 entradas en un `ColumnTransformer` (14 numéricas, 5 binarias, 2 categóricas one-hot, 4 derivadas). Todas existen al cierre de la franja *t*: los rezagos de la OBT usan `rowsBetween(-k,-1)` y el target suma *t+1…t+4*. Derivadas y su aporte en una ablación con LightGBM sobre los 25,8 M de filas (CV MAE, completo = 1,4239 ± 0,016):

| Feature derivada | Por qué | Sin ella |
|---|---|---|
| `perfil_estacional` | media suavizada estación×día×hora (respaldo jerárquico), **ajustada dentro del Pipeline solo con el train del pliegue** | 1,5186 (+0,095) |
| `franja_sin`, `franja_cos` | la hora es circular (23:45 está junto a 00:00) | 1,4324 (+0,009) |
| `salidas_recientes_75m` | ventana de 75 min | 1,4233 (−0,001, **no aporta**; se reporta igual) |

Excluidas: inventario GBFS (solo 6 días), `y_*` (futuro) y columnas censuradas. **Prueba de no-fuga** (notebook 02): se recalculan desde la serie cruda de viajes `salidas_ultima_hora` = Σ(t−4…t−1), `salidas_lag_15m` = t−1 y el target = Σ(t+1…t+4), y coinciden con la OBT (las tres pruebas dan `True`); los pliegues no comparten días y dejan el hueco de 1 día. Calcular el perfil con todo el dataset hace la CV entre 3,7 % y 5,5 % más optimista por pliegue (en la v1, con 4 % de las filas, era 10–20 %): ese es el tamaño de la fuga que el Pipeline evita.

## 3. Preparación y validación

**Una sola división:** train 2025-09-01 → 2026-09-29 (25,8 M filas); el 30-sep se purga porque su target suma viajes del 1-oct; **test = octubre 2026** (2,03 M filas), el único mes con viajes e inventario GBFS a la vez, usado **una vez** en el notebook 05. **Datos de desarrollo:** el **100 %** del train (394 días, hash `7711a0bef7a1cc37`) para candidatos, tuning y modelo final. **CV:** `TimeSeriesSplit` sobre **días** (no filas, para no partir una franja entre train y validación), 3 pliegues con 1 día de hueco: validación dic–mar, mar–jun y jun–sep (6,4 M filas cada uno). Tres pliegues porque cubren estaciones del año distintas (la desviación entre pliegues mide estacionalidad) y porque cada pliegue extra suma ~22 h al tuning del MLP.

**Métricas.** Técnica: MAE. **De negocio: costo asimétrico 3:1** = media de 3·(y−ŷ)⁺ + 1·(ŷ−y)⁺. Una salida no anticipada es una estación que se vacía sin aviso (usuario sin bici); sobreestimar solo cuesta un viaje de camión de más. El peso 3:1 se fijó antes de ver resultados, con sensibilidad 2:1 y 5:1. Validación operativa: **recall@10**, la fracción de estados críticos de la hora siguiente que el modelo pone entre las 10 estaciones más urgentes de cada hora, en los días con GBFS, con IC 95 % por bootstrap de días. **Cambio de métrica justificado (sección 3 del enunciado):** el MAE premia la mediana, mientras que el costo 3:1 lo minimiza el **cuantil 0,75** (=3/(3+1)). Por eso el **tuning optimiza el costo de CV** y el MAE se sigue registrando.

**Por qué no una CV al azar.** No es una omisión: en este problema una partición aleatoria de filas no mide nada útil. Pondría en entrenamiento franjas *posteriores* a las de validación de la misma estación y del mismo día, y como los rezagos de una fila (salidas de la última hora) son parte del objetivo de otra (salidas de la próxima hora), el modelo vería las respuestas: el error saldría optimista y premiaría memorizar. En producción el modelo siempre predice el futuro, así que solo el esquema temporal responde la pregunta del negocio. La magnitud de ese tipo de fuga sí se mide: usar información de validación al construir el perfil hace la CV entre 3,7 % y 5,5 % más optimista (sección 2).

**¿Cuántos datos hacen falta? Curva de aprendizaje** (LightGBM por defecto, misma CV): con 1 % de las filas CV MAE 1,663; 4 % 1,491; 20 % 1,439; 50 % 1,427; 100 % 1,424 (costo 3,24 → 2,85 → 2,74 → 2,72 → 2,71). La ganancia se aplana desde el 20 %: pasar del 4 % (v1) al 100 % mejora el MAE en 4,5 %.

![](img/curva_aprendizaje.png){width=78%}

## 4. Diseño experimental (MLflow)

MLflow 3.11, experimento `ecobici-rebalanceo`, registro `ecobici-modelo`. Cada corrida registra hiperparámetros y semilla (42), datos (tabla, fecha de corte, filas, **hash** del conjunto), métricas (train, CV media ± std y por pliegue, segundos de entrenamiento e inferencia), tags (`fase`, `familia`, `git_commit`) y el pipeline con firma y ejemplo de entrada. **116 corridas** en el experimento; `docs/corridas.csv` exporta las **108 completas**: 3 líneas base, 5 candidatos, LLM, 4 de curva de aprendizaje, 3 búsquedas padre con 90 configuraciones hijas y 2 finales (se excluyen 6 configuraciones interrumpidas y 2 repetidas, ver abajo).

**Infraestructura.** El servidor compartido no permite Docker, así que la v2 corrió con MLflow como proceso (backend SQLite, artefactos servidos con `--serve-artifacts`) y 64 hilos repartidos entre procesos paralelos (`scripts/v2/run_all.sh`): candidatos y tuning se lanzaron como scripts que registran las **mismas** corridas que los notebooks; los notebooks 03 y 04 luego las **reanudan** desde MLflow y Optuna (por eso muestran `[reanudado]`). La base y los artefactos se copiaron a la laptop y se sirven con el `docker-compose` (servicio `mlflow-v2`, puerto 5001). **Excepciones documentadas:** (a) un Random Forest de hojas puras pesa decenas de GB (candidato ~123 GB, ajustado ~20 GB, estimados por nodos) y el proxy de artefactos sube a 0,8 MB/s (medido con 1 GB), así que esas corridas registran todo salvo el pickle (tag `modelo_serializado`, métrica `tamano_modelo_mb`); (b) dos reinicios del servidor cortaron el tuning: se reanudó desde el estudio en SQLite desplazando la semilla del TPE para no repetir configuraciones (el MLP repitió 2, que no se cuentan), y 6 configuraciones cortadas a la mitad quedaron como `KILLED`.

![](img/mlflow_comparacion.png){width=72%}
<p class="fig">Comparación de las 13 corridas principales en la interfaz de MLflow (servidor v2 en Docker).</p>

## 5. Resultados: líneas base y candidatos (CV de 3 pliegues, 25,8 M filas)

| Modelo | Familia | Train MAE | CV MAE (media ± std) | Brecha | Costo 3:1 CV | Entren. (s) |
|---|---|---|---|---|---|---|
| Dummy (mediana) | línea base | 2,823 | 2,775 ± 0,093 | −0,05 | 6,614 ± 0,321 | 0,3 |
| Perfil estacional (PSet #1) | línea base de negocio | 1,473 | 1,533 ± 0,021 | 0,06 | 2,893 ± 0,165 | 10 |
| Perfil ajustado al costo | línea base de negocio | 1,812 | 1,891 ± 0,083 | 0,08 | **2,637 ± 0,045** | 40 |
| Ridge | lineal regularizado | 1,452 | 1,495 ± 0,018 | 0,04 | 2,854 ± 0,136 | 174 |
| **LightGBM** | boosting | 1,377 | **1,424 ± 0,016** | 0,05 | 2,710 ± 0,139 | 119 |
| MLP | red neuronal | 1,390 | 1,433 ± 0,020 | 0,04 | 2,716 ± 0,121 | 11.826 |
| Random Forest | bagging | **0,549** | 1,439 ± 0,015 | **0,89** | 2,692 ± 0,134 | 1.536 |
| Chronos-Bolt small (zero-shot)\* | estado del arte | 1,617 | 1,591 ± 0,058 | −0,03 | 4,121 ± 0,154 | 0 |

\*Evaluado en 200 mil filas por pliegue en GPU (163 ms por cada 1.000 predicciones); el perfil en esas mismas filas da 1,530. **Perfil ajustado al costo:** el perfil multiplicado por el factor que minimiza el costo 3:1 en train (1,35 en el modelo final); se añadió para que los candidatos compitan con una línea base que ya sabe que quedarse corto cuesta el triple. **Lectura:** en MAE los 4 modelos entrenados superan a ambas líneas base; **en costo 3:1, ningún candidato por defecto supera al perfil ajustado al costo (2,637)** — hallazgo: entrenados con pérdida simétrica, predicen la mediana y se quedan cortos; solo el tuning sobre el costo lo corrige (sección 6). El RF memoriza (brecha 0,89, hojas de 1 muestra); con todo el train la brecha de los demás cae a 0,04–0,05 (0,16–0,19 en la v1). Chronos, sin entrenar con nuestros datos, queda cerca del perfil en MAE (1,591 frente a 1,530 en las mismas filas) pero muy lejos en costo, porque pronostica la mediana. **LLM por prompting** (`gemini-3.5-flash-lite`, temperatura 0, JSON; `gemini-2.5-flash` ya no se habilita a cuentas nuevas): con el contexto que tendría un operador, en 60 filas del pliegue 3 obtiene **MAE 2,23** frente a 2,05 del perfil y 1,92 de LightGBM en las mismas filas, a 5,2 s por predicción: no supera al perfil y no es viable para 682 estaciones cada 15 min.

![](img/candidatos.png){width=100%}

## 6. Tuning (Optuna TPE, 30 configuraciones por modelo, corridas hijas anidadas)

Top 3 por CV MAE: LightGBM, MLP y Random Forest. Se usa TPE porque con 30 pruebas una rejilla cubre 2–3 valores por hiperparámetro y la búsqueda aleatoria no aprende de las pruebas anteriores. Espacios en escala log donde el efecto es multiplicativo (tasa de aprendizaje, regularización, hojas); LightGBM incluye la función de pérdida (L2, L1, Poisson, cuantil 0,75). Las tres búsquedas corrieron en paralelo y son reanudables (estudio en SQLite).

| Modelo | Costo por defecto | Costo ajustado | Mejora | ¿> std entre pliegues? | MAE ajustado | Búsqueda |
|---|---|---|---|---|---|---|
| **LightGBM** | 2,710 ± 0,139 | **2,389 ± 0,049** | 0,321 | **Sí** | 1,757 | 4,7 h |
| Random Forest | 2,692 ± 0,134 | 2,651 ± 0,136 | 0,041 | No (no cuenta) | 1,412 | 6,1 h |
| MLP | 2,716 ± 0,121 | 2,680 ± 0,144 | 0,037 | No (no cuenta) | 1,407 | 65 h |

El mejor LightGBM usa la **pérdida cuantil 0,75** (lr 0,129; 969 árboles; 252 hojas; `min_child_samples` 222; `colsample` 0,66): sube el MAE (predice por encima de la mediana) y baja el costo un 12 %, justo lo que anticipa la teoría, y ahora sí supera al perfil ajustado al costo (2,637). En MLP y RF el tuning no mejora más que el ruido entre pliegues, y así se reporta.

**Efecto de la regularización** (de las 30 corridas del tuning del RF, sin reentrenar nada): la brecha train–CV sube con la profundidad (Spearman 0,65) y baja con el tamaño mínimo de hoja (−0,58).

| Random Forest | Brecha MAE (train–CV) | CV MAE |
|---|---|---|
| Por defecto: sin límite de profundidad, hojas de 1 muestra | 0,89 | 1,439 |
| Hojas ≤ 2 y profundidad ≥ 27 (8 configuraciones) | 0,28 (0,19–0,36) | 1,413 |
| Hojas ≥ 35 (4 configuraciones) | 0,07 (0,06–0,09) | 1,414 |
| Profundidad ≤ 12 (3 configuraciones) | 0,07 (0,06–0,07) | 1,438 |

Limitar la profundidad o exigir hojas más grandes casi elimina la memorización sin empeorar la CV; el ajustado (profundidad 28, 14 % de filas por árbol) queda en 0,17.

![](img/tuning_historia.png){width=100%}

## 7. Decisión

**Reglas fijadas antes del test:** ganador = menor costo 3:1 de CV entre los modelos ajustados, confirmado solo si no pierde recall@10 frente a la línea base de negocio; y **solo compiten modelos registrables** (≤ 400 MB): el RF ajustado (~20 GB, segundo en CV con 2,651) tardaría ~7 h en servirse por el proxy y no es operable, así que se reporta pero no va al registro. **Champion: LightGBM con pérdida cuantil 0,75** (CV 2,389 ± 0,049) frente al **challenger MLP** (2,680 ± 0,144): la diferencia de 0,291 **supera** la mayor desviación entre pliegues (0,144). Ambos se reentrenaron con el 100 % del train (25,8 M filas) y se evaluaron **una sola vez** en octubre de 2026 (2,03 M filas):

| Test (oct-2026) | MAE | Costo 3:1 | Costo 2:1 | Costo 5:1 | Bicis no anticipadas | recall@10 [IC 95 %] |
|---|---|---|---|---|---|---|
| **Champion LightGBM q0,75** | 1,703 | **2,419** | **2,061** | **3,136** | **727 mil** | 0,699 [0,644; 0,749] |
| Challenger MLP | **1,411** | 2,823 | 2,117 | 4,235 | 1,43 M | **0,716** [0,649; 0,774] |
| Perfil ajustado al costo | 1,896 | 2,716 | 2,306 | 3,536 | 832 mil | 0,708 [0,650; 0,764] |
| Perfil estacional (negocio) | 1,560 | 3,139 | 2,349 | 4,719 | 1,60 M | 0,711 [0,649; 0,770] |
| Dummy (mediana) | 2,877 | 6,906 | 4,892 | 10,935 | 4,09 M | — |
| Solo inventario / azar | — | — | — | — | — | 0,621 / 0,280 |

**Métrica de negocio:** frente a lo que se hace hoy (perfil histórico), el champion **reduce el costo 3:1 en 23 %** y **deja 55 % menos bicicletas sin anticipar** (727 mil frente a 1,60 M en el mes); frente al perfil ajustado al costo, 11 % menos costo y 13 % menos bicis sin anticipar. El orden se mantiene con pesos 2:1 y 5:1, así que la decisión no depende del 3:1 elegido. A cambio tiene peor MAE (1,70 frente a 1,56): sobreestima a propósito, lo que en operación se traduce en algún viaje de camión de más. **En recall@10** (242 mil filas operativas, 25 oct 22:00 → 31 oct, 27,9 % de estados críticos) **no se distingue de las líneas base** (0,699 frente a 0,708–0,716; los IC se traslapan casi por completo: empate estadístico), así que no pierde y **se confirma**; pero tampoco ordena mejor las estaciones críticas: su ventaja está en cuántas bicis faltan, no en cuáles estaciones priorizar. Todos superan a mirar solo el inventario (0,621) y al azar (0,280). **Costo y explicabilidad:** LightGBM entrena en 6,6 min con 25,8 M filas (MLP 2,3 h), predice 1.000 filas en 2,9 ms y pesa 25 MB. **¿Por qué predice lo que predice?** La importancia por permutación en test la dominan `estacion_codigo` y `hora` (que alimentan el perfil dentro del Pipeline), seguidas de `dia_semana`, la franja y el flujo de la última hora: el modelo aprende el patrón estación×hora y lo corrige con la demanda reciente, y la pérdida cuantil lo desplaza hacia arriba; es una lógica que un operador puede auditar. **Registro:** `ecobici-modelo` versión **1** = `@champion` (run `c9d52966980d491491e389ef3b7cf5fa`), versión **2** = `@challenger` (run `fab306393c3d4e82ae9f765463310915`). Al cargar `models:/ecobici-modelo@champion` en limpio se reproducen exactamente el MAE (1,702600) y el costo (2,419317) del test.

![](img/seleccion_test.png){width=100%}

## 8. Limitaciones

1. **Más datos ayudaron poco.** Contra la v1 (4 % / 20 % de las filas), el champion pasa en test de costo 2,450 a 2,419 (−1,3 %) y de MAE 1,715 a 1,703; el challenger de 2,859 a 2,823, y el recall@10 se mueve dentro del IC (0,713 → 0,699). La curva de aprendizaje (sección 3) muestra el porqué: el modelo está limitado por las features, no por la cantidad de filas. El costo fue de días de cómputo frente a horas.
2. **Inventario solo en 6 días** (26–31 oct): el recall@k tiene IC amplios; la métrica principal (costo) sí usa todo el mes de test.
3. **Censura de la demanda:** si la estación está vacía nadie puede sacar bici; el modelo aprende las salidas observadas, no la demanda real, y subestima justo donde más importa.
4. **Un solo mes de test** (octubre): no prueba la estabilidad en otras estaciones del año (la CV sí cubre dic–sep).
5. **Modelos que no se pudieron registrar:** el Random Forest (candidato y ajustado) por su tamaño; quedó fuera de la decisión por la regla de despliegue, aunque fue segundo en CV.
6. **Reanudaciones del tuning:** los dos reinicios del servidor obligaron a desplazar la semilla del TPE; la secuencia exacta de configuraciones no es la de una corrida sin cortes (el resultado se reproduce desde el estudio guardado en SQLite, no re-ejecutando la búsqueda).
7. Chronos y el LLM se evaluaron en submuestras (200 mil y 60 filas) por costo de inferencia; 67.755 filas con capacidad distinta del catálogo (WARN de dbt heredado del PSet #2).
