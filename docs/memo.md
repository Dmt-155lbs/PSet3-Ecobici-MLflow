# PSet #3 — Experimentación y selección del modelo: Ecobici CDMX

<p class="sub">Parra · Changotasig · Aguiar · López · Martínez — Fundamentos de Ciencia de Datos, USFQ — 22 de noviembre de 2026 · Repositorio: [github.com/Dmt-155lbs/PSet3-Ecobici-MLflow](https://github.com/Dmt-155lbs/PSet3-Ecobici-MLflow)</p>

**Problema.** Predecir las **salidas de bicicletas de cada estación en los próximos 60 minutos** (`y_salidas_prox_60m`, regresión) al cierre de cada franja de 15 min, para las 682 estaciones. Es la pieza central del rebalanceo predictivo del PSet #1: inventario proyectado = bicis en vivo (GBFS) + llegadas − salidas predichas; si cae bajo 10 % o sube sobre 90 % de la capacidad, la estación se marca para un camión. Datos: la OBT del PSet #2 (`ECOBICI.OBT.OBT_ESTACION_VENTANA`, 27,9 M filas, sep-2025 → oct-2026, 21,9 M viajes), reconstruida en una cuenta nueva de Snowflake con el mismo pipeline (dbt 70 PASS / 1 WARN, 4 validaciones de Spark OK).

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

25 entradas en un `ColumnTransformer` (14 numéricas, 5 binarias, 2 categóricas one-hot, 4 derivadas). Todas existen al cierre de la franja *t*: los rezagos de la OBT usan `rowsBetween(-k,-1)` y el target suma *t+1…t+4*. Derivadas y su aporte en una ablación con LightGBM (CV MAE, completo = 1,4908 ± 0,030):

| Feature derivada | Por qué | Sin ella |
|---|---|---|
| `perfil_estacional` | media suavizada estación×día×hora (respaldo jerárquico), **ajustada dentro del Pipeline solo con el train del pliegue** | 1,5274 (+0,037) |
| `franja_sin`, `franja_cos` | la hora es circular (23:45 está junto a 00:00) | 1,4993 (+0,009) |
| `salidas_recientes_75m` | ventana de 75 min | 1,4915 (+0,001, **no aporta**; se reporta igual) |

Excluidas: inventario GBFS (solo 6 días), `y_*` (futuro) y columnas censuradas. **Prueba de no-fuga** (notebook 02): se recalculan desde la serie cruda de viajes `salidas_ultima_hora` = Σ(t−4…t−1), `salidas_lag_15m` = t−1 y el target = Σ(t+1…t+4), y coinciden con la OBT (las tres pruebas dan `True`); los pliegues no comparten días y dejan el hueco de 1 día. Calcular el perfil con todo el dataset hace la CV entre 10 % y 20 % más optimista por pliegue: ese es el tamaño de la fuga que el Pipeline evita.

## 3. Preparación y validación

**Una sola división:** train 2025-09-01 → 2026-09-29 (25,8 M filas); el 30-sep se purga porque su target suma viajes del 1-oct; **test = octubre 2026** (2,03 M filas), el único mes con viajes e inventario GBFS a la vez, usado **una vez** en el notebook 05. **Muestra de desarrollo:** 4 % de las filas de cada día (1,03 M, 394 días) para candidatos y tuning; se muestrea por día porque los rezagos ya vienen calculados, así que cada fila es autosuficiente. **CV:** `TimeSeriesSplit` sobre **días** (no filas, para no partir una franja entre train y validación), 3 pliegues con 1 día de hueco: validación dic–mar, mar–jun y jun–sep. Tres pliegues porque los tres cubren estaciones del año distintas (la desviación entre pliegues mide estacionalidad) y porque 5 pliegues duplicarían el tiempo del tuning del MLP (133 min).

**Métricas.** Técnica: MAE. **De negocio: costo asimétrico 3:1** = media de 3·(y−ŷ)⁺ + 1·(ŷ−y)⁺. Una salida no anticipada es una estación que se vacía sin aviso (usuario sin bici); sobreestimar solo cuesta un viaje de camión de más. El peso 3:1 se fijó antes de ver resultados, con sensibilidad 2:1 y 5:1. Validación operativa: **recall@10**, la fracción de estados críticos de la hora siguiente que el modelo pone entre las 10 estaciones más urgentes de cada hora (un camión por estación), en los días con GBFS, con IC 95 % por bootstrap de días. **Cambio de métrica justificado (sección 3 del enunciado):** en los candidatos se vio que el MAE premia la mediana, mientras que el costo 3:1 lo minimiza el **cuantil 0,75** (=3/(3+1)). Por eso el **tuning optimiza el costo de CV** y el MAE se sigue registrando.

## 4. Diseño experimental (MLflow)

MLflow 3.11 en Docker: Postgres 16 como *backend store* y artifact store en `./mlartifacts`, servido por el servidor (`--serve-artifacts`); experimento `ecobici-rebalanceo`, registro `ecobici-modelo`. Cada corrida registra hiperparámetros y semilla (42), datos (tabla, fecha de corte, filas, **hash** del conjunto: `7f35423b8eb8f9bf` en desarrollo), métricas (train, CV media ± std, segundos de entrenamiento e inferencia), tags (`fase`, `familia`, `git_commit`) y el pipeline con firma y ejemplo de entrada. Hay **103 corridas** exportadas a `docs/corridas.csv`. Excepción documentada: el Random Forest por defecto pesa **4,3 GB** y el proxy de artefactos lo recibe a ~0,8 MB/s (prueba con 1 GB), así que su corrida registra todo salvo el pickle (tag `modelo_serializado`, métrica `tamano_modelo_mb`).

![](img/mlflow_comparacion.png){width=72%}
<p class="fig">Comparación de corridas en la interfaz de MLflow.</p>

<div class="pb"></div>

## 5. Resultados: líneas base y candidatos (CV de 3 pliegues, desarrollo)

| Modelo | Familia | Train MAE | CV MAE (media ± std) | Brecha | Costo 3:1 CV | Entren. (s) |
|---|---|---|---|---|---|---|
| Dummy (mediana) | línea base | 2,820 | 2,776 ± 0,090 | −0,04 | 6,621 ± 0,312 | 0,01 |
| Perfil estacional (PSet #1) | línea base de negocio | 1,437 | 1,677 ± 0,104 | 0,24 | 3,140 ± 0,208 | 0,4 |
| Ridge | lineal regularizado | 1,400 | 1,570 ± 0,051 | 0,17 | 2,989 ± 0,148 | 2,6 |
| **LightGBM** | boosting | 1,329 | **1,491 ± 0,030** | 0,16 | 2,850 ± 0,142 | 4,6 |
| Random Forest | bagging | **0,515** | 1,510 ± 0,032 | **0,99** | 2,849 ± 0,140 | 129 |
| MLP | red neuronal | 1,328 | 1,516 ± 0,031 | 0,19 | 2,890 ± 0,122 | 328 |
| Chronos-Bolt small (zero-shot)\* | estado del arte | 1,629 | 1,608 ± 0,021 | −0,02 | 4,167 ± 0,062 | 0 |

\*Evaluado en 10 mil filas por pliegue (inferencia de ~6 s por cada 1.000 predicciones); el perfil en esas mismas filas da 1,682. **Lectura:** los 4 modelos entrenados superan a ambas líneas base; el RF memoriza (brecha 0,99, hojas de 1 muestra); Chronos, sin entrenar con nuestros datos, supera al perfil en MAE pero no en costo, porque pronostica la mediana. **LLM por prompting** (`gemini-3.5-flash-lite`, temperatura 0, JSON; `gemini-2.5-flash` ya no se habilita a cuentas nuevas): con el contexto que tendría un operador, en 60 filas del pliegue 3 obtiene **MAE 1,90** frente a 1,95 del perfil y 1,85 de LightGBM en las mismas filas, a 7,3 s por predicción: compite con el perfil, pero no es viable para 682 estaciones cada 15 min. La **curva de aprendizaje** se ve en la brecha train–CV: casi nula en Chronos y el dummy (subajuste), ~0,16–0,19 en boosting y MLP y 0,99 en el RF.

![](img/candidatos.png){width=100%}

## 6. Tuning (Optuna TPE, 30 configuraciones por modelo, corridas hijas anidadas)

Top 3 por CV MAE: LightGBM, Random Forest y MLP. Se usa TPE porque con 30 pruebas una rejilla cubre 2–3 valores por hiperparámetro y la búsqueda aleatoria no aprende de las pruebas anteriores. Espacios en escala log donde el efecto es multiplicativo (tasa de aprendizaje, regularización, hojas); LightGBM incluye la función de pérdida (L2, L1, Poisson, cuantil 0,75). La búsqueda es reanudable (estudio en SQLite).

| Modelo | Costo por defecto | Costo ajustado | Mejora | ¿> std entre pliegues? | MAE ajustado | Búsqueda |
|---|---|---|---|---|---|---|
| **LightGBM** | 2,850 ± 0,142 | **2,509 ± 0,062** | 0,341 | **Sí** | 1,786 | 13 min |
| MLP | 2,890 ± 0,122 | 2,805 ± 0,132 | 0,084 | No (no cuenta) | 1,495 | 133 min |
| Random Forest | 2,849 ± 0,140 | 2,806 ± 0,138 | 0,044 | No (no cuenta) | 1,481 | 23 min |

El mejor LightGBM usa la **pérdida cuantil 0,75** (lr 0,041; 285 árboles; 200 hojas; `min_child_samples` 18; `colsample` 0,46): sube el MAE (predice por encima de la mediana) y baja el costo un 12 %, justo lo que anticipa la teoría. En MLP y RF el tuning no mejora más que el ruido entre pliegues, y así se reporta.

![](img/tuning_historia.png){width=100%}

## 7. Decisión

**Regla fijada antes del test:** ganador = menor costo 3:1 de CV entre los modelos ajustados, confirmado solo si no pierde recall@10 frente a la línea base de negocio. **Champion: LightGBM con pérdida cuantil 0,75** (CV 2,509 ± 0,062) frente al **challenger MLP** (2,805 ± 0,132): la diferencia de 0,296 **supera** la mayor desviación entre pliegues (0,132). (El MLP queda segundo frente al RF por 0,0001: es un empate práctico; el MLP además se puede registrar, mientras que el RF con hojas de 1 muestra no.) Ambos se reentrenaron con el 20 % de cada día del train (5,16 M filas, hash `477fa9c78491757d`) y se evaluaron **una sola vez** en octubre de 2026 (2,03 M filas):

| Test (oct-2026) | MAE | Costo 3:1 | Costo 2:1 | Costo 5:1 | Bicis no anticipadas | recall@10 [IC 95 %] |
|---|---|---|---|---|---|---|
| **Champion LightGBM q0,75** | 1,715 | **2,450** | **2,082** | **3,186** | **746 mil** | **0,713** [0,653; 0,764] |
| Challenger MLP | **1,431** | 2,859 | 2,145 | 4,287 | 1,45 M | 0,706 [0,644; 0,754] |
| Perfil estacional (negocio) | 1,570 | 3,154 | 2,362 | 4,738 | 1,61 M | 0,703 [0,649; 0,757] |
| Dummy (mediana) | 2,877 | 6,906 | 4,892 | 10,935 | 4,09 M | — |
| Solo inventario / azar | — | — | — | — | — | 0,621 / 0,280 |

**Métrica de negocio:** frente a lo que se hace hoy (perfil histórico), el champion **reduce el costo 3:1 en 22 %** y **deja 54 % menos bicicletas sin anticipar** (746 mil frente a 1,61 M en el mes), y el orden se mantiene con pesos 2:1 y 5:1, así que la decisión no depende del 3:1 elegido. A cambio tiene peor MAE (1,71 frente a 1,57): sobreestima a propósito, lo que en operación se traduce en algún viaje de camión de más. En recall@10 (242 mil filas operativas, 25 oct desde las 22:00 al 31 oct, 27,9 % de estados críticos) el champion **no pierde** frente al perfil (0,713 frente a 0,703; los IC se traslapan: empate estadístico) y ambos superan a mirar solo el inventario (0,621) y al azar (0,280): **se confirma**. **Costo y explicabilidad:** LightGBM entrena en 51 s con 5,16 M filas (MLP 1.537 s), predice 1.000 filas en 3,8 ms y su pickle pesa 9 MB. La importancia por permutación en test la dominan `hora` y `estacion_codigo` (que alimentan el perfil dentro del Pipeline), seguidas de `dia_semana` y del flujo de la última hora: el modelo aprende el patrón estación×hora y lo corrige con la demanda reciente, una lógica que un operador puede auditar. **Registro:** `ecobici-modelo` versión **1** = `@champion` (run `031e0b1938774f88b71fcd24d6ea6540`), versión **2** = `@challenger` (run `5cbf84f7843d413f93e01bac36127db2`). Al cargar `models:/ecobici-modelo@champion` en limpio se reproducen exactamente el MAE (1,714546) y el costo (2,450005) del test.

![](img/seleccion_test.png){width=100%}

## 8. Limitaciones

1. **Muestra del 4 %** para candidatos y tuning (y 20 % para el modelo final): con todo el train, el tuning del MLP pasaría de 2 h a más de un día. Puede subestimar un poco a los modelos que más ganan con datos.
2. **Inventario solo en 6 días** (26–31 oct): el recall@k tiene IC amplios; la métrica principal (costo) sí usa todo el mes de test.
3. **Censura de la demanda:** si la estación está vacía nadie puede sacar bici; el modelo aprende las salidas observadas, no la demanda real, y subestima justo donde más importa.
4. **Un solo mes de test** (octubre): no prueba la estabilidad en otras estaciones del año (la CV sí cubre dic–sep).
5. Chronos y el LLM se evaluaron en submuestras (10 mil y 60 filas) por costo de inferencia; el Random Forest por defecto no tiene pickle en MLflow (4,3 GB).
6. 67.755 filas con capacidad distinta del catálogo (WARN de dbt heredado del PSet #2); estaciones fuera de servicio sin marca explícita en el feed.
