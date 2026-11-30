# PSet #3 — Experimentación y selección del modelo: Ecobici CDMX

Modelo de **salidas de bicicletas por estación en los próximos 60 minutos**, base del
rebalanceo predictivo del PSet #1 (idea C): el flujo predicho, sumado al inventario en vivo del
GBFS, da el inventario proyectado que dispara alertas (≤10 % o ≥90 % de la capacidad).

```
OBT (Snowflake, PSet #2) → EDA → Features → Pipeline → Líneas base → Candidatos → Tuning → Selección → Model Registry
```

| | |
|---|---|
| Datos | `ECOBICI.OBT.OBT_ESTACION_VENTANA`: 682 estaciones × 426 días × 96 franjas (27,9 M filas), sep-2025 → oct-2026 |
| Target | `y_salidas_prox_60m` (regresión) |
| Validación | CV temporal (TimeSeriesSplit por día), 3 pliegues, 1 día de hueco; test = octubre 2026 |
| Métrica técnica | MAE |
| Métrica de negocio | Costo asimétrico 3:1 (subestimar cuesta el triple) + recall@10 de estados críticos con inventario GBFS |
| Tracking | MLflow 3.11, experimento `ecobici-rebalanceo` (116 corridas; 108 en `docs/corridas.csv`). v2: backend SQLite servido en Docker (puerto 5001) |
| Registro | `ecobici-modelo`, alias `champion` y `challenger` |

> **Versión 2, la entrega final:** el mismo código y los mismos notebooks que la v1
> (tag [`v1`](https://github.com/Dmt-155lbs/PSet3-Ecobici-MLflow/tree/v1), laptop, muestras del 4 % y 20 %
> de las filas), corridos con el **100 % del train** (25,8 M filas) en un servidor de la universidad.
> La regla se fijó antes de correr: la v2 se entrega salga mejor o peor en el test; la v1 queda solo
> como comparación. Resultado en test (oct-2026): champion LightGBM cuantil 0,75, costo 3:1 **2,419**
> (v1: 2,450), MAE 1,703; challenger MLP. Detalle en el memo y en [`scripts/v2/README.md`](scripts/v2/README.md).

Memo técnico: [`docs/PSet3_memo_parra_changotasig_aguiar_lopez_martinez.pdf`](docs/PSet3_memo_parra_changotasig_aguiar_lopez_martinez.pdf) ·
todas las corridas: [`docs/corridas.csv`](docs/corridas.csv)
(108 corridas completas: se quitan 6 interrumpidas por reinicios del servidor y 2 configuraciones
repetidas, con [`scripts/v2/depurar_corridas.py`](scripts/v2/depurar_corridas.py); el notebook 05 muestra el export completo de 116)

---

## 1. Requisitos

- Docker Desktop
- Python 3.12 y `pip install -r requirements.txt`
- Acceso a la cuenta de Snowflake donde corrió el pipeline del PSet #2
  ([repo del PSet #2](https://github.com/Dmt-155lbs/PSet2-Ecobici-Pipeline))
- Una API key de Gemini para la prueba de LLM por prompting (notebook 03)
- ~12 GB de RAM libres (la OBT completa ocupa ~4 GB en memoria)

## 2. Levantar MLflow

```bash
docker compose up -d --build
```

Abre http://localhost:5000. Son dos contenedores:

| Servicio | Papel |
|---|---|
| `mlflow-db` (Postgres 16) | **Backend store**: parámetros, métricas, tags y Model Registry |
| `mlflow` (MLflow 3.11.1) | Servidor de tracking; **artifact store** en la carpeta `./mlartifacts` (bind mount), servido por HTTP (`--serve-artifacts`) |

### Ver las corridas de la v2 (puerto 5001)

La v2 corrió en un servidor sin Docker, con MLflow como proceso y backend SQLite. Su base y sus
artefactos (~80 MB) se copian a la carpeta `v2_mlflow/` (ignorada por git; el archivo
`pset3_mlflow_v2.tgz` lo comparte el equipo) y se sirven con el mismo `docker-compose`:

```bash
mkdir -p v2_mlflow && tar xzf pset3_mlflow_v2.tgz -C v2_mlflow   # crea mlflow-db/, mlartifacts/, data/
docker compose up -d --build mlflow-v2
```

Abre http://localhost:5001: experimento `ecobici-rebalanceo` con las 116 corridas y `ecobici-modelo`
con `@champion` (versión 1) y `@challenger` (versión 2). Para reproducir desde ahí:
`MLFLOW_TRACKING_URI=http://localhost:5001`. Los enlaces `http://127.0.0.1:5000/...` que aparecen en las
salidas de los notebooks de la v2 son los del servidor donde corrieron: en la laptop, la misma corrida
se abre cambiando el puerto a 5001.

Si el puerto 5000 está ocupado: `PUERTO_MLFLOW=5001` en `.env` y
`MLFLOW_TRACKING_URI=http://localhost:5001`.

## 3. Conexión a Snowflake

```bash
cp .env.example .env
```

Completar `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, `SNOWFLAKE_PASSWORD` (y `GEMINI_API_KEY`).
`src/datos.py` lee el `.env` con `python-dotenv`. El `.env` está en `.gitignore`: **nunca** se sube.

La primera vez, `cargar_obt()` descarga la OBT (~2 min) y la guarda en `data/obt.parquet`
(también ignorado por git) para no reanudar el warehouse en cada *Run All*. Con
`cargar_obt(refrescar=True)` se vuelve a leer de Snowflake. Cada corrida registra el **hash**
del conjunto que usó, así que un cambio en la OBT se detecta.

### Datos GBFS capturados fuera de Kestra

El feed GBFS no tiene histórico publicado. Entre el 21-oct y el 22-nov se capturó cada 2 min por
dos vías: una VM de Oracle Cloud (24/7) y una tarea programada en una laptop. Se cargan a Bronze
con [`scripts/cargar_gbfs_historico.py`](scripts/cargar_gbfs_historico.py) y luego se reconstruye
la OBT con el pipeline del PSet #2 (`dbt build` + Spark):

```bash
docker run --rm --env-file ../pset_2/.env -v "<ruta>/datos_ecobici/raw:/datos/raw:ro" \
  -v "$PWD/scripts:/scripts:ro" pset2-ingesta:latest \
  python /scripts/cargar_gbfs_historico.py --raiz /datos/raw --fuente vm
```

## 4. Orden de ejecución de los notebooks

Desde `notebooks/`, cada uno con **Restart & Run All** (la salida guardada es la evidencia). El tamaño
de la corrida se controla con variables de entorno (`src/config.py`): sin ellas, los notebooks
reproducen la v1 en una laptop; con `scripts/v2/entorno.sh`, la v2.

**Por qué los notebooks 03 y 04 de la v2 dicen `[reanudado]`:** con 25,8 M de filas, los candidatos y
el tuning se lanzaron en paralelo como scripts (`scripts/v2_candidato.py`, `scripts/v2_tuning.py`)
que registran exactamente las mismas corridas. Al ejecutarse, el notebook busca cada corrida en
MLflow (mismo nombre, fase y hash de datos) y, si ya existe, la lee en vez de reentrenar; el tuning
se lee del estudio de Optuna guardado en SQLite. Las tablas y gráficos salen de esas corridas.

| # | Notebook | Qué hace | Tiempo aprox. |
|---|---|---|---|
| 1 | `01_eda.ipynb` | Tamaño, tipos, faltantes, distribución del target, atípicos (IQR y Z), Spearman, hallazgos | 5 min |
| 2 | `02_features.ipynb` | División train/test, CV, features derivadas con ablación, **pruebas de no-fuga**; construye la serie para Chronos | 10 min |
| 3 | `03_baseline_candidatos.ipynb` | 3 líneas base + 5 familias (Ridge, Random Forest, LightGBM, MLP, Chronos-Bolt) + curva de aprendizaje + LLM (`gemini-3.5-flash-lite`) | v1: 60 min · v2: ~8 h en paralelo |
| 4 | `04_tuning.ipynb` | Optuna sobre los 3 mejores, 30 corridas hijas cada uno (reanudable) | v1: 3 h · v2: 65 h (MLP) en paralelo |
| 5 | `05_seleccion.ipynb` | Ganador vs. segundo, test único, recall@k, registro `champion`/`challenger`, reproducción desde el registro, `docs/corridas.csv` | v1: 50 min · v2: ~5 h |

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb   # y así con cada uno
```

## 5. Estructura

```
pset_3/
├── docker-compose.yml          v1: MLflow + Postgres (puerto 5000) · v2: mlflow-v2 con SQLite (puerto 5001)
├── mlflow/Dockerfile           Servidor MLflow con driver de Postgres
├── .env.example
├── requirements.txt
├── notebooks/01..05_*.ipynb
├── src/
│   ├── datos.py                OBT -> DataFrame, hash, división, muestra, CV temporal
│   ├── pipeline.py             Features, Pipeline + ColumnTransformer, modelos, métricas
│   │                           (`python src/pipeline.py`: divide por fecha y ajusta la preparación con el train)
│   ├── tracking.py             Evaluación con CV y registro estándar en MLflow
│   └── fundacionales.py        Chronos-Bolt (zero-shot) y LLM por prompting
├── src/config.py               Tamaño de la corrida por variables de entorno (v1 / v2)
├── src/tuning.py               Espacios de búsqueda y estudio de Optuna reanudable
├── scripts/cargar_gbfs_historico.py
├── scripts/v2_*.py, scripts/v2/  Orquestación de la v2 en el servidor (ver su README)
└── docs/
    ├── corridas.csv            Export de mlflow.search_runs (solo corridas completas)
    ├── img/                    Gráficos del memo
    └── PSet3_memo_parra_changotasig_aguiar_lopez_martinez.pdf
```

## 6. Costos

Snowflake: recarga del pipeline del PSet #2 (14 meses, 21,9 M de viajes) y lectura de la OBT,
con el warehouse XSMALL y el monitor de recursos de 40 créditos. v1: el entrenamiento corre en local. v2: servidor de la
universidad, 64 hilos de CPU y una GPU (solo para Chronos), ~4 días de cómputo.
