# %% [md]
# # 04 · Ajuste de hiperparámetros (top 3)
#
# **Herramienta: Optuna (TPE).** Con 30 configuraciones por modelo, una búsqueda en rejilla
# cubriría 2–3 valores por hiperparámetro; la aleatoria no aprende de las pruebas anteriores. TPE
# concentra las pruebas en la región prometedora y maneja espacios mixtos (enteros, log,
# categóricos) y condicionales. Semilla fija en el sampler: la búsqueda es reproducible.
#
# **Objetivo de la búsqueda: el costo asimétrico 3:1 de CV (métrica de negocio)**, con la misma
# CV temporal de 3 pliegues. El MAE se sigue registrando en cada corrida.
#
# *Cambio de métrica, justificado (sección 3 del enunciado):* en el notebook 03 se vio que la
# métrica técnica (MAE) premia predecir la **mediana**, mientras que el costo 3:1 se minimiza
# con el **cuantil 0,75** (para la pérdida lineal asimétrica, el óptimo es el cuantil
# w_fn / (w_fn + w_fp) = 3/4). Optimizar MAE y luego decidir por costo sería ajustar el modelo
# para un error que no es el más caro. Por eso el tuning optimiza el costo y el espacio de
# LightGBM incluye la pérdida cuantílica (α = 0,75).
#
# Cada configuración es una **corrida hija** (`nested`) dentro de una corrida padre por modelo.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import optuna

from src.datos import (cargar_obt, separar_train_test, muestra_desarrollo, cortes_temporales,
                       metadatos_dataset, TARGET, SEMILLA)
from src import pipeline as P
from src.config import N_CONFIGS, TUNING_SOLO_LEER, FRAC_DEV
from src.tracking import configurar, EXPERIMENTO
from src.tuning import espacio, defaults_candidatos, tunear

optuna.logging.set_verbosity(optuna.logging.WARNING)
IMG = Path.cwd().parent / "docs" / "img"
exp_id = configurar()
obt = cargar_obt()
train, _ = separar_train_test(obt); del obt
dev = muestra_desarrollo(train); del train
y = dev[TARGET].to_numpy(dtype="float64")
cortes = cortes_temporales(dev["fecha"])
meta = metadatos_dataset(dev, "desarrollo")
print(f"filas de desarrollo: {len(dev):,} (fraccion {FRAC_DEV}) | configuraciones por modelo: {N_CONFIGS}")
# %% [md]
# ## 1. Los 3 mejores candidatos (leídos de MLflow, no copiados a mano)

# %%
defaults = defaults_candidatos(exp_id, meta["datos_hash"])
top3 = defaults.index[:3].tolist()
print("Top 3:", top3)
defaults.loc[top3, ["metrics.cv_mae_media", "metrics.cv_mae_std", "metrics.cv_costo_asimetrico_media",
                    "metrics.cv_costo_asimetrico_std", "metrics.seg_entrenamiento"]]
# %% [md]
# ## 2. Espacios de búsqueda
#
# | Modelo | Hiperparámetro | Rango | Escala | Por qué |
# |---|---|---|---|---|
# | LightGBM | `learning_rate` | 0,01 – 0,3 | log | su efecto es multiplicativo |
# | | `n_estimators` | 100 – 1000 | log | se compensa con la tasa |
# | | `num_leaves` | 15 – 255 | log | complejidad de cada árbol |
# | | `min_child_samples` | 5 – 300 | log | regularización: hojas con pocos datos sobreajustan |
# | | `subsample`, `colsample_bytree` | 0,5 – 1 / 0,4 – 1 | lineal | bagging de filas y columnas |
# | | `reg_lambda` | 1e-3 – 10 | log | penalización L2 |
# | | `objective` | l2, l1, poisson, cuantil 0,75 | categórica | conteos → poisson; costo 3:1 → cuantil 0,75 |
# | Random Forest | `n_estimators` | 50 – 200 | lineal | más árboles = menos varianza, más tiempo |
# | | `max_depth` | 8 – 30 | lineal | el default (sin límite) memoriza |
# | | `min_samples_leaf` | 1 – 200 | log | regularización |
# | | `max_features` | 0,3 / 0,5 / 0,7 / 1,0 | categórica | decorrelación de árboles |
# | | `max_samples` | 0,1 – 0,5 | lineal | tamaño del bootstrap (y del tiempo) |
# | MLP | `hidden_layer_sizes` | 64 … 256-128 | categórica | capacidad |
# | | `alpha` | 1e-6 – 1e-1 | log | penalización L2 |
# | | `learning_rate_init` | 1e-4 – 1e-2 | log | |
# | | `batch_size` | 256 – 2048 | categórica | |
# | Ridge | `alpha` | 1e-4 – 1e4 | log | ocho órdenes de magnitud |
#
# En MLP se fija `early_stopping=True` para que 30 configuraciones quepan en el tiempo disponible.

# %%
import inspect
print(inspect.getsource(espacio))  # el espacio vive en src/tuning.py (lo comparte el script paralelo de la v2)
# %% [md]
# ## 3. Búsqueda: 30 corridas hijas por modelo
#
# **Reanudable:** cada estudio de Optuna se guarda en `data/optuna_<modelo>.db` (SQLite) y la corrida
# padre se reutiliza si ya existe. Si el notebook se cae, al volver a correrlo solo se evalúan las
# configuraciones que faltan; una configuración que falla queda como corrida hija `FAILED` (en la v2, ninguna; las 6 cortadas por reinicios del servidor quedaron `KILLED`) y no
# detiene la búsqueda.

# %%
# En la v2 los tres modelos se buscan en paralelo (scripts/v2_tuning.py, un proceso por modelo) y
# este notebook solo lee los estudios terminados (PSET_TUNING_SOLO_LEER=1). En la v1 busca aqui mismo.
resumen, historias = {}, {}
for familia in top3:
    resumen[familia], historias[familia] = tunear(familia, dev, y, cortes, meta, defaults,
                                                  n_configs=N_CONFIGS, solo_leer=TUNING_SOLO_LEER)
# %% [md]
# ## 4. Mejora respecto al modelo por defecto
# Regla del enunciado: si la mejora es menor que la desviación entre pliegues, **no es mejora**.

# %%
r = pd.DataFrame(resumen).T
r[["default_costo", "default_costo_std", "tuned_costo", "tuned_costo_std", "mejora_costo", "mejora_supera_std",
   "default_mae", "tuned_mae", "tuned_mae_std", "mejora_mae", "mejor_trial", "configs_completas",
   "configs_fallidas", "minutos"]]

# %%
for f, p in r["mejores_params"].items():
    print(f, p)

# %%
fig, axes = plt.subplots(1, len(historias), figsize=(5 * len(historias), 3.6), squeeze=False)
for ax, (f, h) in zip(axes[0], historias.items()):
    ax.scatter(h["trial"], h["costo"], s=18, label="configuracion")
    ax.plot(h["trial"], h["costo"].cummin(), color="k", label="mejor hasta ahora")
    ax.axhline(resumen[f]["default_costo"], color="r", ls="--", label="por defecto")
    ax.set_title(f"{f}: costo 3:1 de CV por configuracion"); ax.set_xlabel("configuracion"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(IMG / "tuning_historia.png", dpi=130)

# %%
if "lightgbm" in historias:
    h = historias["lightgbm"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    sns_ok = True
    for obj, g in h.groupby("objective"):
        axes[0].scatter(g["learning_rate"], g["costo"], label=obj, s=20)
    axes[0].set_xscale("log"); axes[0].set_xlabel("learning_rate (log)"); axes[0].set_ylabel("costo CV"); axes[0].legend(fontsize=7)
    axes[1].scatter(h["num_leaves"], h["costo"], s=20); axes[1].set_xscale("log"); axes[1].set_xlabel("num_leaves (log)")
    h.groupby("objective")["costo"].min().plot.bar(ax=axes[2]); axes[2].set_title("mejor costo por funcion de perdida")
    fig.tight_layout(); fig.savefig(IMG / "tuning_lightgbm.png", dpi=130)
