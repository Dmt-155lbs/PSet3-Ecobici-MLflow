# %% [md]
# # 02 · Features, división de los datos y prueba de no-fuga
#
# La preparación vive en `src/pipeline.py`; aquí se **justifica** y se **verifica**.
# Momento de predicción: **al cierre de la franja t**. Objetivo: salidas en t+1 … t+4.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.datos import (cargar_obt, separar_train_test, muestra_desarrollo, cortes_temporales,
                       metadatos_dataset, TARGET)
from src import pipeline as P
from src.fundacionales import construir_series, RUTA_SERIES

IMG = Path.cwd().parent / "docs" / "img"
obt = cargar_obt()

# %% [md]
# ## 1. División única train / test

# %%
train, test = separar_train_test(obt)
for nombre, d in [("train", train), ("test (hold-out)", test)]:
    print(f"{nombre:16s} {len(d):>12,} filas | {d['fecha'].min().date()} .. {d['fecha'].max().date()}")
print("Dia purgado entre ambos (su objetivo mira al 1-oct):",
      sorted(set(pd.date_range('2026-09-28', '2026-10-01').date) - set(train.fecha.dt.date) - set(test.fecha.dt.date)))
assert train["fecha"].max() < test["fecha"].min()

# %% [md]
# ## 2. Datos de desarrollo y esquema de validación
#
# La fracción de filas de cada día del train que se usa para candidatos y tuning la fija
# `PSET_FRAC_DEV` (`src/config.py`). **v2 (esta corrida): 100 %**, las 25,8 M filas, en un servidor
# de la universidad. La v1 usó el 4 % de cada día porque 5 familias + 90 configuraciones de
# tuning sobre 25,8 M de filas no cabían en el tiempo de una laptop; al muestrear por día, todos
# los días, meses, feriados, estaciones y horas siguen representados, y como los rezagos ya
# vienen calculados en la OBT, cada fila es autosuficiente.
#
# **CV temporal (TimeSeriesSplit) sobre días, 3 pliegues, 1 día de hueco.** Los datos son una
# serie de tiempo: un split aleatorio pondría en train franjas *posteriores* a las de validación
# y, por los rezagos y el objetivo a 60 min, filtraría información del futuro. Se parte la lista
# de días (no de filas) para no cortar un día a la mitad.

# %%
dev = muestra_desarrollo(train)
cortes = cortes_temporales(dev["fecha"])
print(f"muestra de desarrollo: {len(dev):,} filas ({100*len(dev)/len(train):.1f}% del train) | "
      f"{dev['estacion_codigo'].nunique()} estaciones | {dev['fecha'].nunique()} dias")
filas = []
for i, (tr, va) in enumerate(cortes, 1):
    ftr, fva = dev["fecha"].iloc[tr], dev["fecha"].iloc[va]
    assert ftr.max() < fva.min()
    filas.append({"pliegue": i, "train": f"{ftr.min().date()} .. {ftr.max().date()}",
                  "validacion": f"{fva.min().date()} .. {fva.max().date()}",
                  "hueco_dias": (fva.min() - ftr.max()).days - 1,
                  "filas_train": len(tr), "filas_val": len(va)})
pd.DataFrame(filas)

# %%
metadatos_dataset(dev, "desarrollo")

# %% [md]
# ## 3. Features derivadas
#
# | Feature | Hallazgo de la EDA que la motiva | ¿Existe al predecir? | Codificación |
# |---|---|---|---|
# | `perfil_estacional` | #2: la estación y la hora explican la mayor parte de la demanda | Sí: es un promedio de **objetivos pasados** (solo del train de cada pliegue) para la estación, el día y la hora de la fila | Codificación por objetivo jerárquica y suavizada de `estacion_codigo` (682 categorías: one-hot daría 682 columnas dispersas) |
# | `franja_sin`, `franja_cos` | #3: ciclo diario bimodal; 23:45 y 00:00 son vecinas | Sí: dependen solo del reloj | Numérica continua (seno/coseno de la franja) |
# | `salidas_recientes_75m` | Spearman alto de las salidas recientes con el target | Sí: suma de la franja t (ya cerrada) y la hora previa | Numérica |
#
# Categóricas de baja cardinalidad (`periodo_del_dia`, `tamano`): one-hot dentro del
# `ColumnTransformer`, con `handle_unknown="ignore"`.

# %%
print("Features del modelo:", len(P.FEATURES))
for k, v in P.COLUMNAS_EXCLUIDAS.items():
    print(f"  EXCLUIDA  {k}\n            -> {v}")
pipe = P.crear_pipeline("lightgbm")
pipe

# %% [md]
# ### Evidencia de que aportan: ablación con LightGBM (CV temporal, mismos datos de desarrollo)

# %%
def pipeline_sin(quitar: list[str]) -> Pipeline:
    num = [c for c in P.NUMERICAS_BASE + P.NUMERICAS_DERIVADAS if c not in quitar]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler())]), num),
        ("bin", SimpleImputer(strategy="most_frequent"), P.BINARIAS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), P.CATEGORICAS),
    ])
    return Pipeline([("derivadas", P.FeaturesDerivadas()), ("perfil", P.PerfilEstacional()),
                     ("prep", prep), ("modelo", P.crear_estimador("lightgbm"))])

y_dev = dev[TARGET].to_numpy()
def mae_cv(p):
    r = []
    for tr, va in cortes:
        m = clone(p).fit(dev.iloc[tr], y_dev[tr])
        r.append(np.mean(np.abs(y_dev[va] - m.predict(dev.iloc[va]))))
    return np.mean(r), np.std(r, ddof=1)

variantes = {
    "todas": [],
    "sin perfil_estacional": ["perfil_estacional"],
    "sin franja_sin/cos": ["franja_sin", "franja_cos"],
    "sin salidas_recientes_75m": ["salidas_recientes_75m"],
    "sin ninguna derivada": P.NUMERICAS_DERIVADAS,
}
abl = []
for nombre, quitar in variantes.items():
    t0 = time.time(); media, std = mae_cv(pipeline_sin(quitar))
    abl.append({"variante": nombre, "cv_mae": media, "cv_mae_std": std, "seg": time.time() - t0})
abl = pd.DataFrame(abl).set_index("variante")
abl["delta_vs_todas"] = abl["cv_mae"] - abl.loc["todas", "cv_mae"]
abl.round(4)

# %% [md]
# Una feature aporta si quitarla **sube** el MAE de CV (delta > 0). Si el delta es menor que la
# desviación entre pliegues, el aporte no es concluyente y se reporta así.

# %% [md]
# ## 4. Prueba de no-fuga
#
# ### 4.1 Los rezagos miran al pasado y el objetivo al futuro
# Se reconstruyen desde la serie cruda de salidas (matriz estación × franja) y se comparan
# con las columnas de la OBT.

# %%
construir_series(obt)
z = np.load(RUTA_SERIES); S = z["series"]; pos = {e: i for i, e in enumerate(z["estaciones"])}
chk = obt.sample(20_000, random_state=1)
s = chk["estacion_codigo"].astype(str).map(pos).to_numpy()
t = ((chk["fecha"] - pd.Timestamp("2025-09-01")).dt.days * 96 + chk["franja_key"].astype(int)).to_numpy()
ok = (t >= 4) & (t + 4 < S.shape[1])
s, t, chk = s[ok], t[ok], chk[ok]
pasado = sum(S[s, t - k] for k in range(1, 5))
futuro = sum(S[s, t + k] for k in range(1, 5))
print("salidas_ultima_hora == suma(t-4..t-1):", np.allclose(chk["salidas_ultima_hora"], pasado))
print("y_salidas_prox_60m  == suma(t+1..t+4):", np.allclose(chk[TARGET].fillna(-1), np.where(chk[TARGET].isna(), -1, futuro)))
print("salidas_lag_15m     == serie(t-1):     ", np.allclose(chk["salidas_lag_15m"], S[s, t - 1]))

# %% [md]
# ### 4.2 El perfil estacional se ajusta solo con el train del pliegue
# Si se calculara con **todos** los datos antes de dividir (el error típico), la validación
# "vería" su propio objetivo. Se compara la línea base de perfil ajustada bien vs. con fuga:

# %%
filas = []
for i, (tr, va) in enumerate(cortes, 1):
    bien = P.PerfilEstacionalRegressor().fit(dev.iloc[tr], y_dev[tr])
    fuga = P.PerfilEstacionalRegressor().fit(dev, y_dev)  # incluye la validacion
    filas.append({"pliegue": i,
                  "mae_sin_fuga": np.mean(np.abs(y_dev[va] - bien.predict(dev.iloc[va]))),
                  "mae_con_fuga": np.mean(np.abs(y_dev[va] - fuga.predict(dev.iloc[va])))})
fugas = pd.DataFrame(filas); fugas["optimismo_%"] = 100 * (1 - fugas.mae_con_fuga / fugas.mae_sin_fuga)
fugas.round(4)

# %% [md]
# La versión con fuga reporta un MAE más bajo **sin ser mejor**: es el sesgo que el Pipeline
# evita. En `src/pipeline.py`, `PerfilEstacional` es un paso del Pipeline; `cross_validate`
# o nuestra CV lo reajustan en cada pliegue con el `y` de entrenamiento únicamente.
#
# ### 4.3 Columnas que no entran
# El inventario GBFS existe al cierre de t, pero solo en 6 días (1,4 % de las filas): como feature sería un
# faltante masivo no aleatorio (depende de la fecha). Se reserva para la métrica operativa.
