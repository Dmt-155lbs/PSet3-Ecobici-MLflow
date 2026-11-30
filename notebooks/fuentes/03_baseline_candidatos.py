# %% [md]
# # 03 · Líneas base y modelos candidatos
#
# Todos los modelos usan **la misma muestra, la misma CV temporal (3 pliegues por día, 1 día de
# hueco) y las mismas métricas**: MAE (técnica) y costo asimétrico 3:1 (negocio). Cada corrida
# queda en MLflow (`ecobici-rebalanceo`) con parámetros, semilla, datos (tabla, corte, hash),
# métricas de train y CV, tiempos, tags (fase, familia, commit) y el pipeline serializado.

# %%
import os, sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow

from src.datos import (cargar_obt, separar_train_test, muestra_desarrollo, cortes_temporales,
                       metadatos_dataset, TARGET, SEMILLA)
from src import pipeline as P
from src.tracking import configurar, registrar_corrida, commit_git, EXPERIMENTO
from src.config import FRAC_DEV, CHRONOS_FILAS, VERSION, LLM_FILAS
from src.fundacionales import cortes_chronos

IMG = Path.cwd().parent / "docs" / "img"
exp_id = configurar()
print("experimento:", EXPERIMENTO, "| id:", exp_id, "| commit:", commit_git())

obt = cargar_obt()
train, _ = separar_train_test(obt)
del obt
dev = muestra_desarrollo(train)
del train
y = dev[TARGET].to_numpy(dtype="float64")
cortes = cortes_temporales(dev["fecha"])
meta = metadatos_dataset(dev, "desarrollo")
print(f"version {VERSION} | filas de desarrollo: {len(dev):,} (fraccion por dia: {FRAC_DEV})")
meta

# %% [md]
# ## 1. Líneas base
# 1. **Ingenua:** `DummyRegressor(strategy="median")` — la mediana es la constante que minimiza
#    el MAE (predice 2 bicis en toda estación y hora).
# 2. **De negocio (PSet #1):** perfil estacional — promedio histórico de salidas de la estación
#    por día de la semana y hora (suavizado jerárquico), ajustado solo con el train del pliegue.
# 3. **De negocio ajustada al costo (v2):** el mismo perfil multiplicado por el factor que minimiza
#    el costo 3:1 en el train. Responde si un modelo gana "de verdad" o solo por predecir más alto.

# %%
resultados = {}
for nombre, familia, params in [("baseline_dummy_mediana", "dummy", {"strategy": "median"}),
                                ("baseline_perfil_estacional", "perfil_estacional", {"m": 10.0}),
                                ("baseline_perfil_costo", "perfil_costo", {"m": 10.0})]:
    pipe = P.crear_pipeline(familia, **params)
    run_id, res, _ = registrar_corrida(nombre, familia, pipe, dev, y, cortes, meta,
                                       fase="baseline", params=params)
    resultados[nombre] = {"run_id": run_id, "familia": familia, **res}
    print(f"{nombre:30s} CV MAE {res['cv_mae_media']:.4f} ± {res['cv_mae_std']:.4f} | "
          f"costo {res['cv_costo_asimetrico_media']:.4f}")

# %% [md]
# ## 2. Candidatos con hiperparámetros por defecto
# Única excepción a "por defecto": la semilla (`random_state=42`) y `n_jobs=-1` (no cambia el
# modelo, solo usa los hilos asignados con `PSET_HILOS`).

# %%
for familia in ["ridge", "lightgbm", "mlp", "random_forest"]:
    t0 = time.time()
    pipe = P.crear_pipeline(familia)
    run_id, res, _ = registrar_corrida(f"candidato_{familia}", familia, pipe, dev, y, cortes, meta,
                                       fase="candidato", params={"defaults": True})
    resultados[f"candidato_{familia}"] = {"run_id": run_id, "familia": familia, **res}
    print(f"{familia:14s} train MAE {res['train_mae']:.4f} | CV MAE {res['cv_mae_media']:.4f} ± "
          f"{res['cv_mae_std']:.4f} | brecha {res['brecha_mae']:+.4f} | costo "
          f"{res['cv_costo_asimetrico_media']:.4f} | fit {res['seg_entrenamiento']:.0f}s | total {time.time()-t0:.0f}s")

# %% [md]
# ### Estado del arte: Chronos-Bolt (zero-shot)
# Modelo fundacional de series de tiempo (Amazon, 2024), sin entrenamiento con nuestros datos.
# Lee las últimas 672 franjas (7 días) de salidas de la estación hasta t y pronostica t+1…t+4.
# Su inferencia es cara (~0,01 s por predicción en CPU), así que se evalúa sobre una muestra fija de
# filas por pliegue (`PSET_CHRONOS_FILAS`: 10 mil en la v1 en CPU, 200 mil en la v2 en GPU; mismos
# pliegues, filas al azar con semilla). Con n = 10 000 el error estándar del MAE ya es ~1 % del valor.

# %%
cortes_ch = cortes_chronos(cortes)
pipe = P.crear_pipeline("chronos_bolt")
t0 = time.time()
run_id, res, _ = registrar_corrida("candidato_chronos_bolt", "chronos_bolt", pipe, dev, y, cortes_ch,
                                   meta, fase="candidato", n_eval_train=CHRONOS_FILAS,
                                   params={"modelo_id": "amazon/chronos-bolt-small", "contexto": 672,
                                           "filas_por_pliegue": CHRONOS_FILAS},
                                   tags_extra={"evaluacion": f"{CHRONOS_FILAS} filas por pliegue"})
resultados["candidato_chronos_bolt"] = {"run_id": run_id, "familia": "chronos_bolt", **res}
print(f"chronos_bolt   CV MAE {res['cv_mae_media']:.4f} ± {res['cv_mae_std']:.4f} | {time.time()-t0:.0f}s")

# Comparacion justa: la linea base de perfil en EXACTAMENTE las mismas 10k filas por pliegue
mismo = []
for (tr, va), (_, va_s) in zip(cortes, cortes_ch):
    b = P.crear_pipeline("perfil_estacional").fit(dev.iloc[tr], y[tr])
    mismo.append(np.mean(np.abs(y[va_s] - b.predict(dev.iloc[va_s]))))
print(f"perfil estacional en las mismas filas: CV MAE {np.mean(mismo):.4f} ± {np.std(mismo, ddof=1):.4f}")

# %% [md]
# ## 3. Comparación

# %%
tabla = (pd.DataFrame(resultados).T
         [["familia", "train_mae", "cv_mae_media", "cv_mae_std", "brecha_mae",
           "cv_costo_asimetrico_media", "cv_costo_asimetrico_std", "cv_rmse_media",
           "seg_entrenamiento", "seg_inferencia_por_1000", "run_id"]])
for c in tabla.columns[1:-1]:
    tabla[c] = tabla[c].astype(float)
tabla = tabla.sort_values("cv_mae_media")
mejor_base = tabla.loc[[i for i in tabla.index if i.startswith("baseline_")], "cv_mae_media"].min()
tabla["supera_lineas_base"] = tabla["cv_mae_media"] < mejor_base
tabla.round(4)

# %%
t = tabla.copy()
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
x = np.arange(len(t))
axes[0].bar(x - 0.2, t["train_mae"], 0.4, label="train")
axes[0].bar(x + 0.2, t["cv_mae_media"], 0.4, yerr=t["cv_mae_std"], capsize=3, label="CV (media ± std)")
axes[0].set_xticks(x, [i.replace("candidato_", "").replace("baseline_", "base_") for i in t.index], rotation=45, ha="right")
axes[0].set_title("MAE: train vs CV"); axes[0].legend()
axes[1].bar(x, t["cv_costo_asimetrico_media"], yerr=t["cv_costo_asimetrico_std"], capsize=3, color="#c0504d")
axes[1].set_xticks(x, axes[0].get_xticklabels(), rotation=45, ha="right"); axes[1].set_title("Costo asimetrico 3:1 (CV)")
axes[2].bar(x, t["seg_entrenamiento"], color="#7f7f7f"); axes[2].set_yscale("log")
axes[2].set_xticks(x, axes[0].get_xticklabels(), rotation=45, ha="right"); axes[2].set_title("Segundos de entrenamiento (log)")
fig.tight_layout(); fig.savefig(IMG / "candidatos.png", dpi=130)

# %% [md]
# ## 3b. Curva de aprendizaje: ¿cuántos datos hacen falta?
# LightGBM por defecto con la misma CV y fracciones crecientes de las filas de cada día del train.
# Si el error deja de bajar, más datos no ayudan; si sigue bajando, justifican entrenar con todo.

# %%
from src.datos import cargar_obt as _cargar_obt, separar_train_test as _separar
train_c, _ = _separar(_cargar_obt())
curva = []
for frac in [float(x) for x in os.environ.get("PSET_CURVA", "0.01,0.04,0.2,0.5,1.0").split(",")]:
    if frac == FRAC_DEV:  # es la muestra de desarrollo: ya esta el candidato
        r = resultados["candidato_lightgbm"]
    else:
        m = muestra_desarrollo(train_c, frac=frac)
        ym = m[TARGET].to_numpy(dtype="float64")
        _, r, _ = registrar_corrida(f"curva_lightgbm_{frac}", "lightgbm", P.crear_pipeline("lightgbm"), m, ym,
                                    cortes_temporales(m["fecha"]), metadatos_dataset(m, f"curva_{frac}"),
                                    fase="curva_aprendizaje", params={"defaults": True, "fraccion": frac},
                                    log_modelo=False, ajustar_completo=False)
        del m, ym
    curva.append({"fraccion": frac, "cv_mae": r["cv_mae_media"], "cv_mae_std": r["cv_mae_std"],
                  "cv_costo": r["cv_costo_asimetrico_media"], "cv_costo_std": r["cv_costo_asimetrico_std"]})
del train_c
curva = pd.DataFrame(curva)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a, c, t in [(ax[0], "cv_mae", "MAE de CV"), (ax[1], "cv_costo", "Costo 3:1 de CV")]:
    a.errorbar(curva["fraccion"], curva[c], yerr=curva[c + "_std"], marker="o", capsize=3)
    a.set_xscale("log"); a.set_xlabel("fraccion de filas por dia del train (log)"); a.set_title(t)
fig.suptitle("Curva de aprendizaje de LightGBM (por defecto)"); fig.tight_layout()
fig.savefig(IMG / "curva_aprendizaje.png", dpi=130)
curva.round(4)

# %% [md]
# **Diagnóstico de sobreajuste:** la brecha `cv − train` grande indica memorización
# (típico del Random Forest con hojas de 1 muestra). Una brecha negativa significa que la
# validación es más fácil que el train (p. ej. un periodo de menor demanda), no subajuste.

# %% [md]
# ## 4. LLM por prompting (Gemini)
#
# El problema **sí** se puede plantear como prompt: se le da al LLM el contexto que tendría un
# operador (estación, día, hora, salidas recientes, mismo momento ayer y hace una semana, y el
# promedio histórico) y se le pide un número. Se evalúa en **60 filas** (`PSET_LLM_FILAS`) del pliegue 3 de
# validación, elegidas al azar entre 06:00 y 22:00 (sin mirar el target), y se compara con los
# demás modelos **en esas mismas filas**. Temperatura 0, respuesta JSON.

# %%
from src.fundacionales import predecir_llm
from sklearn.base import clone

MODELO_LLM = "gemini-3.5-flash-lite"  # 2.5-flash ya no se habilita a cuentas nuevas; 3.x-flash con 503 por demanda
tr3, va3 = cortes[-1]
candidatas = va3[(dev["hora"].iloc[va3] >= 6).to_numpy() & (dev["hora"].iloc[va3] <= 21).to_numpy()]
filas_llm = np.sort(np.random.default_rng(SEMILLA).choice(candidatas, LLM_FILAS, replace=False))
perfil3 = P.crear_pipeline("perfil_estacional").fit(dev.iloc[tr3], y[tr3])
lgbm3 = P.crear_pipeline("lightgbm").fit(dev.iloc[tr3], y[tr3])
X_llm = dev.iloc[filas_llm]
pred_perfil = perfil3.predict(X_llm)
t0 = time.time()
r_llm = predecir_llm(X_llm, pred_perfil, MODELO_LLM)
seg_llm = time.time() - t0
validas = r_llm["prediccion"].notna().to_numpy()
y_llm = y[filas_llm]
comp = pd.DataFrame({
    "modelo": ["llm_gemini", "perfil_estacional", "lightgbm_default", "dummy (mediana)"],
    "mae": [np.mean(np.abs(y_llm[validas] - r_llm["prediccion"].to_numpy()[validas])),
            np.mean(np.abs(y_llm[validas] - pred_perfil[validas])),
            np.mean(np.abs(y_llm[validas] - lgbm3.predict(X_llm)[validas])),
            np.mean(np.abs(y_llm[validas] - np.median(y[tr3])))],
})
print(f"respuestas validas: {validas.sum()}/{LLM_FILAS} | {seg_llm:.0f}s en total ({seg_llm/LLM_FILAS:.1f}s por prediccion)")
comp.round(3)

# %%
with mlflow.start_run(run_name="llm_gemini_prompting"):
    mlflow.set_tags({"fase": "llm", "familia": "llm_prompting", "modelo": MODELO_LLM,
                     "git_commit": commit_git(), "target": TARGET})
    mlflow.log_params({"semilla": SEMILLA, "modelo__llm": MODELO_LLM, "modelo__temperatura": 0,
                       "modelo__n_filas": LLM_FILAS, "modelo__pliegue": 3, **meta})
    mlflow.log_metrics({"llm_mae": float(comp.loc[0, "mae"]), "perfil_mae_mismas_filas": float(comp.loc[1, "mae"]),
                        "lightgbm_mae_mismas_filas": float(comp.loc[2, "mae"]),
                        "respuestas_validas": int(validas.sum()), "seg_por_prediccion": seg_llm / LLM_FILAS})
    salida = X_llm[["estacion_codigo", "fecha", "franja_key"]].assign(
        y_real=y_llm, llm=r_llm["prediccion"].to_numpy(), perfil=pred_perfil,
        respuesta=r_llm["respuesta"].to_numpy(), prompt=r_llm["prompt"].to_numpy())
    mlflow.log_table(salida.astype({"fecha": str, "estacion_codigo": str}), "llm_predicciones.json")
    mlflow.log_text(r_llm["prompt"].iloc[0], "ejemplo_prompt.txt")
salida.head(3)

# %% [md]
# ## 5. ¿Qué pasa a tuning?
# Se ajustan los **3 mejores por MAE de CV** entre los candidatos *ajustables*. Chronos-Bolt y el
# LLM son zero-shot (no tienen hiperparámetros de entrenamiento que buscar), así que quedan fuera
# del tuning aunque se reportan arriba.

# %%
ajustables = tabla[tabla["familia"].isin(["ridge", "lightgbm", "mlp", "random_forest"])]
top3 = ajustables.sort_values("cv_mae_media").head(3)["familia"].tolist()
print("Top 3 para tuning:", top3)
(Path.cwd().parent / "data" / "top3.txt").write_text(",".join(top3))
