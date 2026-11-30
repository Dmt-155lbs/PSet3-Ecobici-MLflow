# %% [md]
# # 05 · Selección del ganador, prueba única y Model Registry
#
# **Regla de decisión (fijada antes de mirar el test):**
# 1. Ganador = el menor **costo asimétrico 3:1 de CV** entre los modelos ajustados.
# 2. Se compara con el segundo: ¿la diferencia supera la desviación entre pliegues?
# 3. Ambos se evalúan **una sola vez** en el test (octubre 2026).
# 4. El ganador se confirma solo si **no pierde en recall@k** frente a la línea base de negocio
#    en los días con inventario GBFS (26–31 oct).

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient

from src.datos import (cargar_obt, separar_train_test, muestra_desarrollo, metadatos_dataset,
                       TARGET, SEMILLA, RAIZ)
from src import pipeline as P
from src.config import FRAC_FINAL, VERSION
from src.tracking import configurar, commit_git, _log_modelo, corrida_existente, EXPERIMENTO, NOMBRE_MODELO
import joblib

IMG = RAIZ / "docs" / "img"
exp_id = configurar()
cliente = MlflowClient()

# %% [md]
# ## 1. Ganador y segundo según la CV

# %% [md]
# **Regla de despliegue (fijada antes del test):** solo compiten modelos registrables (<= 400 MB).
# Un bosque de ~20 GB tardaría ~7 h en servirse por el proxy de MLflow y no es operable para el
# rebalanceo; se reporta con su CV pero no va al registry.

# %%
from src.tracking import LIMITE_MODELO_MB
padres = mlflow.search_runs([exp_id], filter_string="tags.fase = 'tuning' and tags.rol = 'padre'")
padres = padres.sort_values("metrics.cv_costo_asimetrico_media")
cols = ["tags.modelo", "metrics.cv_costo_asimetrico_media", "metrics.cv_costo_asimetrico_std",
        "metrics.cv_mae_media", "metrics.cv_mae_std", "metrics.train_mae", "metrics.brecha_mae",
        "metrics.seg_entrenamiento", "metrics.seg_inferencia_por_1000", "run_id"]
display(padres[cols].round(4))
omitido = (padres.get("tags.modelo_serializado", pd.Series("", index=padres.index))
           .fillna("").astype(str).str.startswith("omitido")
           | (padres.get("metrics.tamano_modelo_mb", pd.Series(0.0, index=padres.index))
              .fillna(0) > LIMITE_MODELO_MB))
for _, r in padres[omitido].iterrows():
    print(f"descartado por tamaño: {r['tags.modelo']} ({r['metrics.tamano_modelo_mb']:.0f} MB, "
          f"costo CV {r['metrics.cv_costo_asimetrico_media']:.4f})")
registrables = padres[~omitido]
g, s = registrables.iloc[0], registrables.iloc[1]
dif = s["metrics.cv_costo_asimetrico_media"] - g["metrics.cv_costo_asimetrico_media"]
std_max = max(g["metrics.cv_costo_asimetrico_std"], s["metrics.cv_costo_asimetrico_std"])
print(f"Ganador: {g['tags.modelo']} | segundo: {s['tags.modelo']}")
print(f"Diferencia de costo en CV: {dif:.4f} | mayor desviacion entre pliegues: {std_max:.4f} -> "
      f"{'SUPERA' if dif > std_max else 'NO supera'} la variacion entre pliegues")
print(f"Pliegues ({g['tags.modelo']}):", [round(g[f'metrics.pliegue{i}_cv_mae'], 4) for i in (1, 2, 3)])
print(f"Pliegues ({s['tags.modelo']}):", [round(s[f'metrics.pliegue{i}_cv_mae'], 4) for i in (1, 2, 3)])

def params_de(run):
    """Hiperparametros ganadores tal como quedaron registrados en el padre."""
    import ast
    p = {}
    for k, v in run.items():
        if k.startswith("params.mejor__") and v is not None and v == v:
            n = k.replace("params.mejor__", "")
            try:
                p[n] = ast.literal_eval(v)
            except Exception:
                p[n] = v
    return p

candidatos_finales = {"champion": (g["tags.modelo"], params_de(g), g["run_id"]),
                      "challenger": (s["tags.modelo"], params_de(s), s["run_id"])}
candidatos_finales

# %% [md]
# ## 2. Reentrenamiento final
# Los modelos se reentrenan con los hiperparámetros ganadores sobre `PSET_FRAC_FINAL` de las filas de
# cada día del train (v1: 20 %, ~5 M filas; v2: 100 %, 25,8 M). Las líneas base de negocio se
# reajustan con los mismos datos para que la comparación en test sea justa.

# %%
obt = cargar_obt()
train, test = separar_train_test(obt)
del obt
final = muestra_desarrollo(train, frac=FRAC_FINAL, semilla=SEMILLA + 1)
del train
y_final = final[TARGET].to_numpy(dtype="float64")
y_test = test[TARGET].to_numpy(dtype="float64")
meta_final = metadatos_dataset(final, f"train_final_{int(round(FRAC_FINAL * 100))}pct")
meta_test = metadatos_dataset(test, "test_octubre_2026")
print(meta_final, meta_test, sep="\n")

# %% [md]
# ## 3. Evaluación única en el test (octubre 2026)

# %%
# Reanudable: cada modelo final se guarda en data/finales/ (ignorado por git) al terminar de
# entrenarse; si el notebook se cae, al volver a correrlo se carga en vez de reentrenarse.
DIR_FIN = RAIZ / "data" / "finales" / meta_final["datos_hash"]
DIR_FIN.mkdir(parents=True, exist_ok=True)

def entrenar(nombre, familia, params, X, y):
    ruta = DIR_FIN / f"{nombre}_{familia}.joblib"
    if ruta.exists():
        m, seg = joblib.load(ruta)
        print(f"[reanudado] {nombre} ({familia}) cargado de {ruta.name}")
        return m, seg
    m = P.crear_pipeline(familia, **params)
    t0 = time.perf_counter(); m.fit(X, y); seg = time.perf_counter() - t0
    from src.tracking import _mb_estimado_bosque
    if (_mb_estimado_bosque(m) or 0) < 2000:  # un bosque de decenas de GB no se cachea en disco
        joblib.dump((m, seg), ruta)
    print(f"{nombre} ({familia}) entrenado en {seg:.0f}s")
    return m, seg

modelos, tiempos = {}, {}
for rol, (familia, params, _) in candidatos_finales.items():
    modelos[rol], tiempos[rol] = entrenar(rol, familia, params, final, y_final)
modelos["base_perfil"] = P.crear_pipeline("perfil_estacional").fit(final, y_final)
modelos["base_perfil_costo"] = P.crear_pipeline("perfil_costo").fit(final, y_final)
print("factor de la linea base ajustada al costo:", modelos["base_perfil_costo"][-1].factor_)
modelos["base_dummy"] = P.crear_pipeline("dummy").fit(final, y_final)

preds, filas = {}, []
for nombre, m in modelos.items():
    t0 = time.perf_counter(); preds[nombre] = m.predict(test); seg = time.perf_counter() - t0
    met = P.metricas(y_test, preds[nombre])
    filas.append({"modelo": nombre, **met,
                  "costo_2a1": P.costo_asimetrico(y_test, preds[nombre], 2, 1),
                  "costo_5a1": P.costo_asimetrico(y_test, preds[nombre], 5, 1),
                  "bicis_no_anticipadas_total": float(np.clip(y_test - preds[nombre], 0, None).sum()),
                  "seg_inferencia_test": seg})
res_test = pd.DataFrame(filas).set_index("modelo")
res_test.round(4)

# %% [md]
# **Sensibilidad al peso del falso negativo:** si el orden ganador/segundo/línea base se
# mantiene con 2:1 y 5:1, la decisión no depende del 3:1 elegido.

# %% [md]
# ## 4. Métrica operativa: recall@k en los días con inventario (25 oct 22:00 – 31 oct)
# Para la fórmula del PSet #1 hace falta también el modelo de **llegadas**: se entrena la misma
# configuración con `y_llegadas_prox_60m` (mismas features, mismo train).

# %%
op = test[test["bicis_al_cierre"].notna() & test["y_critica_prox_60m"].notna()].copy()
op = op[(op["bicis_al_cierre"] > 0) & (op["anclajes_al_cierre"] > 0)]  # no criticas al cierre de t
cap = op["capacidad_en_snapshot"].fillna(op["capacidad_actual"])
print(f"Filas operativas: {len(op):,} | dias: {op['fecha'].nunique()} | "
      f"tasa de criticas en 60 min: {100*op['y_critica_prox_60m'].mean():.1f}%")

y_lleg = final["y_llegadas_prox_60m"].to_numpy(dtype="float64")
modelos_lleg = {}
for rol, (familia, params, _) in candidatos_finales.items():
    modelos_lleg[rol], _ = entrenar(f"llegadas_{rol}", familia, params, final, y_lleg)
modelos_lleg["base_perfil"] = P.crear_pipeline("perfil_estacional").fit(final, y_lleg)
modelos_lleg["base_perfil_costo"] = P.crear_pipeline("perfil_costo").fit(final, y_lleg)

idx_op = op.index
for nombre in ["champion", "challenger", "base_perfil", "base_perfil_costo"]:
    sal = pd.Series(preds[nombre], index=test.index).loc[idx_op]
    lle = modelos_lleg[nombre].predict(op)
    op[f"score_{nombre}"] = P.urgencia(op["bicis_al_cierre"], cap, sal, lle)
op["score_solo_inventario"] = P.urgencia(op["bicis_al_cierre"], cap)       # sin modelo de flujo
op["score_azar"] = np.random.default_rng(SEMILLA).random(len(op))

K = 10
rk = {}
for sc in ["champion", "challenger", "base_perfil", "base_perfil_costo", "solo_inventario", "azar"]:
    r = P.recall_at_k(op, f"score_{sc}", k=K)
    por_dia = r.groupby("fecha")[["aciertos", "posibles"]].sum()
    rng = np.random.default_rng(SEMILLA)
    boot = [por_dia.iloc[rng.integers(0, len(por_dia), len(por_dia))].sum() for _ in range(2000)]
    boot = np.array([b["aciertos"] / b["posibles"] for b in boot])
    rk[sc] = {"recall_at_k": r["aciertos"].sum() / r["posibles"].sum(),
              "ic95_inf": np.quantile(boot, 0.025), "ic95_sup": np.quantile(boot, 0.975),
              "horas_evaluadas": len(r), "criticas_por_hora": r["criticas"].mean()}
rk = pd.DataFrame(rk).T
rk.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
rt = res_test.loc[["champion", "challenger", "base_perfil", "base_perfil_costo", "base_dummy"]]
axes[0].bar(rt.index, rt["costo_asimetrico"], color=["#2e7d32", "#81c784", "#9e9e9e", "#757575", "#cfcfcf"])
axes[0].set_title("Test (oct-2026): costo asimetrico 3:1 por estacion-hora")
for i, v in enumerate(rt["costo_asimetrico"]):
    axes[0].text(i, v, f"{v:.3f}", ha="center", va="bottom")
axes[1].bar(rk.index, rk["recall_at_k"], yerr=[rk["recall_at_k"] - rk["ic95_inf"], rk["ic95_sup"] - rk["recall_at_k"]],
            capsize=4, color=["#2e7d32", "#81c784", "#9e9e9e", "#757575", "#64b5f6", "#cfcfcf"])
axes[1].set_title(f"recall@{K} de estados criticos (25 oct 22:00 - 31 oct, IC 95% por dia)")
fig.tight_layout(); fig.savefig(IMG / "seleccion_test.png", dpi=130)

# %% [md]
# ## 5. Costo y explicabilidad

# %%
from sklearn.inspection import permutation_importance
muestra_imp = test.sample(30_000, random_state=SEMILLA)
imp = permutation_importance(modelos["champion"], muestra_imp, muestra_imp[TARGET].to_numpy(),
                             scoring="neg_mean_absolute_error", n_repeats=3, random_state=SEMILLA,
                             n_jobs=1)
imp = (pd.Series(imp.importances_mean, index=muestra_imp.columns).sort_values(ascending=False))
imp = imp[imp.index.isin(P.columnas_entrada())].head(12)
fig, ax = plt.subplots(figsize=(7, 4)); imp[::-1].plot.barh(ax=ax, color="#2e7d32")
ax.set_title("Importancia por permutacion (aumento del MAE, test)"); fig.tight_layout()
fig.savefig(IMG / "importancia.png", dpi=130)
pd.DataFrame({"seg_entrenamiento_final": pd.Series(tiempos),
              "seg_inferencia_por_1000": res_test["seg_inferencia_test"] / len(test) * 1000})

# %% [md]
# ## 6. Corridas finales y Model Registry

# %%
run_final = {}
for rol, (familia, params, run_padre) in candidatos_finales.items():
    previa = corrida_existente(f"final_{rol}_{familia}", meta_final["datos_hash"], "final")
    if previa is not None:  # reanudar: la corrida y su version ya existen
        vs = cliente.search_model_versions(f"name = '{NOMBRE_MODELO}' and run_id = '{previa.info.run_id}'")
        if vs:
            cliente.set_registered_model_alias(NOMBRE_MODELO, rol, vs[0].version)
            run_final[rol] = {"run_id": previa.info.run_id, "version": vs[0].version, "familia": familia}
            print(f"[reanudado] {rol}: run {previa.info.run_id[:8]}, version {vs[0].version}")
            continue
    with mlflow.start_run(run_name=f"final_{rol}_{familia}") as run:
        mlflow.set_tags({"fase": "final", "rol": rol, "familia": P.FAMILIAS[familia], "modelo": familia,
                         "git_commit": commit_git(), "target": TARGET, "run_tuning": run_padre})
        mlflow.log_params({"semilla": SEMILLA, **{f"modelo__{k}": v for k, v in params.items()}, **meta_final,
                           "test_fecha_inicio": meta_test["datos_fecha_inicio"],
                           "test_fecha_corte": meta_test["datos_fecha_corte"], "test_hash": meta_test["datos_hash"],
                           "test_filas": meta_test["datos_filas"]})
        mlflow.log_metrics({**{f"cv_{k}": padres.set_index("run_id").loc[run_padre, f"metrics.cv_{k}"]
                               for k in ["mae_media", "mae_std", "costo_asimetrico_media", "costo_asimetrico_std"]},
                            **{f"test_{k}": v for k, v in res_test.loc[rol].items()},
                            "seg_entrenamiento": tiempos[rol],
                            "test_recall_at_10": rk.loc[rol, "recall_at_k"],
                            "test_recall_at_10_ic95_inf": rk.loc[rol, "ic95_inf"],
                            "test_recall_at_10_ic95_sup": rk.loc[rol, "ic95_sup"],
                            "base_perfil_test_costo": res_test.loc["base_perfil", "costo_asimetrico"],
                            "base_perfil_recall_at_10": rk.loc["base_perfil", "recall_at_k"],
                            "base_perfil_costo_test_costo": res_test.loc["base_perfil_costo", "costo_asimetrico"],
                            "base_perfil_costo_recall_at_10": rk.loc["base_perfil_costo", "recall_at_k"]})
        info = _log_modelo(modelos[rol], test)
        if info is None:
            raise RuntimeError(f"El modelo {rol} supera el limite de tamano y no se puede registrar")
        mv = mlflow.register_model(info.model_uri, NOMBRE_MODELO)
        cliente.set_registered_model_alias(NOMBRE_MODELO, rol, mv.version)
        cliente.set_model_version_tag(NOMBRE_MODELO, mv.version, "familia", familia)
        run_final[rol] = {"run_id": run.info.run_id, "version": mv.version, "familia": familia}
cliente.update_registered_model(NOMBRE_MODELO, description=(
    "Salidas de bicicletas por estacion en los proximos 60 min (Ecobici CDMX). "
    "Entrada: fila de la OBT al cierre de la franja t. champion = menor costo asimetrico 3:1."))
pd.DataFrame(run_final).T

# %% [md]
# ## 7. Reproducción limpia desde el registro
# Sin usar nada de lo anterior en memoria: se lee el test desde la OBT, se carga
# `models:/ecobici-modelo@champion` y se recalcula la métrica registrada en su corrida.

# %%
del modelos, preds
from src.datos import cargar_obt as _cargar, separar_train_test as _separar
_, test_limpio = _separar(_cargar())
campeon = mlflow.sklearn.load_model(f"models:/{NOMBRE_MODELO}@champion")
version = cliente.get_model_version_by_alias(NOMBRE_MODELO, "champion")
registrada = cliente.get_run(version.run_id).data.metrics
pred = campeon.predict(test_limpio)
mae_rep = P.metricas(test_limpio[TARGET], pred)["mae"]
costo_rep = P.costo_asimetrico(test_limpio[TARGET], pred)
print(f"version {version.version} | run {version.run_id}")
print(f"MAE test registrado {registrada['test_mae']:.6f} | reproducido {mae_rep:.6f}")
print(f"Costo test registrado {registrada['test_costo_asimetrico']:.6f} | reproducido {costo_rep:.6f}")
assert np.isclose(mae_rep, registrada["test_mae"], rtol=1e-6)
assert np.isclose(costo_rep, registrada["test_costo_asimetrico"], rtol=1e-6)
print("OK: la metrica registrada se reproduce exactamente desde el Model Registry")

# %% [md]
# ## 8. Exportar las corridas a `docs/corridas.csv`
#
# En la v2 el archivo entregado lo depura `scripts/v2/depurar_corridas.py` (misma exportación): 108 de las 116,
# sin las 6 configuraciones interrumpidas (`KILLED`) ni las 2 repetidas del MLP.

# %%
corridas = mlflow.search_runs([exp_id], max_results=5000)
keep = ["run_id", "tags.mlflow.runName", "tags.fase", "tags.rol", "tags.familia", "tags.modelo",
        "tags.git_commit", "tags.mlflow.parentRunId", "start_time", "end_time"]
keep += sorted(c for c in corridas.columns if c.startswith("metrics."))
keep += sorted(c for c in corridas.columns if c.startswith("params."))
corridas = corridas[[c for c in keep if c in corridas.columns]].sort_values("start_time")
corridas.to_csv(RAIZ / "docs" / "corridas.csv", index=False)
print(f"{len(corridas)} corridas exportadas")
print(corridas["tags.fase"].value_counts())
