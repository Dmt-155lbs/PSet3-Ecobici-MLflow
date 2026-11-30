"""Exporta docs/corridas.csv sin corridas interrumpidas ni configuraciones repetidas.

El notebook 05 exporta TODAS las corridas del experimento (116 en la v2). En la v2, dos reinicios
del servidor dejaron:
  - 6 configuraciones de tuning cortadas a la mitad (estado KILLED, sin metricas), y
  - 2 configuraciones del MLP evaluadas dos veces (al reanudar, el TPE repitio las de los trials
    0 y 1 antes de que se desplazara la semilla; ver commit 4f24e0c).
Este script repite la misma exportacion (mismas columnas que el notebook 05) y deja solo las
corridas FINISHED y la primera aparicion de cada configuracion. Nada se borra de MLflow.

    MLFLOW_TRACKING_URI=http://localhost:5001 python scripts/v2/depurar_corridas.py
"""
from pathlib import Path

import mlflow

RAIZ = Path(__file__).resolve().parents[2]

exp = mlflow.get_experiment_by_name("ecobici-rebalanceo")
corridas = mlflow.search_runs([exp.experiment_id], max_results=5000)
total = len(corridas)

# 1. solo corridas terminadas
interrumpidas = corridas[corridas["status"] != "FINISHED"]
corridas = corridas[corridas["status"] == "FINISHED"]

# 2. configuraciones de tuning repetidas: mismos hiperparametros bajo la misma corrida padre
hijas = (corridas["tags.fase"] == "tuning") & (corridas["tags.rol"] != "padre")
hp = [c for c in corridas.columns if c.startswith("params.modelo__")]
clave = corridas[hp].astype(str).agg("|".join, axis=1) + "@" + corridas["tags.mlflow.parentRunId"].astype(str)
orden = corridas["start_time"].rank(method="first")
repetidas = corridas[hijas & clave.duplicated(keep=False) & (orden > clave.map(orden.groupby(clave).min()))]
corridas = corridas.drop(repetidas.index)

keep = ["run_id", "tags.mlflow.runName", "tags.fase", "tags.rol", "tags.familia", "tags.modelo",
        "tags.git_commit", "tags.mlflow.parentRunId", "start_time", "end_time"]
keep += sorted(c for c in corridas.columns if c.startswith("metrics."))
keep += sorted(c for c in corridas.columns if c.startswith("params."))
corridas = corridas[[c for c in keep if c in corridas.columns]].sort_values("start_time")
corridas.to_csv(RAIZ / "docs" / "corridas.csv", index=False)

print(f"{total} corridas en el experimento")
print(f"  - {len(interrumpidas)} interrumpidas (KILLED):", sorted(interrumpidas["tags.mlflow.runName"]))
print(f"  - {len(repetidas)} configuraciones repetidas:", sorted(repetidas["tags.mlflow.runName"]))
print(f"= {len(corridas)} corridas exportadas a docs/corridas.csv")
print(corridas["tags.fase"].value_counts().to_string())
