"""Registro de experimentos en MLflow: una sola forma de evaluar y registrar.

Cada corrida registra (lo que pide el enunciado, seccion 4):
    parametros : hiperparametros del modelo + semilla
    datos      : tabla de origen, fecha de corte, hash del dataset
    metricas   : entrenamiento, promedio y desviacion de la CV, segundos
    tags       : fase, familia del modelo, commit de Git
    artefacto  : el pipeline entrenado (mlflow.sklearn.log_model) con firma
                 y ejemplo de entrada
"""
from __future__ import annotations

import os
import subprocess
import time
import warnings

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone

from src.datos import RAIZ, SEMILLA, TARGET
from src.pipeline import FAMILIAS, columnas_entrada, metricas

EXPERIMENTO = os.environ.get("PSET_EXPERIMENTO", "ecobici-rebalanceo")
NOMBRE_MODELO = os.environ.get("PSET_MODELO", "ecobici-modelo")
URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def configurar() -> str:
    mlflow.set_tracking_uri(URI)
    exp = mlflow.set_experiment(EXPERIMENTO)
    warnings.filterwarnings("ignore", message=".*Inferred schema contains integer.*")
    return exp.experiment_id


# --------------------------------------------------------------- reanudar
def corrida_existente(nombre: str, datos_hash: str, fase: str | None = None,
                      marca: str | None = None):
    """Ultima corrida con ese nombre y ese hash de datos que ya termino su trabajo.

    Sirve para reanudar un notebook que se cayo a la mitad: lo que ya quedo en
    MLflow no se vuelve a entrenar. `marca` es una metrica que solo existe al
    final de la corrida (si se da, basta con que exista aunque el estado no sea
    FINISHED, p. ej. una corrida padre interrumpida y luego completada).
    """
    filtro = f"tags.mlflow.runName = '{nombre}' and params.datos_hash = '{datos_hash}'"
    if fase:
        filtro += f" and tags.fase = '{fase}'"
    for r in mlflow.search_runs(filter_string=filtro, order_by=["attributes.start_time DESC"],
                                output_format="list", max_results=20):
        if (marca and marca in r.data.metrics) or (not marca and r.info.status == "FINISHED"):
            return r
    return None


def commit_git() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      cwd=RAIZ, text=True).strip()
        sucio = subprocess.check_output(["git", "status", "--porcelain", "--", "src"],
                                        cwd=RAIZ, text=True).strip()
        return sha + ("-dirty" if sucio else "")
    except Exception:
        return "sin-git"


def evaluar_cv(pipe, X: pd.DataFrame, y: np.ndarray, cortes, max_filas_train_eval: int = 200_000,
               semilla: int = SEMILLA) -> dict:
    """Ajusta el pipeline en cada pliegue y mide en su validacion.

    Devuelve metricas de validacion (media y desviacion entre pliegues) y de
    entrenamiento (sobre el train de cada pliegue, submuestreado para no pagar
    una prediccion de un millon de filas solo para diagnosticar sobreajuste).
    """
    rng = np.random.default_rng(semilla)
    por_pliegue = []
    for tr, va in cortes:
        m = clone(pipe)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y[tr])
        seg = time.perf_counter() - t0
        ev_tr = tr if len(tr) <= max_filas_train_eval else rng.choice(tr, max_filas_train_eval, replace=False)
        mt = metricas(y[ev_tr], m.predict(X.iloc[ev_tr]))
        mv = metricas(y[va], m.predict(X.iloc[va]))
        por_pliegue.append({**{f"train_{k}": v for k, v in mt.items()},
                            **{f"cv_{k}": v for k, v in mv.items()},
                            "seg_fit": seg})
    df = pd.DataFrame(por_pliegue)
    res = {}
    for c in df.columns:
        if c.startswith("cv_"):
            res[f"{c}_media"] = float(df[c].mean())
            res[f"{c}_std"] = float(df[c].std(ddof=1))
        elif c.startswith("train_"):
            res[f"{c}_cv"] = float(df[c].mean())
    res["seg_fit_pliegue_media"] = float(df["seg_fit"].mean())
    for i, r in df.iterrows():
        res[f"pliegue{i + 1}_cv_mae"] = float(r["cv_mae"])
    return res


LIMITE_MODELO_MB = 400  # un Random Forest de hojas puras pesa varios GB y cuelga el proxy HTTP


def _mb_estimado_bosque(modelo):
    """Tamano aproximado de un bosque de sklearn sin serializarlo (~80 bytes por nodo)."""
    est = getattr(modelo, "steps", [[None, modelo]])[-1][1]
    arboles = getattr(est, "estimators_", None)
    if arboles is None or not hasattr(arboles[0], "tree_"):
        return None
    return sum(a.tree_.node_count for a in arboles) * 80 / 2**20


def _log_modelo(modelo, X: pd.DataFrame, nombre: str = "modelo", forzar: bool = False):
    import pickle

    mb = _mb_estimado_bosque(modelo)  # un RF de 100 GB no se serializa solo para medirlo
    if mb is None:
        mb = len(pickle.dumps(modelo, protocol=pickle.HIGHEST_PROTOCOL)) / 2**20
    mlflow.log_metric("tamano_modelo_mb", mb)
    if mb > LIMITE_MODELO_MB and not forzar:
        mlflow.set_tag("modelo_serializado", f"omitido: {mb:.0f} MB > {LIMITE_MODELO_MB} MB")
        return None
    cols = [c for c in columnas_entrada() if c in X.columns]
    ejemplo = X[cols].head(5).copy()
    ejemplo["fecha"] = ejemplo["fecha"].astype(str)
    for c in ejemplo.select_dtypes("category").columns:
        ejemplo[c] = ejemplo[c].astype(str)
    firma = infer_signature(ejemplo, np.asarray(modelo.predict(X[cols].head(5)), dtype="float64"))
    return mlflow.sklearn.log_model(modelo, name=nombre, signature=firma, input_example=ejemplo)


def registrar_corrida(nombre: str, familia: str, pipe, X: pd.DataFrame, y: np.ndarray,
                      cortes, meta_datos: dict, fase: str, params: dict | None = None,
                      ajustar_completo: bool = True, log_modelo: bool = True,
                      nested: bool = False, tags_extra: dict | None = None,
                      metricas_extra: dict | None = None,
                      n_eval_train: int = 200_000, reanudar: bool = True) -> tuple[str, dict, object]:
    """Evalua con CV, (opcional) reentrena con todo X y registra la corrida.

    Con reanudar=True, si ya hay una corrida TERMINADA con el mismo nombre, fase y
    hash de datos, no se reentrena: se devuelven sus metricas (y modelo=None).
    """
    params = dict(params or {})
    if reanudar and not nested:
        previa = corrida_existente(nombre, meta_datos["datos_hash"], fase)
        if previa is not None:
            print(f"[reanudado] {nombre}: ya estaba en MLflow (run {previa.info.run_id[:8]})")
            return previa.info.run_id, dict(previa.data.metrics), None
    with mlflow.start_run(run_name=nombre, nested=nested) as run:
        mlflow.set_tags({
            "fase": fase,
            "familia": FAMILIAS.get(familia, familia),
            "modelo": familia,
            "git_commit": commit_git(),
            "target": TARGET,
            **(tags_extra or {}),
        })
        mlflow.log_params({"semilla": SEMILLA, **{f"modelo__{k}": v for k, v in params.items()}})
        mlflow.log_params(meta_datos)

        res = evaluar_cv(pipe, X, y, cortes, max_filas_train_eval=n_eval_train)
        modelo = None
        if ajustar_completo:
            modelo = clone(pipe)
            t0 = time.perf_counter()
            modelo.fit(X, y)
            res["seg_entrenamiento"] = time.perf_counter() - t0
            idx = np.random.default_rng(SEMILLA).choice(len(X), min(len(X), n_eval_train), replace=False)
            t0 = time.perf_counter()
            pred = modelo.predict(X.iloc[idx])
            res["seg_inferencia_por_1000"] = 1000 * (time.perf_counter() - t0) / len(idx)
            for k, v in metricas(y[idx], pred).items():
                res[f"train_{k}"] = v
        else:
            res["seg_entrenamiento"] = res["seg_fit_pliegue_media"]
        res["brecha_mae"] = res["cv_mae_media"] - res.get("train_mae", res["train_mae_cv"])
        res.update(metricas_extra or {})
        mlflow.log_metrics(res)
        if log_modelo and modelo is not None:
            _log_modelo(modelo, X)
        return run.info.run_id, res, modelo
