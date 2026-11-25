"""Busqueda de hiperparametros (Optuna TPE) reanudable, compartida por el notebook 04
y por scripts/v2_tuning.py (que en la v2 corre un proceso por modelo, en paralelo).

Cada configuracion es una corrida hija (nested) de MLflow dentro de una corrida
padre por modelo. El estudio de Optuna vive en data/optuna_<modelo>.db: si el
proceso se cae, al volver a llamarlo solo se evaluan las configuraciones que
faltan; una configuracion que falla queda como corrida hija FAILED y no detiene
la busqueda.
"""
from __future__ import annotations

import time

import mlflow
import numpy as np
import optuna
import pandas as pd

from src import pipeline as P
from src.datos import DIR_DATOS, SEMILLA, TARGET
from src.tracking import _log_modelo, commit_git, corrida_existente, evaluar_cv


def espacio(trial, familia):
    if familia == "lightgbm":
        obj = trial.suggest_categorical("objective", ["regression", "regression_l1", "poisson", "quantile"])
        p = dict(objective=obj,
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                 n_estimators=trial.suggest_int("n_estimators", 100, 1000, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 5, 300, log=True),
                 subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))
        if obj == "quantile":
            p["alpha"] = 0.75
        return p
    if familia == "random_forest":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 200),
                    max_depth=trial.suggest_int("max_depth", 8, 30),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 200, log=True),
                    max_features=trial.suggest_categorical("max_features", [0.3, 0.5, 0.7, 1.0]),
                    max_samples=trial.suggest_float("max_samples", 0.1, 0.5))
    if familia == "mlp":
        capas = trial.suggest_categorical("hidden_layer_sizes", ["64", "128", "64-32", "128-64", "256-128"])
        return dict(hidden_layer_sizes=tuple(int(c) for c in capas.split("-")),
                    alpha=trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
                    learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
                    batch_size=trial.suggest_categorical("batch_size", [256, 512, 1024, 2048]),
                    early_stopping=True)
    if familia == "ridge":
        return dict(alpha=trial.suggest_float("alpha", 1e-4, 1e4, log=True))
    raise ValueError(familia)


def defaults_candidatos(exp_id: str, datos_hash: str) -> pd.DataFrame:
    """Metricas de los candidatos por defecto (fase=candidato) con esos mismos datos."""
    cand = mlflow.search_runs([exp_id], filter_string=(
        f"tags.fase = 'candidato' and params.datos_hash = '{datos_hash}' and attributes.status = 'FINISHED'"))
    cand = cand[cand["tags.modelo"].isin(["ridge", "lightgbm", "mlp", "random_forest"])]
    return cand.sort_values("metrics.cv_mae_media").drop_duplicates("tags.modelo").set_index("tags.modelo")


def tunear(familia: str, dev: pd.DataFrame, y: np.ndarray, cortes, meta: dict, defaults: pd.DataFrame,
           n_configs: int = 30, solo_leer: bool = False) -> tuple[dict, pd.DataFrame]:
    """Busqueda reanudable para un modelo. Devuelve (resumen, historia de configuraciones)."""
    t_modelo = time.time()
    # corrida padre previa (si el proceso se cayo): completa = tiene seg_busqueda
    previo = (corrida_existente(f"tuning_{familia}", meta["datos_hash"], "tuning", marca="seg_busqueda")
              or corrida_existente(f"tuning_{familia}", meta["datos_hash"], "tuning", marca="n_configs_previas"))
    terminado = previo is not None and "seg_busqueda" in previo.data.metrics
    almacen = f"sqlite:///{(DIR_DATOS / f'optuna_{familia}.db').as_posix()}"
    estudio = optuna.create_study(study_name=f"{familia}_{meta['datos_hash']}", storage=almacen,
                                  load_if_exists=True, direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    # Al reanudar, la misma semilla repetiria las configuraciones aleatorias iniciales del TPE:
    # la semilla se desplaza por el numero de trials ya registrados (sin reanudar queda igual a SEMILLA).
    estudio.sampler = optuna.samplers.TPESampler(seed=SEMILLA + len(estudio.trials))
    hechas = [t for t in estudio.trials if t.state == optuna.trial.TrialState.COMPLETE]
    # se cuentan configuraciones DISTINTAS: una repetida no cuenta para las n_configs
    distintas = {tuple(sorted(t.params.items())) for t in hechas}
    faltan = 0 if solo_leer else n_configs - len(distintas)
    if hechas:
        print(f"[reanudado] {familia}: {len(distintas)} configuraciones distintas ya evaluadas "
              f"({len(hechas) - len(distintas)} repetidas), faltan {max(faltan, 0)}")
    if previo is not None:
        contexto = mlflow.start_run(run_id=previo.info.run_id)
    else:
        contexto = mlflow.start_run(run_name=f"tuning_{familia}")
    with contexto as padre:
        if previo is None:
            mlflow.set_tags({"fase": "tuning", "rol": "padre", "familia": P.FAMILIAS[familia],
                             "modelo": familia, "git_commit": commit_git(), "target": TARGET,
                             "optimizador": "optuna_tpe", "objetivo_busqueda": "cv_costo_asimetrico_media"})
            mlflow.log_params({"semilla": SEMILLA, "n_configs": n_configs, **meta})
            mlflow.log_metric("n_configs_previas", 0)

        def objetivo(trial):
            params = espacio(trial, familia)
            with mlflow.start_run(run_name=f"{familia}_config_{trial.number:02d}", nested=True):
                mlflow.set_tags({"fase": "tuning", "rol": "hija", "familia": P.FAMILIAS[familia],
                                 "modelo": familia, "git_commit": commit_git(), "target": TARGET,
                                 "trial": trial.number})
                mlflow.log_params({"semilla": SEMILLA, **{f"modelo__{k}": v for k, v in params.items()}, **meta})
                t0 = time.perf_counter()
                res = evaluar_cv(P.crear_pipeline(familia, **params), dev, y, cortes, max_filas_train_eval=100_000)
                res["seg_entrenamiento"] = res["seg_fit_pliegue_media"]
                res["brecha_mae"] = res["cv_mae_media"] - res["train_mae_cv"]
                res["seg_config"] = time.perf_counter() - t0
                mlflow.log_metrics(res)
            trial.set_user_attr("res", res)
            trial.set_user_attr("params", {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()})
            return res["cv_costo_asimetrico_media"]

        if faltan > 0:
            estudio.optimize(objetivo, n_trials=faltan, catch=(Exception,))
        completas = [t for t in estudio.trials if t.state == optuna.trial.TrialState.COMPLETE]
        fallidas = sum(t.state == optuna.trial.TrialState.FAIL for t in estudio.trials)
        mejor = estudio.best_trial
        bp = {k: tuple(v) if isinstance(v, list) else v for k, v in mejor.user_attrs["params"].items()}
        br = mejor.user_attrs["res"]
        d = defaults.loc[familia]
        mejora_costo = d["metrics.cv_costo_asimetrico_media"] - br["cv_costo_asimetrico_media"]
        mejora_mae = d["metrics.cv_mae_media"] - br["cv_mae_media"]
        if not terminado:
            # Reentrena la mejor configuracion con todo `dev` y la registra en el padre
            modelo = P.crear_pipeline(familia, **bp)
            t0 = time.perf_counter(); modelo.fit(dev, y); seg = time.perf_counter() - t0
            idx = np.random.default_rng(SEMILLA).choice(len(dev), min(len(dev), 200_000), replace=False)
            t0 = time.perf_counter(); pred = modelo.predict(dev.iloc[idx]); seg_inf = time.perf_counter() - t0
            tr_m = P.metricas(y[idx], pred)
            mlflow.log_params({f"mejor__{k}": v for k, v in bp.items()})
            mlflow.log_metrics({**br, "seg_entrenamiento": seg, "seg_inferencia_por_1000": 1000 * seg_inf / len(idx),
                                **{f"train_{k}": v for k, v in tr_m.items()},
                                "brecha_mae": br["cv_mae_media"] - tr_m["mae"],
                                "mejor_trial": mejor.number, "configs_completas": len(completas),
                                "configs_fallidas": fallidas,
                                "mejora_costo_vs_default": mejora_costo, "mejora_mae_vs_default": mejora_mae,
                                "std_costo_default": d["metrics.cv_costo_asimetrico_std"],
                                "mejora_supera_std": float(mejora_costo > d["metrics.cv_costo_asimetrico_std"]),
                                "seg_busqueda": time.time() - t_modelo})
            _log_modelo(modelo, dev)
            del modelo
        else:
            print(f"[reanudado] {familia}: la corrida padre ya estaba completa")
        minutos = sum(t.user_attrs["res"].get("seg_config", 0) for t in completas) / 60
        resumen = {"run_id_padre": padre.info.run_id, "mejor_trial": mejor.number,
                   "configs_completas": len(completas), "configs_fallidas": fallidas,
                   "default_costo": d["metrics.cv_costo_asimetrico_media"],
                   "default_costo_std": d["metrics.cv_costo_asimetrico_std"],
                   "tuned_costo": br["cv_costo_asimetrico_media"], "tuned_costo_std": br["cv_costo_asimetrico_std"],
                   "mejora_costo": mejora_costo,
                   "default_mae": d["metrics.cv_mae_media"], "tuned_mae": br["cv_mae_media"],
                   "tuned_mae_std": br["cv_mae_std"], "mejora_mae": mejora_mae,
                   "mejora_supera_std": mejora_costo > d["metrics.cv_costo_asimetrico_std"],
                   "minutos": minutos, "mejores_params": bp}
        historia = pd.DataFrame([{**t.params, "costo": t.value, "trial": t.number,
                                  "mae": t.user_attrs["res"]["cv_mae_media"]} for t in completas])
    print(f"{familia}: costo {resumen['default_costo']:.4f} -> {resumen['tuned_costo']:.4f} "
          f"(mejora {mejora_costo:+.4f}, std default {d['metrics.cv_costo_asimetrico_std']:.4f}) | "
          f"{len(completas)} configs, {fallidas} fallidas | {minutos:.1f} min de busqueda")
    return resumen, historia
