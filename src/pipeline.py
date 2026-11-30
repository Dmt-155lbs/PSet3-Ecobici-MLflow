"""Preparacion de datos y fabrica de modelos del PSet #3.

Toda la preparacion vive aqui y los notebooks la importan. Cada paso que
aprende algo de los datos (imputacion, escalado, codificacion, perfil
estacional) es un paso de un Pipeline de scikit-learn, asi que en la CV se
ajusta SOLO con el train de cada pliegue.

    crear_pipeline(familia, **params)  -> Pipeline listo para fit/predict

Desde una terminal: `python src/pipeline.py` lee la OBT (cache data/obt.parquet o Snowflake),
la divide por fecha y ajusta la preparacion solo con el train (sin modelo), como prueba.

Momento de prediccion: AL CIERRE de la franja t. Se predicen las salidas de
la estacion en las 4 franjas siguientes (60 min).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # `python src/pipeline.py` desde una terminal nueva
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import HILOS
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------------------------------------------------ features
# Numericas que existen al cierre de la franja t.
NUMERICAS_BASE = [
    "latitud", "longitud", "capacidad_actual", "hora", "dia_semana",
    "salidas", "llegadas",
    "salidas_lag_15m", "llegadas_lag_15m",
    "salidas_ultima_hora", "llegadas_ultima_hora",
    "salidas_mismo_momento_ayer",
    "salidas_mismo_momento_semana_pasada", "llegadas_mismo_momento_semana_pasada",
]
# Derivadas (ver FeaturesDerivadas y PerfilEstacional)
NUMERICAS_DERIVADAS = [
    "franja_sin", "franja_cos",       # hora del dia ciclica
    "salidas_recientes_75m",          # actividad reciente acumulada
    "perfil_estacional",              # demanda tipica de esa estacion a esa hora
]
BINARIAS = ["es_fin_de_semana", "es_feriado", "es_dia_laboral", "es_hora_pico",
            "es_estacion_doble"]
CATEGORICAS = ["periodo_del_dia", "tamano"]

FEATURES = NUMERICAS_BASE + NUMERICAS_DERIVADAS + BINARIAS + CATEGORICAS

# Columnas de la OBT que NO entran al modelo de flujo, y por que.
COLUMNAS_EXCLUIDAS = {
    "y_*": "objetivos: describen t+1..t+4 (futuro)",
    "bicis_al_cierre, anclajes_al_cierre, capacidad_en_snapshot, n_snapshots, "
    "pct_tiempo_vacia, pct_tiempo_llena, tuvo_estado_critico":
        "inventario GBFS: existe al cierre de t, pero solo en los 6 dias con "
        "viajes y captura a la vez (1,4% de las filas). Se usa en la metrica "
        "operativa, no como feature",
    "salidas_censuradas, llegadas_censuradas": "derivadas del GBFS (misma razon)",
    "estacion_codigo": "682 categorias: entra via perfil_estacional (codificacion "
                       "por objetivo ajustada en train), no one-hot",
    "fecha": "identificador temporal; su informacion util ya esta en calendario",
}


class FeaturesDerivadas(BaseEstimator, TransformerMixin):
    """Features sin estado (no aprenden nada de los datos).

    franja_sin / franja_cos : la franja 95 (23:45) y la 0 (00:00) son vecinas;
        como entero quedan en extremos opuestos. Hallazgo de la EDA: la
        demanda tiene dos picos diarios y es casi nula de madrugada.
    salidas_recientes_75m   : salidas de la franja t + la hora previa. Resume la
        actividad reciente en una sola variable menos ruidosa que cada rezago.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        ang = 2 * np.pi * X["franja_key"].astype("float32") / 96
        X["franja_sin"] = np.sin(ang).astype("float32")
        X["franja_cos"] = np.cos(ang).astype("float32")
        X["salidas_recientes_75m"] = (X["salidas"].fillna(0)
                                      + X["salidas_ultima_hora"].fillna(0)).astype("float32")
        return X


class PerfilEstacional(BaseEstimator, TransformerMixin):
    """Codificacion por objetivo jerarquica: demanda media de la estacion a esa hora.

    Es la "linea base de negocio" del PSet #1 convertida en feature. Se ajusta
    con el y del train (dentro del Pipeline, por pliegue), nunca con validacion
    ni test: calcularla antes de dividir seria fuga.

    Niveles, del mas especifico al mas general, con suavizado bayesiano
    (m pseudo-observaciones del nivel superior):
        (estacion, dia_semana, hora) -> (estacion, es_dia_laboral, hora)
        -> (estacion, hora) -> media global
    """

    NIVELES = [
        ["estacion_codigo", "dia_semana", "hora"],
        ["estacion_codigo", "es_dia_laboral", "hora"],
        ["estacion_codigo", "hora"],
    ]

    def __init__(self, m: float = 10.0, salida: str = "perfil_estacional"):
        self.m = m
        self.salida = salida

    def fit(self, X, y):
        d = X[sorted({c for n in self.NIVELES for c in n})].copy()
        d["estacion_codigo"] = d["estacion_codigo"].astype(str)
        d["_y"] = np.asarray(y, dtype="float64")
        self.global_ = float(d["_y"].mean())
        self.tablas_ = []
        for nivel in self.NIVELES:
            g = d.groupby(nivel, observed=True)["_y"].agg(["sum", "count"])
            self.tablas_.append(g)
        return self

    def _codificar(self, X):
        d = X[sorted({c for n in self.NIVELES for c in n})].copy()
        d["estacion_codigo"] = d["estacion_codigo"].astype(str)
        previo = np.full(len(d), self.global_)
        # de lo general a lo especifico: cada nivel se encoge hacia el anterior
        for nivel, g in zip(reversed(self.NIVELES), reversed(self.tablas_)):
            idx = pd.MultiIndex.from_frame(d[nivel])
            s = g["sum"].reindex(idx).to_numpy()
            n = g["count"].reindex(idx).to_numpy()
            s = np.nan_to_num(s)
            n = np.nan_to_num(n)
            previo = (s + self.m * previo) / (n + self.m)
        return previo.astype("float32")

    def transform(self, X):
        X = X.copy()
        X[self.salida] = self._codificar(X)
        return X


def crear_preprocesador() -> ColumnTransformer:
    """Imputacion + escalado + codificacion. Mismo preprocesador para todos.

    - Numericas: mediana (robusta a la cola larga) + estandarizacion. Los
      rezagos de "semana pasada" faltan en la primera semana de la serie.
      El escalado no cambia a los arboles y lo necesitan Ridge y MLP.
    - Binarias: moda (no hay nulos esperados; es una red de seguridad).
    - Categoricas de baja cardinalidad: one-hot, ignorando categorias nuevas.
    """
    return ColumnTransformer(
        [
            ("num", Pipeline([("imputar", SimpleImputer(strategy="median")),
                              ("escalar", StandardScaler())]),
             NUMERICAS_BASE + NUMERICAS_DERIVADAS),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARIAS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                  dtype=np.float32), CATEGORICAS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ------------------------------------------------------------- linea base
class PerfilEstacionalRegressor(BaseEstimator, RegressorMixin):
    """Linea base de negocio (PSet #1): promedio historico por estacion x dia x franja.

    Es lo que un operador haria sin modelo: "a esta hora, en esta estacion,
    suelen salir N bicis". Usa la misma jerarquia suavizada que la feature,
    ajustada solo con el train.
    """

    def __init__(self, m: float = 10.0):
        self.m = m

    def fit(self, X, y):
        self.perfil_ = PerfilEstacional(m=self.m).fit(X, y)
        return self

    def predict(self, X):
        return self.perfil_._codificar(X)


class PerfilCostoRegressor(BaseEstimator, RegressorMixin):
    """Linea base de negocio AJUSTADA AL COSTO 3:1 (agregada en la v2).

    El perfil predice el promedio; el costo 3:1 se minimiza prediciendo un poco
    mas alto. Esta linea base multiplica el perfil por el factor c que minimiza
    el costo asimetrico EN EL TRAIN (c en 0,8 .. 2,5). Responde a la pregunta:
    "¿el modelo gana solo por predecir mas alto, o gana de verdad?".
    """

    def __init__(self, m: float = 10.0, w_fn: float = 3.0, w_fp: float = 1.0):
        self.m, self.w_fn, self.w_fp = m, w_fn, w_fp

    def fit(self, X, y):
        y = np.asarray(y, dtype="float64")
        self.perfil_ = PerfilEstacional(m=self.m).fit(X, y)
        base = self.perfil_._codificar(X)
        grilla = np.round(np.arange(0.8, 2.501, 0.05), 2)
        costos = [costo_asimetrico(y, c * base, self.w_fn, self.w_fp) for c in grilla]
        self.factor_ = float(grilla[int(np.argmin(costos))])
        return self

    def predict(self, X):
        return self.factor_ * self.perfil_._codificar(X)


# ----------------------------------------------------------------- modelos
FAMILIAS = {
    "dummy": "baseline",
    "perfil_estacional": "baseline",
    "perfil_costo": "baseline",
    "ridge": "lineal_regularizado",
    "random_forest": "bagging",
    "lightgbm": "boosting",
    "mlp": "red_neuronal",
    "chronos_bolt": "estado_del_arte",
}


def crear_estimador(familia: str, semilla: int = 42, **params):
    if familia == "dummy":
        from sklearn.dummy import DummyRegressor
        return DummyRegressor(strategy=params.pop("strategy", "median"), **params)
    if familia == "perfil_estacional":
        return PerfilEstacionalRegressor(**params)
    if familia == "perfil_costo":
        return PerfilCostoRegressor(**params)
    if familia == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(random_state=semilla, **params)
    if familia == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=semilla, n_jobs=HILOS, **params)
    if familia == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=semilla, n_jobs=HILOS, verbose=-1, **params)
    if familia == "mlp":
        from sklearn.neural_network import MLPRegressor
        return MLPRegressor(random_state=semilla, **params)
    if familia == "chronos_bolt":
        from src.fundacionales import ChronosBoltRegressor
        return ChronosBoltRegressor(**params)
    raise ValueError(f"familia desconocida: {familia}")


def crear_pipeline(familia: str, semilla: int = 42, **params) -> Pipeline:
    """Pipeline completo: features derivadas -> perfil -> preprocesador -> modelo.

    Las lineas base y Chronos no usan el preprocesador tabular:
      - dummy y perfil_estacional ignoran las features por definicion;
      - Chronos es un modelo de series de tiempo: lee la historia de la
        estacion, no la fila tabular (ver src/fundacionales.py).
    """
    est = crear_estimador(familia, semilla=semilla, **params)
    if familia in ("dummy", "perfil_estacional", "perfil_costo", "chronos_bolt"):
        return Pipeline([("modelo", est)])
    return Pipeline([
        ("derivadas", FeaturesDerivadas()),
        ("perfil", PerfilEstacional()),
        ("prep", crear_preprocesador()),
        ("modelo", est),
    ])


def columnas_entrada() -> list[str]:
    """Columnas crudas de la OBT que necesita el pipeline (para firma y ejemplo)."""
    extra = ["estacion_codigo", "franja_key", "fecha"]
    base = [c for c in FEATURES if c not in NUMERICAS_DERIVADAS]
    return extra + base


# ----------------------------------------------------------------- metricas
PESO_FALSO_NEGATIVO = 3.0   # bici que sale sin haberse anticipado
PESO_FALSO_POSITIVO = 1.0   # bici anticipada que no salio (camion de mas)


def costo_asimetrico(y, yhat, w_fn: float = PESO_FALSO_NEGATIVO,
                     w_fp: float = PESO_FALSO_POSITIVO) -> float:
    """Metrica de negocio principal: costo medio por estacion-hora.

    Subestimar (y > yhat) = bicis que salen sin estar previstas: si la estacion
    estaba baja, son viajes fallidos. Sobreestimar = reposicion innecesaria.
    Pesos fijados ANTES de ver el test (3:1); la sensibilidad se reporta.
    """
    y = np.asarray(y, dtype="float64")
    yhat = np.asarray(yhat, dtype="float64")
    e = y - yhat
    return float(np.mean(w_fn * np.clip(e, 0, None) + w_fp * np.clip(-e, 0, None)))


def metricas(y, yhat) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    y = np.asarray(y, dtype="float64")
    yhat = np.asarray(yhat, dtype="float64")
    return {
        "mae": float(mean_absolute_error(y, yhat)),
        "rmse": float(np.sqrt(mean_squared_error(y, yhat))),
        "costo_asimetrico": costo_asimetrico(y, yhat),
        "bicis_no_anticipadas_media": float(np.mean(np.clip(y - yhat, 0, None))),
    }


# ------------------------------------------------- metrica operativa (GBFS)
UMBRAL_BAJO, UMBRAL_ALTO = 0.10, 0.90


def urgencia(bicis, capacidad, salidas_pred=0.0, llegadas_pred=0.0) -> np.ndarray:
    """Formula del PSet #1: inventario proyectado = inventario actual + flujo predicho.

    Devuelve cuanto (en fraccion de la capacidad) el inventario proyectado a 60 min
    cae por debajo del 10% o sube por encima del 90%. Mayor = mas urgente.
    """
    cap = np.maximum(np.asarray(capacidad, dtype="float64"), 1)
    proy = np.asarray(bicis, dtype="float64") + np.asarray(llegadas_pred) - np.asarray(salidas_pred)
    return np.maximum(UMBRAL_BAJO * cap - proy, proy - UMBRAL_ALTO * cap) / cap


def recall_at_k(df: pd.DataFrame, score: str, k: int = 10, cada: int = 4) -> pd.DataFrame:
    """Metrica operativa: cada hora el operador atiende k estaciones (k camiones).

    Se evalua al inicio de cada hora (franja_key % cada == 0) sobre las estaciones que
    NO estan criticas al cierre de t (lo que interesa es anticipar). Acierto = estacion
    del top-k por `score` que entra en estado critico (0 bicis o 0 anclajes) en los
    proximos 60 min. recall@k = aciertos / min(k, criticas reales): 1 = el operador
    habria atendido todas las que podia atender.
    """
    d = df[(df["franja_key"] % cada == 0)].copy()
    filas = []
    for (fecha, fk), g in d.groupby(["fecha", "franja_key"], observed=True):
        pos = int(g["y_critica_prox_60m"].sum())
        if pos == 0:
            continue
        top = g.nlargest(k, score)
        filas.append({"fecha": fecha, "franja_key": fk, "criticas": pos,
                      "aciertos": int(top["y_critica_prox_60m"].sum()),
                      "posibles": min(k, pos)})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    # Prueba de la preparacion: division por fecha + Pipeline ajustado solo con el train.
    from src.datos import cargar_obt, separar_train_test

    train, test = separar_train_test(cargar_obt())
    print(f"train {len(train):,} filas ({train['fecha'].min():%Y-%m-%d} .. {train['fecha'].max():%Y-%m-%d}) | "
          f"test {len(test):,} filas ({test['fecha'].min():%Y-%m-%d} .. {test['fecha'].max():%Y-%m-%d})")
    tr = train.sample(200_000, random_state=42)
    te = test.sample(50_000, random_state=42)
    prep = Pipeline(crear_pipeline("lightgbm").steps[:-1])   # todo menos el modelo
    Xtr = prep.fit_transform(tr[columnas_entrada()], tr["y_salidas_prox_60m"])
    Xte = prep.transform(te[columnas_entrada()])
    print(f"preparacion ajustada con {len(tr):,} filas del train -> {Xtr.shape[1]} columnas")
    print(f"test transformado: {Xte.shape} | sin faltantes: {not np.isnan(np.asarray(Xte, dtype=float)).any()}")
    print("features:", list(prep.named_steps["prep"].get_feature_names_out()))
