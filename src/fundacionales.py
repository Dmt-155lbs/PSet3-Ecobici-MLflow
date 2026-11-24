"""Modelos fundacionales: Chronos-Bolt (series de tiempo) y un LLM por prompting.

Ninguno de los dos se entrena con nuestros datos (zero-shot). Por eso no
comparten el preprocesador tabular: leen la HISTORIA de salidas de la estacion
hasta el cierre de la franja t, igual que la OBT calcula sus rezagos.

La historia se guarda como matriz densa estacion x franja (data/series_salidas.npz),
construida desde la misma OBT con construir_series(). Ningun modelo lee una
franja posterior a t: el contexto es serie[s, t-L+1 : t+1].
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from src.datos import DIR_DATOS, INICIO, RAIZ

RUTA_SERIES = DIR_DATOS / "series_salidas.npz"


# ------------------------------------------------------------------ series
def construir_series(obt: pd.DataFrame, ruta: Path = RUTA_SERIES) -> None:
    """Matriz [estacion, franja absoluta] de salidas desde INICIO."""
    est = np.array(sorted(obt["estacion_codigo"].astype(str).unique()))
    pos = {e: i for i, e in enumerate(est)}
    dia = (pd.to_datetime(obt["fecha"]) - pd.Timestamp(INICIO)).dt.days.to_numpy()
    t = dia * 96 + obt["franja_key"].to_numpy().astype(int)
    s = obt["estacion_codigo"].astype(str).map(pos).to_numpy()
    m = np.zeros((len(est), int(t.max()) + 1), dtype="float32")
    m[s, t] = obt["salidas"].to_numpy(dtype="float32")
    np.savez_compressed(ruta, series=m, estaciones=est)


def _indices(X: pd.DataFrame, pos: dict) -> tuple[np.ndarray, np.ndarray]:
    dia = (pd.to_datetime(X["fecha"]) - pd.Timestamp(INICIO)).dt.days.to_numpy()
    t = dia * 96 + X["franja_key"].to_numpy().astype(int)
    s = X["estacion_codigo"].astype(str).map(pos).to_numpy()
    return s, t


class _ConSeries:
    _cache: dict = {}

    def _series(self):
        if self.ruta_series not in _ConSeries._cache:
            z = np.load(self.ruta_series, allow_pickle=False)
            est = z["estaciones"]
            _ConSeries._cache[self.ruta_series] = (
                z["series"], {e: i for i, e in enumerate(est)})
        return _ConSeries._cache[self.ruta_series]


# --------------------------------------------------------------- Chronos
class ChronosBoltRegressor(BaseEstimator, RegressorMixin, _ConSeries):
    """Chronos-Bolt (Amazon, 2024) en modo zero-shot como estimador de sklearn.

    Para cada fila (estacion, t) toma las ultimas `contexto` franjas de salidas
    de esa estacion (hasta t inclusive), pronostica 4 franjas y devuelve la suma
    de las medianas = salidas en los proximos 60 min.
    fit() no aprende nada: es un modelo preentrenado.
    """

    def __init__(self, modelo_id: str = "amazon/chronos-bolt-small", contexto: int = 672,
                 lote: int = 512, ruta_series: str = str(RUTA_SERIES)):
        self.modelo_id = modelo_id
        self.contexto = contexto
        self.lote = lote
        self.ruta_series = ruta_series

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def _pipeline(self):
        if not hasattr(self, "_pipe") or self._pipe is None:
            import torch
            from chronos import BaseChronosPipeline
            from src.config import DISPOSITIVO, hilos_torch

            torch.set_num_threads(hilos_torch())
            self._pipe = BaseChronosPipeline.from_pretrained(
                self.modelo_id, device_map=DISPOSITIVO, torch_dtype=torch.float32)
        return self._pipe

    def __getstate__(self):  # no serializar los pesos: se descargan por modelo_id
        d = self.__dict__.copy()
        d.pop("_pipe", None)
        return d

    def predict(self, X):
        import torch

        series, pos = self._series()
        s, t = _indices(X, pos)
        L = self.contexto
        ctx = np.zeros((len(X), L), dtype="float32")
        for j in range(L):  # ventana [t-L+1, t]; antes del inicio de la serie -> 0
            tt = t - (L - 1) + j
            ok = tt >= 0
            ctx[ok, j] = series[s[ok], tt[ok]]
        pipe = self._pipeline()
        out = np.empty(len(X), dtype="float32")
        with torch.inference_mode():
            for i in range(0, len(X), self.lote):
                q, _ = pipe.predict_quantiles(torch.from_numpy(ctx[i:i + self.lote]),
                                              prediction_length=4, quantile_levels=[0.5])
                out[i:i + self.lote] = q[..., 0].sum(dim=1).clamp(min=0).float().cpu().numpy()
        return out


def cortes_chronos(cortes, n: int | None = None, semilla: int = 42):
    """Las MISMAS filas al azar por pliegue para Chronos y para su comparacion justa."""
    from src.config import CHRONOS_FILAS

    n = CHRONOS_FILAS if n is None else n
    rng = np.random.default_rng(semilla)
    return [(rng.choice(tr, min(n, len(tr)), replace=False), rng.choice(va, min(n, len(va)), replace=False))
            for tr, va in cortes]


# ------------------------------------------------------------------- LLM
PROMPT = """Eres un analista de operaciones del sistema de bicicletas compartidas Ecobici \
(Ciudad de Mexico). Debes pronosticar cuantas bicicletas SALDRAN de una estacion en los \
proximos 60 minutos.

Estacion: {estacion} (capacidad {capacidad} anclajes)
Momento de la prediccion: {dia} {fecha}, al cierre de la franja {hora}{feriado}
Salidas en las ultimas 8 franjas de 15 min (la mas reciente al final): {ultimas}
Salidas en los mismos 60 min de AYER: {ayer}
Salidas en los mismos 60 min de hace UNA SEMANA: {semana}
Promedio historico de salidas en esos 60 min para esta estacion y tipo de dia: {perfil:.2f}

Responde SOLO con JSON: {{"salidas_prox_60m": <numero entero>}}"""

DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]


def construir_prompt(fila: pd.Series, series: np.ndarray, pos: dict, perfil: float) -> str:
    s, t = _indices(fila.to_frame().T, pos)
    s, t = int(s[0]), int(t[0])
    ult = series[s, max(0, t - 7):t + 1].astype(int).tolist()
    ayer = int(series[s, t - 96 + 1:t - 96 + 5].sum()) if t >= 96 else "sin dato"
    semana = int(series[s, t - 672 + 1:t - 672 + 5].sum()) if t >= 672 else "sin dato"
    f = pd.Timestamp(fila["fecha"])
    fk = int(fila["franja_key"])
    return PROMPT.format(
        estacion=fila["estacion_codigo"], capacidad=int(fila["capacidad_actual"]),
        dia=DIAS[f.dayofweek], fecha=f.date(), hora=f"{fk // 4:02d}:{(fk % 4) * 15:02d}",
        feriado=" (feriado)" if fila.get("es_feriado", 0) == 1 else "",
        ultimas=ult, ayer=ayer, semana=semana, perfil=perfil)


def predecir_llm(filas: pd.DataFrame, perfiles: np.ndarray, modelo: str,
                 pausa: float = 4.5, ruta_series: str = str(RUTA_SERIES)) -> pd.DataFrame:
    """Una llamada por fila a Gemini (temperatura 0). Devuelve prediccion y latencia."""
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    load_dotenv(RAIZ / ".env", override=False)
    clave = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY ")
    cliente = genai.Client(api_key=clave.strip(), http_options=types.HttpOptions(
        timeout=30_000, retry_options=types.HttpRetryOptions(attempts=1)))  # 30 s; reintentos abajo
    series, pos = _cargar(ruta_series)
    res = []
    for (_, fila), perfil in zip(filas.iterrows(), perfiles):
        prompt = construir_prompt(fila, series, pos, float(perfil))
        t0 = time.perf_counter()
        pred, texto = np.nan, ""
        for intento in range(4):
            try:
                r = cliente.models.generate_content(
                    model=modelo, contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0, response_mime_type="application/json"))
                texto = r.text or ""
                pred = _numero(json.loads(texto))
                break
            except Exception as e:  # limite de cuota o JSON malformado
                texto = f"{type(e).__name__}: {e}"[:300]
                time.sleep(pausa * (intento + 2))
        res.append({"prediccion": pred, "respuesta": texto,
                    "seg": time.perf_counter() - t0, "prompt": prompt})
        time.sleep(pausa)
    return pd.DataFrame(res, index=filas.index)


def _numero(obj) -> float:
    """Valor numerico de la respuesta JSON. Se lee el VALOR, no el texto: la clave
    'salidas_prox_60m' contiene un 60 que una regex sobre el texto tomaria por la prediccion."""
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return float(obj)
    if isinstance(obj, dict):
        for v in obj.values():
            x = _numero(v)
            if not np.isnan(x):
                return x
    if isinstance(obj, list) and obj:
        return _numero(obj[0])
    if isinstance(obj, str):
        m = re.search(r"-?\d+(\.\d+)?", obj)
        return float(m.group()) if m else np.nan
    return np.nan


def _cargar(ruta: str):
    z = np.load(ruta, allow_pickle=False)
    return z["series"], {e: i for i, e in enumerate(z["estaciones"])}
