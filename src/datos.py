"""Acceso a los datos del PSet #3: OBT en Snowflake -> DataFrame local.

Todo lo que un notebook necesita saber sobre los datos sale de aqui:

    cargar_obt()            lee la OBT (con cache local en Parquet)
    metadatos_dataset(df)   tabla de origen, fecha de corte y hash -> MLflow
    separar_train_test(df)  la UNICA division train / test del proyecto
    muestra_desarrollo(df)  submuestra para candidatos y tuning
    cortes_temporales(...)  esquema de CV temporal por dia, con hueco

La OBT es ECOBICI.OBT.OBT_ESTACION_VENTANA, construida por el pipeline del
PSet #2 (dbt + Spark). Grain: estacion x dia x franja de 15 minutos.

La fila t describe lo que se sabe AL CIERRE de la franja t. Los rezagos miran
solo hacia atras (lag / rowsBetween(-k, -1)) y los objetivos y_* suman las
franjas t+1 .. t+4. Por eso cualquier columna que no empiece con y_ existe en
el momento de predecir, excepto las que se excluyen explicitamente en
src/pipeline.py (ver COLUMNAS_EXCLUIDAS alli).
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
TABLA_OBT = "ECOBICI.OBT.OBT_ESTACION_VENTANA"

# Periodo del proyecto (14 meses publicados por Ecobici al 22-nov-2026)
INICIO = "2025-09-01"
FIN = "2026-10-31"
# Hold-out: el ultimo mes completo. Contiene los unicos dias en que hay viajes
# publicados Y snapshots GBFS de la VM (26 al 31 de octubre), que es donde se
# puede medir la metrica operativa (recall@k de estados criticos).
INICIO_TEST = "2026-10-01"

SEMILLA = 42

# Columnas que se leen de la OBT. Se leen explicitamente (no SELECT *) para
# que un cambio en la OBT no altere el experimento sin que nadie lo note.
COLUMNAS = [
    # llaves e identificacion
    "estacion_codigo", "fecha", "franja_key", "hora",
    # atributos de la estacion (estaticos)
    "latitud", "longitud", "capacidad_actual", "tamano", "es_estacion_doble",
    # calendario
    "dia_semana", "es_fin_de_semana", "es_feriado", "es_dia_laboral",
    "periodo_del_dia", "es_hora_pico",
    # flujo observado en la franja t (ya ocurrio al cierre de t)
    "salidas", "llegadas",
    # rezagos (solo pasado)
    "salidas_lag_15m", "llegadas_lag_15m",
    "salidas_ultima_hora", "llegadas_ultima_hora",
    "salidas_mismo_momento_ayer",
    "salidas_mismo_momento_semana_pasada", "llegadas_mismo_momento_semana_pasada",
    # inventario GBFS al cierre de t (solo existe en dias con captura)
    "bicis_al_cierre", "anclajes_al_cierre", "capacidad_en_snapshot",
    "tuvo_estado_critico", "n_snapshots", "pct_tiempo_vacia", "pct_tiempo_llena",
    "salidas_censuradas", "llegadas_censuradas",
    # objetivos (futuro: t+1 .. t+4)
    "y_salidas_prox_60m", "y_llegadas_prox_60m", "y_critica_prox_60m",
]

TARGET = "y_salidas_prox_60m"


# --------------------------------------------------------------- Snowflake
def _leer_env() -> None:
    """Carga el .env del repo (no versionado) en os.environ."""
    from dotenv import load_dotenv

    load_dotenv(RAIZ / ".env", override=False)


def conectar():
    import snowflake.connector

    _leer_env()
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        role=os.environ.get("SNOWFLAKE_ROLE"),
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"),
        database=os.environ.get("SNOWFLAKE_DATABASE", "ECOBICI"),
        schema="OBT",
        login_timeout=60,
        network_timeout=600,
    )


def consulta(sql: str) -> pd.DataFrame:
    """Ejecuta una consulta de lectura y devuelve un DataFrame (columnas en minuscula)."""
    cn = conectar()
    try:
        cur = cn.cursor()
        cur.execute(sql)
        df = cur.fetch_pandas_all()
    finally:
        cn.close()
    df.columns = [c.lower() for c in df.columns]
    return df


def _compactar(df: pd.DataFrame) -> pd.DataFrame:
    """float32 / int16 / category: la OBT completa cabe en ~4 GB de RAM."""
    for c in df.columns:
        s = df[c]
        if c == "fecha":
            df[c] = pd.to_datetime(s)
        elif c in ("estacion_codigo", "tamano", "periodo_del_dia"):
            df[c] = s.astype("category")
        elif pd.api.types.is_numeric_dtype(s) and s.dtype != bool:
            df[c] = s.astype("float32")
        else:  # booleanos de Snowflake (con nulos llegan como object) -> 0/1/NaN
            df[c] = pd.to_numeric(s.map({True: 1, False: 0}).where(s.notna()),
                                  errors="coerce").astype("float32")
    return df


def cargar_obt(refrescar: bool = False) -> pd.DataFrame:
    """Lee la OBT del periodo del proyecto. Usa cache Parquet salvo refrescar=True.

    El cache es solo para no pagar warehouse en cada Restart & Run All; su
    contenido es identico a la tabla (mismo hash) y se regenera con refrescar=True.
    """
    DIR_DATOS.mkdir(exist_ok=True)
    cache = DIR_DATOS / "obt.parquet"
    meta = DIR_DATOS / "obt_meta.json"
    if cache.exists() and meta.exists() and not refrescar:
        return pd.read_parquet(cache)

    cols = ", ".join(COLUMNAS)
    sql = f"""
        SELECT {cols}
        FROM {TABLA_OBT}
        WHERE fecha BETWEEN '{INICIO}' AND '{FIN}'
        ORDER BY estacion_codigo, fecha, franja_key
    """
    cn = conectar()
    partes = []
    try:
        cur = cn.cursor()
        cur.execute(sql)
        for lote in cur.fetch_pandas_batches():
            lote.columns = [c.lower() for c in lote.columns]
            partes.append(_compactar(lote))
        cur.execute(f"SELECT MAX(construido_en) FROM {TABLA_OBT}")
        construido_en = str(cur.fetchone()[0])
    finally:
        cn.close()

    df = pd.concat(partes, ignore_index=True)
    for c in ("estacion_codigo", "tamano", "periodo_del_dia"):
        df[c] = df[c].astype(str).astype("category")
    df.to_parquet(cache, index=False)
    meta.write_text(json.dumps({
        "tabla_origen": TABLA_OBT,
        "obt_construida_en": construido_en,
        "extraido_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1), encoding="utf-8")
    return df


# ------------------------------------------------------- trazabilidad
def huella(df: pd.DataFrame) -> str:
    """Hash determinista del contenido (orden de filas incluido): sha256, 16 hex."""
    h = pd.util.hash_pandas_object(df, index=False).values
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]


def metadatos_dataset(df: pd.DataFrame, nombre: str) -> dict:
    """Lo que cada corrida de MLflow registra sobre sus datos."""
    meta = {}
    ruta = DIR_DATOS / "obt_meta.json"
    if ruta.exists():
        meta = json.loads(ruta.read_text(encoding="utf-8"))
    return {
        "datos_tabla_origen": TABLA_OBT,
        "datos_fecha_corte": str(pd.to_datetime(df["fecha"]).max().date()),
        "datos_fecha_inicio": str(pd.to_datetime(df["fecha"]).min().date()),
        "datos_obt_construida_en": meta.get("obt_construida_en", "?"),
        "datos_conjunto": nombre,
        "datos_filas": int(len(df)),
        "datos_hash": huella(df),
    }


# ------------------------------------------------------------- division
def separar_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """La unica division del proyecto.

    train: 2025-09-01 .. 2026-09-29
    test : 2026-10-01 .. 2026-10-31   (se usa UNA vez, en 05_seleccion)

    El 30 de septiembre se descarta (purga): el objetivo de sus ultimas franjas
    suma viajes del 1 de octubre, y dejarlo filtraria el test al entrenamiento.
    Tambien se descartan las filas sin objetivo (final de la serie).
    """
    df = df[df[TARGET].notna()]
    fin_train = pd.Timestamp(INICIO_TEST) - pd.Timedelta(days=1)
    train = df[df["fecha"] < fin_train]
    test = df[df["fecha"] >= pd.Timestamp(INICIO_TEST)]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def muestra_desarrollo(train: pd.DataFrame, frac: float | None = None,
                       semilla: int = SEMILLA) -> pd.DataFrame:
    """Submuestra para candidatos y tuning: frac de las filas DE CADA DIA.

    Por que se puede muestrear filas sueltas: los rezagos ya vienen calculados
    en la OBT sobre la serie completa, asi que cada fila es autosuficiente y
    muestrearla no rompe ninguna feature. Muestrear por dia (y no globalmente)
    garantiza que todos los dias, meses, feriados, estaciones y horas sigan
    representados. Se ordena por tiempo para que la CV temporal sea valida.
    """
    from src.config import FRAC_DEV

    frac = FRAC_DEV if frac is None else frac
    if frac >= 1:  # v2: todo el train (mismo orden que la muestra)
        return train.sort_values(["fecha", "franja_key", "estacion_codigo"]).reset_index(drop=True)
    m = (train.groupby("fecha", group_keys=False, observed=True)
              .sample(frac=frac, random_state=semilla))
    return m.sort_values(["fecha", "franja_key", "estacion_codigo"]).reset_index(drop=True)


def cortes_temporales(fechas: pd.Series, n_splits: int = 3,
                      gap_dias: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    """TimeSeriesSplit aplicado a DIAS, no a filas.

    TimeSeriesSplit directo sobre filas cortaria a la mitad de un dia y mezclaria
    estaciones de la misma franja en train y validacion. Aqui se parte la lista
    de dias unicos y cada pliegue toma todas las filas de sus dias. gap_dias deja
    un dia sin usar entre train y validacion: el objetivo mira 60 min hacia
    adelante, asi que las ultimas franjas del train no ven la validacion.
    """
    from sklearn.model_selection import TimeSeriesSplit

    f = pd.to_datetime(fechas).to_numpy(dtype="datetime64[ns]")
    dias = np.unique(f)
    cortes = []
    for idx_tr, idx_va in TimeSeriesSplit(n_splits=n_splits, gap=gap_dias).split(dias):
        tr = np.flatnonzero(np.isin(f, dias[idx_tr]))
        va = np.flatnonzero(np.isin(f, dias[idx_va]))
        cortes.append((tr, va))
    return cortes
