"""Carga masiva del GBFS capturado fuera de Kestra a la capa Bronze.

Contexto: la cuenta de Snowflake del PSet 2 vencio y el colector de Kestra
dejo de correr. Mientras tanto el feed GBFS se siguio capturando cada 2 minutos
por dos vias independientes (ver datos_ecobici/captura):

    vm     -> VM de Oracle Cloud, 24/7          -> raw/gbfs_vm   (fuente principal)
    local  -> tarea programada de la laptop     -> raw/gbfs      (contraste)

Ambas escriben el MISMO formato que el colector del PSet 2 (una linea JSON con
FEED, SNAPSHOT_TS, LAST_UPDATED, TTL, N_ESTACIONES, PAYLOAD), asi que se cargan
con el mismo contrato Bronze:

    vm    -> BRONZE.RAW_GBFS        (la que consume dbt: stg_gbfs_*)
    local -> BRONZE.RAW_GBFS_LOCAL  (solo para el contraste del EDA)

Se cargan en tablas separadas a proposito: mezclar dos capturas del mismo feed
duplicaria snapshots y la comparacion entre ambas es un hallazgo en si mismo.

Eficiencia: ~27 mil archivos de 10-250 KB. Un PUT por archivo tardaria horas.
Se concatenan por dia y feed en un NDJSON comprimido (un PUT por dia) y un solo
COPY INTO carga todo. El nombre del archivo original se conserva en
_ARCHIVO_ORIGEN para trazabilidad.

Idempotente: cada tabla se vacia antes de cargar.

Uso (dentro de la imagen pset2-ingesta):
    python cargar_gbfs_historico.py --raiz /datos/raw --fuente vm
    python cargar_gbfs_historico.py --raiz /datos/raw --fuente local
"""
import argparse
import gzip
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/app")
from sf import conectar, log  # noqa: E402

DESTINOS = {
    "vm": ("gbfs_vm", "BRONZE.RAW_GBFS"),
    "local": ("gbfs", "BRONZE.RAW_GBFS_LOCAL"),
}

DDL = """
CREATE TABLE IF NOT EXISTS {tabla} (
    FEED           VARCHAR,
    SNAPSHOT_TS    TIMESTAMP_NTZ,
    LAST_UPDATED   NUMBER,
    TTL            NUMBER,
    N_ESTACIONES   NUMBER,
    PAYLOAD        VARIANT,
    _ARCHIVO_ORIGEN VARCHAR,
    _INGESTADO_EN  TIMESTAMP_NTZ
)
COMMENT = 'Bronze: respuesta cruda del feed GBFS, una fila por llamada a la API.'
"""


def agrupar(carpeta: Path) -> dict[tuple[str, str], list[Path]]:
    grupos: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for f in carpeta.glob("feed=*/fecha=*/hora=*/*.json.gz"):
        feed = f.parts[-4].split("=", 1)[1]
        fecha = f.parts[-3].split("=", 1)[1]
        grupos[(feed, fecha)].append(f)
    return grupos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--fuente", choices=list(DESTINOS), required=True)
    args = ap.parse_args()

    sub, tabla = DESTINOS[args.fuente]
    grupos = agrupar(Path(args.raiz) / sub)
    n_archivos = sum(len(v) for v in grupos.values())
    log(f"{args.fuente}: {n_archivos:,} archivos en {len(grupos)} grupos dia-feed -> {tabla}")

    stage = f"BRONZE.STG_GBFS_HIST_{args.fuente.upper()}"
    cn = conectar("BRONZE")
    cur = cn.cursor()
    try:
        cur.execute(DDL.format(tabla=tabla))
        cur.execute(f"CREATE OR REPLACE STAGE {stage}")
        with tempfile.TemporaryDirectory() as tmp:
            for (feed, fecha), archivos in sorted(grupos.items()):
                destino = Path(tmp) / f"{feed}_{fecha}.json.gz"
                malos = 0
                with gzip.open(destino, "wt", encoding="utf-8") as out:
                    for a in sorted(archivos):
                        try:
                            for linea in gzip.open(a, "rt", encoding="utf-8"):
                                if linea.strip():
                                    fila = json.loads(linea)
                                    fila["_ARCHIVO_ORIGEN"] = a.name
                                    out.write(json.dumps(fila, ensure_ascii=False) + "\n")
                        except Exception:  # archivo truncado por un corte de red
                            malos += 1
                cur.execute(
                    f"PUT 'file://{destino.as_posix()}' '@{stage}' "
                    f"AUTO_COMPRESS=FALSE OVERWRITE=TRUE"
                )
                log(f"  PUT {feed} {fecha}: {len(archivos)} snapshots"
                    + (f" ({malos} ilegibles)" if malos else ""))
                destino.unlink()

        cur.execute(f"TRUNCATE TABLE {tabla}")
        t0 = time.time()
        cur.execute(f"""
            COPY INTO {tabla}
            FROM (
                SELECT $1:FEED::VARCHAR, $1:SNAPSHOT_TS::TIMESTAMP_NTZ,
                       $1:LAST_UPDATED::NUMBER, $1:TTL::NUMBER,
                       $1:N_ESTACIONES::NUMBER, $1:PAYLOAD,
                       $1:_ARCHIVO_ORIGEN::VARCHAR, CURRENT_TIMESTAMP()
                FROM @{stage}
            )
            FILE_FORMAT = (TYPE = JSON)
            ON_ERROR = 'CONTINUE'
        """)
        log(f"COPY INTO en {time.time() - t0:.1f}s")
        cur.execute(f"""
            SELECT FEED, COUNT(*), MIN(SNAPSHOT_TS), MAX(SNAPSHOT_TS)
            FROM {tabla} GROUP BY FEED ORDER BY FEED
        """)
        for r in cur.fetchall():
            log(f"  {tabla} {r[0]}: {r[1]:,} snapshots | {r[2]} .. {r[3]}")
        cur.execute(f"DROP STAGE {stage}")
    finally:
        cur.close()
        cn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
