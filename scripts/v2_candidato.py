"""v2: entrena en paralelo los candidatos del notebook 03 (un proceso por grupo).

Registra EXACTAMENTE las mismas corridas que el notebook 03 (mismo nombre, fase,
parametros y hash de datos). Despues, el notebook 03 las encuentra en MLflow y
las reanuda en segundos: su salida guardada es la evidencia y el trabajo pesado
corrio aqui, en paralelo.

Uso (desde la raiz del repo):  python scripts/v2_candidato.py ligeros|random_forest|mlp|chronos_bolt
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline as P  # noqa: E402
from src.config import CHRONOS_FILAS  # noqa: E402
from src.datos import (TARGET, cargar_obt, cortes_temporales, metadatos_dataset,  # noqa: E402
                       muestra_desarrollo, separar_train_test)
from src.fundacionales import cortes_chronos  # noqa: E402
from src.tracking import configurar, registrar_corrida  # noqa: E402

GRUPOS = {
    "ligeros": [("baseline_dummy_mediana", "dummy", {"strategy": "median"}, "baseline"),
                ("baseline_perfil_estacional", "perfil_estacional", {"m": 10.0}, "baseline"),
                ("baseline_perfil_costo", "perfil_costo", {"m": 10.0}, "baseline"),
                ("candidato_ridge", "ridge", None, "candidato"),
                ("candidato_lightgbm", "lightgbm", None, "candidato")],
    "random_forest": [("candidato_random_forest", "random_forest", None, "candidato")],
    "mlp": [("candidato_mlp", "mlp", None, "candidato")],
    "chronos_bolt": [("candidato_chronos_bolt", "chronos_bolt", None, "candidato")],
}


def main(grupo: str) -> None:
    configurar()
    train, _ = separar_train_test(cargar_obt())
    dev = muestra_desarrollo(train)
    del train
    y = dev[TARGET].to_numpy(dtype="float64")
    cortes = cortes_temporales(dev["fecha"])
    meta = metadatos_dataset(dev, "desarrollo")
    print(f"[{grupo}] filas {len(dev):,} | hash {meta['datos_hash']}", flush=True)
    for nombre, familia, params, fase in GRUPOS[grupo]:
        t0 = time.time()
        if familia == "chronos_bolt":
            _, res, _ = registrar_corrida(
                nombre, familia, P.crear_pipeline(familia), dev, y, cortes_chronos(cortes), meta,
                fase=fase, n_eval_train=CHRONOS_FILAS,
                params={"modelo_id": "amazon/chronos-bolt-small", "contexto": 672,
                        "filas_por_pliegue": CHRONOS_FILAS},
                tags_extra={"evaluacion": f"{CHRONOS_FILAS} filas por pliegue"})
        else:
            p = params if params is not None else {}
            _, res, _ = registrar_corrida(nombre, familia, P.crear_pipeline(familia, **p), dev, y, cortes,
                                          meta, fase=fase, params=params if params is not None else {"defaults": True})
        print(f"[{grupo}] {nombre}: CV MAE {res['cv_mae_media']:.4f} | costo {res['cv_costo_asimetrico_media']:.4f}"
              f" | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
