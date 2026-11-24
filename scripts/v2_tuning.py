"""v2: busqueda de hiperparametros de UN modelo (un proceso por modelo, en paralelo).

Usa la misma funcion que el notebook 04 (src/tuning.py) y el mismo estudio de
Optuna en SQLite; despues el notebook 04 corre con PSET_TUNING_SOLO_LEER=1 y
solo lee los resultados. Si el proceso se cae, al relanzarlo continua donde quedo.

Uso (desde la raiz del repo):  python scripts/v2_tuning.py lightgbm|random_forest|mlp
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_CONFIGS  # noqa: E402
from src.datos import (TARGET, cargar_obt, cortes_temporales, metadatos_dataset,  # noqa: E402
                       muestra_desarrollo, separar_train_test)
from src.tracking import configurar  # noqa: E402
from src.tuning import defaults_candidatos, tunear  # noqa: E402


def main(familia: str) -> None:
    exp_id = configurar()
    train, _ = separar_train_test(cargar_obt())
    dev = muestra_desarrollo(train)
    del train
    y = dev[TARGET].to_numpy(dtype="float64")
    cortes = cortes_temporales(dev["fecha"])
    meta = metadatos_dataset(dev, "desarrollo")
    defaults = defaults_candidatos(exp_id, meta["datos_hash"])
    if familia not in defaults.index:
        raise SystemExit(f"falta la corrida candidata de {familia} con hash {meta['datos_hash']}")
    tunear(familia, dev, y, cortes, meta, defaults, n_configs=N_CONFIGS)


if __name__ == "__main__":
    main(sys.argv[1])
