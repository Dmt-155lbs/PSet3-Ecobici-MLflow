"""Configuracion de la corrida (v1 = laptop con muestras, v2 = servidor con todos los datos).

Todo se controla con variables de entorno para que el MISMO codigo y los MISMOS
notebooks sirvan en ambos casos. Sin variables, los valores son los de la v1.

    PSET_FRAC_DEV       fraccion de filas por dia para candidatos y tuning   (v1 0.04 | v2 1.0)
    PSET_FRAC_FINAL     fraccion para reentrenar champion/challenger          (v1 0.20 | v2 1.0)
    PSET_HILOS          hilos por proceso (n_jobs de sklearn/LightGBM/torch)  (v1 -1   | v2 16..32)
    PSET_DISPOSITIVO    'cpu' o 'cuda' para Chronos                           (v1 cpu  | v2 cuda)
    PSET_CHRONOS_FILAS  filas por pliegue en las que se evalua Chronos        (v1 1e4  | v2 2e5)
    PSET_N_CONFIGS      configuraciones de Optuna por modelo                   (30)
    PSET_LLM_FILAS      filas para la prueba del LLM por prompting              (60)
    PSET_EXPERIMENTO / PSET_MODELO  nombres del experimento y del modelo registrado (pruebas)
    PSET_TUNING_SOLO_LEER  1 = el notebook 04 no evalua configuraciones nuevas: solo lee
                        los estudios que dejaron los procesos paralelos (scripts/v2_tuning.py)
"""
import os


def _f(nombre, defecto):
    v = os.environ.get(nombre)
    return type(defecto)(float(v)) if v not in (None, "") else defecto


VERSION = os.environ.get("PSET_VERSION", "v1")
FRAC_DEV = _f("PSET_FRAC_DEV", 0.04)
FRAC_FINAL = _f("PSET_FRAC_FINAL", 0.20)
HILOS = _f("PSET_HILOS", -1)
DISPOSITIVO = os.environ.get("PSET_DISPOSITIVO", "cpu")
CHRONOS_FILAS = _f("PSET_CHRONOS_FILAS", 10_000)
N_CONFIGS = _f("PSET_N_CONFIGS", 30)
TUNING_SOLO_LEER = os.environ.get("PSET_TUNING_SOLO_LEER", "0") == "1"
LLM_FILAS = _f("PSET_LLM_FILAS", 60)


def hilos_torch() -> int:
    return HILOS if HILOS > 0 else (os.cpu_count() or 4)
