# Variables comunes de la v2 en el servidor (se carga con `source scripts/v2/entorno.sh`).
# Todo vive dentro de /home/dmartinez/pset3: no toca el sistema ni el proyecto de la tesis.
export PSET_RAIZ=/home/dmartinez/pset3
export PSET_REPO=$PSET_RAIZ/repo
export MAMBA_ROOT_PREFIX=$PSET_RAIZ/mamba
export MAMBA_PKGS_DIRS=$PSET_RAIZ/cache/mamba-pkgs
export PIP_CACHE_DIR=$PSET_RAIZ/cache/pip
export HF_HOME=$PSET_RAIZ/cache/hf
export TORCH_HOME=$PSET_RAIZ/cache/torch
export MPLBACKEND=Agg
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1  # los print de los scripts llegan al log al momento (si no, solo al salir)
export MICROMAMBA=${MICROMAMBA:-/home/dmartinez/mantaid/envs/bin/micromamba}

# Configuracion de la v2 (ver src/config.py)
export PSET_VERSION=v2
export PSET_FRAC_DEV=1.0
export PSET_FRAC_FINAL=1.0
export PSET_DISPOSITIVO=cuda
export PSET_CHRONOS_FILAS=200000
export PSET_N_CONFIGS=30
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

# Presupuesto de CPU: 64 hilos en total (servidor compartido)
export PSET_HILOS_TOTAL=64
# Fecha de corte: si el tuning sigue corriendo a esta hora, se detiene y se cierra con lo que haya
export PSET_CORTE="2026-11-28 12:00"
# Guardian de disco: pausa todo por debajo de este espacio libre (GB)
export PSET_DISCO_MIN_GB=300

activar() {
  eval "$("$MICROMAMBA" shell hook -s bash)"
  micromamba activate "$MAMBA_ROOT_PREFIX/envs/pset3"
}

# Limita los hilos de un proceso (BLAS, OpenMP, sklearn, LightGBM, torch)
hilos() {
  export OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 NUMEXPR_NUM_THREADS=$1 PSET_HILOS=$1
}
