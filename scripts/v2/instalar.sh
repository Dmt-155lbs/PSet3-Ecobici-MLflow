#!/usr/bin/env bash
# Instala el entorno de la v2 en el contenedor (una sola vez; idempotente).
#   - micromamba (el binario que ya existe en el contenedor), entorno propio en /home/dmartinez/pset3
#   - Python 3.12 + requirements.txt (MLflow con backend SQLite, sin Docker)
# No usa pip del sistema, ni apt, ni edita .bashrc.
set -euo pipefail
source "$(dirname "$0")/entorno.sh"
mkdir -p "$PSET_RAIZ"/{cache,logs} "$MAMBA_PKGS_DIRS"

if [ ! -x "$MICROMAMBA" ]; then
  echo "No encuentro micromamba en $MICROMAMBA (define MICROMAMBA=/ruta/al/binario)"; exit 1
fi
if [ ! -d "$MAMBA_ROOT_PREFIX/envs/pset3" ]; then
  "$MICROMAMBA" create -y -n pset3 -c conda-forge python=3.12 pip
fi
activar
pip install -r "$PSET_REPO/requirements.txt"
python - <<'EOF'
import torch, sklearn, lightgbm, mlflow
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "| sklearn", sklearn.__version__,
      "| lightgbm", lightgbm.__version__, "| mlflow", mlflow.__version__)
EOF
pip freeze > "$PSET_RAIZ/logs/pip_freeze_v2.txt"
echo "Entorno listo."
