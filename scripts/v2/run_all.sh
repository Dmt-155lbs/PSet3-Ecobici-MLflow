#!/usr/bin/env bash
# Orquestador de la v2 (100 % de los datos) en el contenedor. Correr DENTRO de tmux:
#     tmux new -s pset3 'bash scripts/v2/run_all.sh'
# Es idempotente: si se corta (o se reinicia el contenedor), se vuelve a lanzar igual y
# salta lo que ya termino (marcas en $PSET_RAIZ/estado/ + reanudacion de MLflow y Optuna).
#
# Pasos:
#   1. MLflow (SQLite + artefactos)                 4. tuning en paralelo: top 3, un proceso c/u
#   2. notebooks 01 y 02                            5. notebooks 03 (reanuda), 04 (solo lee), 05
#   3. candidatos en paralelo (ligeros, RF, MLP,    6. resumen final
#      Chronos en GPU)
# Presupuesto: 64 hilos en total. Guardian de disco: pausa todo si quedan < PSET_DISCO_MIN_GB.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/v2/entorno.sh
activar
EST=$PSET_RAIZ/estado; LOG=$PSET_RAIZ/logs; mkdir -p "$EST" "$LOG"
STATUS=$PSET_RAIZ/STATUS.md

nota() { echo "$(date '+%Y-%m-%d %H:%M') $*" | tee -a "$STATUS"; }

# ------------------------------------------------------------ guardian de disco
guardian() {
  while true; do
    libre=$(df -BG --output=avail /home/dmartinez | tail -1 | tr -dc '0-9')
    pids=$(pgrep -f "scripts/v2_|nbconvert --to notebook --execute" || true)
    if [ "${libre:-0}" -lt "$PSET_DISCO_MIN_GB" ]; then
      [ -n "$pids" ] && kill -STOP $pids 2>/dev/null && nota "PAUSA: quedan ${libre} GB libres en disco (< $PSET_DISCO_MIN_GB)"
    elif [ "${libre:-0}" -gt $((PSET_DISCO_MIN_GB + 50)) ] && [ -n "$pids" ]; then
      kill -CONT $pids 2>/dev/null || true
    fi
    sleep 120
  done
}
guardian & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

# ------------------------------------------------- un paso con marca y reintentos
paso() {  # paso <nombre> <hilos> <comando...>
  local nombre=$1 h=$2; shift 2
  if [ -f "$EST/$nombre.ok" ]; then return 0; fi
  for intento in 1 2 3; do
    nota "inicia $nombre (intento $intento, $h hilos)"
    ( hilos "$h"; "$@" ) >> "$LOG/$nombre.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then touch "$EST/$nombre.ok"; nota "OK $nombre"; return 0; fi
    if [ -f "$EST/CORTE" ] && [[ $nombre == tuning_* ]]; then return 0; fi  # detenido a proposito
    nota "FALLO $nombre (codigo $rc) - ver $LOG/$nombre.log"
    bash scripts/v2/mlflow.sh >/dev/null 2>&1 || true   # por si el servidor se cayo
    sleep 60
  done
  touch "$EST/$nombre.fallo"; nota "ABANDONADO $nombre tras 3 intentos: requiere revision"
  return 1
}

# El contenedor trae /etc/ipython/ipython_config.py de Colab (kernel_class google.colab y la
# extension google.colab como fatal); sin google.colab el kernel muere. Se anula por linea de comandos.
KERNEL_ARGS='["--IPKernelApp.kernel_class=ipykernel.ipkernel.IPythonKernel","--InteractiveShellApp.reraise_ipython_extension_failures=False"]'
nb() { (cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
          "--ExecutePreprocessor.extra_arguments=$KERNEL_ARGS" "$1"); }

# commit por fase: solo notebooks ejecutados y docs (datos, MLflow y .env estan en .gitignore).
# Sin push: lo hace Daniel. Si no hay cambios o git falla, no detiene la corrida.
commit_fase() {  # commit_fase <mensaje>
  git add notebooks docs 2>/dev/null
  if ! git diff --cached --quiet; then
    git commit -q -m "$1" && nota "commit: $1 ($(git rev-parse --short HEAD))" || nota "AVISO: no pude hacer commit de: $1"
  fi
}

gpu_libre() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1; }

nota "=== run_all v2 (commit $(git rev-parse --short HEAD)) ==="
bash scripts/v2/mlflow.sh || { nota "FALLO: no levanta MLflow"; exit 1; }

# 2. EDA y features (construye la serie de Chronos)
paso nb01 32 nb 01_eda.ipynb || exit 1
paso nb02 32 nb 02_features.ipynb || exit 1
commit_fase "v2 Fases 1-2: EDA y features ejecutados con el 100 % de los datos"

# 3. candidatos en paralelo (8 + 32 + 16 + 8 = 64 hilos)
# El experimento se crea aqui, una sola vez: si lo crean 4 procesos a la vez, alguno termina
# registrando en el experimento Default (0) y defaults_candidatos ya no lo ve (paso con el RF).
python -c "from src.tracking import configurar; print('experimento', configurar())" >> "$LOG/experimento.log" 2>&1 \
  || { nota "FALLO: no pude crear el experimento de MLflow"; exit 1; }
# OJO: `wait` sin argumentos tambien esperaria al guardian (bucle infinito): se espera por PID.
CAND=()
paso cand_ligeros 8 python scripts/v2_candidato.py ligeros & CAND+=($!)
paso cand_random_forest 32 python scripts/v2_candidato.py random_forest & CAND+=($!)
paso cand_mlp 16 python scripts/v2_candidato.py mlp & CAND+=($!)
( export CUDA_VISIBLE_DEVICES=$(gpu_libre); paso cand_chronos 8 python scripts/v2_candidato.py chronos_bolt ) & CAND+=($!)
wait "${CAND[@]}"
for g in ligeros random_forest mlp; do [ -f "$EST/cand_$g.ok" ] || { nota "faltan candidatos: me detengo"; exit 1; }; done

# 4. tuning en paralelo del top 3 (por CV MAE de los candidatos), con fecha de corte
TOP3=$(python - <<'EOF'
from src.tracking import configurar
from src.tuning import defaults_candidatos
from src.datos import cargar_obt, separar_train_test, muestra_desarrollo, metadatos_dataset
exp = configurar()
dev = muestra_desarrollo(separar_train_test(cargar_obt())[0])
print(" ".join(defaults_candidatos(exp, metadatos_dataset(dev, "desarrollo")["datos_hash"]).index[:3]))
EOF
)
nota "top 3 para tuning: $TOP3"
declare -A H=( [lightgbm]=16 [random_forest]=32 [mlp]=16 [ridge]=4 )
PIDS=()
for f in $TOP3; do paso "tuning_$f" "${H[$f]}" python scripts/v2_tuning.py "$f" & PIDS+=($!); done
corte=$(date -d "$PSET_CORTE" +%s)
while pgrep -f "scripts/v2_tuning.py" >/dev/null; do
  if [ "$(date +%s)" -ge "$corte" ]; then
    nota "CORTE $PSET_CORTE: detengo el tuning y sigo con las configuraciones completas"
    touch "$EST/CORTE"; pkill -TERM -f "scripts/v2_tuning.py"; sleep 30
    for f in $TOP3; do touch "$EST/tuning_$f.ok"; done
    break
  fi
  sleep 300
done
[ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"

# 5. notebooks finales (todo el CPU del presupuesto, uno a la vez)
paso nb03 64 nb 03_baseline_candidatos.ipynb || exit 1
commit_fase "v2 Fase 3: baselines, candidatos y curva de aprendizaje con el 100 % de los datos"
( export PSET_TUNING_SOLO_LEER=1; paso nb04 64 nb 04_tuning.ipynb ) || exit 1
commit_fase "v2 Fase 4: tuning con Optuna (30 configuraciones por modelo)"
paso nb05 64 nb 05_seleccion.ipynb || exit 1
commit_fase "v2 Fase 5: seleccion, prueba unica en test, Model Registry y export de corridas"

# 6. listo
nota "=== TERMINADO: notebooks 01-05 ejecutados con el 100 % de los datos ==="
bash scripts/v2/estado.sh >> "$STATUS" 2>&1 || true
