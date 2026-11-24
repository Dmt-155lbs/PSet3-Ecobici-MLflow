#!/usr/bin/env bash
# Resumen rapido del avance de la v2 (para el control diario). Solo lee.
#     bash scripts/v2/estado.sh
cd "$(dirname "$0")/../.."
source scripts/v2/entorno.sh
activar >/dev/null 2>&1
echo "== $(date '+%Y-%m-%d %H:%M') | commit $(git rev-parse --short HEAD)"
echo "== pasos terminados:   $(ls "$PSET_RAIZ/estado" 2>/dev/null | grep '\.ok$' | sed 's/\.ok//' | tr '\n' ' ')"
echo "== pasos abandonados:  $(ls "$PSET_RAIZ/estado" 2>/dev/null | grep '\.fallo$' | sed 's/\.fallo//' | tr '\n' ' ')"
echo "== procesos vivos:"; pgrep -af "scripts/v2_|nbconvert --to notebook" | sed 's/^/   /' || echo "   ninguno"
echo "== disco libre: $(df -h --output=avail /home/dmartinez | tail -1) | carga: $(cut -d' ' -f1-3 /proc/loadavg)"
python - <<'EOF'
import glob, os, sqlite3
from collections import Counter
try:
    import mlflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    r = mlflow.search_runs(search_all_experiments=True, max_results=5000)
    c = Counter(zip(r.get("tags.fase", []), r["status"]))
    print("== corridas en MLflow:", ", ".join(f"{f}/{s}: {n}" for (f, s), n in sorted(c.items(), key=str)))
    fin = r[r["status"] == "FINISHED"]
    for _, x in fin[fin["tags.fase"].isin(["baseline", "candidato"])].iterrows():
        print(f"   {x['tags.mlflow.runName']:30s} CV MAE {x.get('metrics.cv_mae_media', float('nan')):.4f}"
              f"  costo {x.get('metrics.cv_costo_asimetrico_media', float('nan')):.4f}")
except Exception as e:
    print("== MLflow no responde:", type(e).__name__)
for db in sorted(glob.glob(os.path.join(os.environ["PSET_REPO"], "data", "optuna_*.db"))):
    con = sqlite3.connect(db)
    est = dict(con.execute("select state, count(*) from trials group by state").fetchall())
    mejor = con.execute("select min(value) from trial_values").fetchone()[0]
    print(f"== tuning {os.path.basename(db)[7:-3]}: {est} | mejor costo {mejor}")
EOF
echo "== ultimas lineas de STATUS.md:"; tail -8 "$PSET_RAIZ/STATUS.md" 2>/dev/null | sed 's/^/   /'
