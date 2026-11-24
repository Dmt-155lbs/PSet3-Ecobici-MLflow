# v2: todo el PSet 3 con el 100 % de los datos (servidor H200 de la U)

La v1 (tag `v1`) se corrió en una laptop con muestras: 4 % de las filas de cada día para candidatos
y tuning, y 20 % para el modelo final. La v2 corre **el mismo código y los mismos notebooks** con
todo el train (25,8 M filas). Solo cambian las variables de `scripts/v2/entorno.sh` (ver
`src/config.py`). Además agrega una curva de aprendizaje y una línea base de perfil ajustada al
costo 3:1.

**Regla fijada antes de correr:** la v2 es la entrega final, salga mejor o peor en el test que la
v1. La v1 se reporta solo como comparación; si no, el test dejaría de ser una prueba limpia.

## Reglas del servidor (compartido)

- Todo vive en `/home/dmartinez/pset3/`: entorno micromamba, cachés, logs, datos y MLflow.
- **64 hilos en total**, repartidos por proceso (`hilos` en `entorno.sh`), y una sola GPU (la menos cargada), solo para Chronos.
- Nada de `docker`, `apt`, `pip` del sistema ni cambios a `.bashrc`.
- Un guardián pausa todo si quedan menos de 300 GB libres en el disco compartido.
- No se tocan procesos ni archivos de otros proyectos.

## Pasos (una sola vez)

```bash
mkdir -p /home/dmartinez/pset3 && cd /home/dmartinez/pset3
git clone -b v2 https://github.com/Dmt-155lbs/PSet3-Ecobici-MLflow.git repo && cd repo
# .env con SNOWFLAKE_* y GEMINI_API_KEY: lo escribe Daniel a mano (cp .env.example .env)
bash scripts/v2/instalar.sh
tmux new -d -s pset3 'bash scripts/v2/run_all.sh'
```

## Control diario

```bash
cd /home/dmartinez/pset3/repo && bash scripts/v2/estado.sh
```

Si algo se cortó (incluido un reinicio del contenedor), basta volver a lanzar
`tmux new -d -s pset3 'bash scripts/v2/run_all.sh'`. Salta lo que ya terminó, y MLflow y Optuna
reanudan el resto. Un paso que falla 3 veces queda marcado como `ABANDONADO` en
`/home/dmartinez/pset3/STATUS.md` con su log en `/home/dmartinez/pset3/logs/`.

Para ver la interfaz de MLflow desde la laptop: `ssh -L 5000:127.0.0.1:5000 <servidor>`.

## Orden y paralelismo

| Paso | Qué | Hilos |
|---|---|---|
| 1 | MLflow: backend SQLite + artifact store, como proceso (sin Docker) | — |
| 2 | Notebooks 01 y 02 | 32 |
| 3 | Candidatos en paralelo: ligeros 8 · Random Forest 32 · MLP 16 · Chronos (GPU) 8 | 64 |
| 4 | Tuning en paralelo del top 3: LightGBM 16 · Random Forest 32 · MLP 16. Se corta el sábado 28 a las 12:00 | 64 |
| 5 | Notebooks 03 (reanuda los candidatos), 04 (solo lee los estudios) y 05 | 64 |

## Al terminar

Copiar a la laptop `mlflow-db/`, `mlartifacts/`, `notebooks/*.ipynb`, `docs/` y `data/optuna_*.db`.
El `docker-compose` sirve el backend SQLite y los artefactos tal cual.
