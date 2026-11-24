# %% [md]
# # 01 · Exploración de datos (EDA)
#
# **Proyecto:** rebalanceo predictivo de Ecobici CDMX (idea C del PSet #1).
# **Pregunta del modelo:** al cierre de cada franja de 15 min, ¿cuántas bicis saldrán de cada
# estación en los próximos 60 min? (`y_salidas_prox_60m`). Ese flujo, sumado al inventario en vivo
# del GBFS, da el inventario proyectado que dispara las alertas (≤10 % o ≥90 % de la capacidad).
#
# **Fuente:** `ECOBICI.OBT.OBT_ESTACION_VENTANA` (pipeline del PSet #2), 14 meses: sep-2025 → oct-2026.
# Grain: estación × día × franja de 15 min.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.datos import cargar_obt, consulta, metadatos_dataset, TARGET, TABLA_OBT

IMG = Path.cwd().parent / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 50, "display.width", 160)

obt = cargar_obt()
metadatos_dataset(obt, "obt_completa")

# %% [md]
# ## 1. Tamaño, tipos y faltantes

# %%
print(f"{len(obt):,} filas x {obt.shape[1]} columnas | {obt.memory_usage(deep=True).sum()/1e9:.2f} GB en memoria")
print(f"{obt['estacion_codigo'].nunique()} estaciones | {obt['fecha'].nunique()} dias "
      f"({obt['fecha'].min().date()} .. {obt['fecha'].max().date()}) | 96 franjas/dia")
faltantes = pd.DataFrame({
    "tipo": obt.dtypes.astype(str),
    "pct_faltante": (100 * obt.isna().mean()).round(2),
}).sort_values("pct_faltante", ascending=False)
faltantes

# %% [md]
# Dos grupos de faltantes, con causas distintas:
#
# * **Rezagos de "semana pasada"/"ayer"/15 min**: faltan solo al inicio de la serie (no hay pasado).
#   Es estructural y se imputa dentro del Pipeline.
# * **Columnas de inventario GBFS** (`bicis_al_cierre`, `n_snapshots`, …): faltan en ~99 % de las
#   filas: el feed no tiene histórico publicado y la captura propia empezó el 26-oct (VM). Hay GBFS
#   hasta el 21-nov, pero la OBT llega hasta el último mes de viajes publicado (31-oct): el cruce
#   viajes + inventario son **6 días**.

# %%
gbfs_dia = (obt.assign(con_gbfs=obt["n_snapshots"].notna())
               .groupby("fecha")["con_gbfs"].mean())
dias_gbfs = gbfs_dia[gbfs_dia > 0.5]
print(f"Dias con inventario GBFS en la OBT: {len(dias_gbfs)} -> {dias_gbfs.index.min().date()} .. {dias_gbfs.index.max().date()}")
print(f"Filas con inventario: {100*obt['n_snapshots'].notna().mean():.2f}% de la OBT")
print(f"Dias con GBFS Y viajes publicados (utiles para la metrica operativa): "
      f"{(dias_gbfs.index <= obt['fecha'].max()).sum()}")

# %% [md]
# ### Dos capturas del GBFS: VM vs. laptop
# El feed se capturó cada 2 min por dos vías independientes. Se cargaron en tablas separadas
# (`BRONZE.RAW_GBFS` = VM, `BRONZE.RAW_GBFS_LOCAL` = laptop) para compararlas.

# %%
cobertura = consulta("""
    with v as (select to_date(convert_timezone('UTC','America/Mexico_City', snapshot_ts)) d,
                      count(*) n, count(distinct last_updated) versiones
               from ECOBICI.BRONZE.RAW_GBFS where feed = 'status' group by 1),
         l as (select to_date(convert_timezone('UTC','America/Mexico_City', snapshot_ts)) d,
                      count(*) n, count(distinct last_updated) versiones
               from ECOBICI.BRONZE.RAW_GBFS_LOCAL where feed = 'status' group by 1)
    select coalesce(v.d, l.d) as dia, v.n as snapshots_vm, l.n as snapshots_laptop
    from v full outer join l on v.d = l.d order by 1
""")
# Emparejamiento por tiempo: para cada snapshot de la laptop, el de la VM mas cercano (<= 60 s).
# Las dos capturas leen el feed en segundos distintos y el feed se renueva cada ~10 s, asi que
# casi nunca comparten la misma version (last_updated); se compara el inventario estacion por estacion.
coincidencia = consulta("""
    with l as (select snapshot_ts ts, payload from ECOBICI.BRONZE.RAW_GBFS_LOCAL where feed = 'status'),
         v as (select snapshot_ts ts, payload from ECOBICI.BRONZE.RAW_GBFS where feed = 'status'),
         par as (select l.ts as lts, l.payload as lp, v.payload as vp,
                        abs(datediff('second', l.ts, v.ts)) as dif_seg
                 from l join v on v.ts between dateadd('second', -60, l.ts) and dateadd('second', 60, l.ts)
                 qualify row_number() over (partition by l.ts order by dif_seg) = 1),
         el as (select lts, s.value:station_id::string sid, s.value:num_bikes_available::int b
                from par, lateral flatten(input => lp:data:stations) s),
         ev as (select lts, s.value:station_id::string sid, s.value:num_bikes_available::int b
                from par, lateral flatten(input => vp:data:stations) s)
    select (select count(*) from l) as snapshots_laptop,
           (select count(*) from par) as con_par_en_vm,
           (select avg(dif_seg) from par) as seg_entre_capturas,
           count(*) as estacion_snapshot_comparados,
           avg(iff(el.b = ev.b, 1, 0)) as pct_bicis_identicas,
           avg(abs(el.b - ev.b)) as dif_media_bicis
    from el join ev on el.lts = ev.lts and el.sid = ev.sid
""")
cobertura["pct_vm"] = (100 * cobertura["snapshots_vm"] / 720).round(1)
cobertura["pct_laptop"] = (100 * cobertura["snapshots_laptop"] / 720).round(1)
print(cobertura[["pct_vm", "pct_laptop"]].describe().round(1).loc[["count", "mean", "min", "max"]])
print(coincidencia.T)

fig, ax = plt.subplots(figsize=(11, 3.2))
ax.plot(cobertura["dia"], cobertura["pct_vm"], marker="o", label="VM Oracle (24/7)")
ax.plot(cobertura["dia"], cobertura["pct_laptop"], marker="s", label="Laptop (tarea programada)")
ax.set_ylabel("% de los 720 snapshots/dia"); ax.set_title("Cobertura diaria de la captura GBFS")
ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(IMG / "eda_cobertura_gbfs.png", dpi=130)

# %% [md]
# ## 2. Estadística descriptiva

# %%
num = ["salidas", "llegadas", "salidas_ultima_hora", "salidas_mismo_momento_ayer",
       "salidas_mismo_momento_semana_pasada", "capacidad_actual", TARGET, "y_llegadas_prox_60m"]
obt[num].describe(percentiles=[.5, .75, .9, .99]).T.round(2)

# %% [md]
# ## 3. Distribución del target

# %%
y = obt[TARGET].dropna()
print(f"ceros: {100*(y == 0).mean():.1f}% | media {y.mean():.2f} | mediana {y.median():.0f} | "
      f"p90 {y.quantile(.9):.0f} | p99 {y.quantile(.99):.0f} | max {y.max():.0f} | "
      f"asimetria {y.skew():.2f}")
top10 = obt.groupby("estacion_codigo", observed=True)["salidas"].sum().sort_values(ascending=False)
print(f"El 10% de estaciones con mas salidas concentra el {100*top10.head(len(top10)//10).sum()/top10.sum():.1f}% de las salidas")

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
y.clip(upper=30).plot.hist(bins=31, ax=axes[0], color="#3b6ea5")
axes[0].set_title("y_salidas_prox_60m (recortado en 30)"); axes[0].set_xlabel("bicis")
np.log1p(y).plot.hist(bins=40, ax=axes[1], color="#5a9e6f")
axes[1].set_title("log1p(target)")
perfil_hora = obt.groupby(["es_dia_laboral", "franja_key"])["salidas"].mean().unstack(0)
perfil_hora.columns = ["no laboral", "laboral"]
(perfil_hora * 4).plot(ax=axes[2]); axes[2].set_xticks(range(0, 96, 16), [f"{h:02d}h" for h in range(0, 24, 4)])
axes[2].set_title("Salidas/hora promedio por estacion"); axes[2].set_xlabel("franja")
fig.tight_layout(); fig.savefig(IMG / "eda_target.png", dpi=130)

# %% [md]
# ## 4. Valores atípicos: IQR y Z-score

# %%
q1, q3 = y.quantile([.25, .75]); iqr = q3 - q1
lim_iqr = q3 + 1.5 * iqr
z = (y - y.mean()) / y.std()
print(f"IQR: Q1={q1:.0f}, Q3={q3:.0f}, limite superior={lim_iqr:.1f} -> {100*(y > lim_iqr).mean():.2f}% atipicos")
print(f"Z-score >= 3 (y >= {y.mean() + 3*y.std():.1f}): {100*(z >= 3).mean():.2f}% de las filas")
at = obt.loc[z.index[z >= 3]]
print("Atipicos (z>=3) por periodo del dia (%):")
print((100 * at["periodo_del_dia"].value_counts(normalize=True)).round(1).head())
print(f"Estaciones distintas con atipicos: {at['estacion_codigo'].nunique()}; "
      f"top 20 estaciones concentran el {100*at['estacion_codigo'].value_counts().head(20).sum()/len(at):.0f}%")

muestra = obt.sample(400_000, random_state=42)
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
sns.boxplot(x=muestra[TARGET], ax=axes[0], color="#a5c8e4", fliersize=1)
axes[0].axvline(lim_iqr, color="r", ls="--", label=f"Q3 + 1.5 IQR = {lim_iqr:.0f}"); axes[0].legend()
axes[0].set_title("Boxplot del target (muestra de 400 mil filas)")
orden = ["Madrugada", "Manana", "Mediodia", "Tarde", "Noche"]
orden = [o for o in orden if o in set(muestra["periodo_del_dia"].astype(str))] or None
sns.boxplot(data=muestra, x="periodo_del_dia", y=TARGET, ax=axes[1], order=orden, fliersize=1)
axes[1].set_title("Target por periodo del dia")
fig.tight_layout(); fig.savefig(IMG / "eda_atipicos.png", dpi=130)

# %% [md]
# Los atípicos **no son errores**: son las horas pico de las estaciones más concurridas
# (pocas estaciones, mañana y tarde). Eliminarlos quitaría exactamente los casos donde el
# rebalanceo importa. Se conservan; por eso la métrica técnica es MAE (no RMSE, que
# los sobrepondera) y no se recorta el target.

# %% [md]
# ## 5. Relación target ↔ features: Spearman
#
# Se usa **Spearman** porque el target es un conteo con ~36 % de ceros y cola larga (no normal),
# y las relaciones esperadas son monótonas pero no lineales (más actividad reciente → más salidas,
# con saturación). Pearson se muestra como contraste: es sensible a la cola.

# %%
cols_corr = ["salidas", "llegadas", "salidas_lag_15m", "salidas_ultima_hora", "llegadas_ultima_hora",
             "salidas_mismo_momento_ayer", "salidas_mismo_momento_semana_pasada",
             "capacidad_actual", "hora", "dia_semana", "es_fin_de_semana", "es_feriado", "es_hora_pico",
             "latitud", "longitud", TARGET]
m = muestra[cols_corr].dropna()
sp = m.corr(method="spearman"); pe = m.corr(method="pearson")
rel = pd.DataFrame({"spearman": sp[TARGET], "pearson": pe[TARGET]}).drop(TARGET).sort_values("spearman", ascending=False)
print(rel.round(3))
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(sp, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
ax.set_title("Correlacion de Spearman (muestra de 400 mil filas)")
fig.tight_layout(); fig.savefig(IMG / "eda_spearman.png", dpi=130)

# %% [md]
# ### ¿Cuánto explica "qué estación y qué hora"?

# %%
tr = obt[obt["fecha"] < "2026-07-01"]; va = obt[(obt["fecha"] >= "2026-07-01") & (obt["fecha"] < "2026-10-01")]
perfil = tr.groupby(["estacion_codigo", "es_dia_laboral", "hora"], observed=True)[TARGET].mean().rename("perfil")
v = va.join(perfil, on=["estacion_codigo", "es_dia_laboral", "hora"])
print(f"Spearman(perfil estacion x tipo de dia x hora, target) en datos posteriores: "
      f"{v[['perfil', TARGET]].corr('spearman').iloc[0,1]:.3f}")
print(f"MAE prediciendo 0 (mediana): {v[TARGET].abs().mean():.3f} | MAE prediciendo el perfil: "
      f"{(v[TARGET]-v['perfil']).abs().mean():.3f}")

# %% [md]
# ## 6. Censura: estaciones vacías

# %%
g = obt[obt["n_snapshots"].notna()]
print(f"Filas con GBFS: {len(g):,}")
print(f"Franjas en que la estacion estuvo vacia algun momento: {100*g['salidas_censuradas'].mean():.1f}% (incluye estaciones fuera de servicio)")
print(f"Franjas con estado critico en servicio (0 bicis o 0 anclajes): {100*g['tuvo_estado_critico'].mean():.1f}%")
print(f"Franjas en que estuvo llena algun momento:            {100*g['llegadas_censuradas'].mean():.1f}%")
print(g.groupby("salidas_censuradas")["salidas"].mean().rename("salidas medias por franja"))

# %% [md]
# ## 7. Desbalance del evento crítico (métrica operativa)
# El modelo es de regresión, pero la métrica operativa mira el evento "la estación queda en
# 0 bicis o 0 anclajes en los próximos 60 min".

# %%
c = obt.loc[obt["y_critica_prox_60m"].notna() & (obt["fecha"] <= "2026-10-31"), "y_critica_prox_60m"]
print(f"Filas evaluables (con viajes y GBFS): {len(c):,} | positivos: {100*c.mean():.1f}%")

# %% [md]
# ## 8. Hallazgos que cambian el experimento
#
# Las cifras exactas están en las salidas de arriba; el memo las resume.
#
# | # | Hallazgo | Evidencia | Consecuencia en el modelo |
# |---|---|---|---|
# | 1 | Target de conteo, inflado en ceros y con cola larga | Ver sección 3: % de ceros, p99 y asimetría | Métrica técnica **MAE**; Dummy con **mediana**; el costo asimétrico se mide en bicis, sin transformar |
# | 2 | La demanda la explica sobre todo *qué estación y a qué hora* | Spearman alto del perfil estación×día×hora contra el target en datos posteriores (sección 5); el 10 % de estaciones concentra gran parte de las salidas | Feature derivada **`perfil_estacional`** (codificación por objetivo ajustada solo en train) y línea base de negocio = ese perfil |
# | 3 | Ciclo diario bimodal (picos 7–9 h y 18–20 h, ~0 de madrugada) | Curva de la sección 3 | Features **`franja_sin`/`franja_cos`**: 23:45 y 00:00 quedan juntas |
# | 4 | El inventario GBFS cruza con viajes solo en 6 de 426 días (1,4 % de las filas) | Sección 1 (cobertura y faltantes) | El inventario **no** es feature del modelo de flujo; se usa solo en la métrica operativa (26–31 oct) |
# | 5 | La laptop captura de forma irregular; la VM casi completa, y donde coinciden el inventario es el mismo | Gráfico de cobertura; % de estaciones con el mismo número de bicis en snapshots emparejados (≤60 s) | La VM es la fuente; la laptop solo valida que la VM no introduce error |
# | 6 | Atípicos = picos reales de estaciones grandes | Sección 4: concentrados en pocas estaciones y en horas pico | Se conservan; no se recorta el target; MAE en vez de RMSE |
# | 7 | Censura: con la estación vacía, salidas observadas < demanda | Sección 6 | Limitación declarada; refuerza penalizar más la subestimación (costo 3:1) |
