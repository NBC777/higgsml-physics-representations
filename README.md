# ATLAS HiggsML : análisis reproducible (caso B)

Código para corregir y completar el manuscrito *Clasificación señal-fondo en H-->ττ…*
según el parecer (ítems B1-B9) y para añadir una pregunta con contenido físico:
**¿de dónde viene la ganancia de los modelos no lineales?**

# ATLAS HiggsML : análisis reproducible del Artículo 1

Código completo del Artículo: **¿cuándo y por qué importa la estructura física de la
representación de los datos en la clasificación señal-fondo de H --> ττ?** Todo se controla con
un archivo de configuración (`config.yaml`) y un único comando.

## 1. Instalación (una sola vez)

Requiere Python 3.10 o más reciente. Todo corre en CPU; no hace falta GPU.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip freeze > requirements.lock.txt                      # archivar junto con los resultados
pytest -q tests/                                        # 28 pruebas, unos segundos
```

## 2. Prueba rápida con datos sintéticos (recomendada antes de la ejecución real)

```bash
python run.py --config config_prueba.yaml
```
Genera solo `data/synthetic.csv.gz` y corre los 14 pasos en `results_quick/`. Los números
sintéticos no significan nada: la prueba solo confirma que todo funciona en su máquina.
Con solo 3 semillas por estrategia, la prueba de permutación de H7 no puede rechazar a
nivel 0.05 en la prueba rápida; en la ejecución definitiva (10 semillas) sí.

## 3. Ejecución definitiva

```bash
python run.py
```
Eso es todo: usa `config.yaml`, corre los 14 pasos en orden y deja todo en `results_full/`.

* **Datos.** Si `data/atlas-higgs-challenge-2014-v2.csv.gz` no existe, el programa intenta
  descargarlo (`data_url`). Si la descarga falla, bájelo a mano del registro
  https://opendata.cern.ch/record/328 (DOI 10.7483/OPENDATA.ATLAS.ZBP2.M5T8) y guárdelo en
  `data/`. El programa comprueba que tenga 818 238 eventos.
* **Se reanuda.** Si se interrumpe, relance el mismo comando: lo ya calculado no se repite.
  Para rehacer un paso, borre su carpeta dentro de `results_full/`.
* **Un paso a la vez.** `python run.py eda`, `python run.py tune`, etc. (lista en la tabla de
  costos). `--models lr xgb` y `--strategies P2 P4_canon` limitan `tune` y `train`.
* **Antes de ver los resultados**, fije en `config.yaml` el umbral de H5
  (`hypotheses.h5_threshold`). Mientras sea `null`, H5 queda "no concluyente".

* **Idioma de las figuras.** `report.language: en` (inglés) o `es` (español) en la
  configuración. Las figuras no llevan título; las tablas LaTeX quedan en español.
  Para cambiarlo después: `python run.py report` (segundos, no reentrena nada).

### Verificación automática de `DER_met_phi_centrality`

La documentación de 2014 (v1.8) imprime esta variable sin el factor
sign(sin(φ_had - φ_lep)); la del conjunto sucesor FAIR Universe lo incluye. Sin el factor, la
variable cambia de signo bajo (η,φ)-->(-η,-φ) y la representación P4 y la prueba de simetría
deben tenerlo en cuenta. Al arrancar, `run.py` compara las dos fórmulas con la columna del
archivo, guarda el resultado en `eda/met_phi_centrality_check.json` y aplica la paridad
correcta (`symmetry.met_phi_centrality: auto`). Si los resultados de P4 se calcularon con la
otra paridad, el programa se detiene y pide borrarlos.

**Costo.** La prueba rápida (60 000 eventos) tardó 10 min en una máquina de prueba (cuente con 10-15 min). Estimaciones para el
archivo completo, a partir de ajustes medidos con un conjunto sintético del mismo tamaño en 2
núcleos (los datos reales son más difíciles: cuente con hasta 2-3x más en XGBoost y MLP).
La columna de 8 núcleos supone escalamiento casi lineal en XGBoost y Random Forest.

| Paso | Trabajo | 2 núcleos | 8 núcleos |
|---|---|---|---|
| `eda` | verificaciones y figuras | 1-2 min | 1 min |
| `tune` | 15 configuraciones x 4 modelos x 5 estrategias (200 000 eventos) | 5-8 h (RF ≈ 3-4 h) | 1.5-3 h |
| `train` | 1 LR + 3 RF + 10 XGB + 3 MLP semillas x 5 estrategias | 3-5 h (RF ≈ 2 h) | 1-2 h |
| `weights` | 10 XGBoost con pesos | 10-20 min | 3-6 min |
| `official` | partición KaggleSet | 30-60 min | 10-20 min |
| `evaluate` | métricas + 200 remuestreos bootstrap | 15-25 min | 10-15 min |
| `significance` | forma vs corte (con bootstrap), prior físico | 5-15 min | 5-10 min |
| `interpret` | TreeSHAP en 50 modelos XGBoost | 15-30 min | 5-10 min |
| `symmetry` | rotaciones y reflexión | 1-3 min | 1 min |
| `gap` | escalera de 7 modelos logísticos | 3-10 min | 3-8 min |
| `categories` | análisis por categoría | 2-5 min | 2-5 min |
| `learning` | 150 XGBoost + 90 LR en 5 tamaños | 35-90 min | 10-30 min |
| `hypotheses` | contraste de H1-H7 | segundos | segundos |
| `report` | figuras y tablas | 1-2 min | 1 min |
| **Total** | | **~10-16 h** | **~4-7 h** |

Memoria: ~4 GB de RAM. Cada ajuste registra su duración en el log. Si prefiere correr por
etapas (lo más importante primero):

```bash
python run.py eda                                   # minutos: revisar eda/eda_summary.json
python run.py tune  --models lr xgb
python run.py train --models lr xgb
python run.py tune  --models rf mlp                 # puede ir en otra sesión
python run.py train --models rf mlp
python run.py                                       # completa todo lo que falte
```
No reduzca las semillas de `xgb` (10): las usa el nulo de estabilidad (45 pares dentro de cada
estrategia) y la prueba de permutación necesita ≥ 5 réplicas por estrategia para tener potencia.

### Ejecución larga en segundo plano

Linux/Mac (sigue corriendo aunque se cierre la terminal):
```bash
nohup python run.py > ejecucion.log 2>&1 &
tail -f ejecucion.log          # seguir el avance (Ctrl+C solo deja de mirar)
```
Windows: `python run.py > ejecucion.log 2>&1`, con la ventana abierta.

Al terminar, los resultados quedan en `results_full/`. Para el manuscrito basta esa carpeta
**sin** `preds/` ni `models/` (que son grandes).

## 4. Qué hace cada paso y qué ítem del parecer responde

| Paso | Salida principal | Responde a |
|---|---|---|
| `eda` | `eda/eda_summary.json`, tablas cruzadas, `figures/eda_*.pdf` | correspondencia **fila a fila** centinela<-->jets; duplicados **sin** EventId; sumas de pesos por clase (b/s físico); MMC indefinida × jets × Label; `PRI_jet_all_pt`=0 sin jets (M3.a, M3.e, M6, M1.b) |
| `tune` | `tuning/*.json` | mismo presupuesto de búsqueda por modelo y estrategia, solo validación (M6) |
| `train` | `preds/random/*.npz`, `models/` | varias semillas; partición estratificada Label × categoría de jets (M2, M6) |
| `official` | `preds/official/` | partición oficial KaggleSet con KaggleWeight: AMS comparable al desafío (M1.e) |
| `evaluate` | `metrics/summary_*.csv`, `bootstrap_ci_*.csv`, `paired_*.csv` | AMS con pesos **renormalizados por clase**; AUC/AP con y sin pesos; rechazo de fondo y SIC; punto de operación en eventos y en rendimientos esperados (pureza física); Brier, log-loss, ECE; IC bootstrap y diferencias **pareadas** (M1, M2, M7, M8.d) |
| `interpret` | `interpret/importance_by_seed.csv`, `rank_agreement_*.csv`, `stability_permutation_tests.csv` | TreeSHAP exacto **agrupado por observable**; nulo entre semillas; Spearman, τ ponderada, top-k; prueba de permutación (M5) |
| `symmetry` | `interpret/symmetry_invariance.csv` | invariancia del clasificador bajo rotación en φ y (η,φ)-->(-η,-φ) (M4, M9) |
| `gap` | `metrics/gap_ladder.csv` | fracción de la brecha LR→XGBoost cerrada por cada representación física (pregunta nueva) |
| `weights` | `preds/random/xgb_w__*.npz` | XGBoost entrenado con pesos de evento balanceados por clase vs sin pesos (M1.c) |
| `significance` | `metrics/significance_prior_*.csv`, `significance_gain_bootstrap.csv` | significancia binada de Asimov (forma completa) vs AMS de un corte; probabilidades físicas por cambio de prior; cierre de rendimientos $\hat s/s$; razón de verosimilitud en el umbral (Neyman-Pearson) |
| `categories` | `metrics/per_category_*.csv`, `interpret/shap_by_category.csv` | desempeño, AMS por categoría (0, 1, ≥2 jets) y significancia combinada; SHAP por categoría (M8.c) |
| `learning` | `metrics/learning_curves_*.csv` | curvas de aprendizaje: ¿la estructura física ayuda con pocos datos? (pareado por submuestra) |
| `hypotheses` | `metrics/hypotheses.csv`, `tables/tab_hipotesis.tex` | veredicto de H1-H7 con los criterios fijados antes de la ejecución |
| `report` | `figures/*.pdf`, `tables/*.tex` | figuras con rótulos en español y tablas para el manuscrito (B9) |

`logs/environment.json` registra las versiones de los paquetes y el hash de la configuración.

## 5. Estrategias de representación (`higgsml/features.py`)

| Código | Descripción |
|---|---|
| P1 | 30 variables originales con -999.0 (referencia del benchmark) |
| P2 | -999.0 --> NaN; indicador de MMC indefinida; one-hot de `PRI_jet_num`. **Sin** los 10 indicadores de jets, que son copias de funciones de `PRI_jet_num` (M3.a) |
| P2_nophi | P2 sin los cinco φ absolutos (ablación de control, M4.b) |
| P3 | P2 con φ→(sin φ, cos φ); la ausencia se conserva (sin(NaN)=NaN), M3.f |
| P4_canon | P2 canonizado por simetrías **exactas** de colisiones pp: Δφ respecto del τ y orientación con η_τ ≥ 0. Ambas son rotaciones propias (no se usa paridad) |

XGBoost recibe NaN de forma nativa. Random Forest, LR y MLP usan imputación por mediana
(y escalamiento para LR/MLP) **dentro de un Pipeline ajustado solo con entrenamiento**.

## 6. Decisiones que deben declararse en el manuscrito

* Selección de hiperparámetros por ROC-AUC de validación (`tuning.selection_metric`); umbral por máximo AMS en validación; el conjunto de prueba no interviene en ninguna decisión.
* Parada temprana de XGBoost y del MLP con un 10 % interno del **entrenamiento**: la validación se usa solo para elegir hiperparámetros y umbrales (mismo trato para ambos modelos).
* Significancia binada: límites con igual rendimiento de señal por bin, fijados en validación, con ≥ `min_bkg_events` eventos de fondo simulados por bin; el umbral del AMS se incluye como límite, de modo que la comparación es anidada (Z_binada ≥ Z_corte por construcción). Z_corte es la significancia de Asimov de un experimento de contaje (solo los eventos sobre el umbral). Un bin que quede sin fondo en la prueba o en un remuestreo se funde con un vecino sin quitar nunca el umbral. La ganancia Z_binada/Z_corte (con IC bootstrap) mide cuánto aporta usar la forma completa.
* Estabilidad SHAP: cada comparación usa solo los observables presentes en las dos representaciones (los φ ausentes en P2_nophi, y φ_τ en P4, tienen importancia nula por
  construcción).
* Cambio de prior: corrige la prevalencia de clase, **no** la mezcla de procesos dentro de cada clase. Si el modelo entrenado sin pesos queda descalibrado en escala física (ŝ/s ≠ 1) y el entrenado con pesos no, la diferencia se debe a la mezcla Z/tt̄/W dentro del fondo.
* Curvas de aprendizaje: hiperparámetros elegidos con el entrenamiento completo (favorece ligeramente a los regímenes grandes, por igual para todas las estrategias).
* Pesos de evaluación: `Weight` renormalizado por clase a los totales del archivo (aleatorio) o `KaggleWeight` (oficial). Los modelos se entrenan **sin** pesos.
* Dos fuentes de incertidumbre reportadas por separado: semillas (desviación estándar) y muestreo del test (bootstrap estratificado, mismos remuestreos para todas las configuraciones).
* SHAP: `pred_contribs` de XGBoost (TreeSHAP exacto, dependiente del camino), en log-odds, sobre la misma muestra de prueba para todas las estrategias.
* El AMS ignora incertidumbres sistemáticas: no es una sensibilidad física completa.

## 7. Contraste de las hipótesis (paso `hypotheses`)

Los criterios son los de la tabla «Criterios de decisión» del manuscrito. Métrica principal:
`hypotheses.metric` (por defecto ROC-AUC sin pesos). Una diferencia está **establecida** si el
IC bootstrap pareado del 95% excluye el cero y la diferencia media entre semillas tiene el
mismo signo.

| Hipótesis | Archivo | Confirmada si |
|---|---|---|
| H1 | `paired_random.csv` | sin diferencia establecida P1−P2 en RF y XGBoost |
| H2 | `paired_random.csv` | P2 no es peor que P1 de forma establecida en LR y MLP |
| H3 | `paired_random.csv` | P2_nophi no es peor que P2, y P3 no es mejor que P2_nophi (XGBoost) |
| H4 | `learning_curves_paired.csv` | P4 mejor que P2 (IC t > 0) en alguna fracción pequeña y la ventaja disminuye al 100 % |
| H5 | `gap_ladder.csv` | límite inferior del IC de la brecha cerrada por L2 ≥ `h5_threshold` |
| H6 | `significance_gain_bootstrap.csv`, `significance_prior_per_seed.csv` | IC bootstrap del cociente > 1 y media - 2 de entre semillas > 1 (XGBoost P2) |
| H7 | `stability_permutation_tests.csv` | ninguna prueba de permutación con p < `alpha` |

Cada fila de `hypotheses.csv` lleva la evidencia numérica usada. Ningún número debe pasar al
manuscrito sin provenir de estas salidas.


