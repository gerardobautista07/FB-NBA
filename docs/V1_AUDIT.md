# Auditoría de partida de FB-NBA

**Base examinada:** main, commit `f74e546ac77363a928b6ca85f8dcf83e24f9f913` (2027-01-01). Revisión estática del código y pruebas locales con fixtures; no supone certificación de datos remotos, cobertura histórica real, éxito de Actions ni rendimiento prospectivo.

## Lo que se conserva

- Fuentes hoopR/SportsDataverse, ESPN y NBA CDN; normalización y descarga de Parquet.
- Workflows CI, Train Historical First Basket y Daily First Basket Slate.
- Extracción de primer anotador, tablas de salto Elo, participaciones históricas, calibrador binario y CLI.
- Interfaces y artefactos V1 hasta que una migración versionada demuestre compatibilidad.

## Hallazgos bloqueantes

| ID | Evidencia en V1 | Consecuencia | Resolución prevista |
|---|---|---|---|
| A01 | `games/first_basket_events.py` por defecto acepta tiros libres; `scripts/download_hoopr_pbp.py` detiene la búsqueda en la primera anotación. | First Scorer puede etiquetarse como First Basket. | Dos etiquetas canónicas y certificación contra PBP y marcador. |
| A02 | `download_hoopr_pbp.py` infiere titulares de los primeros cinco nombres observados durante el primer cuarto, y rellena local/visitante y ganador del salto a partir de otros eventos. `build_tipoff_elo_table.py` puede asignar ganador al primer nombre o sustituir jugadores por equipos. | Identidad, localía, titularidad, salto y posesión pueden quedar ambiguos. | IDs canónicos, box scores/lineups independientes y cuarentena de ambiguos; no inferir identidades. |
| A03 | `train_first_basket.py` entrena si el equipo ganador del salto anotó primero; no una distribución del jugador ganador. Sustituye columnas faltantes por .5/.55/0/99, divide por posición de filas sin ordenar por fecha explícita y ajusta Platt y sus métricas en la misma ventana. | Métricas binarias de equipo no certifican el objetivo jugador-partido; constantes no aportan señal aprendida; evaluación optimista. | Contratos por partido, disponibilidad point-in-time, cortes por jornada, baseline multiclase, calibración y evaluación separadas. |
| A04 | `daily_slate.yml` invoca `predict_daily_slate.py`, que no llama a `model.predict_proba` ni al calibrador. El bundle de entrenamiento no contiene las claves de tasa esperadas por dicho lector; existe un valor fijo .6535. | El camino diario puede ignorar el modelo entrenado y utilizar una heurística constante. `run_slate.py` constituye otro camino y no el workflow diario. | Paridad train/inference, artefacto explícito y pruebas end-to-end con modelo real; no fallback silencioso. |
| A05 | `build_player_shares.py` genera `raw_share` y `smoothed_share`; `_build_shares_map` en `predict_daily_slate.py` no acepta ninguna. Aunque la columna existiera, normaliza respecto a todo el equipo y recorta a cinco anotadores históricos, sin usar titulares actuales. | Puede devolver listas vacías o masa incompleta; los jugadores históricos no equivalen a candidatos elegibles de hoy. | Esquema común, roster/lineup point-in-time, distribución completa, masa residual explícita y validación de suma. |
| A06 | `predict_daily_slate.py` promedia Elo de jugadores por equipo, usa valor 1500 a falta de dato y no utiliza los saltadores esperados de ESPN; `fetch_espn_slate.py` devuelve contexto ofensivo y pace constantes. | Elo del equipo no representa necesariamente al duelo real; valores por defecto no son datos medidos. | Modelo de salto por saltador/recuperador con incertidumbre y contexto auténtico; variables ausentes declaradas. |
| A07 | `predict_daily_slate.py` no filtra por inicio efectivo o estado del partido, usa INSERT OR REPLACE y tolera archivos históricos/modelos ausentes; el workflow no conserva el SQLite en el artefacto. | Riesgo de pronósticos tardíos, pérdida del historial prospectivo y salida vacía que aparenta éxito. | Ledger append-only persistente, revisiones, corte pregame, alertas y evaluación solo de la última revisión válida. |
| A08 | `audit_first_basket.py` cuenta NA, no siempre cadenas vacías; el downloader deduplica game_id conservando el último sin registrar conflicto y acepta esquemas incompletos. | Cobertura aparente puede superar la cobertura certificada. | Manifiestos por temporada, cobertura del calendario, comprobación de campos, discrepancias y trazabilidad. |
| A09 | `models/metrics.py` mide Log Loss/Brier binarios por fila; `games/predict_slate.py` incluye edge/Kelly y el README anterior menciona CLV/ROI. | No son el criterio científico principal; el módulo de apuestas no debe entrar en la V2. | Métricas multiclase por partido, política explícita de no cuotas, pruebas de dependencias/proveniencia. |
| A10 | CI aporta fixtures sintéticos y pruebas unitarias; no prueba la igualdad de interfaz de entrenamiento y servicio diario sobre los artefactos producidos, ni certifica resultados históricos reales. | Una CI verde no certifica calidad de datos ni probabilidades. | Pruebas de regresión con fixtures adversariales, auditoría real de datos y validación prospectiva antes de promoción. |

## Primera incorporación V2

`first_basket_v2/labels.py`, `evaluation.py` y `temporal.py` son contratos reutilizables sin dependencia externa. Las pruebas `tests/test_v2_foundations.py` verifican etiquetas separadas, identidades/orden no ambiguos, normalización, log loss por partido, Brier, Top-K, transformación de temperatura y ventanas temporales sin mezcla de jornadas.

No son adaptadores de las fuentes ni un modelo entrenado. A01–A10 siguen abiertos hasta que se implementen y certifiquen las integraciones correspondientes. No se modifica el funcionamiento de los workflows ni de los scripts legados en este bloque.

## Prioridad de ejecución

1. A01, A02, A08: certificar el significado de cada fila histórica y su denominador de cobertura.
2. A03, A05: construir tabla de candidatos y baseline por juego, con cortes explícitos.
3. A04, A06, A07: verificar artefactos, paridad entre entrenamiento y servicio, trazabilidad y no fuga.
4. A09, A10: ampliar métricas, pruebas de robustez y evaluación científica.
5. Solo entonces, entrenar y comparar motores candidatos avanzados.

Toda resolución debe incluir prueba de regresión, evidencia y estado. No borrar ni reemplazar registros históricos para ocultar una incidencia.
