# FB-NBA — especificación maestra V2

**Estado:** directrices propuestas y fundamentos de software iniciales. No es una certificación de precisión, de cobertura ni un compromiso de implementar todos los modelos candidatos. El objetivo es mejorar la predicción deportiva fuera de muestra, no acumular algoritmos.

## 1. Objetivo y unidad estadística

Por cada partido NBA futuro, antes del primer evento efectivo, estimar una distribución conjunta de probabilidades sobre el primer anotador de una **canasta de campo válida** (2 o 3 puntos). First Scorer (primeros puntos, incluyendo tiros libres) es una etiqueta separada. Las adjudicaciones oficiales y correcciones de acta determinan el resultado; eventos ambiguos van a cuarentena.

Universo: todos los partidos NBA con cobertura certificada, temporada regular y playoffs (reportar separados y combinados); todos los jugadores elegibles según información disponible al corte. Los diez titulares confirmados son un caso especial, no una excusa para excluir suplentes potencialmente elegibles antes de la primera canasta. Con quintetos inciertos, marginalizar escenarios de alineación. Si no es posible desglosar toda la identidad, una categoría residual explícita de elegibles no identificados mantiene la masa y el estado de cobertura; no equivale a un jugador real ni permite afirmar cobertura completa. No se predice para partidos iniciados o finalizados.

Para juego g y candidato i:

```
P_i(g) = P(primer anotador de campo = i | información antes del inicio)
0 <= P_i(g) <= 1; sum_i P_i(g) = 1
```

La evaluación no puede descartar a un ganador simplemente porque faltó en el universo predicho. Debe revelar los fallos de cobertura y, si se definió ex ante una clase residual, evaluarla como tal. Guardar probabilidades sin redondeo; redondear solo la presentación.

## 2. Fuentes y contrato histórico

- hoopR/SportsDataverse: adquisición masiva de temporadas y PBP; confirmar años, licencia, esquema y cobertura real por temporada.
- NBA CDN: ingestión y contraste de PBP/box score finalizado; NBA Stats para estadísticas y datos especializados según acceso.
- ESPN: calendario, equipos, plantilla y alineaciones con procedencia y timestamp.
- Datos oficiales de alineaciones, lesiones, tiro y tracking cuando se demuestre acceso y disponibilidad histórica comparable. No asumir que PBP incluye jugadas tácticas, defensores o coordenadas completas.
- No usar cuotas, líneas, spreads, probabilidades implícitas, CLV, ROI o información de apuestas como señal o criterio de entrenamiento.

Objetivo de adquisición: hasta ~25 temporadas si existe cobertura verificable. Contar partidos y eventos reales después del inventario. La unidad canónica utiliza IDs de jugador, partido y equipo de cada proveedor, enlace verificado de identidades y temporadas, calendario con hora UTC y jornada liga. Nombres sirven para visualización, no para unir sin auditoría.

Separar:
- raw: instantáneas originales inmutables, hash de contenido, URL/fuente, hora de adquisición, licencia y versión.
- canonical: eventos ordenados, equipo y jugador ID, tipo de acción, reloj/periodo, marcador antes/después, anotación validada, finalización, participación.
- opening_sequence: salto y recuperación inicial, posesiones, faltas, intentos, rebotes, turnovers, tiro de campo válido, anotador y tiempo hasta evento.
- candidate_game: una fila por jugador elegible y partido con etiqueta acumulada a nivel de juego.
- feature_snapshot: valor, timestamp de disponibilidad, versión, fecha máxima de insumo y motivo de ausencia.
- audit: juegos esperados, obtenidos, certificados, discrepantes, parciales, duplicados y excluidos por razón; no usar cobertura que solo cuenta filas no nulas.

No inventar localía, salto, iniciales, identidades o quintetos. Los cinco primeros jugadores observados en PBP no prueban titularidad. Distinguir ganar el salto físico, equipo que recupera control y primer equipo con posesión. Los eventos posteriores al corte solo pueden ser etiquetas de entrenamiento histórico.

## 3. Motores especializados candidatos

Cada motor tiene dataset/objetivo, baseline, calidad, evaluación fuera de muestra y versión propios. Su salida no entra a producción hasta superar la puerta de calidad.

| Motor | Predicción o diagnóstico | Métodos candidatos |
|---|---|---|
| Tip-off | Probabilidad de ganar salto entre saltadores elegibles | Elo point-in-time, Bradley–Terry, regresión bayesiana, CatBoost |
| First possession | Equipo con control efectivo, condicionado al salto | Modelos multinomiales y transiciones |
| Opening play | Acción inicial y patrones de ataque | Regresión multinomial, HMM, modelos de secuencias |
| Shooter selection | Distribución del tirador entre quintetos | Conditional logit, Plackett–Luce, Deep Sets |
| Shot quality | Localización/tipo de tiro y prob. de éxito | GAM, boosting, splines, redes si hay tracking |
| Conversion | Conversión por jugador, rival, tipo, zona | Beta-binomial, boosting, modelos jerárquicos |
| Defensive matchup | Modulación de selección y éxito por rival | Interacciones regularizadas, jerárquicos, GNN si hay datos |
| Lineups | Escenarios de titulares y sinergias | Modelos de conjuntos, embeddings, mezclas |
| Coaching | Tendencias de apertura y cambios de sistema | Efectos jerárquicos, ventanas adaptativas |
| Rebound | Continuar ataque tras fallo vs cambio de control | Riesgos competitivos, multinomial |
| Turnover/foul | Pérdidas, faltas, posesión y tiros libres | Modelos de estados y riesgos |
| Temporal | Cambios de rol y relevancia reciente | EWMA, Kalman, changepoints |
| Availability | Escenarios de elegibilidad y titularidad al corte | Estimador probabilístico de escenarios, no usar resultado posterior |
| Sequential | Trayectorias hasta primera canasta válida | Markov absorbente, semi-Markov, survival/competing risks |
| Bayesian | Regularización y cuantificación de incertidumbre | Partial pooling, BART, modelos dinámicos |
| Simulation | Integrar escenarios y secuencias | Solución analítica cuando procede, Monte Carlo |

No confundir variables históricas conocidas antes de juego con acciones reales del juego objetivo. En particular, el ganador real del salto y el quinteto final no son variables pregame si no se conocían al emitir el pronóstico.

## 4. Catálogo de variables candidatas

Meta inicial de investigación: centenares de variables candidatas, no un requisito de cantidad. Mantener un registro con fórmula, fuente, granularidad, cobertura, disponibilidad, ventanas, versión y prueba de fuga de cada variable.

- Salto: intentos/éxitos, local/visitante, rival directo, altura/alcance cuando esté verificado, rating Elo/Bradley–Terry, recuperación, incertidumbre y volumen de muestra.
- Individuo: tasas de primera canasta de campo y de equipo, primer tiro y primer tiro de equipo, conversiones por zona y tipo, participación en posesiones iniciales, tiempo hasta primer intento/anotación, frecuencias a 15/30/60/90/120 s.
- Rol: minutos iniciales, titularidad, uso ofensivo, interacciones con compañeros, ausencia de compañero, cambios de equipo/entrenador y retornos.
- Equipo y rival: ritmo, eficiencia, posesiones iniciales, rebotes, pérdidas, tipos de jugadas, concedidos por zona/rol, tendencia a atacar aro/tiro exterior.
- Táctica: pick-and-roll, pick-and-pop, post-up, isolation, catch-and-shoot, cuts, putbacks, transición solo si clasificación verificable disponible.
- Contexto: descanso, back-to-back, localía, viajes/altitud si confiables, competición y temporada.
- Historia: acumulada y ventanas anteriores de 5/10/20/50 juegos, ponderación por antigüedad, recencia, shrinkage por muestra, regular/playoffs y cambio de régimen.
- Missingness: cobertura, novato, transferencia, ausencia de historial, disponibilidad de fuente. No ocultar faltantes con valores arbitrarios.

Las tasas de first basket requieren denominadores de oportunidades y candidatos del juego, no solo contar anotadores ganadores.

## 5. Formulación probabilística y secuencial

Baseline B0: uniforme sobre el universo elegible modelado (1/N). B1: participaciones suavizadas por oportunidades con partial pooling; B2: conditional logit regularizado por juego sin odds. Cada baseline usa exactamente el universo y corte de su challenger.

Descomposición inicial:
```
P(FB=i | X) = sum_l P(L=l | X) * sum_t P(T=t | X,L) * P(FB=i | X,L,T)
```
L es escenario de alineación; T representa control inicial, con incertidumbre. La última probabilidad integra ambos equipos, incluidas pérdidas y fallos. No se supone que el ganador del salto también anota primero.

Modelo secuencial: estados transitorios para posesión, selección de jugador, tipo de acción, lanzamiento, fallo, rebote, pérdida, falta y tiros libres; estados absorbentes correspondientes a primera canasta de campo identificada. Para transición Q entre estados transitorios y R hacia resultados:

```
B = (I - Q)^(-1) R
P(FB=i) = [alpha B]_i
```

alpha es la distribución inicial. Exigir absorción válida, consistencia de reglas y probabilidades, y ausencia de bucles sin resolución. Usar riesgos competitivos/survival o semi-Markov si el tiempo aporta valor. Una simulación Monte Carlo debe reproducir el cálculo analítico en casos verificables; el número de simulaciones se adapta al error numérico objetivo y presupuesto. 100k–1M es un rango candidato, no requisito. Separar error Monte Carlo de incertidumbre de parámetros, datos y alineaciones.

## 6. Familias de algoritmos y entrenamiento

Familias candidatas: logística regularizada; multinomial/conditional logit; ranking Plackett–Luce; GAM; Random Forest/Extra Trees; LightGBM/XGBoost/CatBoost; Bradley–Terry; modelos jerárquicos, dinámicos y BART; survival/competing risks; HMM/semi-Markov; LSTM/GRU/temporal Transformer; Deep Sets/GNN; mixture of experts; super learner/stacking. No añadir dependencias ni modelos hasta su fase.

- Walk-forward con ventanas expansivas y móviles, por jornada efectivamente anterior. Entrenamiento, búsqueda de hiperparámetros, selección y calibración internos se separan temporalmente de cada evaluación.
- Nested temporal CV, Optuna/TPE u optimización bayesiana, L1/L2, early stopping; semillas, configuraciones y archivos de dependencias versionados.
- Para stacking usar únicamente predicciones base out-of-fold temporales; meta-learner entrenado antes de su propia evaluación. Mezclas convexas o logits normalizados por juego.
- Reservar holdout final explícito, congelado y no usado para diseñar ni elegir. Publicar el protocolo y umbrales antes de observarlo.
- Ablaciones por bloque, permutation importance y SHAP cuando sean apropiados; contribuciones no implican causalidad.
- Comparaciones pareadas sobre los mismos partidos elegibles; bootstrap por jornada y sensibilidad a temporada, rol, tamaño del universo, faltantes y régimen.
- Reentrenamiento incremental con champion/challenger y rollback reproducible. EWMA, Kalman, detección de change point, ADWIN/Page-Hinkley u otros monitores deben demostrar utilidad; no actualizar automáticamente un modelo certificado tras mero aviso de drift.

## 7. Calibración y criterios de promoción

Calibración conjunta: transformación de temperatura, vector/Dirichlet con mapeo coherente de clases o estructura de candidatos, calibración jerárquica, adaptación temporal y mezclas evaluadas. Platt, isotónica y beta calibración son candidatos apropiados para submotores binarios (por ejemplo, salto); cualquier adaptación a la salida multiclase exige normalización y evaluación conjunta posterior. No aplicar independientemente por jugador y confundir las salidas con una distribución conjunta.

Toda calibración se ajusta en predicciones previamente fuera de muestra en periodo de calibración; medir en periodo distinto. No entrenar, ajustar, escoger ni certificar con las mismas etiquetas. Tamaños mínimos, calibradores, reglas de promoción y umbrales se prerregistran después de verificar cobertura y antes de entrenar challengers.

Métrica primaria:
```
LL = -(1/G) sum_g log(p_g,ganador)
Brier = (1/G) sum_g sum_i (p_g,i - y_g,i)^2
Skill_LL = 1 - LL_modelo / LL_baseline
```
Un juego tiene exactamente un ganador, y peso igual; informar cero asignado al ganador como error crítico (LL infinito). La Brier multiclase anterior no divide por número de candidatos. Uniforme con diez candidatos: LL = ln(10), Brier = 0.9 y Top-1 esperado 0.1 (empates con crédito fraccional). No confundir con Brier binario por fila.

Secundarias: Top-1/2/3/5, MRR, calibración top-label y clase/roles, ECE con binning preregistrado, pendiente/intercepto de calibración bajo definición válida, curvas de fiabilidad, cobertura y nitidez/entropía diagnóstica. ECE sensible a bins y tamaño muestral; no usarlo solo. Cada motor tiene además su propia pérdida apropiada. Para incertidumbre, intervalos por bootstrap agrupado o posterior según modelo; no afirmar que un intervalo numérico Monte Carlo es incertidumbre real.

Puerta de promoción: código y datos certificados, no fuga ni probabilidades inválidas, superioridad frente al baseline en LL fuera de muestra con intervalo pareado y estabilidad temporal, calibración y cobertura no deterioradas según límites predefinidos, coste viable y reproducibilidad. Si el resultado es incierto, mantener champion; no retirar modelos estables por complejidad.

## 8. Operación prospectiva

- Ingestión diaria de todos los juegos, calendario y estado; pregame temprano y revisión al confirmar alineaciones con sello temporal. Excluir información publicada después del corte.
- Ledger duradero append-only: game ID, revisión, corte, fecha prevista/real, fuente, versión de datos/modelo/calibrador, universo completo y distribución, estado e incidencias. No INSERT OR REPLACE para registros originales.
- Reprogramaciones: conservar original, emitir revisión y evaluar última revisión elegible anterior al inicio efectivo. No emitir predicciones retroactivas como prospectivas.
- Contrastar resultado con fuente finalizada certificada, registrar discrepancias, producir métricas diarias/semanales, cobertura y deriva. Alertar explícitamente si hay calendario con partidos y ninguna predicción; distinguir jornada vacía válida de fallo de servicio.
- Datos/artefactos duraderos con Parquet y DuckDB/Polars según rendimiento, manifiestos con hashes y versiones, modelos y parámetros versionados. SQLite solo si el ledger persiste fuera de runners efímeros y tiene respaldo. No guardar millones de eventos sin compresión en Git.
- Pronóstico explicable: ID/nombre/equipo, probabilidad y rango, alineación/corte, incertidumbre, principales señales verificables, cobertura y estado de certificación. Telegram/Web al final; no enviar supuestas señales cuando faltan datos.

## 9. Infraestructura y migración

Mantener scripts de descarga, workflows y artefactos V1 durante migración. V2 independiente en `first_basket_v2/` (contratos iniciales); a medida que se certifiquen bloques, añadir paquetes de ingestion/identity/certification/features, engines/models, simulation, calibration, backtesting, explainability, monitoring, ledger y reportes. No crear directorios vacíos ni dependencias avanzadas solo para simular progreso.

Python principal; posible R/hoopR para adquisición. Candidatos de stack: pandas/Polars, Arrow/Parquet, DuckDB, sklearn, boosting, PyMC, PyTorch, Optuna, MLflow/DVC, SHAP y validadores de esquema. Elegir por utilidad, compatibilidad y coste.

Un motor gemátrico separado puede ser contemplado si el propietario lo solicita, sin modificar probabilidades estadísticas; cualquier hipótesis de aporte predictivo debe probarse prospectivamente y controlar comparaciones múltiples. Actualmente queda fuera del núcleo deportivo.

## 10. Hoja de ruta con puertas de cierre

| Fase | Entregable y criterio de cierre |
|---|---|
| A | Definición y arquitectura, contratos, auditoría de V1. Confirmar definición, elegibilidad, tipos de temporada y criterios antes de avanzar. |
| B | Inventario y descarga masiva reproducible; manifiestos por temporada y cobertura frente al calendario. |
| C | Certificación de identidades, primeras canastas de campo/primeros puntos, salto, posesiones y titulares. Discrepancias visibles y cuarentena. |
| D | Feature store point-in-time, oportunidades y variables verificadas, tests de fuga y paridad. |
| E | Baselines multiclase B0/B1/B2, partición y protocolo prerregistrados; métricas certificadas sin reutilizar holdout. |
| F | Motores especializados desarrollados uno por uno, benchmarks y ablaciones por bloque. |
| G | Gradient boosting, bayesianos y optimización controlada; challengers temporales. |
| H | Redes y modelos secuenciales solo con evidencia y datos suficientes. |
| I | Cadena absorbente/simulación, verificación analítica-fixture y sensibilidad. |
| J | Stacking/mixtures y calibración conjunta con out-of-fold y control de masa. |
| K | Auditoría científica final, comparación pareada, intervalos, subgrupos, holdout intacto. |
| L | Ledger prospectivo persistente, pronósticos pregame, resultados e informes; mínimo de jornadas fijado antes de iniciar. |
| M | Producción automatizada, monitorización, control de versiones y canales de entrega. |

Estado de A: especificación inicial y contratos independientes (no cierre oficial de fase). No iniciar entrenamientos masivos por el mero hecho de aprobar pruebas unitarias. Los umbrales científicos concretos, fuentes accesibles, universo de temporadas y periodo prospectivo requieren certificación y aprobación antes del protocolo final.
