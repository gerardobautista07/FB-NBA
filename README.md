# FB-NBA — First Basket Research Engine

Laboratorio de predicción probabilística del primer anotador de canasta de campo en un partido NBA. Objetivo: obtener la distribución conjunta de probabilidades de todos los candidatos elegibles, sin cuotas ni líneas de apuestas como entradas.

## Estado del proyecto

- **V1 (legado):** infraestructura funcional de adquisición histórica, PBP, Elo, participaciones históricas, regresión/calibración inicial y ejecución diaria. Sus pronósticos y métricas todavía no constituyen capacidad predictiva certificada.
- **V2 (fundamentos):** contratos independientes de etiquetas, distribución multiclase, métricas por partido, transformación conjunta de temperatura y partición cronológica. No se utiliza todavía en producción.
- **Objetivo principal propuesto:** First Basket = primera canasta de campo válida (2 o 3 puntos); First Scorer = primer jugador que anota puntos, incluyendo tiros libres, como etiqueta separada.

## Protocolo científico

La arquitectura, la hoja de ruta, los motores candidatos, las condiciones de promoción y la auditoría de la versión existente se encuentran en:

- [Especificación maestra V2](docs/ARCHITECTURE_V2.md)
- [Auditoría técnica y plan de migración](docs/V1_AUDIT.md)

No se promoverá ningún modelo por complejidad o por resultados dentro de muestra. El criterio primario será Log Loss multiclase por partido en evaluación temporal independiente, con Brier y calibración como métricas secundarias. Los contratos V2 no certifican por sí mismos los datos de ninguna fuente.

## Pruebas

```sh
python -m unittest discover -s tests -p test_v2_foundations.py -v
PYTHONPATH=. python -m pytest -q
PYTHONPATH=. python -m scripts.check_pipeline
```

Los workflows existentes conservan su comportamiento mientras se certifica la V2. No usar resultados V1 como evidencia de superioridad ni como señales certificadas.
