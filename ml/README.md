# Priorización de brechas: dataset y entrenamiento

```text
build_dataset.py        dataset desde el inventario real + muestra para etiquetar
export_candidates.py    exporta brechas reales de la BD para etiquetar
validate_dataset.py     nulos, rangos, clases, duplicados, desbalance
train_random_forest.py / train_xgboost.py   partición estratificada, random_state=42, GridSearchCV 5 pliegues
evaluate_models.py      Macro F1, balanced accuracy, precisión, recall, F1 por clase, matriz de confusión
merge_expert_labels.py  consolida las etiquetas de los especialistas y calcula el acuerdo (kappa)
export_model.py         artefacto versionado + .sha256 + MODEL_CARD.json
```

## Dataset `real-assets-v1`

Parte del inventario real de activos (`assets-inventory.csv`, 1.504 activos de
una entidad financiera): E, C, D y O son las calificaciones reales de cada activo. Cada
activo se combina con niveles de severidad normativa (N) y de calidad de la
evidencia (Q); para los activos poco expuestos y de baja criticidad, escasos en
un inventario financiero, se generan las 16 combinaciones. Se conserva un caso
por vector de features (`n_assets` indica cuántos activos lo comparten):
2.151 casos, clases alta 937 · media 614 · crítica 502 · baja 98.

Etiqueta de entrenamiento: baseline ponderado de la tesis (ec. 2.3, cortes
0,45 / 0,60 / 0,75) ajustado por tres reglas de auditoría: (1) exposición
≥ 0,8 con severidad ≥ 0,75 y evidencia insuficiente sube un nivel; (2) activo
interno poco crítico con evidencia completa no es crítico; (3) severidad baja
con evidencia completa baja un nivel desde alta/crítica.

## Modelo v1.1.0 (retirado)

XGBoost (200 árboles, profundidad 3, lr 0,1, pesos inversos a la frecuencia de
clase) sobre partición estratificada 75/25: Macro F1 0,891, balanced accuracy
0,904; F1 por clase baja 0,86 · media 0,88 · alta 0,89 · crítica 0,93.
Random Forest sobre la misma partición: Macro F1 0,858.

## Etiquetado por especialistas: `expert-labels-v1`

`expert-sample-v1.xlsx` contiene 320 casos estratificados por etiqueta de
referencia y severidad, sin mostrar puntaje ni sugerencia. Fue etiquetada en
una sola pasada por los autores con el siguiente criterio:

- Crítica: incumplimiento normativo crítico, o riesgo especialmente elevado por
  exposición, impacto y relevancia del activo.
- Alta: obligación normativa explícita o combinación importante de criticidad,
  sensibilidad y exposición.
- Media: riesgo que requiere tratamiento planificado, sin condiciones
  suficientes para elevarlo a urgente.
- Baja: requisito de menor severidad, con impacto y exposición acotados.

Distribución: crítica 126 · alta 103 · media 73 · baja 18. Al haber una sola
pasada no hay medida de acuerdo inter-evaluador; `merge_expert_labels.py` la
calcula (acuerdo exacto y kappa de Cohen) cuando hay dos columnas.

### Contraste con la fórmula de la tesis

Sobre los 320 casos, la etiqueta baseline+reglas coincide exactamente con el
criterio experto en el 56,2 % y queda a lo sumo un nivel por debajo o por
encima en el 91,6 %. El desvío es sistemático hacia abajo: la ponderación
inicial subestima la prioridad respecto del criterio de auditoría (57 de 96
casos "media" fueron elevados a alta o crítica; 32 de 50 "baja" a media).

Se compararon tres estrategias contra las etiquetas expertas (validación
cruzada estratificada de 5 pliegues):

| Estrategia | Macro F1 |
|---|---|
| Entrenar con etiquetas de la fórmula (1.831 casos), evaluar contra experto | 0,71 |
| Entrenar solo con etiquetas expertas (320 casos) | 0,88–0,89 |
| Experto + fórmula como etiqueta débil (peso 0,2) | 0,76–0,78 |

## Modelo v1.2.0 (vigente)

Entrenado únicamente con `expert-labels-v1` (partición estratificada 75/25,
240 / 80 casos, GridSearchCV 5 pliegues). XGBoost (100 árboles, profundidad 4,
lr 0,05, pesos inversos a la frecuencia de clase): **Macro F1 0,879 en test,
0,897 en validación cruzada; balanced accuracy 0,878**; F1 por clase baja 0,75
· media 0,86 · alta 0,93 · crítica 0,98; ningún error de más de un nivel en el
conjunto de prueba. Random Forest sobre la misma partición: Macro F1 0,851.
Model card: `labels_are_expert: true`.

Las decisiones de prioridad tomadas en la aplicación (`final_priority`) se
exportan con `export_candidates.py` y alimentan la siguiente versión.

## Decisiones

- Features v1: `E C D O N Q`; `gap_type` se guarda pero no entra al modelo.
- Escala del activo 1-5 normalizada ÷5. `context_score` y `control_coverage`
  no son features.
- Bandas del baseline en `app/prioritization/baseline.py`.
