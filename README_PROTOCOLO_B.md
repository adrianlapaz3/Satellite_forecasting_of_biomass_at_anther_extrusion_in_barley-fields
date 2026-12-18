# Protocolo B — validación temporal 2026

## Diseño fijado antes de volver a evaluar Test

| Uso | Campañas | Lotes registrados antes de filtros (según inventario suministrado) |
|---|---|---:|
| Train | 2019–2023 | 4.575 |
| Validation | 2026 | 1.033 |
| Test | 2024–2025 | 2.953 |

No se vuelve a sortear 80/20. Todos los lotes elegibles de Train ajustan los parámetros y pesos. El conjunto de validación corresponde exclusivamente a 2026 y selecciona los hiperparámetros y la época de parada; no ajusta pesos, climatologías ni normalizaciones. Test se reserva para reevaluación y no se utiliza para elegir el protocolo. Es una evaluación retrospectiva de otras campañas, no una simulación de un pronóstico emitido en 2024 con información disponible entonces: 2026 participa en la selección. 2024–2025 ya se examinaron con el protocolo anterior.

Se admiten polígonos recurrentes entre campañas y se informa su solapamiento. No se afirma independencia espacial. Los conteos efectivos se recalculan tras limpieza y disponibilidad. Los datos de adquisición del módulo 1 permanecen intactos.

## 1. Instalación en WSL

Guardar el ZIP en `~/article`. Antes de activar, cerrar los notebooks abiertos del proyecto (evitar que VS Code sobrescriba una fuente nueva con una copia vieja), asegurarse de que no hay ejecuciones locales ni seguidores Vast activos, disponer de espacio para datos antiguos y nuevos y conservar la descarga completa anterior.

```bash
cd ~/article
mamba activate seq2seq
python -m zipfile -e protocolo_B_2026.zip .protocol_B
python .protocol_B/protocolo_B_2026/instalar_protocolo_B.py
```

El primer comando de instalación es una vista previa. Revisa la lista de carpetas: `2_Satellite_data_preparation/data` y `figures`, las carpetas generadas de 3.1–3.6 y los antiguos espejos/controles Vast. Si alguna contiene insumos manuales en vez de productos generados, detente antes de activar. Se conservarán dentro del archivo de respaldo.

Cuando la vista previa sea correcta:

```bash
python .protocol_B/protocolo_B_2026/instalar_protocolo_B.py --apply
```

El instalador compara las fuentes entregadas con las instaladas (ignora los outputs de los notebooks; no ignora modificaciones en celdas). Si no coinciden, se detiene antes de tocar resultados. Los notebooks de benchmark y comparación se adaptan sobre la versión **local** existente, conservando su código de guardado de figuras y configuración. Se respalda cada notebook antiguo. Las carpetas de resultados se trasladan por rename en el mismo disco a `.protocol_backups/before_B_…/generated/`; no se borran. Los archivos previos de código quedan en `sources/`. Un marcador impide volver a activar y archivar por accidente los resultados nuevos. El respaldo no sube a Git.

La adquisición (módulo 1), los módulos de biomasa 4–7 y la configuración SSH no se modifican. Los resultados antiguos de módulos 4–7 siguen perteneciendo al protocolo anterior; habrá que recalcularlos después de la comparación NDVI. No mezclar versiones al interpretar resultados.

## 2. Regenerar los productos locales

El ejecutor nuevo usa el journal de Jupyter (nbclient) que ya viene en las fuentes entregadas de módulo 3, extendido al módulo 2. Requiere nbformat, nbclient, ipykernel, matplotlib_inline y todas las dependencias normales del proyecto en el entorno seq2seq. No reinstala paquetes.

Primero ejecutar y revisar solamente la partición:

```bash
python .protocol_B/protocolo_B_2026/ejecutar_preparacion_B.py --through 2.1
```

Verificar la tabla de lotes: 2026 solo Validation, 2019–2023 solo Train, 2024–2025 solo Test. Los conteos de inventario esperados arriba no se usan como filtros. Confirmar el solapamiento espacial descriptivo. Después:

```bash
python .protocol_B/protocolo_B_2026/ejecutar_preparacion_B.py --from 2.2 --through 2.3
```

La selección LOYO se repite exclusivamente con Train (2019–2023). Si el método seleccionado deja de ser M3, la ejecución se detiene para revisar el cambio: la construcción y los experimentos posteriores están configurados para M3. No forzar M3 silenciosamente ni renombrar otro método como M3. Si el método sigue siendo M3:

```bash
python .protocol_B/protocolo_B_2026/ejecutar_preparacion_B.py --from 2.4
```

El orden es 2.4 → 2.5 → 3.1.1 → 3.1.2. Se guardan los notebooks ejecutados en su ubicación habitual tras éxito, y cada notebook, sus estados parciales y figuras emitidas en `.notebook_runs/B_<fecha>/`. Las figuras que crea cada notebook explícitamente se conservan en sus carpetas habituales. Si una celda falla, no se publica un notebook exitoso ficticio; el journal permite ver lo ocurrido. El runner no reanuda una celda interrumpida ni promete reinicio de un export parcial: revisar el error y su directorio antes de reintentar desde la etapa afectada. No repetir etapas con exportadores inmutables si ya terminaron.

## 3. Comprobación obligatoria antes de alquilar una GPU

Revisar la salida de 3.1.1 y el CSV:

```text
3_NDVI_Seq2Seq_modelling/3_1_Horizon_construction/data/horizonDiagnosticsV3/validationCoverage2026BySowingMonth.csv
```

Contiene número de lotes, lotes con observaciones, series y referencias reales por mes de siembra y bin 9–20. Debe existir al menos una referencia primaria en cada bin; una cobertura tardía pequeña merece revisión aun si no es cero. No se establece un umbral arbitrario ni se elimina una campaña para mejorar Test. También revisar las tablas de 3.1.2 y las huellas en `datasetConfiguration.json` y `samplingConfiguration.json`. La configuración compacta incluye el protocolo temporal y los notebooks 3.2–3.4 verifican las campañas efectivas.

## 4. Optuna y entrenamiento

No se cambia la arquitectura original, Huber, predictores de E1–E4, tamaño de batch, número de ensayos (25 por experimento), máximo de 100 épocas, búsqueda de L2 ni las seis semillas (42 primaria y 11,22,33,44,55 replicadas). Se conserva el early stopping en el RRMSE autorregresivo de validación. Optuna usa el 10 % reproducible por lote de Train y Validation; el entrenamiento final usa todas las trayectorias supervisadas de Train y valida sobre toda la partición supervisada de 2026. No se reusa ningún modelo ni estudio anterior.

El protocolo conserva el diseño de reconstrucción conjunta para el ajuste y causal M3 para pronóstico; el modo retrospectivo de dominio de cultivo sigue igual. Se modifica la partición y las dependencias del protocolo, no se resuelven otras cuestiones metodológicas como el criterio F2 retrospectivo. Tampoco se modifica el NDVI de entrada ni se recortan las salidas. La hipótesis sobre L2 se estudiará con la nueva selección; no se promete un aumento de precisión.

Para Vast, **usar una sesión nueva con directorios de resultados vacíos**. No transferir sobre un estudio completado del protocolo anterior. Confirmar que está instalado el parche anterior de guardado:

```bash
grep -n 'ARTICLE_NOTEBOOK_RESULTS' 3_vast_worker.sh
grep -n 'notebooks.sha256' 3_vast_artifacts.py
test -f 3_vast_prueba_notebooks.sh && echo 'Notebook journal test available'
```

Si falta cualquiera de esos elementos, no lanzar todavía: usar la versión actualizada del sistema de guardado de notebooks. Configurar host, puerto e ID de la nueva instancia. Después de que se autorice la transferencia externa:

```bash
bash 3_vast_ssh.sh 3_vast_paquetes.sh
bash 3_vast_subir.sh --authorized
bash 3_vast_ssh.sh 3_vast_prueba_notebooks.sh
bash 3_vast_ssh.sh 3_vast_cache_y_prueba.sh
```

No continuar si falla un piloto. Tras revisar la cobertura y las pruebas, lanzar únicamente Optuna inicialmente:

```bash
bash 3_vast_lanzar.sh optuna
VAST_POLL_SECONDS=60 bash 3_vast_seguir.sh
bash 3_vast_importar.sh
```

Revisar HPO antes de lanzar Train y, solo después de cerrar la selección, Test. Importar cada etapa verificada. La instalación de este paquete no cambia la configuración SSH ni alquila instancias. Para 3.5 y 3.6 se actualizan los controles de campañas; ejecutar los benchmarks nuevamente con los mismos datos y selección 2026. La comparación requiere también los metadatos de módulo 2 y los insumos geográficos que ya usa su código; preparar su transferencia autorizada explícitamente si se ejecuta en Vast. El runner `src/executeNotebook.py` permite archivar esos notebooks ejecutados y sus figuras tal como se documentó en el parche anterior. No usar la copia previa de 3.6.

## 5. Verificación realizada y límites

Se comprobaron las 19 nuevas fuentes de notebook, limpiadas de resultados anteriores, y todos los archivos Python mediante análisis sintáctico. Se probó en una copia sintética que la vista previa no altera archivos; una modificación de fuente detiene la instalación; la activación archiva los resultados sin tocar adquisición; los 23 notebooks antiguos quedan respaldados; una segunda activación se rechaza. Se probaron controles de asignación sobre tablas sintéticas con campañas incorrectas, duplicados y un identificador espacial recurrente. Las pruebas de referencia y LightGBM del módulo 3 se ajustaron a las nuevas campañas.

No se ejecutaron datos reales ni TensorFlow, Optuna, LightGBM, GeoPandas o el kernel Jupyter en el entorno de preparación: sus dependencias no estaban disponibles. Por tanto, las verificaciones reales serán 2.1, las etapas de preparación y el piloto remoto. No se ha escrito en el repositorio del usuario ni se ha utilizado la instancia anterior.
