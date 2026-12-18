# Guardado real de notebooks y figuras — Module 3 / Vast.ai

## Qué fallaba

El launcher 3.2–3.4 anterior interpretaba las celdas mediante exec() y conservaba stdout en logs. No escribía los outputs Jupyter. Los manifiestos SHA-256 y rsync verificaban datos, no los notebooks ni sus figuras. El resultado podía ser un LISTO sin notebooks ejecutados.

## Qué cambia

- El launcher utiliza nbclient e ipykernel reales (el mismo intérprete Python que el coordinador usa para lanzar los procesos GPU). No se cambian las celdas de los 12 notebooks, las semillas, el protocolo o los hiperparámetros.
- El kernel usa IPC local y un kernelspec temporal de nombre propio. La distribución de GPU sigue a cargo de runExperiments y parallelExecution.
- Los notebooks ejecutados guardan tablas HTML, mensajes, figuras y errores reales. Se guardan atómicamente al iniciar y finalizar cada celda de código; cuando llegan mensajes de una celda larga, también se actualiza como máximo cada 30 segundos. Los logs de GPU y los resultados científicos siguen siendo archivos separados. Una pérdida abrupta de VM puede perder el trabajo de la celda en curso o lo aún no sincronizado.
- Las figuras que Matplotlib emite en el notebook se extraen en PNG (300 dpi) y PDF, con nombres específicos por notebook/celda/salida. No se recrean imágenes desde métricas ni se inventan outputs.
- Cada corrida tiene un archivo de notebook independiente bajo .vast/runs/<run-id>/notebooks/. Los originales remotos no se modifican. El seguidor sincroniza primero esa carpeta y los logs, luego los datos. Intervalo por defecto: 60 segundos; no garantiza que una transferencia grande termine en 60 segundos.
- LISTO exige notebooks COMPLETE, celdas de código ejecutadas, sin errores, fuentes de celdas iguales a los originales, pares PNG/PDF y un manifiesto SHA-256. El seguidor comprueba los dos manifiestos antes de marcar la corrida verificada.
- La importación actualiza las salidas del notebook local únicamente si las fuentes de todas sus celdas coinciden con el notebook ejecutado. Se guarda copia previa en .vast_notebook_backup/. Los resultados científicos distintos nunca se sobrescriben automáticamente.
- La prueba remota aislada verifica stdout, tabla HTML, PNG/PDF y un error intencional que debe propagarse conservando un notebook FAILED. Se ejecuta automáticamente antes de la etapa científica y también puede ejecutarse manualmente.

## 1. Instalar localmente (WSL)

Descargar el ZIP y situarlo en ~/article. No ejecutar mientras haya un seguidor o una corrida activos.

```bash
cd ~/article
python -m zipfile -e module3_guardado_notebooks_update.zip .update_notebooks
python .update_notebooks/module3_guardado_notebooks_update/3_instalar_guardado_notebooks.py
```

El instalador verifica las versiones de origen que se revisaron y aborta si alguna difiere, sin modificar archivos. Es idempotente para el mismo patch. No sustituye la configuración local de Vast ni los notebooks científicos. La carpeta de extracción y las copias de respaldo son locales; no incluirlas en Git.

## 2. Nueva instancia, una vez cerrada la partición científica

Configurar 3_vast_config.local.sh con host/puerto/ID de la nueva instancia. Usar un ID de sesión único; no reutilizar NUEVO_INSTANCE_ID. Si cambió el protocolo científico, preparar los nuevos compactos, muestreos, huellas y notebooks compatibles antes de subir; este parche no hace ese cambio. No mezclar salidas viejas y nuevas en directorios data/E* de una misma etapa. Conservar la ejecución anterior separada.

```bash
cd ~/article
bash 3_vast_ssh.sh 3_vast_paquetes.sh
bash 3_vast_subir.sh --authorized
bash 3_vast_ssh.sh 3_vast_prueba_notebooks.sh
bash 3_vast_ssh.sh 3_vast_cache_y_prueba.sh
```

Esperar NOTEBOOK JOURNAL OK y el piloto GPU OK. Si una prueba falla, no iniciar Optuna; resolver primero. Se mantienen las comprobaciones de espacio, seguridad de datos, protocolo y versión del código originales. No subir datos a Git.

## 3. Ejecutar por etapas

```bash
bash 3_vast_lanzar.sh optuna
VAST_POLL_SECONDS=60 bash 3_vast_seguir.sh
bash 3_vast_importar.sh
```

Después de verificar y revisar Optuna, repetir con train y, cuando corresponda metodológicamente, evaluate. Importar al terminar **cada etapa** si se lanzaron con IDs separados. Los resultados de cada corrida están archivados bajo su propio ID. Cuando ya esté autorizado ejecutar las tres etapas sin revisión intermedia, usar all en vez de optuna (un ID, 12 notebooks). En ese caso importar al final.

En caso de conflicto de datos locales, la importación se niega a sobrescribirlos. Los notebooks verificados siguen disponibles en .vast_downloads/<session>/.vast/runs/<run-id>/notebooks/. No borrar resultados anteriores: archivarlos de forma explícita antes de importar un nuevo protocolo.

## 4. Dónde mirar mientras corre

En una segunda terminal: bash 3_vast_estado.sh. Los notebooks guardados incrementalmente se encuentran en:

```text
.vast_downloads/<session>/.vast/runs/<run-id>/notebooks/
  3_NDVI_Seq2Seq_modelling/
    3_2_Hyperparameter_optimization/
      3_2_E1.ipynb
      figures/3_2_E1/cell_XX_output_XX.png
      figures/3_2_E1/cell_XX_output_XX.pdf
```

Abrir estas copias en modo lectura. No editarlas mientras se sincronizan. Si se pierde la conexión, relanzar el seguidor para el mismo ID. Si falla una celda, conservar la copia parcial, leer sus mensajes y los logs. La corrida no se marcará LISTO. No destruir Vast hasta verificar e importar las salidas y comprobar que los notebooks se abren.

## 5. Benchmarks 3.5 y comparación 3.6

El launcher oficial adjunto solamente automatiza 3.2–3.4. Los notebooks extra se ejecutaban manualmente. El mismo ejecutor ahora permite guardarlos con checkpoints y figuras, después de transferir sus notebooks/módulos/insumos y verificar dependencias. Desde una terminal remota, con ningún otro proceso ejecutando/leyendo/escribiendo los mismos resultados:

```bash
cd /workspace/article
export ARTICLE_ROOT="$PWD"
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=32
M=3_NDVI_Seq2Seq_modelling
A="$PWD/.vast/extra_notebooks_$(date -u +%Y%m%dT%H%M%S)"
for n in "$M/3_5_Benchmark_models/3_5_1_Reference_models.ipynb" \
         "$M/3_5_Benchmark_models/3_5_2_Parametric_curve.ipynb" \
         "$M/3_5_Benchmark_models/3_5_3_LightGBM.ipynb" \
         "$M/3_6_Model_comparison/3_6_Model_comparison.ipynb"; do
  /venv/main/bin/python "$M/src/executeNotebook.py" "$n" --root "$PWD" --archive "$A" || break
done
echo "Executed copies: $A"
```

Verificar primero que las rutas corresponden a la estructura real (anteriormente la carpeta local 3.6 tenía una extensión .ipynb). El runner no altera los originales ni sustituye automáticamente esos notebooks. Descargar el archivo A con rsync y verificar sus notebooks, además de las carpetas data/figures de 3.5/3.6 creadas por su propio código. No se amplía el upload automático para incluir materiales de esos módulos. La comparación puede guardar figuras directamente en figures/ que no se muestran en las celdas y que, por tanto, se deben descargar desde el directorio científico original.

## 6. Alcance de pruebas

Sintaxis de todos los shells y Python revisada; pruebas sintéticas de manifiestos, SHA-256, respaldo, prevención de modificación de fuentes y detección de corrupción superadas. Se verificó que el formateador de Matplotlib produce PNG y PDF. En el entorno de preparación no fue posible iniciar el kernel real por restricción de sockets IPC/TCP; por eso el test real en Vast se exige antes de cada corrida. No se ha probado una GPU ni el servidor remoto en esta sesión. No se garantiza la supervivencia de información que todavía no se había escrito o descargado al perder una instancia.

No se modifica ningún criterio del diseño científico, ni se ejecuta ningún estudio o instancia desde este paquete.
