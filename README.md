# Predicción de riesgo académico en matemáticas

Proyecto de ciencia de datos orientado a identificar posibles casos de bajo rendimiento en matemáticas y apoyar el acompañamiento docente.

**Dashboard publicado:** https://gestion-de-proyectos.streamlit.app  
**Tablero de gestión (Trello):** https://trello.com/b/beWTkJsh/educacion-mediante-machine-learning

## Contenido
- `matematicas-train-validacion-test.ipynb`: análisis exploratorio, preparación de datos, entrenamiento y comparación de modelos, evaluación, auditoría de equidad por subgrupos y predicción por lotes.
- `experimentos/Matematicas_Optimizacion_Modelo.ipynb`: experimento de optimización que respalda la decisión de mantener HistGradientBoosting con umbral 0,14.
- `salidas_matematicas/`: salidas versionadas de cada ejecución (métricas, auditoría, ficha del modelo, modelo serializado y script de inferencia).
- `lote_matematicas_1500.csv`: lote de 1.500 predicciones sintéticas que consume el dashboard (224 alertas).
- `T11_verificacion_lote.ipynb`: la misma verificación lista para Google Colab.
- `verificar_lote.py`: verificación del lote (1.500 registros, IDs únicos, alerta cuando la probabilidad es igual o superior a 0,14 y total de alertas).
- `dashboard_matematicas.py`: dashboard docente en Streamlit (reemplaza la visualización en Power BI prevista en el plan).

## Ejecuciones guardadas en `salidas_matematicas/`
| Carpeta | Modelo y umbral | Uso |
|---|---|---|
| `20261105T135517_37d8b059` | HistGradientBoosting, umbral 0,14 | Primera ejecución oficial (recall 78,99 %) |
| `20261111T010106_22ef1d43` | Boosting 31 hojas, umbral 0,1751 | Experimento de optimización, **no adoptado** (recall 74,32 %) |
| `20261111T013930_7f71df6b` | HistGradientBoosting, umbral 0,14 | **Versión oficial**: mismas métricas que 37d8b059; genera el lote y el dashboard |

El dashboard solo acepta lotes de HistGradientBoosting con umbral 0,14.

## Ejecución
1. Cuaderno: abrir el `.ipynb` en Google Colab y ejecutar las celdas en orden. El código descarga los datos desde Kaggle y genera los archivos de resultados.
2. Verificar el lote: `python verificar_lote.py` (en Colab, usar `T11_verificacion_lote.ipynb`)
3. Dashboard local: `python -m streamlit run dashboard_matematicas.py`

## Funciones del dashboard para docentes
- Vista «Mis cursos» por perfil docente, con estudiantes evaluados, alertas y pendientes por curso.
- Prioridad de revisión: 🔴 Alta (50 % o más), 🟠 Media (30 % a 49 %) y 🟡 Baja (14 % a 29 %).
- Búsqueda de estudiante por código.
- Registro de revisión con observación breve y fecha (requerimiento RF-06 del plan).
- Descarga de la lista en CSV compatible con Excel.
- Guía rápida de uso dentro de la aplicación.

## Consideraciones
Se utilizan datos sintéticos y un corte provisional de 60 puntos para definir bajo rendimiento. Las predicciones requieren revisión docente y no sustituyen el criterio profesional. Los perfiles docentes son simulados; la autenticación, el cifrado y el registro de accesos (RNF-02) quedan para la etapa institucional.
