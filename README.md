# Reportes ciudadanos de la CDMX · Dashboard 2023

Dashboard en Streamlit (consultas con **DuckDB**) sobre los tiempos de atención de los reportes ciudadanos de la
Ciudad de México en **2023** (569,362 reportes). Tiene dos vistas:

* **Dashboard final** (la página que abre el enlace): recomendación, indicadores, gráficas interactivas, segmentos,
  mapa y conclusiones, todo en una sola página. El botón **Ir a desarrollo por pasos** abre la otra vista.
* **Desarrollo por pasos**: un recorrido de 7 pasos con **Anterior / Siguiente**, un selector para saltar a cualquier
  paso y el botón **Dashboard final** para volver.

**Pregunta de decisión:** ¿a qué temas, canales y alcaldías conviene dar prioridad para reducir los días que tarda
en concluirse un reporte ciudadano?

## Cobertura de la rúbrica

| Paso | Unidad | Contenido |
|---|---|---|
| 1 Planteamiento y datos | U1 | Situación, pregunta, tipos de dato, fuente, riesgos éticos, protocolo de manejo y por qué el dataset sirve |
| 2 Exploración | U2 | Media, mediana, desviación estándar, rango, histograma, diagrama de caja, regla de Tukey y comparación por canal, trimestre o alcaldía |
| 3 Limpieza de datos | U3 | Imputación por mediana (edad), capping al P99 (días de atención) y z-score (variables del K-means), con antes y después |
| 4 Pruebas de hipótesis | U4 | Prueba t de Student con IC 95% y regresión lineal simple con r de Pearson; supuestos y limitaciones |
| 5 Segmentos de temas | U5 | K-means con k elegido por coeficiente de silueta; cada segmento con nombre y acción |
| 6 Territorio y tiempo | U6 | Mapa por alcaldía y mapa de calor por día y hora |
| 7 Conclusión y recomendación | U6 | Narrativa de datos y recomendación calculada con los resultados |

Elementos interactivos: interruptor de la base de análisis, selector de comparación, selección de canales A y B,
datos depurados u originales, mínimos de tamaño de grupo, número de segmentos k y métrica del mapa.

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en línea (Streamlit Community Cloud)

1. Sube esta carpeta a un repositorio de GitHub (el archivo de datos pesa 3.4 MB).
2. En <https://share.streamlit.io> crea una app nueva, elige el repositorio y pon `app.py` como archivo principal.
3. Copia el enlace público en la entrega.

## Ejecutar con Docker

```bash
docker build -t reportes-cdmx .
docker run -p 8501:8501 reportes-cdmx
```

## Estructura

| Archivo | Contenido |
|---|---|
| `app.py` | Aplicación de Streamlit; carga el archivo en DuckDB y consulta con SQL |
| `data/reportes_cdmx_publico.csv.gz` | Datos generalizados (sin folio, colonia ni código postal; edad en rangos; coordenadas a ~1 km) |
| `data/alcaldias_cdmx.geojson` | Polígonos de las 16 alcaldías |
| `prepare_data.py` | Genera la versión pública a partir de `datos2023.csv`: `python prepare_data.py datos2023.csv` |
| `.streamlit/config.toml` | Tema y configuración |
| `Dockerfile`, `requirements.txt` | Despliegue |

## Cómo funciona

* **DuckDB** crea una base en memoria al iniciar, carga el CSV comprimido en la tabla `reportes` y responde cada
  gráfica con SQL (medianas, cuartiles, conteos). Calcula también `dias_cap`, la variable con capping al percentil 99.
* **SciPy** calcula la prueba t, Levene, Welch, Mann-Whitney, la regresión, Spearman y Shapiro-Wilk.
* **scikit-learn** ejecuta K-means y el coeficiente de silueta sobre los temas, estandarizados con z-score.
* **Streamlit** guarda el paso actual en `st.session_state`; los botones lo cambian con un callback.
* Los textos de interpretación y la recomendación final se generan con los resultados, así que se actualizan si
  cambia la base de análisis.

## Decisiones de análisis

* Se excluye por defecto el canal Interoperabilidad Iztapalapa (15% de los reportes, mediana de 0 días).
* El tema «Otro» (25% de los reportes) se excluye de los análisis por tema porque no permite proponer acciones.
* Solo se miden reportes **concluidos**; los tiempos reales de los abiertos son mayores.

## Fuentes y limitaciones

* Datos: reportes ciudadanos de la CDMX 2023 (`datos2023.csv`). *Completar con el enlace de la fuente oficial.*
* Polígonos: Marco Geoestadístico (INEGI), tomados de un repositorio público de GitHub; verificar su licencia o
  sustituir por el archivo oficial.
* Los resultados muestran asociaciones, no causas; las alcaldías no están normalizadas por población.
