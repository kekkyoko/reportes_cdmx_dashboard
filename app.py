"""Dashboard: tiempos de atención de los reportes ciudadanos de la CDMX (2023).

Dos vistas: el dashboard final (página de inicio) y el desarrollo por pasos (Anterior / Siguiente
y selector para saltar a cualquier paso), que cubre la rúbrica:
U1 situación y datos · U2 estadística descriptiva · U3 limpieza · U4 inferencia ·
U5 K-means · U6 dashboard con narrativa y recomendación.
Las consultas pesadas se hacen con DuckDB; SciPy y scikit-learn hacen las pruebas y el K-means.
"""
import json
import unicodedata
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Reportes ciudadanos CDMX · 2023", layout="wide", initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ Constantes de la situación
ANIO = 2023
FUENTE = "Reportes ciudadanos de la Ciudad de México, 2023 (archivo datos2023.csv, datos abiertos)"
SITUACION = (
    "Eres parte del equipo que da seguimiento a los reportes que los ciudadanos hacen a la Ciudad de México "
    "(falta de agua, alumbrado, baches, poda de árboles y más). Hay recursos limitados y cientos de miles de "
    "reportes al año: no se puede mejorar todo a la vez."
)
PREGUNTA = (
    "¿A qué temas, canales y alcaldías conviene dar prioridad para reducir los días que tarda en concluirse "
    "un reporte ciudadano?"
)

DATA = Path(__file__).parent / "data"
CONFIG = {"displayModeBar": False}
INDIGO, NARANJA, TEAL, PIZARRA, GRIS = "#4F46E5", "#F97316", "#0D9488", "#64748B", "#CBD5E1"
COLORES_SEG = [INDIGO, TEAL, NARANJA, "#A855F7", "#0EA5E9", "#EAB308", "#EC4899", PIZARRA]
CENTRO_MAPA = {"lat": 19.36, "lon": -99.14}
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
RANGOS_EDAD = ["<18", "18-29", "30-44", "45-59", "60+"]
CANALES = {
    "APP CDMX": "App CDMX",
    "INTEROPERABILIDAD IZTAPALAPA": "Interoperabilidad Iztapalapa",
    "INTEROPERABILIDAD MIGUEL HIDALGO": "Interoperabilidad Miguel Hidalgo",
    "INTEROPERABILIDAD XOCHIMILCO": "Interoperabilidad Xochimilco",
    "OPERADOR TELEFÓNICO - VENTANILLA": "Operador telefónico - ventanilla",
    "OPERADOR TELEFÓNICO LOCATEL": "Operador telefónico Locatel",
    "PORTAL CIUDADANO SUAC": "Portal Ciudadano SUAC",
    "USUARIOS SUAC DEPENDENCIA": "Usuarios SUAC dependencia",
}
CANAL_IZT = "Interoperabilidad Iztapalapa"
FEATURES = ["ln", "mediana", "cierre"]  # volumen (log10), mediana de días, tasa de cierre

PASOS = [
    ("Planteamiento y datos", "U1"),
    ("Exploración", "U2"),
    ("Limpieza de datos", "U3"),
    ("Pruebas de hipótesis", "U4"),
    ("Segmentos de temas", "U5"),
    ("Territorio y tiempo", "U6"),
    ("Conclusión y recomendación", "U6"),
]

# ------------------------------------------------------------------ Estilo
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
html, body, .stApp, .stApp :is(p, h1, h2, h3, h4, li, label, button, input, textarea, td, th, a, caption) {
    font-family: 'Poppins', sans-serif;
}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer { display: none !important; }
.block-container { max-width: 1040px; padding-top: 2.2rem; padding-bottom: 3rem; }
h1, h2, h3 { letter-spacing: -0.02em; color: #111827; }
h3 { font-weight: 600; font-size: 1.25rem; margin-top: 1.6rem; }
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 20px; background: #FFFFFF; border: 1px solid #E5E7EB; box-shadow: 0 1px 2px rgba(17,24,39,.04);
}
.eyebrow, .titulo, .mensaje, .mensaje div, .kpi, .kpi div, .seg, .seg div, .rec, .rec div, .nota,
.stApp [data-testid="stMarkdownContainer"] span { font-family: 'Poppins', sans-serif; }
.eyebrow { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: #4F46E5; font-weight: 600; }
.titulo { font-size: 2.1rem; font-weight: 700; letter-spacing: -0.03em; color: #111827; margin: .15rem 0 .9rem; line-height: 1.15; }
.progreso { height: 6px; background: #E5E7EB; border-radius: 999px; overflow: hidden; margin-bottom: 1.4rem; }
.progreso > div { height: 100%; background: #4F46E5; border-radius: 999px; transition: width .3s; }
.mensaje { background: #EEF2FF; border-radius: 20px; padding: 1.1rem 1.4rem; margin: .2rem 0 1.2rem; color: #1E1B4B; }
.mensaje .t { font-weight: 600; font-size: 1.15rem; line-height: 1.35; }
.mensaje .d { font-size: .92rem; margin-top: .35rem; color: #3730A3; }
.kpi { background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 18px; padding: 1rem 1.15rem; height: 100%; }
.kpi .l { font-size: .68rem; letter-spacing: .08em; text-transform: uppercase; color: #6B7280; font-weight: 500; }
.kpi .v { font-size: 1.65rem; font-weight: 600; color: #111827; line-height: 1.25; }
.kpi .n { font-size: .75rem; color: #6B7280; }
.seg { border-radius: 20px; padding: 1.1rem 1.25rem; background: #fff; border: 1px solid #E5E7EB; min-height: 360px; }
.seg .nombre { font-weight: 600; font-size: 1.05rem; }
.seg .meta { font-size: .78rem; color: #6B7280; margin: .15rem 0 .6rem; }
.seg .acc { font-size: .88rem; color: #111827; }
.nota { font-size: .8rem; color: #6B7280; }
.rec { border-radius: 20px; padding: 1.2rem 1.4rem; background: #111827; color: #F9FAFB; margin-bottom: 1rem; }
.rec .t { font-size: 1.25rem; font-weight: 600; line-height: 1.35; }
.rec .d { font-size: .9rem; color: #D1D5DB; margin-top: .4rem; }
div[data-testid="stButton"] > button { border-radius: 999px; padding: .5rem 1.6rem; font-weight: 500; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def estilo(fig, alto=360, leyenda=False):
    fig.update_layout(
        font={"family": "Poppins, sans-serif", "size": 12, "color": "#374151"},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=alto, showlegend=leyenda,
        margin={"l": 0, "r": 10, "t": 46, "b": 0}, title_font={"size": 14, "color": "#111827"},
        colorway=COLORES_SEG, hoverlabel={"font_family": "Poppins, sans-serif"},
    )
    fig.update_xaxes(gridcolor="#EEF0F4", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF0F4", zeroline=False)
    return fig


def kpi(etiqueta, valor, nota=""):
    return (f'<div class="kpi"><div class="l">{etiqueta}</div><div class="v">{valor}</div>'
            f'<div class="n">{nota}</div></div>')


def kpis(items):
    cols = st.columns(len(items))
    for col, (e, v, n) in zip(cols, items):
        col.markdown(kpi(e, v, n), unsafe_allow_html=True)


def mensaje(titular, detalle=""):
    d = f'<div class="d">{detalle}</div>' if detalle else ""
    st.markdown(f'<div class="mensaje"><div class="t">{titular}</div>{d}</div>', unsafe_allow_html=True)


def n0(x):
    return f"{x:,.0f}"


MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def fecha_es(f):
    return f"{f.day} {MESES[f.month - 1]} {f.year}"


def pf(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def normaliza(texto):
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return texto.upper().strip()


# ------------------------------------------------------------------ Datos
@st.cache_data
def cargar_geojson():
    with open(DATA / "alcaldias_cdmx.geojson", encoding="utf-8") as f:
        geo = json.load(f)
    nombres = {}
    for ft in geo["features"]:
        clave = normaliza(ft["properties"]["NOMGEO"])
        ft["properties"]["KEY"] = clave
        nombres[clave] = ft["properties"]["NOMGEO"]
    return geo, nombres


@st.cache_resource(show_spinner="Cargando los datos de 2023 en DuckDB...")
def conexion():
    """Base DuckDB en memoria con la tabla `reportes`. `dias_cap` es la variable con capping al percentil 99."""
    con = duckdb.connect()
    _, nombres = cargar_geojson()
    con.register("mapa_canales", pd.DataFrame({"original": list(CANALES), "canal": list(CANALES.values())}))
    con.register("mapa_alcaldias", pd.DataFrame({"clave": list(nombres), "nombre": list(nombres.values())}))
    ruta = (DATA / "reportes_cdmx_publico.csv.gz").as_posix()
    con.execute(f"""
        CREATE TABLE reportes AS
        WITH r AS (SELECT * FROM read_csv('{ruta}', header = true)),
             lim AS (SELECT quantile_cont(dias_atencion, 0.99) AS p99 FROM r)
        SELECT r.fecha_solicitud,
               r.hora,
               month(r.fecha_solicitud)                                             AS mes,
               'T' || CAST(quarter(r.fecha_solicitud) AS VARCHAR)                   AS trimestre,
               isodow(r.fecha_solicitud) - 1                                        AS dia_semana,
               COALESCE(c.canal, r.tipo_de_entrada)                                 AS canal,
               upper(left(r.tema_solicitud, 1)) || lower(substr(r.tema_solicitud, 2)) AS tema,
               r.sexo,
               r.rango_edad,
               r.edad_invalida,
               COALESCE(r.alcaldia, 'SIN DATO')                                     AS alcaldia,
               COALESCE(m.nombre, 'Sin dato')                                       AS alcaldia_nombre,
               r.estatus,
               r.dias_atencion,
               CASE WHEN r.dias_atencion IS NULL THEN NULL ELSE least(r.dias_atencion, lim.p99) END AS dias_cap,
               lim.p99                                                              AS limite_cap,
               r.latitud,
               r.longitud
        FROM r CROSS JOIN lim
        LEFT JOIN mapa_canales c ON r.tipo_de_entrada = c.original
        LEFT JOIN mapa_alcaldias m ON r.alcaldia = m.clave
    """)
    return con


@st.cache_data(show_spinner=False)
def consulta(sql, params=()):
    return conexion().cursor().execute(sql, list(params)).df()


# La exclusión del canal Iztapalapa se decide en el paso 1 y se conserva al cambiar de paso
EXCL = st.session_state.get("excl", True)
COND = f"canal <> '{CANAL_IZT}'" if EXCL else "TRUE"
BASE_TXT = "sin el canal Iztapalapa" if EXCL else "con todos los canales"
geo, ALC_NOMBRE = cargar_geojson()


@st.cache_data(show_spinner=False)
def estadisticos(cond):
    return consulta(f"""
        SELECT count(*) AS n, avg(dias_atencion) AS media, median(dias_atencion) AS mediana,
               stddev_samp(dias_atencion) AS sd, min(dias_atencion) AS minimo, max(dias_atencion) AS maximo,
               quantile_cont(dias_atencion, 0.25) AS q1, quantile_cont(dias_atencion, 0.75) AS q3,
               skewness(dias_atencion) AS asimetria
        FROM reportes WHERE dias_atencion IS NOT NULL AND {cond}
    """).iloc[0]


@st.cache_data(show_spinner=False)
def tabla_temas(cond, minimo):
    d = consulta(f"""
        SELECT tema, count(*) AS reportes, count(dias_atencion) AS concluidos,
               100.0 * count(dias_atencion) / count(*) AS cierre,
               median(dias_atencion) AS mediana, quantile_cont(dias_atencion, 0.9) AS p90
        FROM reportes WHERE {cond} AND tema <> 'Otro'
        GROUP BY 1 HAVING count(dias_atencion) >= ? ORDER BY reportes DESC
    """, (minimo,))
    d["ln"] = np.log10(d["reportes"])
    return d


def zscore(df, cols=FEATURES):
    return (df[cols] - df[cols].mean()) / df[cols].std(ddof=0)


@st.cache_data(show_spinner=False)
def siluetas(datos, estandarizar):
    X = zscore(datos).to_numpy() if estandarizar else datos[FEATURES].to_numpy()
    out = {}
    for k in range(2, 9):
        if k >= len(X):
            break
        etiquetas = KMeans(k, n_init=20, random_state=42).fit_predict(X)
        out[k] = silhouette_score(X, etiquetas)
    return pd.Series(out)


@st.cache_data(show_spinner=False)
def segmentar(datos, k):
    Z = zscore(datos)
    km = KMeans(k, n_init=20, random_state=42).fit(Z.to_numpy())
    return km.labels_, pd.DataFrame(km.cluster_centers_, columns=FEATURES)


def caja(df, x="grupo", colores=None):
    """Diagrama de caja a partir de cuartiles calculados en DuckDB (bigotes con la regla de Tukey)."""
    fig = go.Figure()
    for r in df.itertuples():
        iqr = r.q3 - r.q1
        fig.add_trace(go.Box(
            x=[getattr(r, x)], name=getattr(r, x), q1=[r.q1], median=[r.mediana], q3=[r.q3],
            lowerfence=[max(r.minimo, r.q1 - 1.5 * iqr)], upperfence=[min(r.maximo, r.q3 + 1.5 * iqr)],
            marker_color=(colores or {}).get(getattr(r, x), INDIGO), line={"width": 1.4}))
    return fig


# ------------------------------------------------------------------ Navegación
if "paso" not in st.session_state:
    st.session_state["paso"] = 0


def ir(delta):
    st.session_state["paso"] = min(max(st.session_state["paso"] + delta, 0), len(PASOS) - 1)
    st.session_state["subir"] = True  # solo se sube al inicio de la página cuando cambia el paso


NOMBRES_PASO = [f"{i + 1} · {n}" for i, (n, _) in enumerate(PASOS)]


def saltar(clave):
    st.session_state["paso"] = NOMBRES_PASO.index(st.session_state[clave])
    st.session_state["subir"] = True


def a_final():
    st.session_state["vista"] = "final"
    st.session_state["subir"] = True


def a_pasos(n=0):
    st.session_state["vista"] = "pasos"
    st.session_state["paso"] = n
    st.session_state["subir"] = True


def encabezado(i):
    nombre, unidad = PASOS[i]
    izq, med, der = st.columns([2.6, 2.8, 1.8], vertical_alignment="bottom")
    izq.markdown(f'<div class="eyebrow">Paso {i + 1} de {len(PASOS)} · {unidad}</div>'
                 f'<div class="titulo">{nombre}</div>', unsafe_allow_html=True)
    med.selectbox("Ir a un paso", NOMBRES_PASO, index=i, key=f"ir{i}", on_change=saltar, args=(f"ir{i}",))
    der.button("Dashboard final", on_click=a_final, key=f"fin{i}", width="stretch")
    st.markdown(f'<div class="progreso"><div style="width:{(i + 1) / len(PASOS) * 100:.0f}%"></div></div>',
                unsafe_allow_html=True)


def pie(i):
    st.write("")
    izq, centro, der = st.columns([1, 3, 1])
    izq.button("Anterior", on_click=ir, args=(-1,), disabled=i == 0, width="stretch", key=f"ant{i}")
    centro.markdown(f'<div class="nota" style="text-align:center;padding-top:.7rem">{PASOS[i][0]}</div>',
                    unsafe_allow_html=True)
    der.button("Siguiente", on_click=ir, args=(1,), disabled=i == len(PASOS) - 1, type="primary",
               width="stretch", key=f"sig{i}")


def subir():
    if not st.session_state.pop("subir", False):
        return
    js = ("<script>const ir=()=>{try{const m=window.parent.document.querySelector('[data-testid=\"stMain\"]');"
          "if(m){m.scrollTo({top:0});}window.parent.scrollTo(0,0);}catch(e){}};"
          "ir();setTimeout(ir,150);setTimeout(ir,500);</script>")
    if hasattr(st, "iframe"):
        st.iframe(js, height=1)
    else:
        components.html(js, height=0)


# ================================================================== PASO 1 · Planteamiento y datos (U1)
def paso_planteamiento():
    tot = consulta("""
        SELECT count(*) AS n, count(dias_atencion) AS concluidos, count(DISTINCT tema) AS temas,
               count(DISTINCT canal) AS canales, min(fecha_solicitud) AS desde, max(fecha_solicitud) AS hasta,
               sum(edad_invalida::INT) AS edades_invalidas
        FROM reportes""").iloc[0]
    izt = consulta(f"SELECT count(*) AS n, median(dias_atencion) AS med FROM reportes WHERE canal = '{CANAL_IZT}'").iloc[0]
    resto = consulta(f"SELECT median(dias_atencion) AS med FROM reportes WHERE canal <> '{CANAL_IZT}'").iloc[0]

    mensaje("Cada reporte ciudadano es una promesa de atención. ¿Cuántos días tarda en cumplirse?",
            f"En {ANIO} la ciudad recibió {n0(tot['n'])} reportes. Este recorrido responde en siete pasos a qué "
            "conviene atender primero.")

    with st.container(border=True):
        st.markdown("#### Situación")
        st.write(SITUACION)
        st.markdown("#### Pregunta de decisión")
        st.markdown(f"**{PREGUNTA}**")
        st.caption("Medida de resultado: días entre la fecha de solicitud y la fecha en que el reporte se concluye.")

    kpis([
        ("Reportes", n0(tot["n"]), f"{fecha_es(tot['desde'])} a {fecha_es(tot['hasta'])}"),
        ("Concluidos", f"{tot['concluidos'] / tot['n'] * 100:.0f}%", f"{n0(tot['concluidos'])} reportes"),
        ("Temas", n0(tot["temas"]), "categorías de solicitud"),
        ("Canales", n0(tot["canales"]), "formas de ingreso"),
    ])

    st.markdown("### Decisión de análisis")
    with st.container(border=True):
        st.toggle("Excluir el canal Interoperabilidad Iztapalapa de los tiempos de atención",
                  value=st.session_state.get("excl", True), key="excl_w",
                  on_change=lambda: st.session_state.update(excl=st.session_state["excl_w"]))
        st.caption(
            f"Ese canal reúne {izt['n'] / tot['n'] * 100:.0f}% de los reportes y su mediana es de {izt['med']:.0f} días, "
            f"contra {resto['med']:.0f} del resto: casi todo se cierra el mismo día y distorsiona las comparaciones. "
            "Todos los pasos siguientes respetan esta decisión.")

    st.markdown("### Descripción del conjunto de datos")
    calidad = consulta("""
        SELECT 100.0 * avg((tema <> 'Otro')::INT) AS tema, 100.0 * avg((sexo IS NOT NULL)::INT) AS sexo,
               100.0 * avg((rango_edad IS NOT NULL)::INT) AS edad, 100.0 * avg((alcaldia <> 'SIN DATO')::INT) AS alcaldia,
               100.0 * avg((latitud IS NOT NULL)::INT) AS coord, 100.0 * avg((dias_atencion IS NOT NULL)::INT) AS conc
        FROM reportes""").iloc[0]
    tabla = pd.DataFrame([
        ("Fecha de solicitud", "Temporal", "Periodo y trimestre", 100),
        ("Hora", "Cuantitativa discreta (0 a 23)", "Cuándo se reporta", 100),
        ("Canal de ingreso", "Cualitativa nominal", "Comparar canales", 100),
        ("Tema", "Cualitativa nominal", "Comparar y segmentar temas", calidad["tema"]),
        ("Sexo", "Cualitativa nominal", "Contexto", calidad["sexo"]),
        ("Rango de edad", "Cualitativa ordinal", "Limpieza (U3)", calidad["edad"]),
        ("Alcaldía", "Cualitativa nominal", "Mapa y comparación territorial", calidad["alcaldia"]),
        ("Coordenadas", "Cuantitativa continua", "Mapa de concentración", calidad["coord"]),
        ("Días de atención", "Cuantitativa discreta (razón)", "Variable de resultado", calidad["conc"]),
    ], columns=["Variable", "Tipo de dato", "Para qué se usa", "% con dato"])
    st.dataframe(tabla.style.format({"% con dato": "{:.0f}%"}), hide_index=True, width="stretch")
    st.caption(f"Fuente: {FUENTE}. Polígonos de alcaldías: Marco Geoestadístico (INEGI). "
               "En la columna de tema, «Otro» se considera dato faltante y se excluye de los análisis por tema.")

    izq, der = st.columns(2)
    with izq, st.container(border=True):
        st.markdown("#### Riesgos éticos identificados")
        st.markdown(
            "- **Reidentificación:** fecha, hora, lugar, tema, sexo y edad combinados pueden señalar a una persona.\n"
            "- **Datos sensibles:** hay temas como quejas contra funcionarios, asistencia social o desempleo.\n"
            "- **Sesgo de representación:** reporta quien tiene acceso y confianza en los canales; no refleja todos "
            "los problemas de la ciudad.\n"
            "- **Canales exclusivos:** el canal de Iztapalapa funciona distinto y puede confundirse con un efecto "
            "territorial.")
    with der, st.container(border=True):
        st.markdown("#### Protocolo de manejo ético")
        st.markdown(
            "- **Minimización:** se eliminan folio, colonia y código postal.\n"
            f"- **Generalización:** la edad se agrupa en rangos y las coordenadas se redondean a ~1 km "
            f"({n0(tot['edades_invalidas'])} edades imposibles se marcan como faltantes).\n"
            "- **Agregación:** el tablero solo muestra resultados agregados y no permite descargar registros.\n"
            "- **Uso:** solo académico; no se intenta identificar a nadie.")

    with st.container(border=True):
        st.markdown("#### Por qué este conjunto sirve para la pregunta")
        st.write(
            "Trae fecha de solicitud y fecha de conclusión, así que los días de atención se miden directamente. "
            "Cubre un año completo, 8 canales, decenas de temas y las 16 alcaldías, y eso permite comparar los "
            "tres frentes de la decisión. Su límite principal: solo se mide a los reportes ya concluidos.")


# ================================================================== PASO 2 · Exploración (U2)
def cercas(e):
    iqr = e["q3"] - e["q1"]
    return max(e["q1"] - 1.5 * iqr, 0), e["q3"] + 1.5 * iqr, iqr


def graficas_distribucion(e, cond, alto=340):
    """Histograma y diagrama de caja con la regla de Tukey."""
    cerca_inf, cerca_sup, _ = cercas(e)
    izq, der = st.columns([3, 2])
    hist = consulta(f"""
        SELECT dias_atencion AS dias, count(*) AS reportes FROM reportes
        WHERE dias_atencion IS NOT NULL AND dias_atencion <= 90 AND {cond} GROUP BY 1 ORDER BY 1""")
    fig = px.bar(hist, x="dias", y="reportes", title="Histograma de días de atención (hasta 90 días)",
                 labels={"dias": "Días", "reportes": "Reportes"})
    fig.update_traces(marker_color=INDIGO)
    fig.add_vline(x=e["mediana"], line_dash="dash", line_color=NARANJA, annotation_text=f"Mediana {e['mediana']:.0f}",
                  annotation_position="top left")
    fig.add_vline(x=e["media"], line_dash="dot", line_color=PIZARRA, annotation_text=f"Media {e['media']:.1f}",
                  annotation_position="top right")
    izq.plotly_chart(estilo(fig, alto), width="stretch", config=CONFIG)
    fig = go.Figure(go.Box(
        x=["Todos los reportes"], q1=[e["q1"]], median=[e["mediana"]], q3=[e["q3"]],
        lowerfence=[cerca_inf], upperfence=[min(e["maximo"], cerca_sup)], marker_color=INDIGO, line={"width": 1.6}))
    fig.update_layout(title="Diagrama de caja (regla de Tukey)", yaxis_title="Días")
    fig.add_hline(y=cerca_sup, line_dash="dot", line_color=NARANJA, annotation_text=f"Cerca superior {cerca_sup:.0f}")
    der.plotly_chart(estilo(fig, alto), width="stretch", config=CONFIG)


def comparar_grupos(cond, clave):
    """Compara la distribución de días entre canales, trimestres o alcaldías."""
    dim = st.segmented_control("Comparar por", ["Canal", "Trimestre", "Alcaldía"], default="Canal", key=clave) or "Canal"
    col = {"Canal": "canal", "Trimestre": "trimestre", "Alcaldía": "alcaldia_nombre"}[dim]
    extra = " AND alcaldia <> 'SIN DATO'" if dim == "Alcaldía" else ""
    g = consulta(f"""
        SELECT {col} AS grupo, count(*) AS reportes, count(dias_atencion) AS concluidos,
               100.0 * count(dias_atencion) / count(*) AS cierre,
               min(dias_atencion) AS minimo, quantile_cont(dias_atencion, 0.25) AS q1, median(dias_atencion) AS mediana,
               quantile_cont(dias_atencion, 0.75) AS q3, max(dias_atencion) AS maximo
        FROM reportes WHERE {cond}{extra} GROUP BY 1 HAVING count(dias_atencion) >= 100""")
    if g.empty:
        st.info("No hay grupos con datos suficientes.")
        return
    g = g.sort_values("grupo" if dim == "Trimestre" else "mediana")
    fig = caja(g)
    fig.update_layout(yaxis_title="Días", title=f"Días de atención por {dim.lower()}")
    st.plotly_chart(estilo(fig, 380), width="stretch", config=CONFIG)
    t = g[["grupo", "reportes", "cierre", "q1", "mediana", "q3"]].rename(columns={
        "grupo": dim, "reportes": "Reportes", "cierre": "% concluidos", "q1": "Q1", "mediana": "Mediana", "q3": "Q3"})
    st.dataframe(t.style.format({"Reportes": "{:,.0f}", "% concluidos": "{:.0f}%", "Q1": "{:.0f}",
                                 "Mediana": "{:.0f}", "Q3": "{:.0f}"}), hide_index=True, width="stretch")
    if len(g) < 2:
        return
    lento, rapido = g.loc[g["mediana"].idxmax()], g.loc[g["mediana"].idxmin()]
    if dim == "Trimestre":
        mensaje(f"{lento['grupo']} parece el periodo más lento, pero no hay que concluir que mejoró o empeoró el servicio.",
                f"La mediana va de {rapido['mediana']:.0f} a {lento['mediana']:.0f} días, y el porcentaje de reportes "
                "concluidos cambia mucho entre trimestres (consulta la columna % concluidos). Cada mediana se calcula sobre "
                "una parte distinta de los reportes, así que los periodos no son del todo comparables.")
    else:
        nombre = "canal" if dim == "Canal" else "alcaldía"
        mensaje(f"Conclusión accionable: revisar primero el {nombre} «{lento['grupo']}».",
                f"Su mediana es de {lento['mediana']:.0f} días, {lento['mediana'] - rapido['mediana']:.0f} más que "
                f"«{rapido['grupo']}» ({rapido['mediana']:.0f} días). Conviene entender qué hace distinto al más "
                "rápido y replicarlo.")


def paso_exploracion():
    e = estadisticos(COND)
    _, cerca_sup, iqr = cercas(e)
    n_at = int(consulta(f"SELECT count(*) AS n FROM reportes WHERE dias_atencion > ? AND {COND}", (float(cerca_sup),))["n"].iloc[0])
    pct_at = n_at / e["n"] * 100

    mensaje(f"El reporte típico se concluye en {e['mediana']:.0f} días, pero {pct_at:.0f}% tarda más de {cerca_sup:.0f}.",
            f"Base: {n0(e['n'])} reportes concluidos, {BASE_TXT}. La media ({e['media']:.1f} días) queda por encima "
            "de la mediana: pocos reportes muy lentos jalan el promedio.")

    kpis([
        ("Media", f"{e['media']:.1f}", "días"),
        ("Mediana", f"{e['mediana']:.0f}", "días"),
        ("Desv. estándar", f"{e['sd']:.1f}", "días"),
        ("Rango", f"{e['minimo']:.0f} a {e['maximo']:.0f}", "días"),
        ("Q1 a Q3", f"{e['q1']:.0f} a {e['q3']:.0f}", f"IQR = {iqr:.0f}"),
    ])
    st.write("")

    graficas_distribucion(e, COND)

    with st.container(border=True):
        st.markdown("#### Cómo leerlo")
        st.markdown(
            f"- La mitad de los reportes se concluye en **{e['mediana']:.0f} días o menos**; el 50% central está entre "
            f"**{e['q1']:.0f} y {e['q3']:.0f} días**.\n"
            f"- La desviación estándar ({e['sd']:.1f}) es casi tan grande como la media: hay mucha dispersión.\n"
            f"- La asimetría es {e['asimetria']:.1f} (positiva): la cola derecha es larga, por eso la **mediana** es "
            "la medida principal de este tablero y no la media.")

    st.markdown("### Anomalías con la regla de Tukey")
    st.write(f"Un reporte es atípico si tarda más de Q3 + 1.5 × IQR = {e['q3']:.0f} + 1.5 × {iqr:.0f} = "
             f"**{cerca_sup:.0f} días**. Son {n0(n_at)} reportes ({pct_at:.1f}%).")
    at = consulta(f"""
        SELECT tema, count(*) AS concluidos, 100.0 * avg((dias_atencion > ?)::INT) AS pct
        FROM reportes WHERE dias_atencion IS NOT NULL AND {COND}
        GROUP BY 1 HAVING count(*) >= 300 ORDER BY pct DESC LIMIT 8""", (float(cerca_sup),))
    fig = px.bar(at, x="pct", y="tema", orientation="h", text="pct",
                 title="Temas con mayor proporción de reportes atípicos (%)", labels={"pct": "% atípicos", "tema": ""})
    fig.update_traces(marker_color=NARANJA, texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(estilo(fig, 360), width="stretch", config=CONFIG)
    if not at.empty:
        top = at.iloc[0]
        st.caption(f"En «{top['tema']}» {top['pct']:.0f}% de los reportes concluidos rebasa la cerca. "
                   "Hipótesis a verificar: son temas que requieren obra física o coordinación entre dependencias; "
                   "el conjunto de datos no incluye el motivo del retraso.")

    st.markdown("### Comparar subgrupos y periodos")
    comparar_grupos(COND, "dim_comp")


# ================================================================== PASO 3 · Limpieza (U3)
def paso_limpieza():
    lim = float(consulta("SELECT max(limite_cap) AS l FROM reportes")["l"].iloc[0])
    mensaje("Limpiar los datos cambia las conclusiones: sin tratar los extremos, el promedio exagera lo que tarda un reporte.",
            "Se aplican tres técnicas, cada una a la variable donde tiene sentido: imputación por mediana, capping "
            "y estandarización.")

    # ---- Imputación por mediana
    st.markdown("### 1 · Imputación por mediana: rango de edad")
    c = consulta("""SELECT count(*) AS total, count(rango_edad) AS validos, sum(edad_invalida::INT) AS invalidos
                    FROM reportes""").iloc[0]
    faltan = int(c["total"] - c["validos"])
    dist = consulta("SELECT rango_edad AS rango, count(*) AS n FROM reportes WHERE rango_edad IS NOT NULL GROUP BY 1")
    dist = dist.set_index("rango").reindex(RANGOS_EDAD, fill_value=0)["n"]
    acum = dist.cumsum() / dist.sum()
    mediana_cat = acum[acum >= 0.5].index[0]
    antes = dist / dist.sum() * 100
    despues = dist.copy()
    despues[mediana_cat] += faltan
    despues = despues / despues.sum() * 100
    comp = pd.DataFrame({"Rango": RANGOS_EDAD * 2, "% de reportes": list(antes) + list(despues),
                         "Versión": ["Antes (solo datos válidos)"] * 5 + ["Después de imputar"] * 5})
    izq, der = st.columns([2, 3])
    with izq, st.container(border=True):
        st.markdown(f"**Problema real:** {faltan / c['total'] * 100:.0f}% de los reportes no tiene edad y "
                    f"{n0(c['invalidos'])} traen edades imposibles (0 o mayores de 120, hasta 16,090), que se "
                    "convirtieron en faltantes.")
        st.markdown(f"**Técnica:** la edad se publica por rangos (ordinal), y la mediana sí está definida en una "
                    f"variable ordinal; la media no. El rango mediano es **{mediana_cat}**.")
        st.markdown("**Por qué no otra:** con media se inventarían edades que no existen y con moda se "
                    "sobrerrepresentaría al grupo más común.")
    fig = px.bar(comp, x="Rango", y="% de reportes", color="Versión", barmode="group",
                 title="Distribución de la edad antes y después de imputar",
                 color_discrete_map={"Antes (solo datos válidos)": GRIS, "Después de imputar": INDIGO})
    der.plotly_chart(estilo(fig, 330, leyenda=True), width="stretch", config=CONFIG)
    st.caption(f"Efecto: {despues[mediana_cat]:.0f}% de los reportes queda en «{mediana_cat}» solo por imputación. "
               "Con tanta información faltante la edad imputada no sirve para sacar conclusiones, así que en este "
               "tablero no se usa para comparar grupos. La imputación se documenta para dejar claro cuánto se pierde.")

    # ---- Capping
    st.markdown("### 2 · Capping (winsorización): días de atención")
    s = consulta(f"""
        SELECT avg(dias_atencion) AS m0, avg(dias_cap) AS m1, stddev_samp(dias_atencion) AS s0, stddev_samp(dias_cap) AS s1,
               max(dias_atencion) AS x0, max(dias_cap) AS x1, count(*) FILTER (WHERE dias_atencion > dias_cap) AS recortados,
               count(*) AS n
        FROM reportes WHERE dias_atencion IS NOT NULL AND {COND}""").iloc[0]
    izq, der = st.columns([2, 3])
    with izq, st.container(border=True):
        st.markdown(f"**Problema real:** hay reportes de hasta {s['x0']:.0f} días; la cola larga infla la media y la "
                    "desviación estándar.")
        st.markdown(f"**Técnica:** se limitan los valores al percentil 99 (**{lim:.0f} días**). Se recortan "
                    f"{n0(s['recortados'])} reportes ({s['recortados'] / s['n'] * 100:.1f}%) y ninguno se elimina.")
        st.markdown("**Por qué no otra:** borrar los extremos perdería reportes que sí ocurrieron; el capping los "
                    "conserva con un valor menos extremo.")
    cmp = consulta(f"""
        SELECT canal, avg(dias_atencion) AS antes, avg(dias_cap) AS despues FROM reportes
        WHERE dias_atencion IS NOT NULL AND {COND} GROUP BY 1 HAVING count(*) >= 500 ORDER BY antes DESC""")
    largo = cmp.melt(id_vars="canal", var_name="Versión", value_name="Media de días")
    largo["Versión"] = largo["Versión"].map({"antes": "Antes del capping", "despues": "Después del capping"})
    fig = px.bar(largo, x="Media de días", y="canal", color="Versión", barmode="group", orientation="h",
                 title="Media de días por canal", labels={"canal": ""},
                 color_discrete_map={"Antes del capping": GRIS, "Después del capping": INDIGO})
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    der.plotly_chart(estilo(fig, 360, leyenda=True), width="stretch", config=CONFIG)
    st.dataframe(pd.DataFrame({
        "Medida": ["Media", "Desviación estándar", "Máximo"],
        "Antes": [s["m0"], s["s0"], s["x0"]], "Después": [s["m1"], s["s1"], s["x1"]],
    }).style.format({"Antes": "{:.1f}", "Después": "{:.1f}"}), hide_index=True, width="stretch")
    st.caption("La mediana no cambia con el capping; por eso las comparaciones principales usan la mediana y las "
               "pruebas t del paso 4 usan los datos depurados.")

    # ---- Estandarización
    st.markdown("### 3 · Estandarización (z-score): variables del K-means")
    minimo = 200
    temas = tabla_temas(COND, minimo)
    if len(temas) < 6:
        st.info("Hay muy pocos temas con datos para comparar la estandarización.")
        return
    Z = zscore(temas)
    resumen = pd.DataFrame({
        "Variable": ["Volumen (log10 de reportes)", "Mediana de días", "Tasa de cierre (%)"],
        "Media antes": temas[FEATURES].mean().values, "Desv. antes": temas[FEATURES].std(ddof=0).values,
        "Media después": Z.mean().round(6).values, "Desv. después": Z.std(ddof=0).round(6).values,
    })
    izq, der = st.columns([2, 3])
    with izq, st.container(border=True):
        st.markdown("**Problema real:** las variables viven en escalas muy distintas (el cierre va de 54 a 98 y el "
                    "volumen en logaritmo de 2.3 a 4.8). K-means usa distancias y dejaría que la de mayor escala mande.")
        st.markdown("**Técnica:** z-score (media 0, desviación 1). Se aplica a los temas con al menos "
                    f"{minimo} reportes concluidos ({len(temas)} temas).")
        st.markdown("**Por qué no min-max:** los extremos de un solo tema moverían todo el rango; el z-score "
                    "es más estable.")
    sil_con, sil_sin = siluetas(temas, True), siluetas(temas, False)
    comp = pd.DataFrame({"k": sil_con.index, "Con z-score": sil_con.values, "Sin estandarizar": sil_sin.values}) \
             .melt(id_vars="k", var_name="Versión", value_name="Silueta")
    fig = px.line(comp, x="k", y="Silueta", color="Versión", markers=True, title="Silueta según el número de segmentos",
                  color_discrete_map={"Con z-score": INDIGO, "Sin estandarizar": GRIS})
    der.plotly_chart(estilo(fig, 320, leyenda=True), width="stretch", config=CONFIG)
    st.dataframe(resumen.style.format({"Media antes": "{:.2f}", "Desv. antes": "{:.2f}",
                                       "Media después": "{:.2f}", "Desv. después": "{:.2f}"}),
                 hide_index=True, width="stretch")
    st.caption("Sin estandarizar, la silueta sube porque domina una sola variable y el agrupamiento solo "
               "refleja esa escala, no el comportamiento conjunto del tema. Con z-score las tres variables pesan igual.")


# ================================================================== PASO 4 · Inferencia (U4)
def efecto_txt(d):
    d = abs(d)
    return "muy pequeño" if d < 0.2 else "pequeño" if d < 0.5 else "mediano" if d < 0.8 else "grande"


def paso_inferencia():
    mensaje("Con cientos de miles de reportes cualquier diferencia sale significativa; lo que importa es su tamaño.",
            "Primero se comparan dos canales con una prueba t y después se revisa si los temas con más reportes "
            "se atienden más lento.")

    # ---------------- Prueba t
    st.markdown("### Prueba t de Student: ¿dos canales tardan lo mismo?")
    lista = sorted(CANALES.values())
    c1, c2, c3 = st.columns([2, 2, 2])
    a_nom = c1.selectbox("Canal A", lista, index=lista.index("App CDMX"))
    b_nom = c2.selectbox("Canal B", lista, index=lista.index("Portal Ciudadano SUAC"))
    datos_sel = c3.segmented_control("Datos", ["Depurados", "Originales"], default="Depurados", key="datos_t") or "Depurados"
    if a_nom == b_nom:
        st.warning("Elige dos canales distintos.")
    else:
        var = "dias_cap" if datos_sel == "Depurados" else "dias_atencion"
        a = consulta(f"SELECT {var} AS x FROM reportes WHERE canal = ? AND {var} IS NOT NULL", (a_nom,))["x"].to_numpy(float)
        b = consulta(f"SELECT {var} AS x FROM reportes WHERE canal = ? AND {var} IS NOT NULL", (b_nom,))["x"].to_numpy(float)
        st.markdown(f"**H0:** los reportes de «{a_nom}» y de «{b_nom}» tardan en promedio lo mismo (μA = μB).  \n"
                    f"**H1:** el tiempo promedio es distinto (μA ≠ μB).  \n"
                    "**Decisión que informa:** si conviene empujar a la ciudadanía hacia un canal.")
        r = stats.ttest_ind(a, b, equal_var=True)
        ic = r.confidence_interval(0.95)
        dif = a.mean() - b.mean()
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        d = dif / sp
        welch = stats.ttest_ind(a, b, equal_var=False)
        lev = stats.levene(a, b, center="median")
        mw = stats.mannwhitneyu(a, b, method="asymptotic")

        kpis([
            ("Diferencia de medias", f"{dif:+.2f}", "días (A menos B)"),
            ("Estadístico t", f"{r.statistic:.1f}", f"gl = {r.df:,.0f}"),
            ("Valor p", "< 0.001" if r.pvalue < 0.001 else f"{r.pvalue:.3f}", "dos colas"),
            ("IC 95% de la diferencia", f"{ic.low:.2f} a {ic.high:.2f}", "días"),
            ("d de Cohen", f"{d:.2f}", efecto_txt(d)),
        ])
        st.write("")
        rechaza = r.pvalue < 0.05
        incluye0 = ic.low <= 0 <= ic.high
        masrapido = a_nom if dif < 0 else b_nom
        mensaje(
            f"{'Se rechaza H0' if rechaza else 'No se rechaza H0'}: "
            f"{'hay evidencia de que los canales tardan distinto' if rechaza else 'no hay evidencia de diferencia'}.",
            f"El valor p es {'menor' if rechaza else 'mayor'} que 0.05. Con 95% de confianza, la diferencia verdadera "
            f"está entre {ic.low:.2f} y {ic.high:.2f} días; el intervalo {'incluye' if incluye0 else 'no incluye'} el cero. "
            f"El efecto es {efecto_txt(d)} (d = {abs(d):.2f}): "
            + (f"«{masrapido}» es más rápido por unos {abs(dif):.1f} días en promedio." if rechaza else "la diferencia es pequeña."))

        with st.container(border=True):
            st.markdown("#### Verificación de supuestos")
            sa, sb = pd.Series(a).skew(), pd.Series(b).skew()
            fuerte = max(abs(sa), abs(sb)) >= 1
            sup = pd.DataFrame([
                ("Independencia", "Reportes de casos distintos", "Se asume; no se puede verificar con estos datos"),
                ("Normalidad", f"Asimetría A = {sa:.1f}, B = {sb:.1f}",
                 "Cola derecha fuerte; el teorema central del límite sostiene la prueba con muestras grandes" if fuerte
                 else "Asimetría moderada tras el capping; la prueba es confiable con estas muestras"),
                ("Varianzas iguales", f"Levene, {pf(lev.pvalue)}",
                 "No se cumple: se revisa con Welch" if lev.pvalue < 0.05 else "Se cumple"),
                ("Robustez: Welch", pf(welch.pvalue),
                 "Misma decisión que Student" if (welch.pvalue < 0.05) == rechaza else "Decisión distinta: tomar con cautela"),
                ("Robustez: Mann-Whitney", pf(mw.pvalue),
                 "Misma decisión que Student" if (mw.pvalue < 0.05) == rechaza
                 else "Compara toda la distribución, no solo la media: difiere aunque las medias coincidan"),
            ], columns=["Supuesto", "Resultado", "Lectura"])
            st.dataframe(sup, hide_index=True, width="stretch")
            lim = float(consulta("SELECT max(limite_cap) AS l FROM reportes")["l"].iloc[0])
            st.caption(f"Muestras: A = {n0(len(a))}, B = {n0(len(b))} reportes concluidos. Datos {datos_sel.lower()}"
                       + (f" (capping a {lim:.0f} días)." if datos_sel == "Depurados"
                          else ". Cambia a «Depurados» para ver el efecto de la limpieza."))

    # ---------------- Regresión
    st.markdown("### Regresión lineal simple y correlación de Pearson: ¿más volumen, más lentitud?")
    minimo = st.slider("Mínimo de reportes concluidos por tema", 100, 1000, 200, step=50, key="min_reg")
    t = tabla_temas(COND, minimo)
    if len(t) < 8:
        st.info("Hay muy pocos temas con ese mínimo; bájalo para ajustar la regresión.")
        return
    st.markdown("**H0:** no hay relación lineal entre el volumen de reportes de un tema y su mediana de días (ρ = 0).  \n"
                "**H1:** sí la hay (ρ ≠ 0).  \n"
                "**Variable X:** log10 del número de reportes del tema. **Variable Y:** mediana de días de atención.")
    reg = stats.linregress(t["ln"], t["mediana"])
    tcrit = stats.t.ppf(0.975, len(t) - 2)
    ic_b = (reg.slope - tcrit * reg.stderr, reg.slope + tcrit * reg.stderr)
    resid = t["mediana"] - (reg.intercept + reg.slope * t["ln"])
    sh = stats.shapiro(resid)
    rho = stats.spearmanr(t["ln"], t["mediana"])
    kpis([
        ("r de Pearson", f"{reg.rvalue:.2f}", f"R² = {reg.rvalue ** 2:.2f}"),
        ("Pendiente", f"{reg.slope:+.2f}", "días por cada ×10 de volumen"),
        ("IC 95% pendiente", f"{ic_b[0]:.1f} a {ic_b[1]:.1f}", "días"),
        ("Valor p", f"{reg.pvalue:.3f}" if reg.pvalue >= 0.001 else "< 0.001", f"{len(t)} temas"),
    ])
    st.write("")
    xs = np.linspace(t["ln"].min(), t["ln"].max(), 50)
    fig = px.scatter(t, x="reportes", y="mediana", hover_name="tema", log_x=True,
                     labels={"reportes": "Reportes del tema (escala log)", "mediana": "Mediana de días"},
                     title="Volumen del tema contra mediana de días")
    fig.update_traces(marker={"size": 10, "color": INDIGO, "opacity": .75})
    fig.add_trace(go.Scatter(x=10 ** xs, y=reg.intercept + reg.slope * xs, mode="lines", name="Recta ajustada",
                             line={"color": NARANJA, "width": 2.5}))
    st.plotly_chart(estilo(fig, 380), width="stretch", config=CONFIG)
    sig = reg.pvalue < 0.05
    mensaje(
        f"{'Hay' if sig else 'No hay'} evidencia suficiente de que los temas con más reportes se atiendan "
        f"{'más lento' if reg.slope > 0 else 'más rápido'}.",
        f"La correlación es {'positiva' if reg.rvalue > 0 else 'negativa'} y {'moderada' if abs(reg.rvalue) >= .3 else 'débil'} "
        f"(r = {reg.rvalue:.2f}). Con p = {reg.pvalue:.3f} {'se rechaza' if sig else 'no se rechaza'} H0 al 5%. "
        f"Cada vez que el volumen se multiplica por 10, la mediana cambia en {reg.slope:+.1f} días "
        f"(IC 95%: {ic_b[0]:.1f} a {ic_b[1]:.1f}); el intervalo {'no incluye' if not (ic_b[0] <= 0 <= ic_b[1]) else 'incluye'} el cero.")
    with st.container(border=True):
        st.markdown("#### Supuestos y limitaciones")
        st.markdown(
            f"- **Linealidad:** revisa la nube de puntos; el volumen se pasó a logaritmo por su asimetría.\n"
            f"- **Normalidad de los residuos:** Shapiro-Wilk p = {sh.pvalue:.3f} "
            f"({'se cumple' if sh.pvalue >= 0.05 else 'no se cumple del todo'}).\n"
            f"- **Robustez:** correlación de Spearman ρ = {rho.statistic:.2f} (p = {rho.pvalue:.3f}), "
            f"{'coincide' if (rho.pvalue < 0.05) == sig else 'no coincide'} con la decisión de Pearson.\n"
            f"- **Muestra pequeña:** solo {len(t)} temas; un par de temas puede mover la recta.\n"
            "- **Correlación no implica causalidad:** que un tema tenga más reportes no es la causa de su "
            "lentitud; puede haber factores comunes como el tipo de obra requerida.")


# ================================================================== PASO 5 · K-means (U5)
CATALOGO = {
    "gigantes_lentos": ("Gigantes saturados",
                        "Volumen muy alto y atención por encima de la mediana global: la demanda parece rebasar la capacidad. "
                        "Cada día que se reduzca aquí pesa más que en cualquier otro grupo.",
                        "Asignar más cuadrillas y automatizar el seguimiento de estos temas."),
    "gigantes": ("Gigantes estables",
                 "Volumen muy alto con tiempos cercanos o mejores que la mediana global.",
                 "Mantener la capacidad actual y vigilar que no se saturen."),
    "rezagados": ("Rezagados",
                  "Volumen bajo o medio con las medianas más altas: el cuello de botella parece de proceso, no de demanda.",
                  "Revisar el turnado entre dependencias y fijar un tiempo máximo de respuesta."),
    "express": ("Express",
                "Temas que se atienden más rápido que el promedio de los temas y con alta tasa de cierre.",
                "No invertir más recursos; documentar cómo operan y replicar su flujo en los rezagados."),
    "intermedios": ("Intermedios",
                    "Temas cercanos al promedio en tiempo y con volumen bajo.",
                    "Mantener y vigilar: definir una alerta cuando su mediana supere la mediana global."),
}


def tipo_segmento(zv, zm):
    if zv >= 0.5:
        return "gigantes_lentos" if zm >= 0.35 else "gigantes"
    if zm >= 0.35:
        return "rezagados"
    if zm <= -0.35:
        return "express"
    return "intermedios"


def nombrar(centros):
    """Asigna nombre, descripción y acción a cada segmento a partir de su centroide (en z-scores)."""
    tipos = [tipo_segmento(r.ln, r.mediana) for r in centros.itertuples()]
    out = {}
    for i, tipo in enumerate(tipos):
        nombre, desc, acc = CATALOGO[tipo]
        iguales = [j for j, t in enumerate(tipos) if t == tipo]
        if len(iguales) > 1:  # varios segmentos del mismo tipo: se distinguen por volumen
            orden = sorted(iguales, key=lambda j: -centros.loc[j, "ln"])
            pos = orden.index(i)
            etiquetas = {2: ["de mayor volumen", "de menor volumen"],
                         3: ["de mayor volumen", "de volumen medio", "de menor volumen"]}.get(len(iguales))
            nombre = f"{nombre} {etiquetas[pos]}" if etiquetas else f"{nombre} (grupo {pos + 1})"
            if tipo == "express":
                if pos > 0:
                    acc = "No invertir más recursos; mantener su flujo actual y vigilar que la tasa de cierre no baje."
            else:
                acc += (" Empezar por el grupo de mayor volumen." if pos == 0 else " Atenderlo después del grupo de mayor volumen.")
        if tipo == "gigantes_lentos" and centros.loc[i, "cierre"] <= -0.3:
            acc += " Revisar además por qué se concluye una proporción menor de sus reportes."
        out[i] = (nombre, desc, acc)
    return out


def dibujar_segmentos(temas, k, mejor, sil, alto=420):
    """Gráfico de segmentos K-means y una tarjeta con nombre y acción por segmento."""
    etiquetas, centros = segmentar(temas, k)
    nombres = nombrar(centros)
    temas = temas.assign(seg=etiquetas)
    temas["Segmento"] = temas["seg"].map(lambda s: nombres[s][0])

    orden = temas.groupby("seg")["reportes"].sum().sort_values(ascending=False).index.tolist()
    colores = {nombres[s][0]: COLORES_SEG[i % len(COLORES_SEG)] for i, s in enumerate(orden)}
    fig = px.scatter(temas, x="reportes", y="mediana", color="Segmento", hover_name="tema", log_x=True,
                     color_discrete_map=colores, labels={"reportes": "Reportes del tema (escala log)", "mediana": "Mediana de días"},
                     title=f"Temas por segmento (k = {k})", size="concluidos", size_max=26)
    st.plotly_chart(estilo(fig, alto, leyenda=True), width="stretch", config=CONFIG)
    if k == mejor:
        st.caption(f"Silueta con k = {k}: {sil[k]:.2f}.")
    else:
        st.caption(f"Silueta con k = {k}: {sil[k]:.2f} (el mejor valor entre 3 y 8 es k = {mejor}, con {sil[mejor]:.2f}).")

    total = temas["reportes"].sum()
    cols = st.columns(min(len(orden), 3))
    resumen_filas = []
    for i, s in enumerate(orden):
        sub = temas[temas["seg"] == s]
        nombre, desc, acc = nombres[s]
        ejemplos = ", ".join(sub.sort_values("reportes", ascending=False)["tema"].head(3))
        color = colores[nombre]
        with cols[i % len(cols)]:
            st.markdown(
                f'<div class="seg"><div style="width:38px;height:6px;border-radius:99px;background:{color};margin-bottom:.7rem"></div>'
                f'<div class="nombre">{nombre}</div>'
                f'<div class="meta">{len(sub)} {"tema" if len(sub) == 1 else "temas"} · {sub["reportes"].sum() / total * 100:.0f}% de los reportes · '
                f'mediana típica {sub["mediana"].median():.0f} días · cierre {sub["cierre"].median():.0f}%</div>'
                f'<div class="acc">{desc}<br><br><b>Acción:</b> {acc}<br><br>'
                f'<span class="nota">Ejemplos: {ejemplos}</span></div></div>', unsafe_allow_html=True)
            st.write("")
        resumen_filas.append({"segmento": nombre, "tema": ", ".join(sub["tema"]), "temas": len(sub),
                              "reportes": int(sub["reportes"].sum()), "mediana_tipica": sub["mediana"].median(),
                              "accion": acc})
    st.download_button("Descargar segmentos (CSV)", pd.DataFrame(resumen_filas).to_csv(index=False).encode("utf-8"),
                       "segmentos_temas.csv", "text/csv")


def paso_segmentos():
    minimo = st.slider("Mínimo de reportes concluidos por tema", 100, 1000, 200, step=50, key="min_km")
    temas = tabla_temas(COND, minimo)
    if len(temas) < 8:
        st.info("Hay muy pocos temas con ese mínimo; bájalo para segmentar.")
        return
    sil = siluetas(temas, True)
    mejor_global = int(sil.idxmax())
    mejor = int(sil[sil.index >= 3].idxmax())

    mensaje(f"Los temas se agrupan en {mejor} segmentos con perfiles distintos, cada uno con su propia acción.",
            f"Se segmentaron {len(temas)} temas con tres variables estandarizadas: volumen, mediana de días y tasa de cierre. "
            "El tema «Otro» queda fuera porque es una categoría comodín y no permite proponer una acción.")

    izq, der = st.columns([2, 3])
    with izq, st.container(border=True):
        st.markdown("#### Cómo se eligió k")
        st.markdown(
            f"El coeficiente de silueta mide qué tan bien separados están los segmentos (más alto es mejor). "
            f"El valor más alto es con **k = {mejor_global}** ({sil[mejor_global]:.2f}), "
            + ("pero ese agrupamiento solo separa a los temas grandes de los pequeños y daría solo dos acciones. "
               f"Se pide al menos 3 segmentos; entre 3 y 8 el mejor es **k = {mejor}** (silueta {sil[mejor]:.2f})."
               if mejor_global < 3 else "y se usa como valor por defecto.")
            + " Una silueta entre 0.25 y 0.5 indica estructura moderada: los segmentos ayudan a priorizar, "
              "pero las fronteras no son tajantes.")
    fig = px.line(x=sil.index, y=sil.values, markers=True, title="Coeficiente de silueta por número de segmentos",
                  labels={"x": "k", "y": "Silueta"})
    fig.update_traces(line_color=INDIGO)
    fig.add_vline(x=mejor, line_dash="dash", line_color=NARANJA, annotation_text=f"k = {mejor}")
    der.plotly_chart(estilo(fig, 280), width="stretch", config=CONFIG)

    k = st.slider("Número de segmentos (k)", 2, min(8, len(temas) - 1), mejor, key="k_km")
    dibujar_segmentos(temas, k, mejor, sil)


# ================================================================== PASO 6 · Territorio y tiempo
def paso_territorio():
    dims = consulta("""SELECT 100.0 * avg((alcaldia <> 'SIN DATO')::INT) AS alc, 100.0 * avg((latitud IS NOT NULL)::INT) AS coord
                       FROM reportes""").iloc[0]
    mensaje("El mapa solo cuenta una parte de la historia: casi la mitad de los reportes no dice en qué alcaldía ocurrió.",
            f"Solo {dims['alc']:.0f}% trae alcaldía y {dims['coord']:.0f}% trae coordenadas. Las lecturas territoriales "
            "son orientativas.")
    metrica = st.segmented_control("Colorear las alcaldías por", ["Número de reportes", "Mediana de días de atención"],
                                   default="Mediana de días de atención", key="metrica_mapa") or "Número de reportes"
    if metrica == "Número de reportes":
        d = consulta("SELECT alcaldia, count(*) AS valor FROM reportes WHERE alcaldia <> 'SIN DATO' GROUP BY 1")
        etiqueta = "Reportes"
    else:
        d = consulta(f"""SELECT alcaldia, median(dias_atencion) AS valor FROM reportes
                         WHERE alcaldia <> 'SIN DATO' AND dias_atencion IS NOT NULL AND {COND}
                         GROUP BY 1 HAVING count(*) >= 300""")
        etiqueta = "Mediana de días"
    d["Alcaldía"] = d["alcaldia"].map(ALC_NOMBRE)
    fig = px.choropleth_map(d, geojson=geo, locations="alcaldia", featureidkey="properties.KEY", color="valor",
                            hover_name="Alcaldía", color_continuous_scale="Purples", labels={"valor": etiqueta},
                            map_style="carto-positron", zoom=8.6, center=CENTRO_MAPA, opacity=0.8)
    fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=520, font_family="Poppins, sans-serif")
    st.plotly_chart(fig, width="stretch", config=CONFIG)
    st.caption("Las alcaldías no están normalizadas por población: más reportes no significa más problemas por habitante.")

    st.markdown("### Cuándo se reporta")
    dh = consulta("SELECT dia_semana, hora, count(*) AS n FROM reportes GROUP BY 1, 2")
    mapa_calor = dh.pivot_table(index="dia_semana", columns="hora", values="n", aggfunc="sum", fill_value=0) \
                   .reindex(index=range(7), columns=range(24), fill_value=0)
    fig = px.imshow(mapa_calor.values, x=list(range(24)), y=DIAS, color_continuous_scale="Purples", aspect="auto",
                    title="Reportes por día y hora", labels={"x": "Hora", "y": "", "color": "Reportes"})
    st.plotly_chart(estilo(fig, 320), width="stretch", config=CONFIG)
    mes = consulta(f"""SELECT mes, count(*) AS reportes FROM reportes WHERE {COND} GROUP BY 1 ORDER BY 1""")
    fig = px.bar(mes, x="mes", y="reportes", title="Reportes por mes", labels={"mes": "Mes", "reportes": "Reportes"})
    fig.update_traces(marker_color=INDIGO)
    fig.update_xaxes(tickmode="linear", dtick=1)
    st.plotly_chart(estilo(fig, 300), width="stretch", config=CONFIG)


# ================================================================== PASO 7 · Conclusión (U6)
def paso_conclusion(mostrar_rec=True):
    e = estadisticos(COND)
    med_global = float(e["mediana"])
    temas = tabla_temas(COND, 200)
    temas["extra"] = (temas["concluidos"] * (temas["mediana"] - med_global)).clip(lower=0)
    prioridad = temas.sort_values("extra", ascending=False).head(3)
    extra_total, extra_top = temas["extra"].sum(), prioridad["extra"].sum()
    canales = consulta(f"""SELECT canal, count(*) AS n, median(dias_atencion) AS mediana FROM reportes
                           WHERE dias_atencion IS NOT NULL AND {COND} GROUP BY 1 HAVING count(*) >= 1000 ORDER BY mediana DESC""")
    alc = consulta(f"""SELECT alcaldia_nombre AS alcaldia, count(*) AS n, median(dias_atencion) AS mediana FROM reportes
                       WHERE dias_atencion IS NOT NULL AND alcaldia <> 'SIN DATO' AND {COND}
                       GROUP BY 1 HAVING count(*) >= 300 ORDER BY mediana DESC""")
    sin_alc = float(consulta("SELECT 100.0 * avg((alcaldia = 'SIN DATO')::INT) AS p FROM reportes")["p"].iloc[0])

    nombres_top = ", ".join(f"«{t}»" for t in prioridad["tema"])
    if mostrar_rec:
        st.markdown(
            f'<div class="rec"><div class="t">Recomendación: concentrar los recursos en {nombres_top}.</div>'
            f'<div class="d">Son tres de los {len(temas)} temas analizados y reúnen {extra_top / extra_total * 100:.0f}% de los '
            f'días de espera por encima de la mediana global ({med_global:.0f} días). Reducir su tiempo a esa mediana '
            f'ahorraría unos {extra_top:,.0f} días de espera acumulados al año (estimación con medianas).</div></div>',
            unsafe_allow_html=True)

    st.markdown("### La historia en cuatro puntos")
    canal_txt = (f"El canal más lento con volumen relevante es «{canales.iloc[0]['canal']}» ({canales.iloc[0]['mediana']:.0f} días) "
                 f"y el más rápido «{canales.iloc[-1]['canal']}» ({canales.iloc[-1]['mediana']:.0f}). "
                 if not canales.empty else "")
    p = [
        ("El problema es la cola, no el promedio",
         f"La mitad de los reportes se concluye en {med_global:.0f} días o menos, pero {e['media']:.1f} días de media "
         "revelan una cola larga que castiga a quien espera más (pasos 2 y 3)."),
        ("El canal importa, pero hay que medir cuánto",
         canal_txt + "La prueba t del paso 4 permite comparar dos canales cualesquiera y ver el tamaño del efecto."),
        ("Los temas forman segmentos con necesidades distintas",
         "El K-means (paso 5) separa los temas de gran volumen y atención lenta de los temas ágiles. No todos "
         "requieren lo mismo: unos necesitan capacidad y otros un mejor proceso."),
        ("Los datos mismos son parte del problema",
         f"{sin_alc:.0f}% de los reportes no registra alcaldía y la edad falta en 9 de cada 10. "
         "Sin esos datos no se puede decir dónde falla el servicio."),
    ]
    cols = st.columns(2)
    for i, (t, d) in enumerate(p):
        with cols[i % 2], st.container(border=True):
            st.markdown(f"**{i + 1}. {t}**")
            st.write(d)

    st.markdown("### Acciones recomendadas")
    acciones = [
        f"**Temas:** priorizar {nombres_top}. "
        + "; ".join(f"«{r.tema}» tiene mediana de {r.mediana:.0f} días con {n0(r.concluidos)} reportes concluidos"
                    for r in prioridad.itertuples()) + ".",
    ]
    if not canales.empty:
        acciones.append(f"**Canales:** revisar el flujo de «{canales.iloc[0]['canal']}» (mediana de {canales.iloc[0]['mediana']:.0f} días) "
                        f"y replicar lo que funciona en «{canales.iloc[-1]['canal']}» ({canales.iloc[-1]['mediana']:.0f}).")
    if not alc.empty:
        acciones.append(f"**Territorio:** empezar el seguimiento por «{alc.iloc[0]['alcaldia']}» (mediana de {alc.iloc[0]['mediana']:.0f} días); "
                        "como las alcaldías no están normalizadas por población, confirmar con tasas por habitante.")
    acciones.append(f"**Datos:** volver obligatoria la alcaldía al registrar un reporte ({sin_alc:.0f}% hoy falta) y publicar también "
                    "los reportes abiertos con su antigüedad.")
    for a in acciones:
        st.markdown(f"- {a}")

    with st.container(border=True):
        st.markdown("#### Limitaciones")
        st.markdown(
            "- Solo se miden reportes **concluidos**; los tiempos reales de los reportes abiertos son mayores.\n"
            "- Los resultados muestran **asociaciones, no causas**.\n"
            "- El tema «Otro» es una cuarta parte de los reportes y se excluye de los análisis por tema porque no permite "
            "recomendar acciones.\n"
            "- La silueta del K-means es moderada: los segmentos orientan, no son fronteras exactas.")

    with st.expander("Cómo funciona este tablero"):
        st.markdown(
            "- **DuckDB** carga el archivo comprimido al iniciar y responde cada gráfica con SQL (medianas, cuartiles, "
            "conteos). Así no se mueven más de medio millón de filas a Python.\n"
            "- **SciPy** calcula la prueba t, Levene, Mann-Whitney, la regresión y Shapiro-Wilk.\n"
            "- **scikit-learn** ejecuta K-means y el coeficiente de silueta sobre los temas, estandarizados con z-score.\n"
            "- **Streamlit** guarda el paso actual en `st.session_state` y los botones Anterior y Siguiente lo cambian.\n"
            "- Cada resultado escrito en las tarjetas se calcula con los datos; si cambia la decisión del paso 1, el texto se actualiza.")


# ================================================================== VISTA FINAL (dashboard interactivo)
def tarjeta_recomendacion():
    e = estadisticos(COND)
    med = float(e["mediana"])
    t = tabla_temas(COND, 200)
    t["extra"] = (t["concluidos"] * (t["mediana"] - med)).clip(lower=0)
    top = t.sort_values("extra", ascending=False).head(3)
    nombres = ", ".join(f"«{x}»" for x in top["tema"])
    st.markdown(
        f'<div class="rec"><div class="t">Recomendación: concentrar los recursos en {nombres}.</div>'
        f'<div class="d">Son tres de los {len(t)} temas analizados y reúnen {top["extra"].sum() / t["extra"].sum() * 100:.0f}% '
        f'de los días de espera por encima de la mediana global ({med:.0f} días). Reducir su tiempo a esa mediana '
        f'ahorraría unos {top["extra"].sum():,.0f} días de espera acumulados al año (estimación con medianas).</div></div>',
        unsafe_allow_html=True)


def sincroniza_excl():
    st.session_state["excl"] = st.session_state["excl_f"]


def vista_final():
    e = estadisticos(COND)
    _, cerca_sup, _ = cercas(e)
    tot = consulta("SELECT count(*) AS n, count(dias_atencion) AS c FROM reportes").iloc[0]
    n_at = int(consulta(f"SELECT count(*) AS n FROM reportes WHERE dias_atencion > ? AND {COND}", (float(cerca_sup),))["n"].iloc[0])

    izq, der = st.columns([3.6, 1.8], vertical_alignment="bottom")
    izq.markdown(f'<div class="eyebrow">Dashboard · Reportes ciudadanos CDMX {ANIO}</div>'
                 '<div class="titulo">¿Qué atender primero para que los reportes se concluyan antes?</div>',
                 unsafe_allow_html=True)
    der.button("Ir a desarrollo por pasos", on_click=a_pasos, type="primary", width="stretch", key="a_pasos")
    st.markdown('<div class="progreso"><div style="width:100%"></div></div>', unsafe_allow_html=True)

    tarjeta_recomendacion()

    st.toggle("Excluir el canal Interoperabilidad Iztapalapa (se cierra el mismo día y distorsiona la comparación)",
              value=st.session_state.get("excl", True), key="excl_f", on_change=sincroniza_excl)
    kpis([
        ("Reportes", n0(tot["n"]), f"año {ANIO}"),
        ("Concluidos", f"{tot['c'] / tot['n'] * 100:.0f}%", "del total"),
        ("Mediana", f"{e['mediana']:.0f} días", BASE_TXT),
        ("Media", f"{e['media']:.1f} días", "jalada por la cola"),
        ("Atípicos", f"{n_at / e['n'] * 100:.0f}%", f"más de {cerca_sup:.0f} días (Tukey)"),
    ])

    st.markdown("### 1 · Cuánto tarda un reporte")
    graficas_distribucion(e, COND, 320)

    st.markdown("### 2 · Dónde está el rezago")
    comparar_grupos(COND, "dim_final")

    st.markdown("### 3 · Qué temas priorizar")
    temas = tabla_temas(COND, 200)
    if len(temas) >= 8:
        sil = siluetas(temas, True)
        mejor = int(sil[sil.index >= 3].idxmax())
        k = st.slider("Número de segmentos (k)", 2, min(8, len(temas) - 1), mejor, key="k_final")
        dibujar_segmentos(temas, k, mejor, sil, 380)
        st.caption(f"K-means con volumen, mediana de días y tasa de cierre estandarizados; k = {mejor} elegido por silueta "
                   f"({sil[mejor]:.2f}).")
        reg = stats.linregress(temas["ln"], temas["mediana"])
        kpis([
            ("Correlación volumen y días", f"r = {reg.rvalue:.2f}", "Pearson, entre temas"),
            ("Valor p", f"{reg.pvalue:.3f}" if reg.pvalue >= 0.001 else "< 0.001", "regresión simple"),
            ("Efecto", f"{reg.slope:+.1f} días", "por cada ×10 de volumen"),
        ])
        st.caption("Asociación, no causa. Las pruebas t, los supuestos y la limpieza de datos están en el desarrollo por pasos.")

    st.markdown("### 4 · Dónde y cuándo")
    paso_territorio()

    st.markdown("### 5 · Conclusiones")
    paso_conclusion(mostrar_rec=False)

    with st.container(border=True):
        st.markdown("#### Ver el desarrollo completo")
        st.write("Cada unidad de la rúbrica tiene su propio paso con la explicación y los resultados.")
        c1, c2, c3 = st.columns(3)
        c1.button("Planteamiento y datos", on_click=a_pasos, args=(0,), key="v0", width="stretch")
        c2.button("Limpieza de datos", on_click=a_pasos, args=(2,), key="v2", width="stretch")
        c3.button("Pruebas de hipótesis", on_click=a_pasos, args=(3,), key="v3", width="stretch")


# ================================================================== Ejecución
if st.session_state.get("vista", "final") == "final":
    vista_final()
else:
    paso = st.session_state["paso"]
    encabezado(paso)
    [paso_planteamiento, paso_exploracion, paso_limpieza, paso_inferencia, paso_segmentos, paso_territorio,
     paso_conclusion][paso]()
    pie(paso)
subir()
