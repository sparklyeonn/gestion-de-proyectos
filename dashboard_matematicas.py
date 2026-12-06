"""Ejecutar con python -m streamlit run dashboard_matematicas.py"""
from contextlib import closing
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from io import BytesIO
import hashlib
import sqlite3

import pandas as pd

PROB = "Probabilidad_bajo_rendimiento"
MODELO = "HistGradientBoosting"
UMBRAL = 0.14


def leer_lote(archivo):
    datos = pd.read_csv(archivo, dtype={"ID_Caso": "string"}, float_precision="round_trip")
    requeridas = {"ID_Caso", "Grade", PROB, "Alerta", "Modelo", "Umbral"}
    faltantes = requeridas.difference(datos.columns)
    if faltantes:
        raise ValueError("Faltan columnas: " + ", ".join(sorted(faltantes)))
    datos["ID_Caso"] = datos["ID_Caso"].str.strip()
    ids = datos["ID_Caso"]
    if datos.empty or ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("El lote debe contener filas con identificadores únicos y completos.")
    if "ID_Lote" in datos and datos["ID_Lote"].nunique(dropna=False) != 1:
        raise ValueError("Carga un solo lote a la vez.")
    for campo in ["Grade", PROB, "Alerta", "Umbral"]:
        datos[campo] = pd.to_numeric(datos[campo], errors="raise")
    if not (datos["Modelo"].eq(MODELO) & datos["Umbral"].eq(UMBRAL)).all():
        raise ValueError("Usa el CSV del primer modelo HistGradientBoosting con umbral 0,14.")
    if not datos[PROB].between(0, 1).all() or not datos["Alerta"].eq(datos[PROB].ge(UMBRAL).astype(int)).all():
        raise ValueError("Las probabilidades o las alertas no corresponden al umbral 0,14.")
    if not datos["Grade"].isin([9, 10, 11, 12]).all():
        raise ValueError("Se esperaba un nivel entre 9 y 12 en Grade.")
    return datos


BASE = Path(__file__).resolve().parent
PERFILES = {"Docente A": [9, 10], "Docente B": [11, 12]}
NIVELES = {9: "1.º medio", 10: "2.º medio", 11: "3.º medio", 12: "4.º medio"}
CHILE = ZoneInfo("America/Santiago")


def prioridad(probabilidad):
    """Traduce la probabilidad en una prioridad de revisión fácil de leer."""
    if probabilidad >= 0.50:
        return "🔴 Alta"
    if probabilidad >= 0.30:
        return "🟠 Media"
    return "🟡 Baja"


def iniciar_base(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS lote_actual (
            id INTEGER PRIMARY KEY CHECK(id = 1), contenido BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS revisiones (
            lote TEXT NOT NULL, estudiante TEXT NOT NULL,
            PRIMARY KEY(lote, estudiante));
        CREATE TABLE IF NOT EXISTS notas_revision (
            lote TEXT NOT NULL, estudiante TEXT NOT NULL,
            observacion TEXT, fecha TEXT NOT NULL,
            PRIMARY KEY(lote, estudiante));
    """)


def lote_disponible(db, carpeta):
    registro = db.execute("SELECT contenido FROM lote_actual WHERE id = 1").fetchone()
    if registro:
        return registro[0]
    rutas = [carpeta / "lote_matematicas_1500.csv", carpeta / "predicciones_actuales.csv"]
    existentes = [ruta for ruta in rutas if ruta.is_file()]
    if existentes:
        return max(existentes, key=lambda ruta: ruta.stat().st_mtime).read_bytes()
    return None


def mis_cursos(datos, perfil):
    vista = datos.loc[datos["Grade"].isin(PERFILES[perfil])].copy()
    vista["Curso docente"] = vista["Grade"].map(NIVELES)
    if "Curso" in vista:
        seccion = vista["Curso"].astype("string").str.strip()
        tiene_seccion = seccion.fillna("").ne("")
        vista.loc[tiene_seccion, "Curso docente"] += " · " + seccion[tiene_seccion]
    return vista


def actualizar_revision(db, lote, estudiante, revisado, observacion=""):
    with db:
        if revisado:
            fecha = datetime.now(CHILE).strftime("%d/%m/%Y %H:%M")
            db.execute("INSERT OR IGNORE INTO revisiones VALUES (?, ?)", (lote, estudiante))
            db.execute("INSERT OR REPLACE INTO notas_revision VALUES (?, ?, ?, ?)",
                       (lote, estudiante, observacion.strip(), fecha))
        else:
            db.execute("DELETE FROM revisiones WHERE lote=? AND estudiante=?", (lote, estudiante))
            db.execute("DELETE FROM notas_revision WHERE lote=? AND estudiante=?", (lote, estudiante))


COLOR_PRIORIDAD = {"Alta": "F8B4B4", "Media": "FDD9A8", "Baja": "FFF3B0"}


def lista_excel(tabla, perfil, curso):
    """Arma un Excel ordenado: prioridad con color, probabilidad en % y fechas legibles."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    libro = Workbook()
    hoja = libro.active
    hoja.title = "Alertas"
    hoja.append([f"Estudiantes con alerta · {perfil} · {curso}"])
    hoja["A1"].font = Font(bold=True, size=13)
    hoja.append(["Generado el " + datetime.now(CHILE).strftime("%d/%m/%Y %H:%M")
                 + " · La alerta no es un diagnóstico; requiere revisión docente."])
    hoja["A2"].font = Font(italic=True, color="666666")
    encabezado = ["Estudiante", "Curso", "Prioridad", "Probabilidad estimada", "Estado",
                  "Observación", "Revisado el"]
    hoja.append([])
    hoja.append(encabezado)
    for celda in hoja[4]:
        celda.font = Font(bold=True, color="FFFFFF")
        celda.fill = PatternFill("solid", fgColor="1F3A5F")
        celda.alignment = Alignment(horizontal="center", vertical="center")
    for est, curso_est, prio, prob, estado, obs, fecha in tabla.itertuples(index=False, name=None):
        nivel = str(prio).split()[-1]
        hoja.append([est, curso_est, nivel, float(prob) / 100, estado, obs or "", fecha or ""])
        actual = hoja.max_row
        hoja.cell(actual, 3).fill = PatternFill("solid", fgColor=COLOR_PRIORIDAD.get(nivel, "FFFFFF"))
        hoja.cell(actual, 3).font = Font(bold=True)
        hoja.cell(actual, 4).number_format = "0.0%"
        for col in (2, 3, 4, 5, 7):
            hoja.cell(actual, col).alignment = Alignment(horizontal="center")
        hoja.cell(actual, 6).alignment = Alignment(wrap_text=True, vertical="top")
        if estado == "Revisado":
            hoja.cell(actual, 5).font = Font(color="2E7D32", bold=True)
    for letra, ancho in zip("ABCDEFG", [13, 12, 11, 20, 12, 45, 18]):
        hoja.column_dimensions[letra].width = ancho
    hoja.freeze_panes = "A5"
    hoja.auto_filter.ref = f"A4:G{hoja.max_row}"
    salida = BytesIO()
    libro.save(salida)
    return salida.getvalue()


def guia_rapida(st):
    with st.expander("📖 Guía rápida para docentes (1 minuto)"):
        st.markdown(
            "1. **Elige tu curso** en la lista desplegable.\n"
            "2. Revisa primero a los estudiantes con prioridad **🔴 Alta** "
            "(probabilidad estimada de 50 % o más), luego **🟠 Media** (30 % a 49 %) "
            "y **🟡 Baja** (14 % a 29 %).\n"
            "3. Cuando revises un caso, selecciónalo, escribe una **observación breve** "
            "y pulsa **Marcar como revisado**.\n"
            "4. Usa **Descargar lista** para llevar los casos a una reunión con UTP.\n\n"
            "La alerta **no es un diagnóstico**: es una señal para mirar el caso con más atención.")


def administrar(st, db):
    st.title("Administración del lote")
    st.write("Carga el CSV de predicciones sintéticas que verán los perfiles docentes.")
    archivo = st.file_uploader("Archivo de predicciones", type="csv")
    if archivo is not None:
        contenido = archivo.getvalue()
        datos = leer_lote(BytesIO(contenido))
        st.write(f"{len(datos):,} estudiantes · {int(datos['Alerta'].sum())} con alerta")
        if st.button("Usar este lote", type="primary"):
            with db:
                db.execute("INSERT OR REPLACE INTO lote_actual VALUES (1, ?)", (contenido,))
            st.success("Lote guardado. Abre Mis cursos para revisar los resultados.")


def mostrar_resumen(st, vista, curso, alertas):
    if curso == "Todos mis cursos":
        st.subheader("Estudiantes con alerta por curso")
        resumen = vista.groupby("Curso docente")["Alerta"].agg(
            con_alerta="sum", evaluados="size", proporcion="mean"
        ).sort_values("proporcion", ascending=False, kind="stable")
        for nombre, fila in resumen.iterrows():
            porcentaje = f"{fila.proporcion:.1%}".replace(".", ",")
            etiqueta = (f"{nombre} · {int(fila.con_alerta)} de {int(fila.evaluados)} "
                        f"estudiantes con alerta ({porcentaje})")
            st.progress(float(fila.proporcion), text=etiqueta)
        return

    st.subheader("Avance de revisión del curso")
    total = len(alertas)
    if total == 0:
        st.caption("Este curso no tiene alertas que revisar en el lote actual.")
        return
    revisadas = int(alertas["Estado"].eq("Revisado").sum())
    porcentaje = f"{revisadas / total:.1%}".replace(".", ",")
    st.progress(revisadas / total, text=f"{revisadas} de {total} alertas revisadas ({porcentaje})")


def mostrar_cursos(st, db, contenido, perfil):
    datos = leer_lote(BytesIO(contenido))
    lote = hashlib.sha256(contenido).hexdigest()
    vista = mis_cursos(datos, perfil)
    if vista.empty:
        st.info("Este lote no contiene estudiantes de los niveles asignados al perfil.")
        return
    curso = st.selectbox("Curso", ["Todos mis cursos", *sorted(vista["Curso docente"].unique())],
                         key=f"curso_{perfil}")
    if curso != "Todos mis cursos":
        vista = vista.loc[vista["Curso docente"].eq(curso)]
    if "Fecha_UTC" in datos:
        fecha = pd.to_datetime(datos["Fecha_UTC"], utc=True, errors="coerce").max()
        if pd.notna(fecha):
            st.caption("Última actualización del lote · " +
                       fecha.tz_convert("America/Santiago").strftime("%d/%m/%Y a las %H:%M") +
                       " (hora de Chile)")
    revisados = {fila[0] for fila in db.execute(
        "SELECT estudiante FROM revisiones WHERE lote=?", (lote,))}
    notas = {fila[0]: (fila[1] or "", fila[2]) for fila in db.execute(
        "SELECT estudiante, observacion, fecha FROM notas_revision WHERE lote=?", (lote,))}
    alertas = vista.loc[vista.Alerta.eq(1)].sort_values(PROB, ascending=False).copy()
    alertas["Estado"] = alertas.ID_Caso.isin(revisados).map({True: "Revisado", False: "Pendiente"})
    alertas["Prioridad"] = alertas[PROB].map(prioridad)
    alertas["Observación"] = alertas.ID_Caso.map(lambda i: notas.get(i, ("", ""))[0])
    alertas["Revisado el"] = alertas.ID_Caso.map(lambda i: notas.get(i, ("", ""))[1])
    guia_rapida(st)
    a, b, c, d = st.columns(4)
    a.metric("Estudiantes evaluados", len(vista))
    b.metric("Con alerta", len(alertas), help=f"{100*len(alertas)/len(vista):.1f}% del grupo")
    c.metric("Prioridad alta pendiente",
             int((alertas.Prioridad.eq("🔴 Alta") & alertas.Estado.eq("Pendiente")).sum()),
             help="Casos con probabilidad estimada de 50 % o más que aún no se revisan.")
    d.metric("Pendientes de revisión", int(alertas.Estado.eq("Pendiente").sum()))
    mostrar_resumen(st, vista, curso, alertas)
    st.subheader("Estudiantes para revisar")
    st.caption("Revisa primero los casos con mayor probabilidad estimada de bajo puntaje.")
    filtro = st.radio("Estado de revisión", ["Pendiente", "Revisado", "Todos"], horizontal=True)
    buscar = st.text_input("Buscar estudiante por código", placeholder="Ejemplo: EST-0001")
    tabla = alertas if filtro == "Todos" else alertas.loc[alertas.Estado.eq(filtro)]
    if buscar.strip():
        tabla = tabla.loc[tabla.ID_Caso.str.contains(buscar.strip(), case=False, regex=False)]
    if tabla.empty:
        st.info("No hay estudiantes con alerta para esta selección.")
    else:
        tabla = tabla.assign(Probabilidad=(tabla[PROB] * 100).round(1)).rename(
            columns={"ID_Caso": "Estudiante", "Curso docente": "Curso"})
        columnas = ["Estudiante", "Curso", "Prioridad", "Probabilidad", "Estado",
                    "Observación", "Revisado el"]
        st.dataframe(tabla[columnas],
                     column_config={"Probabilidad": st.column_config.ProgressColumn(
                         "Probabilidad estimada", min_value=0, max_value=100, format="%.1f%%")},
                     hide_index=True, use_container_width=True)
        nombre = f"alertas_{perfil.replace(' ', '_')}_{filtro.lower()}"
        try:
            st.download_button(
                "⬇️ Descargar lista (Excel)", lista_excel(tabla[columnas], perfil, curso),
                file_name=nombre + ".xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except ImportError:
            st.download_button(
                "⬇️ Descargar lista (CSV)",
                tabla[columnas].to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                file_name=nombre + ".csv", mime="text/csv")
        estudiante = st.selectbox("Estudiante para actualizar", tabla.Estudiante.tolist())
        marcar = estudiante not in revisados
        observacion = ""
        if marcar:
            observacion = st.text_area(
                "Observación breve (opcional)", max_chars=300, key=f"obs_{lote}_{estudiante}",
                placeholder="Ejemplo: Conversé con el estudiante; se deriva a reforzamiento.")
        if st.button("Marcar como revisado" if marcar else "Volver a pendiente", type="primary"):
            actualizar_revision(db, lote, estudiante, marcar, observacion)
            st.rerun()
    with st.expander("Cómo se genera la alerta"):
        st.write("El modelo HistGradientBoosting marca para revisión las probabilidades "
                 "iguales o superiores al 14 % de obtener menos de 60 puntos sobre 100. "
                 "El docente contrasta la señal con los antecedentes del estudiante. "
                 "La prioridad solo ordena la revisión: Alta desde 50 %, Media entre "
                 "30 % y 49 % y Baja entre 14 % y 29 %.")


def main():
    import streamlit as st

    st.set_page_config(page_title="Mis cursos · Matemáticas", page_icon="📘", layout="wide")
    st.sidebar.header("Acompañamiento en matemáticas")
    pagina = st.sidebar.radio("Vista", ["Mis cursos", "Administración"])
    st.sidebar.caption("Prototipo con perfiles simulados y datos sintéticos.")
    try:
        with closing(sqlite3.connect(BASE / "seguimiento_demo.sqlite3")) as db:
            iniciar_base(db)
            if pagina == "Administración":
                administrar(st, db)
                return
            perfil = st.sidebar.selectbox("Simular docente", list(PERFILES))
            st.title("Mis cursos")
            st.caption(f"{perfil} · Acompañamiento en matemáticas")
            contenido = lote_disponible(db, BASE)
            if contenido is None:
                st.info("Para comenzar, carga el CSV del cuaderno en Administración.")
            else:
                mostrar_cursos(st, db, contenido, perfil)
    except (ValueError, OSError, sqlite3.Error, UnicodeError) as error:
        st.error(f"No se pudo completar la operación. {error}")


if __name__ == "__main__":
    main()
