"""Verificación del lote de predicciones (tarjeta T11 / M4 en Trello).

Uso:  python verificar_lote.py            (revisa lote_matematicas_1500.csv)
      python verificar_lote.py otro.csv   (revisa otro archivo)
"""
import sys
from pathlib import Path

import pandas as pd

PROB = "Probabilidad_bajo_rendimiento"
UMBRAL = 0.14
NIVELES = {9: "1.º medio", 10: "2.º medio", 11: "3.º medio", 12: "4.º medio"}


def verificar(ruta):
    datos = pd.read_csv(ruta, encoding="utf-8-sig", dtype={"ID_Caso": "string"})
    alerta_esperada = datos[PROB].ge(UMBRAL).astype(int)
    controles = {
        "El archivo tiene 1.500 registros": len(datos) == 1500,
        "Cada ID_Caso es único y no está vacío": bool(
            datos["ID_Caso"].notna().all() and datos["ID_Caso"].is_unique),
        "Las probabilidades están entre 0 y 1": bool(datos[PROB].between(0, 1).all()),
        "Alerta = 1 si y solo si probabilidad >= 0,14": bool(datos["Alerta"].eq(alerta_esperada).all()),
        "Un solo modelo (HistGradientBoosting) y umbral 0,14": bool(
            datos["Modelo"].eq("HistGradientBoosting").all() and datos["Umbral"].eq(UMBRAL).all()),
        "Sin valores vacíos": int(datos.isna().sum().sum()) == 0,
    }
    print("=" * 62)
    print("VERIFICACIÓN DEL LOTE · T11 / M4 procesamiento por lotes")
    print("=" * 62)
    print(f"Archivo: {Path(ruta).name}")
    if "ID_Lote" in datos:
        print(f"ID del lote: {datos['ID_Lote'].iloc[0]}")
    print(f"Registros: {len(datos):,}".replace(",", "."))
    print(f"IDs únicos: {datos['ID_Caso'].nunique():,}".replace(",", "."))
    print("-" * 62)
    for texto, ok in controles.items():
        print(f"[{'OK' if ok else 'ERROR'}] {texto}")
    print("-" * 62)
    total = int(datos["Alerta"].sum())
    print(f"TOTAL DE ALERTAS (probabilidad >= 0,14): {total} de {len(datos)} "
          f"({total / len(datos):.1%})".replace(".", ","))
    print("Alertas por nivel:")
    for grado, grupo in datos.groupby("Grade"):
        print(f"  {NIVELES.get(grado, grado)}: {int(grupo['Alerta'].sum())} de {len(grupo)}")
    print("=" * 62)
    print("RESULTADO:", "LOTE VERIFICADO" if all(controles.values()) else "REVISAR ERRORES")
    return all(controles.values())


if __name__ == "__main__":
    archivo = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("lote_matematicas_1500.csv")
    sys.exit(0 if verificar(archivo) else 1)
