"""Episteme · Versión base (sin LLM).

El script fijo que queremos agentificar: decide el análisis por palabras clave,
no revisa supuestos y no adapta el análisis a los datos.

Ejecuta: python episteme_base.py datos/penguins.csv
"""
import sys
import unicodedata

import pandas as pd
from scipy import stats

# Palabras en español → columnas de Palmer Penguins
SINONIMOS = {
    "pico": "bill_length_mm",
    "profundidad": "bill_depth_mm",
    "aleta": "flipper_length_mm",
    "masa": "body_mass_g",
    "peso": "body_mass_g",
    "especie": "species",
    "isla": "island",
    "sexo": "sex",
}

# Regla → palabras clave que la disparan (en orden de prioridad)
REGLAS = {
    "perfil": ["falta", "faltantes", "nulos"],
    "diferencia": ["diferencia", "diferente"],
    "relacion": ["relacion", "relacionad", "correlacion"],
}


def normalizar(texto: str) -> str:
    """Minúsculas y sin acentos, para comparar palabras."""
    sin_acentos = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in sin_acentos if unicodedata.category(c) != "Mn")


def elegir_regla(pregunta: str):
    texto = normalizar(pregunta)
    for regla, palabras in REGLAS.items():
        if any(p in texto for p in palabras):
            return regla
    return None


def encontrar_variables(pregunta: str) -> list:
    """Columnas mencionadas en la pregunta, en el orden en que aparecen."""
    texto = normalizar(pregunta)
    encontradas = sorted((texto.find(palabra), columna)
                         for palabra, columna in SINONIMOS.items() if palabra in texto)
    columnas = []
    for _, columna in encontradas:
        if columna not in columnas:
            columnas.append(columna)
    return columnas


def perfil(df: pd.DataFrame, columnas: list) -> dict:
    faltantes = df.isna().sum()
    return {"filas": len(df), "columnas": df.shape[1],
            "faltantes": {c: int(n) for c, n in faltantes.items() if n > 0},
            "duplicados": int(df.duplicated().sum())}


def diferencia(df: pd.DataFrame, columnas: list) -> dict:
    numericas = [c for c in columnas if pd.api.types.is_numeric_dtype(df[c])]
    grupos = [c for c in columnas if not pd.api.types.is_numeric_dtype(df[c])]
    if not numericas or not grupos:
        raise ValueError(f"necesito una variable numérica y una de grupo; encontré {columnas}")
    variable, grupo = numericas[0], grupos[0]
    muestras = [g[variable].dropna() for _, g in df.groupby(grupo)]
    if len(muestras) == 2:                       # sin revisar supuestos
        prueba, (estadistico, p) = "t de Student", stats.ttest_ind(*muestras)
    else:
        prueba, (estadistico, p) = "ANOVA", stats.f_oneway(*muestras)
    return {"prueba": prueba, "variable": variable, "grupo": grupo,
            "estadistico": round(float(estadistico), 4), "p": float(p),
            "conclusion": "hay diferencia" if p < 0.05 else "no hay diferencia"}


def relacion(df: pd.DataFrame, columnas: list) -> dict:
    if len(columnas) < 2:
        raise ValueError(f"necesito dos variables; encontré {columnas}")
    x, y = columnas[:2]
    datos = df[[x, y]].dropna()
    r, p = stats.pearsonr(datos[x], datos[y])    # siempre Pearson
    return {"prueba": "Pearson", "x": x, "y": y, "r": round(float(r), 4), "p": float(p)}


ANALISIS = {"perfil": perfil, "diferencia": diferencia, "relacion": relacion}


def responder_base(pregunta: str, df: pd.DataFrame) -> dict:
    """Lo que la versión base contesta a una pregunta. Nunca lanza excepciones."""
    regla = elegir_regla(pregunta)
    columnas = encontrar_variables(pregunta)
    if regla is None:
        return {"regla": None, "variables": columnas,
                "error": "No reconozco la pregunta (no tiene palabras clave)"}
    try:
        resultado = ANALISIS[regla](df, columnas)
        return {"regla": regla, "variables": columnas, "resultado": resultado}
    except Exception as error:
        return {"regla": regla, "variables": columnas, "error": f"{type(error).__name__}: {error}"}


if __name__ == "__main__":
    ruta = sys.argv[1] if len(sys.argv) > 1 else "datos/penguins.csv"
    df = pd.read_csv(ruta)
    print(f"{ruta}: {len(df)} filas · {df.shape[1]} columnas. Escribe 'salir' para terminar.")
    while True:
        pregunta = input("\nPregunta: ").strip()
        if pregunta.lower() == "salir":
            break
        salida = responder_base(pregunta, df)
        print(f"  [regla] {salida['regla']}  [variables] {salida['variables']}")
        print(f"  {salida.get('resultado') or salida.get('error')}")
