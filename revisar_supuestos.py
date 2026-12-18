"""Episteme · ¿Se cumplían los supuestos que la versión base nunca revisa?

Ejecuta: python revisar_supuestos.py datos/penguins.csv
"""
import sys

import pandas as pd
from scipy import stats

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "datos/penguins.csv")

for variable in ["bill_length_mm", "body_mass_g", "flipper_length_mm"]:
    muestras = {especie: g[variable].dropna() for especie, g in df.groupby("species")}
    print(f"\n=== {variable} por especie ===")
    for especie, m in muestras.items():
        w, p = stats.shapiro(m)
        print(f"  Normalidad (Shapiro-Wilk) {especie:<10} n={len(m):>3}  p={p:.4f}  "
              f"{'normal' if p >= 0.05 else 'NO normal'}")
    w, p = stats.levene(*muestras.values())
    print(f"  Varianzas iguales (Levene)            p={p:.4f}  "
          f"{'iguales' if p >= 0.05 else 'NO iguales'}")
    h, p_kw = stats.kruskal(*muestras.values())
    print(f"  Kruskal-Wallis (alternativa)          H={h:.2f}  p={p_kw:.3g}")
