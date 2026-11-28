# test_predictor.py
from pathlib import Path
import pandas as pd
from src.predictor import Predictor

ARTIFACTS = Path(__file__).parent / "Artifacts"

print("=" * 60)
print("TEST INDEPENDIENTE DEL PREDICTOR")
print("=" * 60)

p = Predictor(ARTIFACTS)
print("OK Predictor instanciado")
print(f"   {p.info()}")

df_A_muestra = pd.read_parquet(ARTIFACTS / "muestra_df_A.parquet")
df_B_muestra = pd.read_parquet(ARTIFACTS / "muestra_df_B.parquet")
print(f"OK Muestras cargadas: df_A={len(df_A_muestra)}, df_B={len(df_B_muestra)}")

# ---------- Modelo A ----------
ventana_A = df_A_muestra[p.feat_A].iloc[-p.win_A:].reset_index(drop=True)
pred_A = p.predecir_tramo_seg(ventana_A)
print(f"\nModelo A:")
print(f"   {pred_A:.1f} s ({pred_A/60:.2f} min)")

# ---------- Modelo B ----------
# Buscamos un grupo (stop_unif_id, tramo) con suficientes filas
# para construir la ventana despues de aplicar lags.
grupo_B = None
ventana_B = None
for key, g in df_B_muestra.groupby(['stop_unif_id', 'tramo']):
    v = p.prep_ventana_B(g, p.win_B)
    if v is not None:
        grupo_B, ventana_B = key, v
        break

print(f"\nModelo B:")
if ventana_B is None:
    print("   AVISO: ningun grupo de muestra_df_B tiene filas suficientes")
    print(f"          para armar ventana de {p.win_B} despues de aplicar lags.")
    print("          Re-guarda la muestra con df_B.to_parquet(...) (sin tail).")
    pred_B = None
else:
    print(f"   Grupo: {grupo_B}")
    pred_B = p.predecir_pax_hora(ventana_B)
    print(f"   {pred_B:.1f} pax/hora")

# ---------- Asserts ----------
assert 1.0 <= pred_A <= 3600.0, f"pred_A fuera de rango: {pred_A}"
if pred_B is not None:
    assert pred_B >= 0, f"pred_B negativa: {pred_B}"

print("\nTEST PASADO: artefactos independientes del notebook")