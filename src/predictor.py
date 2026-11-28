# src/predictor.py
"""
Wrapper de los modelos LSTM entrenados en el notebook.
Carga los artefactos desde Artifacts/ y expone metodos de prediccion
listos para usar desde el entorno de RL.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model


class Predictor:
    """Carga LSTM A (tiempo entre paradas) y LSTM B (pasajeros por hora)."""

    def __init__(self, artifacts_dir: str | Path):
        self.dir = Path(artifacts_dir)
        if not self.dir.exists():
            raise FileNotFoundError(f"No existe la carpeta de artefactos: {self.dir}")

        with open(self.dir / "config.json") as f:
            self.cfg = json.load(f)

        self.model_A = load_model(self.dir / "model_A.keras", compile=False)
        self.model_B = load_model(self.dir / "model_B.keras", compile=False)

        self.scaler_X  = joblib.load(self.dir / "scaler_X.pkl")
        self.scaler_y  = joblib.load(self.dir / "scaler_y.pkl")
        self.scaler_Xb = joblib.load(self.dir / "scaler_Xb.pkl")
        self.scaler_yb = joblib.load(self.dir / "scaler_yb.pkl")

        self.rango_t = tuple(self.cfg["modelo_A"]["tramo_seg_rango"])
        self.rango_pax = (0.0, np.inf)

        self.feat_A = self.cfg["modelo_A"]["features"]
        self.feat_B = self.cfg["modelo_B"]["features"]
        self.win_A  = self.cfg["modelo_A"]["window"]
        self.win_B  = self.cfg["modelo_B"]["window"]

    # ------------------------------------------------------------
    # Modelo A — Tiempo entre paradas (ventana ya viene con features)
    # ------------------------------------------------------------
    def predecir_tramo_seg(self, ventana: pd.DataFrame) -> float:
        self._validar_ventana(ventana, self.feat_A, self.win_A, "A")
        X = ventana[self.feat_A].values
        X_s = self.scaler_X.transform(X).reshape(1, self.win_A, len(self.feat_A))
        y_s = self.model_A.predict(X_s, verbose=0)
        y = float(self.scaler_y.inverse_transform(y_s).ravel()[0])
        return float(np.clip(y, *self.rango_t))

    # ------------------------------------------------------------
    # Modelo B — Pasajeros por hora (preparar ventana desde crudo)
    # ------------------------------------------------------------
    @staticmethod
    def prep_ventana_B(g: pd.DataFrame, window: int) -> pd.DataFrame | None:
        """
        Toma un grupo crudo (una parada x tramo, con columnas
        'FECHA','hora','dia_semana','es_finde','n_valid','n_visitas')
        y devuelve la ultima `window` filas con las FEATURES_B calculadas.
        Devuelve None si no alcanzan los datos despues de aplicar lags.
        """
        g = g.sort_values(['FECHA', 'hora']).reset_index(drop=True).copy()
        g['hora_sin'] = np.sin(2 * np.pi * g['hora'] / 24)
        g['hora_cos'] = np.cos(2 * np.pi * g['hora'] / 24)
        g['dia_sin']  = np.sin(2 * np.pi * g['dia_semana'] / 7)
        g['dia_cos']  = np.cos(2 * np.pi * g['dia_semana'] / 7)
        for L in [1, 2, 24]:
            g[f'n_valid_lag{L}'] = g['n_valid'].shift(L)
        g['n_visitas_lag1'] = g['n_visitas'].shift(1)
        g = g.dropna().reset_index(drop=True)
        if len(g) < window:
            return None
        return g.iloc[-window:].reset_index(drop=True)

    def predecir_pax_hora(self, ventana: pd.DataFrame) -> float:
        self._validar_ventana(ventana, self.feat_B, self.win_B, "B")
        X = ventana[self.feat_B].values
        X_s = self.scaler_Xb.transform(X).reshape(1, self.win_B, len(self.feat_B))
        y_s = self.model_B.predict(X_s, verbose=0)
        y = float(self.scaler_yb.inverse_transform(y_s).ravel()[0])
        return float(np.clip(y, *self.rango_pax))

    # ------------------------------------------------------------
    @staticmethod
    def _validar_ventana(ventana: pd.DataFrame, feats, win, nombre: str):
        if len(ventana) != win:
            raise ValueError(
                f"Modelo {nombre}: se esperaban {win} filas, hay {len(ventana)}")
        faltantes = [c for c in feats if c not in ventana.columns]
        if faltantes:
            raise KeyError(f"Modelo {nombre}: faltan columnas {faltantes}")
        if ventana[feats].isna().any().any():
            raise ValueError(f"Modelo {nombre}: hay NaN en features")

    def info(self) -> dict:
        return {
            "A": {"window": self.win_A, "n_features": len(self.feat_A),
                  "rango_seg": self.rango_t},
            "B": {"window": self.win_B, "n_features": len(self.feat_B)},
        }