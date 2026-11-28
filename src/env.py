# src/env.py
"""
Entorno toy de linea de buses con control de headway via retencion.

Modelo:
- N buses en linea circular.
- t[i] = tiempo hasta la proxima parada del bus i.
- Accion h[i] ∈ [0, H_max]: retencion aplicada al bus i.
- Dinamica por step:
    t[i] += h[i] - dt
    Si t[i] <= 0: el bus llega, se resetea t[i] = t_viaje
- Headway del bus i = diferencia con el bus inmediatamente anterior (circular).
- Recompensa: -RMSE(headways, H_target)/H_target - eta * mean(h)
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class BusLineEnvToy(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_buses: int = 4,
        headway_target: float = 300.0,
        H_max: float = 120.0,
        eta: float = 0.1,
        dt: float = 30.0,
        t_viaje_natural: float = 300.0,
        jitter_inicial: float = 40.0,
        max_steps: int = 200,
        seed: int | None = None,
    ):
        super().__init__()
        self.n_buses = n_buses
        self.H_target = headway_target
        self.H_max = H_max
        self.eta = eta
        self.dt = dt
        self.t_viaje = t_viaje_natural
        self.jitter = jitter_inicial
        self.max_steps = max_steps
        self.ciclo = n_buses * headway_target   # tiempo de una vuelta completa

        self.action_space = spaces.Box(
            low=0.0, high=H_max, shape=(n_buses,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(2 * n_buses + 1,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self._reset_state()

    # ------------------------------------------------------------
    def _reset_state(self):
        self.paso = 0
        # Estado ideal: buses uniformemente espaciados cada H_target
        t_ideal = np.arange(self.n_buses) * self.H_target
        # Jitter para que no arranque en el optimo
        self.t = t_ideal + self._rng.normal(0, self.jitter, self.n_buses)
        self.t = np.clip(self.t, 0, self.ciclo - 1e-3).astype(np.float32)
        self.t = np.sort(self.t).astype(np.float32)

    def _headways(self) -> np.ndarray:
        """Headway del bus i respecto al inmediatamente anterior (circular)."""
        orden = np.argsort(self.t)
        sorted_t = self.t[orden]
        diffs = np.diff(np.concatenate([sorted_t, [sorted_t[0] + self.ciclo]]))
        headways = np.empty(self.n_buses, dtype=np.float32)
        headways[orden] = diffs.astype(np.float32)
        return headways

    def _get_obs(self) -> np.ndarray:
        headways = self._headways()
        return np.concatenate([
            self.t / self.ciclo,             # en [0, 1]
            headways / self.H_target,        # ~1 ideal
            [self.paso / self.max_steps],
        ]).astype(np.float32)

    # ------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_state()
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), 0.0, self.H_max)

        # 1) Aplicar retencion (aumenta t) y avanzar dt (reduce t)
        self.t = self.t + action - self.dt

        # 2) Buses que llegaron a la parada (t <= 0)
        llegaron = self.t <= 0
        if llegaron.any():
            if llegaron.all():
                # Caso degenerado: solo el minimo
                idx_min = int(np.argmin(self.t))
                self.t[idx_min] = self.t_viaje
            else:
                self.t[llegaron] = self.t_viaje

        # 3) Headways y recompensa normalizada
        headways = self._headways()
        error_rmse = float(np.sqrt(np.mean((headways - self.H_target) ** 2)))
        error_norm = error_rmse / self.H_target         # ~[0, ~2]
        costo_ret  = self.eta * float(action.mean())    # ~[0, 12]
        reward     = -error_norm - costo_ret

        # 4) Cierre
        self.paso += 1
        terminated = False
        truncated = self.paso >= self.max_steps

        info = {
            "error_headway_s": error_rmse,
            "error_norm": error_norm,
            "retencion_media": float(action.mean()),
            "min_headway": float(headways.min()),
            "max_headway": float(headways.max()),
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------
    def render(self):
        hw = self._headways()
        bar = " ".join(f"{h:6.0f}" for h in hw)
        err = np.abs(hw - self.H_target).mean()
        print(f"paso {self.paso:3d} | headways: {bar} | error medio: {err:5.1f}s")