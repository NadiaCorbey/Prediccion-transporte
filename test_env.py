# test_env.py
from stable_baselines3.common.env_checker import check_env
from src.env import BusLineEnvToy
import numpy as np

print("=" * 60)
print("SMOKE TEST DEL ENTORNO")
print("=" * 60)

env = BusLineEnvToy(seed=42)

# 1) check_env valida la API de Gymnasium
check_env(env, warn=True)
print("OK check_env paso")

# 2) Rollout aleatorio
obs, _ = env.reset()
total_reward = 0.0
for _ in range(20):
    a = env.action_space.sample()
    obs, r, term, trunc, info = env.step(a)
    total_reward += r
    if term or trunc:
        break
print(f"OK rollout 20 steps, reward total = {total_reward:.1f}")
print(f"   ultimo obs shape: {obs.shape}")
print(f"   ultimo error headway: {info['error_headway_s']:.1f}s")

# 3) Determinismo con reset(seed)
env_a = BusLineEnvToy(seed=1)
env_b = BusLineEnvToy(seed=1)
oa, _ = env_a.reset(seed=1)
ob, _ = env_b.reset(seed=1)
assert np.allclose(oa, ob), "reset(seed) no es reproducible"
print("OK reset(seed) reproducible")

print("\nENTORNO OK")