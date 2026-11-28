# train.py
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from src.env import BusLineEnvToy

ARTIFACTS = Path(__file__).parent / "Artifacts"
TB_LOG = Path.home() / "tb_logs_tp"      # C:\Users\Selene\tb_logs_tp — sin acentos
TB_LOG.mkdir(exist_ok=True)

print("=" * 60)
print("ENTRENAMIENTO PPO - ENTORNO TOY")
print("=" * 60)

env      = BusLineEnvToy(seed=42)
env_eval = BusLineEnvToy(seed=123)  # semilla distinta para evaluar

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=1,
    tensorboard_log=str(TB_LOG),
    seed=42,
)

eval_cb = EvalCallback(
    env_eval,
    best_model_save_path=str(ARTIFACTS / "ppo_toy_best"),
    log_path=str(TB_LOG / "eval"),
    eval_freq=5_000,
    n_eval_episodes=5,
    deterministic=True,
    verbose=0,
)

model.learn(
    total_timesteps=100_000,
    callback=eval_cb,
    progress_bar=True,
)

model.save(str(ARTIFACTS / "ppo_toy_final"))
print(f"\nOK modelo guardado en {ARTIFACTS / 'ppo_toy_final.zip'}")