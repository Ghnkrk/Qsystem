import sys, os
_root = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.insert(0, _root)
import numpy as np
from stable_baselines3 import PPO
from sizer_env import PositionSizerEnv
import pandas as pd

df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_full_probs.parquet'))
env = PositionSizerEnv(df)
model = PPO.load(os.path.join(_root, 'models/ppo_sizer'))

obs, _ = env.reset()
done = False
positions = []
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)
    positions.append(action[0])
    done = terminated or truncated

print(f"Final balance: {env.balance:.4f}")
print(f"Avg position: {np.mean(positions):.3f}, Max: {np.max(positions):.3f}")