import sys, os
_root = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.insert(0, _root)
import pandas as pd
from stable_baselines3 import PPO
from sizer_env import PositionSizerEnv

df = pd.read_parquet(os.path.join(_root, 'data/features/btc_features_full_probs.parquet'))
env = PositionSizerEnv(df)

model = PPO(
    'MlpPolicy', env,
    learning_rate=1e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    verbose=1,
    tensorboard_log=os.path.join(_root, 'logs')
)

model.learn(total_timesteps=200_000)
model.save(os.path.join(_root, 'models/ppo_sizer'))
print("✅ PPO sizer saved.")