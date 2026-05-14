import numpy as np
import gymnasium as gym
from gymnasium import spaces

class PositionSizerEnv(gym.Env):
    def __init__(self, df):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.ret = self.df['log_return'].values
        self.signal = self.df['catboost_prob'].values
        self.regime = self.df['hmm_state'].values.astype(np.float32)
        self.vol = self.df['volatility'].values
        self.max_steps = len(self.ret) - 1

        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        # obs: [signal_prob, regime_id/2, scaled_vol, drawdown]
        self.observation_space = spaces.Box(
            low=np.array([0,0,0,0], dtype=np.float32),
            high=np.array([1,1,5,1], dtype=np.float32),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.idx = 60  # skip warmup
        self.balance = 1.0
        self.peak = 1.0
        self.prev_pos = 0.0
        return self._obs(), {}

    def _obs(self):
        prob = float(self.signal[self.idx])
        if np.isnan(prob):
            prob = 0.5
        regime = self.regime[self.idx] / 2.0
        vol = self.vol[self.idx]
        if np.isnan(vol) or vol <= 0:
            vol = 0.02
        vol_scaled = np.clip(vol / 0.02, 0, 5)
        dd = 1 - self.balance / self.peak if self.peak > 0 else 0
        dd = np.clip(dd, 0, 1)
        obs = np.array([prob, regime, vol_scaled, dd], dtype=np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=0.0)
        return obs

    def step(self, action):
        pos = float(np.clip(action[0], 0, 1))
        reward = pos * self.ret[self.idx] - abs(pos - self.prev_pos) * 0.001  # fee friction
        self.balance *= np.exp(reward)
        self.peak = max(self.peak, self.balance)
        self.prev_pos = pos
        self.idx += 1
        terminated = self.idx >= self.max_steps
        truncated = False
        info = {'balance': self.balance}
        return self._obs(), reward, terminated, truncated, info