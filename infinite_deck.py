import gymnasium as gym
from gymnasium import spaces
import numpy as np

class BlackjackEnvWrapper(gym.Wrapper):
    def __init__(self):
        # 建立原始 Blackjack 環境
        # natural=True: 起手兩張是 blackjack 時可得 1.5 倍報酬
        env = gym.make("Blackjack-v1", natural=True)
        super().__init__(env)

        # 原始 observation:
        # (player_sum, dealer_upcard, usable_ace)
        # 例如 (18, 10, 0)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.1, 0.0], dtype=np.float32),
            high=np.array([1.5, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # action space 沿用原本環境
        # 0 = stick, 1 = hit
        self.action_space = env.action_space

    def _process_obs(self, obs):
        """
        把原本 tuple observation 轉成 numpy array，
        方便之後直接餵給 DQN。
        """
        player_sum, dealer_upcard, usable_ace = obs

        return np.array(
            [player_sum/21, dealer_upcard/10, int(usable_ace)],
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        """
        重設環境，並回傳處理後的 observation。
        """
        obs, info = self.env.reset(seed=seed, options=options)
        return self._process_obs(obs), info

    def step(self, action):
        """
        執行動作，並回傳處理後的 observation。
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._process_obs(obs), reward, terminated, truncated, info