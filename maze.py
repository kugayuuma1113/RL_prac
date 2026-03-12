import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO

class SlidingEnemyEnv(gym.Env):
    """
    敵AIの特訓用環境：壁まで直進するルール
    """
    def __init__(self):
        super().__init__()
        self.grid_size = 10
        # アクション: 0:上, 1:右, 2:下, 3:左
        self.action_space = spaces.Discrete(4)
        # 観測: [敵のy, 敵のx, プレイヤーのy, プレイヤーのx] の4つの数値
        self.observation_space = spaces.Box(low=0, high=9, shape=(4,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # 敵とプレイヤーをランダムに配置
        self.enemy_pos = np.random.randint(0, self.grid_size, size=2)
        self.player_pos = np.random.randint(0, self.grid_size, size=2)
        
        # 重なっていたら再配置
        while np.array_equal(self.enemy_pos, self.player_pos):
            self.player_pos = np.random.randint(0, self.grid_size, size=2)
            
        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([*self.enemy_pos, *self.player_pos], dtype=np.float32)

    def step(self, action):
        # 1. 敵の移動（壁まで直進）
        moves = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
        dy, dx = moves[int(action)]
        
        # 壁に当たるまで進む
        while True:
            next_y = self.enemy_pos[0] + dy
            next_x = self.enemy_pos[1] + dx
            
            # 枠の外に出るかチェック
            if 0 <= next_y < self.grid_size and 0 <= next_x < self.grid_size:
                self.enemy_pos = np.array([next_y, next_x])
                # 移動中にプレイヤーを通過した（捕まえた）かチェック
                if np.array_equal(self.enemy_pos, self.player_pos):
                    break
            else:
                # 壁に当たったので停止
                break

        # 2. プレイヤーの移動（学習相手：とりあえずランダムに1マス動く）
        p_move = moves[np.random.randint(0, 4)]
        new_p_y = np.clip(self.player_pos[0] + p_move[0], 0, self.grid_size-1)
        new_p_x = np.clip(self.player_pos[1] + p_move[1], 0, self.grid_size-1)
        self.player_pos = np.array([new_p_y, new_p_x])

        # 3. 報酬と終了判定
        terminated = False
        dist = np.linalg.norm(self.enemy_pos - self.player_pos)
        
        # 捕まえたら大きな報酬
        if dist < 0.5: # ほぼ同じ位置
            reward = 10.0
            terminated = True
        else:
            # 近づくほど少し報酬（学習を早めるヒント）
            reward = -0.1 * dist 

        return self._get_obs(), reward, terminated, False, {}

# --- 学習実行 ---
if __name__ == "__main__":
    env = SlidingEnemyEnv()
    # 敵AIの脳をPPOで作成
    model = PPO("MlpPolicy", env, verbose=1)
    
    print("特訓開始！AIが直進移動を覚えています...")
    model.learn(total_timesteps=100000) # 直進は少し複雑なので回数多め
    
    model.save("sliding_enemy_model")
    print("モデルを保存しました：sliding_enemy_model.zip")