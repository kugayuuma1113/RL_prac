import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

# --- 設定値 ---
GRID_SIZE = 7  # 7x7の盤面
CELL_SIZE = 60 # 描画時の1マスの大きさ
FPS = 10       # 描画速度

# オブジェクトの定義 (マップ上のID)
EMPTY = 0
WALL = 1
PLAYER = 2
ENEMY = 3
ITEM = 4

class MiniPacmanEnv(gym.Env):
    """
    カスタム強化学習環境: 簡易パックマン
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.window = None
        self.clock = None

        # アクション空間: 上下左右の4方向
        # 0: 上, 1: 右, 2: 下, 3: 左
        self.action_space = spaces.Discrete(4)

        # 観測空間: 盤面全体の状態を数値配列として渡す
        # 0〜4の値が入った GRID_SIZE x GRID_SIZE のグリッド
        self.observation_space = spaces.Box(
            low=0, high=4, shape=(GRID_SIZE, GRID_SIZE), dtype=np.uint8
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # マップの初期化（周囲を壁で囲む）
        self.grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        self.grid[0, :] = WALL
        self.grid[-1, :] = WALL
        self.grid[:, 0] = WALL
        self.grid[:, -1] = WALL

        # プレイヤー、敵、アイテムの配置（重ならないようにランダム配置）
        positions = self._get_random_positions(3)
        self.player_pos = positions[0]
        self.enemy_pos = positions[1]
        self.item_pos = positions[2]

        self._update_grid()
        
        # 描画の準備
        if self.render_mode == "human" and self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((GRID_SIZE * CELL_SIZE, GRID_SIZE * CELL_SIZE))
            self.clock = pygame.time.Clock()

        return self.grid, {}

    def step(self, action):
        # 1. プレイヤーの移動処理
        moves = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
        dy, dx = moves[action]
        new_pos = self.player_pos + np.array([dy, dx])

        # 壁判定: 壁でなければ移動確定
        if self.grid[new_pos[0], new_pos[1]] != WALL:
            self.player_pos = new_pos

        # 2. 敵の移動処理（ランダムに動く）
        enemy_move = moves[np.random.randint(0, 4)]
        new_enemy_pos = self.enemy_pos + np.array(enemy_move)
        # 敵も壁は通れない
        if (0 <= new_enemy_pos[0] < GRID_SIZE and 
            0 <= new_enemy_pos[1] < GRID_SIZE and 
            self.grid[new_enemy_pos[0], new_enemy_pos[1]] != WALL):
            self.enemy_pos = new_enemy_pos

        # 3. 報酬と終了判定の計算
        terminated = False
        reward = -0.1  # 時間経過ペナルティ（早くゴールさせるため）

        # 敵に当たった場合
        if np.array_equal(self.player_pos, self.enemy_pos):
            reward = -10
            terminated = True
        
        # アイテムを取った場合
        elif np.array_equal(self.player_pos, self.item_pos):
            reward = 10
            terminated = True

        self._update_grid()
        
        # ステップ数の上限による打ち切り（今回は簡易化のためFalse固定）
        truncated = False

        if self.render_mode == "human":
            self.render()

        return self.grid, reward, terminated, truncated, {}

    def render(self):
        if self.window is None: return

        self.window.fill((0, 0, 0)) # 背景黒

        # グリッドの描画
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                obj = self.grid[r, c]
                
                if obj == WALL:
                    pygame.draw.rect(self.window, (50, 50, 200), rect) # 壁（青）
                elif obj == PLAYER:
                    pygame.draw.circle(self.window, (255, 255, 0), rect.center, CELL_SIZE//3) # プレイヤー（黄）
                elif obj == ENEMY:
                    pygame.draw.circle(self.window, (255, 0, 0), rect.center, CELL_SIZE//3) # 敵（赤）
                elif obj == ITEM:
                    pygame.draw.circle(self.window, (0, 255, 0), rect.center, CELL_SIZE//6) # アイテム（緑）

        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.quit()

    # --- 内部ヘルパー ---
    def _update_grid(self):
        # グリッドをクリアして再配置（壁以外）
        self.grid[1:-1, 1:-1] = EMPTY
        self.grid[self.item_pos[0], self.item_pos[1]] = ITEM
        self.grid[self.enemy_pos[0], self.enemy_pos[1]] = ENEMY
        self.grid[self.player_pos[0], self.player_pos[1]] = PLAYER

    def _get_random_positions(self, count):
        # 壁以外の場所にランダムに配置するための座標を取得
        positions = []
        while len(positions) < count:
            pos = np.random.randint(1, GRID_SIZE-1, size=2)
            # 重複チェック
            if not any(np.array_equal(pos, p) for p in positions):
                positions.append(pos)
        return positions


# --- メイン実行処理 ---
if __name__ == "__main__":
    # 1. 環境の作成
    env = MiniPacmanEnv()
    
    # 環境がGymnasiumの規格に合っているかチェック
    check_env(env) 

    # 2. モデルの作成 (MlpPolicy: 画像ではなく数値データとして処理)
    model = PPO("MlpPolicy", env, verbose=1)

    # 3. 学習開始 (50,000ステップ程度で賢くなります)
    print("学習を開始します... (数分かかる場合があります)")
    model.learn(total_timesteps=50000)
    print("学習完了！")

    # 4. 学習結果のテスト（画面表示あり）
    env_vis = MiniPacmanEnv(render_mode="human")
    obs, info = env_vis.reset()
    
    print("テストプレイ開始：AIがプレイします")
    try:
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env_vis.step(action)
            if terminated or truncated:
                obs, info = env_vis.reset()
    except KeyboardInterrupt:
        pass
    finally:
        env_vis.close()