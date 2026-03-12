import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque

class SlidingHunterEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, level=1, render_mode=None):
        super(SlidingHunterEnv, self).__init__()
        self.level = level
        self.grid_size = 10
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(400,), dtype=np.float32)

        self.DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)] # 0:UP, 1:DOWN, 2:LEFT, 3:RIGHT

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.coins_collected = 0
        self.walls = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        if self.level == 2:
            for i in range(2, 8):
                self.walls[3][i] = 1.0
                self.walls[6][i] = 1.0
            self.walls[4][2] = 1.0
            self.walls[5][7] = 1.0

        empty_cells = [(r, c) for r in range(self.grid_size) for c in range(self.grid_size) if self.walls[r][c] == 0]
        indices = self.np_random.permutation(len(empty_cells))
        
        self.player_pos = list(empty_cells[indices[0]])
        self.enemy_pos = list(empty_cells[indices[1]])
        self.coin_pos = list(empty_cells[indices[2]])

        return self._get_obs(), {}

    def _get_obs(self):
        obs = np.zeros((4, self.grid_size, self.grid_size), dtype=np.float32)
        obs[0, :, :] = self.walls
        obs[1, self.player_pos[0], self.player_pos[1]] = 1.0
        obs[2, self.enemy_pos[0], self.enemy_pos[1]] = 1.0
        if self.coin_pos != [-1, -1]:
            obs[3, self.coin_pos[0], self.coin_pos[1]] = 1.0
        return obs.flatten()

    def _get_valid_end_pos(self, start_pos, dy, dx):
        path = []
        r, c = start_pos
        while True:
            nr, nc = r + dy, c + dx
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and self.walls[nr][nc] == 0:
                r, c = nr, nc
                path.append((r, c))
            else:
                break
        return r, c, path

    def spawn_coin(self):
        empty_cells = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if self.walls[r][c] == 0 and [r, c] != self.player_pos and [r, c] != self.enemy_pos:
                    empty_cells.append([r, c])
        if empty_cells:
            self.coin_pos = list(empty_cells[self.np_random.choice(len(empty_cells))])
        else:
            self.coin_pos = [-1, -1]

    def _slide_enemy(self, action):
        dy, dx = self.DIRECTIONS[action]
        r, c = self.enemy_pos
        caught = False
        while True:
            nr, nc = r + dy, c + dx
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and self.walls[nr][nc] == 0:
                r, c = nr, nc
                if [r, c] == self.player_pos:
                    caught = True
                    break
            else:
                break
        self.enemy_pos = [r, c]
        return caught

    def _slide_player(self, action):
        dy, dx = self.DIRECTIONS[action]
        r, c = self.player_pos
        caught = False
        while True:
            nr, nc = r + dy, c + dx
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and self.walls[nr][nc] == 0:
                r, c = nr, nc
                if [r, c] == self.enemy_pos:
                    caught = True
                    break
                if [r, c] == self.coin_pos:
                    self.coins_collected += 1
                    if self.coins_collected < 3:
                        self.spawn_coin()
                    else:
                        self.coin_pos = [-1, -1]
            else:
                break
        self.player_pos = [r, c]
        return caught

    def get_player_action(self):
        queue = deque([(self.player_pos[0], self.player_pos[1], [])])
        visited = set()
        visited.add((self.player_pos[0], self.player_pos[1]))

        while queue:
            r, c, path = queue.popleft()
            for a, (dy, dx) in enumerate(self.DIRECTIONS):
                er, ec, cell_path = self._get_valid_end_pos((r, c), dy, dx)
                got_coin = any(list(prc) == self.coin_pos for prc in cell_path)
                
                if got_coin:
                    if path:
                        return path[0]
                    return a
                
                if (er, ec) not in visited:
                    visited.add((er, ec))
                    queue.append((er, ec, path + [a]))
        
        return int(self.np_random.integers(0, 4))

    def step(self, action):
        caught = self._slide_enemy(action)
        if caught:
            return self._get_obs(), 10.0, True, False, {"msg": "敵がプレイヤーを捕まえた！(学習成功)"}

        p_action = self.get_player_action()
        caught = self._slide_player(p_action)
        
        if caught:
            return self._get_obs(), 10.0, True, False, {"msg": "プレイヤーが敵に衝突した！(学習成功)"}
            
        if self.coins_collected >= 3:
            return self._get_obs(), -5.0, True, False, {"msg": "プレイヤーがコインを3枚集めた！(学習失敗)"}
            
        return self._get_obs(), -0.05, False, False, {}
