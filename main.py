import gymnasium as gym
import numpy as np
import time

# --- 1. 設定（ハイパーパラメータ） ---
ENV_NAME = "CartPole-v1"
NUM_DIZITIZED = 6  # 各状態を6分割して「箱」に入れる
GAMMA = 0.99       # 割引率（将来の報酬をどれくらい大事にするか）
ETA = 0.5          # 学習率（一度の失敗からどれくらい学ぶか）
MAX_STEPS = 200    # 1ゲームの最大歩数
NUM_EPISODES = 1000 # 学習させる回数

class Agent:
    def __init__(self, num_states, num_actions):
        self.num_actions = num_actions
        # カンペ（Qテーブル）を0で初期化。形状は (6, 6, 6, 6, 2)
        self.q_table = np.random.uniform(low=-1, high=1, size=(NUM_DIZITIZED**num_states, num_actions))

    # 状態（連続値）を「箱の番号（0〜5）」に変換する魔法
    def bins(self, clip_min, clip_max, num):
        return np.linspace(clip_min, clip_max, num + 1)[1:-1]

    def digitize_state(self, observation):
        # 各数値を「どの箱に入るか」に変換
        cart_pos, cart_v, pole_angle, pole_v = observation
        digitized = [
            np.digitize(cart_pos, bins=self.bins(-2.4, 2.4, NUM_DIZITIZED)),
            np.digitize(cart_v, bins=self.bins(-3.0, 3.0, NUM_DIZITIZED)),
            np.digitize(pole_angle, bins=self.bins(-0.5, 0.5, NUM_DIZITIZED)),
            np.digitize(pole_v, bins=self.bins(-2.0, 2.0, NUM_DIZITIZED))
        ]
        # 4つの数字を1つのインデックス（0〜1295）にまとめる
        return sum([d * (NUM_DIZITIZED**i) for i, d in enumerate(digitized)])

    # 行動を決める（ε-greedy法）
    def get_action(self, state, episode):
        epsilon = 0.5 * (1 / (episode + 1)) # 徐々に冒険を減らす
        if epsilon <= np.random.uniform(0, 1):
            return np.argmax(self.q_table[state]) # カンペで一番いいやつ
        else:
            return np.random.choice([0, 1]) # 冒険（ランダム）

    # カンペを更新する
    def update_q_table(self, state, action, reward, next_state):
        # Q学習の公式
        next_max_q = np.max(self.q_table[next_state])
        self.q_table[state, action] = self.q_table[state, action] + ETA * (reward + GAMMA * next_max_q - self.q_table[state, action])

# --- 2. 実行 ---
env = gym.make(ENV_NAME, render_mode="human") # 動きを見たい場合は human に
agent = Agent(4, 2) # 4つの状態、2つの行動

for episode in range(NUM_EPISODES):
    observation, info = env.reset()
    state = agent.digitize_state(observation)
    
    for step in range(MAX_STEPS):
        action = agent.get_action(state, episode) # 行動を選択
        observation, reward, terminated, truncated, info = env.step(action)
        
        # 失敗したら大きな罰（報酬を-200に）
        if terminated:
            reward = -200
        
        next_state = agent.digitize_state(observation)
        agent.update_q_table(state, action, reward, next_state) # 学習！
        
        state = next_state
        if terminated or truncated:
            if episode % 10 == 0:
                print(f"エピソード {episode}: {step}歩持ちこたえた！")
            break

env.close()