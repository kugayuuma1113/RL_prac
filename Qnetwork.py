import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque

# --- 1. QNetwork（脳）の定義 ---
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(QNetwork, self).__init__()
        # 4つの入力（状態）を受け取り、128個の隠れ層を通って、2つの出力（行動）を出す
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_size)

    def forward(self, x):
        # 活性化関数 ReLU を使って情報を伝達
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# --- 2. ReplayBuffer（記憶）の定義 ---
class ReplayBuffer:
    def __init__(self, buffer_size, batch_size):
        self.memory = deque(maxlen=buffer_size) # 古い記憶から捨てるキュー
        self.batch_size = batch_size

    def add(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self):
        # 記憶の中からランダムにバッチサイズ分だけ取り出す
        experiences = random.sample(self.memory, k=self.batch_size)
        
        # PyTorchで扱えるように「テンソル」という形式に変換
        states = torch.from_numpy(np.vstack([e[0] for e in experiences])).float()
        actions = torch.from_numpy(np.vstack([e[1] for e in experiences])).long()
        rewards = torch.from_numpy(np.vstack([e[2] for e in experiences])).float()
        next_states = torch.from_numpy(np.vstack([e[3] for e in experiences])).float()
        dones = torch.from_numpy(np.vstack([e[4] for e in experiences]).astype(np.uint8)).float()
        
        return (states, actions, rewards, next_states, dones)

# --- 3. DQN Agent（司令塔）の定義 ---
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        
        # 2つの脳（メインとターゲット）を用意
        self.q_net = QNetwork(state_size, action_size)
        self.target_net = QNetwork(state_size, action_size)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=1e-4) # 学習を司るツール
        
        self.memory = ReplayBuffer(buffer_size=10000, batch_size=64)
        self.epsilon = 1.0 # 冒険率

    def step(self, state, action, reward, next_state, done):
        # 経験を記憶に追加し、一定量溜まったら学習を開始する
        self.memory.add(state, action, reward, next_state, done)
        if len(self.memory.memory) > 64:
            self.learn()

    def act(self, state):
        # ε-greedy法で行動を選択
        if random.random() > self.epsilon:
            state = torch.from_numpy(state).float().unsqueeze(0)
            self.q_net.eval()
            with torch.no_grad():
                action_values = self.q_net(state)
            self.q_net.train()
            return np.argmax(action_values.cpu().data.numpy()) # 一番いい行動
        else:
            return random.choice(np.arange(self.action_size)) # 冒険

    def learn(self):
        # 1. 記憶からランダムに経験を取り出す
        states, actions, rewards, next_states, dones = self.memory.sample()

        # 2. 今の脳での予測値を計算（gatherで実際に取った行動のQ値だけ抽出）
        q_expected = self.q_net(states).gather(1, actions)

        # 3. ターゲット脳を使って「理想の点数（ゴール）」を計算
        q_targets_next = self.target_net(next_states).detach().max(1)[0].unsqueeze(1)
        q_targets = rewards + (0.99 * q_targets_next * (1 - dones))

        # 4. 予測とゴールの誤差を計算して、脳を更新する
        loss = F.mse_loss(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 5. ターゲットネットワークをゆっくり更新（同期）
        for target_param, local_param in zip(self.target_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(0.01 * local_param.data + (1.0 - 0.01) * target_param.data)

# --- 4. メインループ ---
env = gym.make("CartPole-v1")
agent = DQNAgent(state_size=4, action_size=2)

for episode in range(200):
    state, _ = env.reset()
    score = 0
    for t in range(200):
        action = agent.act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        agent.step(state, action, reward, next_state, done)
        state = next_state
        score += reward
        if done: break
    
    agent.epsilon = max(0.01, agent.epsilon * 0.999) # 徐々に冒険を減らす
    if episode % 10 == 0:
        print(f"Episode {episode}, Score: {score}")

env.close()