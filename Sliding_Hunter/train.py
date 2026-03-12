import os
from stable_baselines3 import PPO
from environment import SlidingHunterEnv
from stable_baselines3.common.callbacks import BaseCallback

class LoggingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_count = 0
        
    def _on_step(self):
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is not None and infos is not None:
            for d, info in zip(dones, infos):
                if d:
                    self.episode_count += 1
                    if self.episode_count % 100 == 0:
                        msg = info.get("msg", "エピソード終了")
                        print(f"[学習ログ] {self.episode_count}回目終了: {msg}")
        return True

def train_phase1():
    print("=== Phase 1: 広場特訓 (Level 1) の学習を開始します ===")
    env = SlidingHunterEnv(level=1)
    model = PPO("MlpPolicy", env, verbose=0, n_steps=1024, batch_size=128)
    print("学習中...(しばらくお待ちください)")
    model.learn(total_timesteps=50000, callback=LoggingCallback())
    
    os.makedirs("models", exist_ok=True)
    model.save("models/enemy_easy")
    print("Phase 1 完了！ models/enemy_easy.zip を保存しました。\n")

def train_phase2():
    print("=== Phase 2: 迷路特訓 (Level 2) の学習を開始します ===")
    env = SlidingHunterEnv(level=2)
    print("models/enemy_easy.zip を読み込んでいます...")
    try:
        model = PPO.load("models/enemy_easy", env=env)
    except Exception as e:
        print(f"モデルの読み込みに失敗しました: {e}")
        return
    
    print("追加学習中...(しばらくお待ちください)")
    model.learn(total_timesteps=80000, callback=LoggingCallback())
    model.save("models/enemy_hard")
    print("Phase 2 完了！ models/enemy_hard.zip を保存しました。\n")

if __name__ == "__main__":
    train_phase1()
    train_phase2()
    print("全ての学習ステップが完了しました。")
