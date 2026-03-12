import pygame
import sys
import os
import time
from stable_baselines3 import PPO
from environment import SlidingHunterEnv

def play_game():
    pygame.init()
    CELL_SIZE = 60
    GRID_SIZE = 10
    WIDTH = CELL_SIZE * GRID_SIZE
    HEIGHT = CELL_SIZE * GRID_SIZE + 60

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Sliding_Hunter")
    clock = pygame.time.Clock()

    BG_COLOR = (30, 30, 30)
    WALL_COLOR = (100, 100, 100)
    PLAYER_COLOR = (50, 200, 50)
    ENEMY_COLOR = (200, 50, 50)
    COIN_COLOR = (255, 215, 0)
    TEXT_COLOR = (255, 255, 255)

    try:
        font = pygame.font.SysFont("notosanscjk", 24)
        large_font = pygame.font.SysFont("notosanscjk", 48)
    except:
        default_font = pygame.font.get_default_font()
        font = pygame.font.Font(default_font, 24)
        large_font = pygame.font.Font(default_font, 48)

    level = 1
    
    while GameLoopForLevel(level, screen, font, large_font, clock, CELL_SIZE, GRID_SIZE, WIDTH, HEIGHT, BG_COLOR, WALL_COLOR, PLAYER_COLOR, ENEMY_COLOR, COIN_COLOR, TEXT_COLOR):
        level += 1
        if level > 2:
            print("【ゲームクリア】全ステージをクリアしました！おめでとうございます！")
            break

    pygame.quit()
    sys.exit()

def GameLoopForLevel(level, screen, font, large_font, clock, CELL_SIZE, GRID_SIZE, WIDTH, HEIGHT, BG_COLOR, WALL_COLOR, PLAYER_COLOR, ENEMY_COLOR, COIN_COLOR, TEXT_COLOR):
    if level == 1:
        print("\n=== ステージ1: 広場特訓 (Level 1) 開始 ===")
        model_path = "models/enemy_easy"
    else:
        print("\n=== ステージ2: 迷路特訓 (Level 2) 開始 ===")
        model_path = "models/enemy_hard"
        
    if not os.path.exists(model_path + ".zip"):
         print(f"エラー: モデル {model_path}.zip が見つかりません。先に train.py を実行してください。")
         return False

    env = SlidingHunterEnv(level=level)
    obs, _ = env.reset()
    model = PPO.load(model_path)

    DIRECTIONS = {
        pygame.K_UP: 0,
        pygame.K_DOWN: 1,
        pygame.K_LEFT: 2,
        pygame.K_RIGHT: 3
    }
    
    px, py = env.player_pos[1] * CELL_SIZE, env.player_pos[0] * CELL_SIZE
    ex, ey = env.enemy_pos[1] * CELL_SIZE, env.enemy_pos[0] * CELL_SIZE
    
    state = "PLAYER_IDLE"
    player_caught = False
    enemy_caught = False
    
    print(f"操作方法: 矢印キーでプレイヤー（緑）を操作。コイン（黄）を3枚集めてください。敵（赤）から逃げて！")

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
                
            if state == "PLAYER_IDLE" and event.type == pygame.KEYDOWN:
                if event.key in DIRECTIONS:
                    action = DIRECTIONS[event.key]
                    player_caught = env._slide_player(action)
                    state = "PLAYER_SLIDE"

        speed = 15
        p_animating = False
        e_animating = False

        if state in ("PLAYER_SLIDE", "ENEMY_SLIDE"):
            tx = env.player_pos[1] * CELL_SIZE
            ty = env.player_pos[0] * CELL_SIZE
            if px < tx: px = min(tx, px + speed)
            elif px > tx: px = max(tx, px - speed)
            if py < ty: py = min(ty, py + speed)
            elif py > ty: py = max(ty, py - speed)
            p_animating = (px != tx or py != ty)

            tex = env.enemy_pos[1] * CELL_SIZE
            tey = env.enemy_pos[0] * CELL_SIZE
            if ex < tex: ex = min(tex, ex + speed)
            elif ex > tex: ex = max(tex, ex - speed)
            if ey < tey: ey = min(tey, ey + speed)
            elif ey > tey: ey = max(tey, ey - speed)
            e_animating = (ex != tex or ey != tey)

        if state == "PLAYER_SLIDE" and not p_animating:
            if player_caught:
                state = "GAME_OVER"
                print("【ゲームオーバー】敵に衝突しました...")
            elif env.coins_collected >= 3:
                state = "STAGE_CLEAR"
                print(f"【ステージクリア】ステージ {level} をクリアしました！")
            else:
                state = "ENEMY_ACTION"

        elif state == "ENEMY_ACTION":
            obs = env._get_obs()
            action, _ = model.predict(obs, deterministic=True)
            enemy_caught = env._slide_enemy(int(action))
            state = "ENEMY_SLIDE"

        elif state == "ENEMY_SLIDE" and not e_animating:
            if enemy_caught:
                state = "GAME_OVER"
                print("【ゲームオーバー】敵に捕まりました...")
            else:
                state = "PLAYER_IDLE"

        screen.fill(BG_COLOR)
        
        for i in range(GRID_SIZE + 1):
            pygame.draw.line(screen, (50, 50, 50), (i*CELL_SIZE, 0), (i*CELL_SIZE, HEIGHT-60))
            pygame.draw.line(screen, (50, 50, 50), (0, i*CELL_SIZE), (WIDTH, i*CELL_SIZE))

        for r in range(env.grid_size):
            for c in range(env.grid_size):
                if env.walls[r][c] == 1:
                    pygame.draw.rect(screen, WALL_COLOR, (c*CELL_SIZE, r*CELL_SIZE, CELL_SIZE, CELL_SIZE))

        if env.coin_pos != [-1, -1]:
            cx, cy = env.coin_pos[1] * CELL_SIZE, env.coin_pos[0] * CELL_SIZE
            pygame.draw.circle(screen, COIN_COLOR, (cx + CELL_SIZE//2, cy + CELL_SIZE//2), CELL_SIZE//3)

        pygame.draw.rect(screen, PLAYER_COLOR, (px, py, CELL_SIZE, CELL_SIZE))
        pygame.draw.rect(screen, ENEMY_COLOR, (ex, ey, CELL_SIZE, CELL_SIZE))

        pygame.draw.rect(screen, (20, 20, 20), (0, HEIGHT-60, WIDTH, 60))
        try:
            # simple text render handling missing unicode
            img = font.render(f"Coins: {env.coins_collected} / 3 | Level: {level}", True, TEXT_COLOR)
            screen.blit(img, (20, HEIGHT - 45))
        except:
            pass

        if state == "GAME_OVER":
            try:
                msg = large_font.render("GAME OVER", True, (255, 0, 0))
                screen.blit(msg, (WIDTH//2 - msg.get_width()//2, HEIGHT//2 - msg.get_height()//2 - 30))
            except:
                pass
            pygame.display.flip()
            time.sleep(2)
            return False
            
        elif state == "STAGE_CLEAR":
            try:
                msg = large_font.render("STAGE CLEAR!", True, (0, 255, 0))
                screen.blit(msg, (WIDTH//2 - msg.get_width()//2, HEIGHT//2 - msg.get_height()//2 - 30))
            except:
                pass
            pygame.display.flip()
            time.sleep(2)
            return True

        pygame.display.flip()
        clock.tick(60)

if __name__ == "__main__":
    play_game()
