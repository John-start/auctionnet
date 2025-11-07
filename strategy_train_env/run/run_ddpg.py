import os
import sys
import ast
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd

# 直接从模块导入类，与IQL的导入方式保持一致
from bidding_train_env.baseline.ddpg.replay_buffer import ReplayBuffer
from bidding_train_env.baseline.ddpg.ddpg import DDPG

# 导入数据处理函数，与IQL的导入路径保持一致
from bidding_train_env.common.utils import normalize_state, normalize_reward, save_normalize_dict

# --------------------------- 超参数配置（和IQL保持一致，便于对比）---------------------------
STATE_DIM = 16  # 16维状态特征（和IQL完全一致）
ACTION_DIM = 1  # 1维动作（投标系数α）
ACTION_BOUND = 50.0  # α的上限
BATCH_SIZE = 64  # 批次大小
REPLAY_BUFFER_CAPACITY = 100000  # 经验池容量
LR_ACTOR = 1e-4  # Actor学习率（比Critic小，避免动作更新过快）
LR_CRITIC = 1e-3  # Critic学习率
TAU = 0.001  # 软更新系数
GAMMA = 0.99  # 折扣因子
EPISODES = 10000  # 训练轮数（每轮对应一个投放记录log_id）
EXPLORATION_NOISE = 0.1  # 探索噪声（高斯噪声，鼓励模型尝试不同动作）

# --------------------------- 数据加载（复用IQL的训练数据）---------------------------
def safe_literal_eval(val):
    """安全地解析字符串列表，处理可能的NaN值和格式错误"""
    if pd.isna(val):
        return val
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        print(f"解析错误: {val}")
        return val

def load_data(data_path="./data/traffic/training_data_rlData_folder/training_data_all-rlData.csv"):
    """加载IQL生成的RL样本数据（state, action, reward, next_state, done）"""
    df = pd.read_csv(data_path)
    # 使用安全的解析方法处理state和next_state
    df["state"] = df["state"].apply(safe_literal_eval)
    df["next_state"] = df["next_state"].apply(safe_literal_eval)
    
    # 过滤掉无法解析的数据
    df = df[df["state"].notna() & df["next_state"].notna()]
    
    # 转换为numpy数组
    df["state"] = df["state"].apply(lambda x: np.array(x, dtype=np.float32))
    df["next_state"] = df["next_state"].apply(lambda x: np.array(x, dtype=np.float32))
    
    # 归一化状态和奖励（使用与IQL相同的归一化索引）
    normalize_dic = normalize_state(df, STATE_DIM, normalize_indices=[13, 14, 15])
    df["reward"] = normalize_reward(df, "reward_continuous")  # 使用与IQL相同的奖励归一化方式
    save_normalize_dict(normalize_dic, "saved_model/DDPGtest")  # 保存归一化字典
    return df, normalize_dic

# --------------------------- 训练循环（核心流程）---------------------------
def run_ddpg():
    # 1. 加载数据
    df, normalize_dic = load_data()
    
    # 2. 初始化模型和经验池
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ddpg = DDPG(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        action_bound=ACTION_BOUND,
        lr_actor=LR_ACTOR,
        lr_critic=LR_CRITIC,
        tau=TAU,
        gamma=GAMMA
    ).to(device)
    replay_buffer = ReplayBuffer(capacity=REPLAY_BUFFER_CAPACITY)
    
    # 3. 将所有数据添加到经验池（与IQL处理方式一致）
    for index, row in df.iterrows():
        state = row["state"].reshape(1, -1)
        action = np.array([row["action"]])  # 假设数据中已有action列
        reward = row["reward"]
        next_state = row["next_state"].reshape(1, -1)
        done = row.get("done", False)  # 如果没有done列，默认为False
        replay_buffer.push(state, action, reward, next_state, done)
    
    print(f"经验池初始化完成，包含{len(replay_buffer)}条数据")
    
    # 4. 开始训练模型（与IQL的训练逻辑保持一致）
    for episode in range(EPISODES):
        if len(replay_buffer) < BATCH_SIZE:
            continue  # 等待经验池中有足够数据
        
        total_reward = 0.0
        # 每轮训练多个批次
        for _ in range(100):  # 每轮训练100个批次
            # 直接将经验池和批次大小传递给update方法
            # 采样和更新在update方法内部完成
            ddpg.update(replay_buffer, BATCH_SIZE)
            
            # 为了跟踪奖励，单独采样一批来计算平均奖励
            _, _, rewards, _, _ = replay_buffer.sample(BATCH_SIZE)
            # 使用PyTorch张量的mean方法并转换为Python浮点数
            total_reward += rewards.mean().item()
        
        # 打印训练进度
        if episode % 10 == 0:
            print(f"Episode {episode}, Average Reward: {total_reward/100:.4f}")
    
    # 5. 训练完成后保存模型（与IQL保持一致）
    os.makedirs("saved_model/DDPGtest", exist_ok=True)
    torch.save(ddpg.actor.state_dict(), "saved_model/DDPGtest/actor.pth")
    torch.save(ddpg.critic.state_dict(), "saved_model/DDPGtest/critic.pth")
    print("DDPG模型训练完成并保存")

if __name__ == "__main__":
    run_ddpg()