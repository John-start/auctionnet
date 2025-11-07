import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------- Actor网络（生成连续动作α）---------------------------
class Actor(nn.Module):
    def __init__(self, state_dim=16, action_dim=1, action_bound=50.0):
        super().__init__()
        self.state_dim = state_dim  # 输入：16维状态特征（和IQL完全一致）
        self.action_dim = action_dim  # 输出：1维动作（投标系数α）
        self.action_bound = action_bound  # α的上限（业务经验值，可调整）
        
        # 网络结构：和IQL的Actor类似，用全连接层，适配连续动作输出
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, action_dim),
            nn.Sigmoid()  # Sigmoid将输出限制在[0,1]，再缩放至[0, action_bound]
        )

    def forward(self, state):
        """输入状态，输出连续动作α"""
        alpha = self.net(state) * self.action_bound  # α ∈ [0, 5.0]
        return alpha

# --------------------------- Critic网络（评价动作α的好坏）---------------------------
class Critic(nn.Module):
    def __init__(self, state_dim=16, action_dim=1):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 状态特征分支：单独处理16维状态（和IQL的Q网络多分支思路一致）
        self.state_branch = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(inplace=True)
        )
        
        # 拼接状态+动作，计算Q值
        self.concat_branch = nn.Sequential(
            nn.Linear(64 + action_dim, 128),  # 64（状态特征）+1（动作α）=65维
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)  # 输出Q值（s,a对应的累积奖励）
        )

    def forward(self, state, action):
        """输入状态+动作，输出Q值"""
        # 确保state是二维张量（批量维度在前）
        if state.dim() == 1:
            state = state.unsqueeze(0)  # [state_dim] -> [1, state_dim]
        elif state.dim() > 2:
            state = state.view(state.size(0), -1)  # 展平多余的维度
        
        # 处理action的维度问题
        # 确保action至少是二维张量
        while action.dim() < 2:
            action = action.unsqueeze(-1)
        
        # 如果action的批量维度太多，展平它
        if action.dim() > 2:
            action = action.view(action.size(0), -1)
        
        # 确保action只有1个特征维度
        if action.size(1) > 1:
            action = action.mean(dim=1, keepdim=True)
        
        # 计算状态特征
        state_feat = self.state_branch(state)
        
        # 确保action的批量维度与state_feat完全匹配
        if action.size(0) != state_feat.size(0):
            # 如果action只有单个样本，扩展到state_feat的批量大小
            if action.size(0) == 1:
                action = action.repeat(state_feat.size(0), 1)
            else:
                # 否则，截断或填充到相同大小
                action = action[:state_feat.size(0), :]
                # 如果action不够长，用最后一个样本填充
                if action.size(0) < state_feat.size(0):
                    last_action = action[-1:]
                    padding = last_action.repeat(state_feat.size(0) - action.size(0), 1)
                    action = torch.cat([action, padding], dim=0)
        
        # 确保action只有1个特征维度（再次检查）
        if action.size(1) != 1:
            action = action.mean(dim=1, keepdim=True)
        
        # 现在应该可以安全地拼接了
        concat_feat = torch.cat([state_feat, action], dim=1)
        q_value = self.concat_branch(concat_feat)
        return q_value

# --------------------------- DDPG整体模型（整合Actor/Critic/目标网络）---------------------------
class DDPG(nn.Module):
    def __init__(self, state_dim=16, action_dim=1, action_bound=50, lr_actor=1e-4, lr_critic=1e-3, tau=0.001, gamma=0.99):
        super().__init__()
        # 1. 初始化当前网络（ Actor + Critic ）
        self.actor = Actor(state_dim, action_dim, action_bound)
        self.critic = Critic(state_dim, action_dim)
        
        # 2. 初始化目标网络（ Actor + Critic ）：复制当前网络参数
        self.target_actor = Actor(state_dim, action_dim, action_bound)
        self.target_critic = Critic(state_dim, action_dim)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        
        # 3. 优化器（Actor和Critic分开优化，学习率不同）
        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # 4. 超参数（和IQL的超参数逻辑一致，便于对比调优）
        self.tau = tau  # 软更新系数（小值，保证目标网络稳定）
        self.gamma = gamma  # 折扣因子（权衡即时奖励和未来奖励）
        self.action_bound = action_bound

    def soft_update(self, target_net, current_net):
        """软更新目标网络：target = τ*current + (1-τ)*target（DDPG核心稳定机制）"""
        for target_param, current_param in zip(target_net.parameters(), current_net.parameters()):
            target_param.data.copy_(
                self.tau * current_param.data + (1 - self.tau) * target_param.data
            )

    def update(self, replay_buffer, batch_size=64):
        """从经验池采样，更新网络（核心训练逻辑）"""
        # 1. 采样批次经验
        s, a, r, s_, done = replay_buffer.sample(batch_size)
        
        # 2. 将numpy数组转换为PyTorch张量
        device = next(self.actor.parameters()).device  # 获取模型所在设备
        
        # 使用clone().detach()避免警告
        if isinstance(s, torch.Tensor):
            s = s.clone().detach().to(device)
        else:
            s = torch.tensor(s, dtype=torch.float32, device=device)
            
        if isinstance(a, torch.Tensor):
            a = a.clone().detach().to(device)
        else:
            a = torch.tensor(a, dtype=torch.float32, device=device)
            
        if isinstance(r, torch.Tensor):
            r = r.clone().detach().to(device)
        else:
            r = torch.tensor(r, dtype=torch.float32, device=device)
            
        if isinstance(s_, torch.Tensor):
            s_ = s_.clone().detach().to(device)
        else:
            s_ = torch.tensor(s_, dtype=torch.float32, device=device)
            
        if isinstance(done, torch.Tensor):
            done = done.clone().detach().to(device)
        else:
            done = torch.tensor(done, dtype=torch.float32, device=device)
        
        # 确保张量维度正确（添加批量维度并检查形状）
        if s.dim() == 1:
            s = s.unsqueeze(0)
        if a.dim() == 1:
            a = a.unsqueeze(-1)  # 确保动作维度正确
        if r.dim() == 1:
            r = r.unsqueeze(-1)
        if s_.dim() == 1:
            s_ = s_.unsqueeze(0)
        if done.dim() == 1:
            done = done.unsqueeze(-1)
        
        # 确保批次维度一致
        assert s.size(0) == a.size(0), f"批次大小不匹配: {s.size(0)} vs {a.size(0)}"
        
        # --------------------------- 第一步：更新Critic网络 ---------------------------
        # 计算目标Q值（用目标网络，避免当前网络更新过快）
        with torch.no_grad():  # 目标网络不计算梯度
            a_target = self.target_actor(s_)  # 目标Actor生成s'的最优动作
            q_target = self.target_critic(s_, a_target)  # 目标Critic评价这个动作
            # 目标Q值公式：r + γ*q_target（done时没有未来奖励，q_target=0）
            target_q = r + self.gamma * q_target * (1 - done)
        
        # 当前Critic预测Q值
        current_q = self.critic(s, a)
        
        # 计算Critic损失（MSE：预测Q值 vs 目标Q值）
        critic_loss = F.mse_loss(current_q, target_q)
        
        # 反向传播更新Critic
        self.optimizer_critic.zero_grad()
        critic_loss.backward()
        self.optimizer_critic.step()
        
        # --------------------------- 第二步：更新Actor网络 ---------------------------
        # Actor的目标是最大化Critic对其生成动作的评价（Q值越高越好）
        a_pred = self.actor(s)  # 当前Actor生成动作
        actor_loss = -self.critic(s, a_pred).mean()  # 负号：最大化→最小化负Q值
        
        # 反向传播更新Actor
        self.optimizer_actor.zero_grad()
        actor_loss.backward()
        self.optimizer_actor.step()
        
        # --------------------------- 第三步：软更新目标网络 ---------------------------
        self.soft_update(self.target_actor, self.actor)
        self.soft_update(self.target_critic, self.critic)
        
        # 返回损失，便于监控训练
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item()
        }