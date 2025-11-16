import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ----------------------------
# 1. 配置与数据预处理
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 超参数
gamma = 0.99  # 折扣因子
lambda_gae = 0.95  # GAE参数
clip_epsilon = 0.2  # PPO剪辑参数
lr_actor = 3e-4
lr_critic = 1e-3
epochs = 100
batch_size = 64

# 加载数据
data = pd.read_csv("data.csv")
# 划分训练集和测试集
train_data, test_data = train_test_split(data, test_size=0.2, shuffle=False)  # 时间序列不打乱

# 特征标准化
def preprocess(data):
    # 用户偏好特征（构建偏好矩阵P的列）
    user_features = ['risk_preference', 'liquidity_preference', 'return_preference', 'term_preference']
    # 市场因子
    market_features = ['market_index', 'volatility', 'interest_rate', 'commodity_price']
    # 产品因子
    product_features = ['risk_level', 'liquidity_score', 'historical_return', 'issuer_credit']
    # 标签与奖励相关
    label_features = ['future_return', 'actual_trend', 'max_drawdown', 'variance']
    
    # 标准化
    scaler_user = StandardScaler()
    scaler_market = StandardScaler()
    scaler_product = StandardScaler()
    
    data[user_features] = scaler_user.fit_transform(data[user_features])
    data[market_features] = scaler_market.fit_transform(data[market_features])
    data[product_features] = scaler_product.fit_transform(data[product_features])
    
    return data, user_features, market_features, product_features, label_features

train_data, user_feats, market_feats, product_feats, label_feats = preprocess(train_data)
test_data, _, _, _, _ = preprocess(test_data)  # 用训练集的scaler标准化测试集


# ----------------------------
# 2. 状态构建（用户偏好+市场+产品）
# ----------------------------
class StateBuilder:
    def __init__(self, user_feats, market_feats, product_feats):
        self.user_feats = user_feats
        self.market_feats = market_feats
        self.product_feats = product_feats
        # 用户偏好矩阵P的维度 (m=用户数, n=偏好特征数)，此处简化为每个样本对应1个用户的偏好向量
        self.m = 1  # 单用户
        self.n = len(user_feats)  # 偏好特征数
        self.d_p = self.m * self.n  # p_vec维度
        self.d_m = len(market_feats)  # 市场因子维度
        self.d_f = len(product_feats)  # 产品因子维度
        self.d_s = self.d_p + self.d_m + self.d_f  # 状态总维度

    def build_state(self, row):
        # 构建用户偏好矩阵P (m×n)，此处简化为1×n的行向量
        P = row[self.user_feats].values.reshape(self.m, self.n)
        # 向量化 p_vec = vec(P)
        p_vec = P.flatten()  # 维度d_p = m*n
        # 市场因子 f_market(t)
        f_market = row[self.market_feats].values  # 维度d_m
        # 产品因子 f_product
        f_product = row[self.product_feats].values  # 维度d_f
        # 融合状态 s_t = [p_vec; f_market; f_product]
        s_t = np.concatenate([p_vec, f_market, f_product])
        return s_t.astype(np.float32)


# ----------------------------
# 3. PPO模型（Actor-Critic）
# ----------------------------
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)  # 动作概率分布
        )

    def forward(self, state):
        return self.net(state)  # 输出动作概率


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)  # 输出状态价值
        )

    def forward(self, state):
        return self.net(state)  # 输出V(s)


class PPO:
    def __init__(self, state_dim, action_dim):
        self.actor = Actor(state_dim, action_dim).to(device)
        self.critic = Critic(state_dim).to(device)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.action_dim = action_dim

    def select_action(self, state):
        state = torch.tensor(state, dtype=torch.float32).to(device).unsqueeze(0)
        with torch.no_grad():
            probs = self.actor(state)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item(), self.critic(state).item()

    def update(self, states, actions, old_log_probs, rewards, values, dones):
        # 计算GAE优势函数
        returns = []
        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t+1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lambda_gae * (1 - dones[t]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])

        # 转换为tensor
        states = torch.tensor(states, dtype=torch.float32).to(device)
        actions = torch.tensor(actions, dtype=torch.long).to(device)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32).to(device)
        returns = torch.tensor(returns, dtype=torch.float32).to(device)
        advantages = torch.tensor(advantages, dtype=torch.float32).to(device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)  # 标准化优势

        # 多轮更新
        for _ in range(10):
            # 重新计算策略和价值
            probs = self.actor(states)
            dist = Categorical(probs)
            new_log_probs = dist.log_prob(actions)
            values = self.critic(states).squeeze()

            # PPO剪辑损失
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            # 价值损失
            critic_loss = nn.MSELoss()(values, returns)

            # 优化
            self.actor_optim.zero_grad()
            actor_loss.backward(retain_graph=True)
            self.actor_optim.step()

            self.critic_optim.zero_grad()
            critic_loss.backward()
            self.critic_optim.step()


# ----------------------------
# 4. 奖励函数
# ----------------------------
class RewardFunction:
    def __init__(self, type="recommendation"):
        self.type = type  # "trend" 或 "recommendation"
        # 超参数
        self.alpha = 1.0  # 趋势预测正确奖励权重
        self.beta = 0.5   # 最大回撤惩罚权重
        self.lambda_ = 0.3  # 波动率惩罚权重

    def compute(self, row, action):
        if self.type == "trend":
            # 趋势预测型奖励：正确预测+惩罚回撤
            y_pred = action  # 动作0:下跌, 1:上涨
            y_actual = row["actual_trend"]  # 实际趋势（0/1）
            correct = 1 if y_pred == y_actual else 0
            drawdown = row["max_drawdown"]
            return self.alpha * correct - self.beta * drawdown
        else:
            # 推荐收益型奖励：收益-波动率惩罚
            portfolio_return = row["future_return"]
            variance = row["variance"]
            return portfolio_return - self.lambda_ * variance


# ----------------------------
# 5. 训练与测试
# ----------------------------
def train(ppo, state_builder, reward_fn, data):
    state_dim = state_builder.d_s
    action_dim = 2  # 动作空间：0=不推荐/卖出, 1=推荐/买入（或趋势下跌/上涨）
    total_rewards = []

    for epoch in range(epochs):
        states, actions, old_log_probs, rewards, values, dones = [], [], [], [], [], []
        epoch_reward = 0

        # 按批次采样
        for i in tqdm(range(0, len(data), batch_size), desc=f"Epoch {epoch+1}"):
            batch = data.iloc[i:i+batch_size]
            for _, row in batch.iterrows():
                # 构建状态
                s_t = state_builder.build_state(row)
                # 选择动作
                action, log_prob, value = ppo.select_action(s_t)
                # 计算奖励
                reward = reward_fn.compute(row, action)
                # 记录
                states.append(s_t)
                actions.append(action)
                old_log_probs.append(log_prob)
                rewards.append(reward)
                values.append(value)
                dones.append(0)  # 简化：无终止状态
                epoch_reward += reward

            # PPO更新
            values.append(0)  # 最后一个状态的价值设为0
            ppo.update(states, actions, old_log_probs, rewards, values, dones)
            # 重置缓存
            states, actions, old_log_probs, rewards, values, dones = [], [], [], [], [], []

        total_rewards.append(epoch_reward / len(data))
        print(f"Epoch {epoch+1}, Avg Reward: {total_rewards[-1]:.4f}")

    return total_rewards


def test(ppo, state_builder, reward_fn, data):
    ppo.actor.eval()
    ppo.critic.eval()
    total_reward = 0
    correct = 0  # 仅用于趋势预测型
    with torch.no_grad():
        for _, row in data.iterrows():
            s_t = state_builder.build_state(row)
            action, _, _ = ppo.select_action(s_t)
            reward = reward_fn.compute(row, action)
            total_reward += reward
            # 统计趋势预测准确率
            if reward_fn.type == "trend" and action == row["actual_trend"]:
                correct += 1
    avg_reward = total_reward / len(data)
    if reward_fn.type == "trend":
        acc = correct / len(data)
        print(f"Test Avg Reward: {avg_reward:.4f}, Trend Accuracy: {acc:.4f}")
    else:
        print(f"Test Avg Reward: {avg_reward:.4f}")
    return avg_reward


# ----------------------------
# 主函数
# ----------------------------
if __name__ == "__main__":
    # 初始化状态构建器
    state_builder = StateBuilder(user_feats, market_feats, product_feats)
    # 初始化奖励函数（可选"trend"或"recommendation"）
    reward_fn = RewardFunction(type="recommendation")
    # 初始化PPO
    ppo = PPO(state_dim=state_builder.d_s, action_dim=2)
    # 训练
    print("开始训练...")
    train_rewards = train(ppo, state_builder, reward_fn, train_data)
    # 测试
    print("\n开始测试...")
    test_reward = test(ppo, state_builder, reward_fn, test_data)