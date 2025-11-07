import numpy as np
import torch
import pickle
from bidding_train_env.strategy.base_bidding_strategy import BaseBiddingStrategy
import os


class DDPGBiddingStrategy(BaseBiddingStrategy):
    """
    DDPG Strategy
    """

    def __init__(self, budget=100, name="DDPG-PlayerStrategy", cpa=2, category=1):
        super().__init__(budget, name, cpa, category)

        # 模型路径 - 指向DDPG训练保存的模型
        project_root = "d:\AuctionNet-main"
        actor_model_path = os.path.join(project_root, "saved_model", "DDPGtest", "actor.pth")
        dict_path = os.path.join(project_root, "saved_model", "IQLtest", "normalize_dict.pkl")  # 复用IQL的归一化字典
        
        # 初始化DDPG的Actor网络结构（根据训练时的结构）
        self.actor = self._build_actor_network()
        self.actor.load_state_dict(torch.load(actor_model_path, map_location=torch.device('cpu')))
        self.actor.eval()  # 设置为评估模式
        
        # 加载归一化字典
        with open(dict_path, 'rb') as file:
            self.normalize_dict = pickle.load(file)
    
    def _build_actor_network(self):
        """构建DDPG Actor网络结构，与训练时保持一致"""
        # 根据错误信息，训练时使用的是nn.Sequential结构
        class Actor(torch.nn.Module):
            def __init__(self):
                super(Actor, self).__init__()
                # 使用nn.Sequential匹配训练时的网络结构
                self.net = torch.nn.Sequential(
                    torch.nn.Linear(16, 128),
                    torch.nn.ReLU(),
                    torch.nn.Linear(128, 64),
                    torch.nn.ReLU(),
                    torch.nn.Linear(64, 1),
                    torch.nn.Sigmoid()
                )
            
            def forward(self, state):
                # 确保输入有批量维度
                if len(state.shape) == 1:
                    state = state.unsqueeze(0)
                
                return self.net(state)
        
        return Actor()

    def reset(self):
        self.remaining_budget = self.budget

    def bidding(self, timeStepIndex, pValues, pValueSigmas, historyPValueInfo, historyBid,
                historyAuctionResult, historyImpressionResult, historyLeastWinningCost):
        """
        Bids for all the opportunities in a delivery period

        parameters:
         @timeStepIndex: the index of the current decision time step.
         @pValues: the conversion action probability.
         @pValueSigmas: the prediction probability uncertainty.
         @historyPValueInfo: the history predicted value and uncertainty for each opportunity.
         @historyBid: the advertiser's history bids for each opportunity.
         @historyAuctionResult: the history auction results for each opportunity.
         @historyImpressionResult: the history impression result for each opportunity.
         @historyLeastWinningCosts: the history least wining costs for each opportunity.

        return:
            Return the bids for all the opportunities in the delivery period.
        """
        time_left = (48 - timeStepIndex) / 48
        budget_left = self.remaining_budget / self.budget if self.budget > 0 else 0
        history_xi = [result[:, 0] for result in historyAuctionResult]
        history_pValue = [result[:, 0] for result in historyPValueInfo]
        history_conversion = [result[:, 1] for result in historyImpressionResult]

        historical_xi_mean = np.mean([np.mean(xi) for xi in history_xi]) if history_xi else 0

        historical_conversion_mean = np.mean(
            [np.mean(reward) for reward in history_conversion]) if history_conversion else 0

        historical_LeastWinningCost_mean = np.mean(
            [np.mean(price) for price in historyLeastWinningCost]) if historyLeastWinningCost else 0

        historical_pValues_mean = np.mean([np.mean(value) for value in history_pValue]) if history_pValue else 0

        historical_bid_mean = np.mean([np.mean(bid) for bid in historyBid]) if historyBid else 0

        def mean_of_last_n_elements(history, n):
            last_three_data = history[max(0, n - 3):n]
            if len(last_three_data) == 0:
                return 0
            else:
                return np.mean([np.mean(data) for data in last_three_data])

        last_three_xi_mean = mean_of_last_n_elements(history_xi, 3)
        last_three_conversion_mean = mean_of_last_n_elements(history_conversion, 3)
        last_three_LeastWinningCost_mean = mean_of_last_n_elements(historyLeastWinningCost, 3)
        last_three_pValues_mean = mean_of_last_n_elements(history_pValue, 3)
        last_three_bid_mean = mean_of_last_n_elements(historyBid, 3)

        current_pValues_mean = np.mean(pValues)
        current_pv_num = len(pValues)

        historical_pv_num_total = sum(len(bids) for bids in historyBid) if historyBid else 0
        last_three_ticks = slice(max(0, timeStepIndex - 3), timeStepIndex)
        last_three_pv_num_total = sum(
            [len(historyBid[i]) for i in range(max(0, timeStepIndex - 3), timeStepIndex)]) if historyBid else 0

        test_state = np.array([
            time_left, budget_left, historical_bid_mean, last_three_bid_mean,
            historical_LeastWinningCost_mean, historical_pValues_mean, historical_conversion_mean,
            historical_xi_mean, last_three_LeastWinningCost_mean, last_three_pValues_mean,
            last_three_conversion_mean, last_three_xi_mean,
            current_pValues_mean, current_pv_num, last_three_pv_num_total,
            historical_pv_num_total
        ])

        def normalize(value, min_value, max_value):
            return (value - min_value) / (max_value - min_value) if max_value > min_value else 0

        for key, value in self.normalize_dict.items():
            test_state[key] = normalize(test_state[key], value["min"], value["max"])

        # 使用DDPG的Actor网络生成动作
        test_state = torch.tensor(test_state, dtype=torch.float)
        with torch.no_grad():  # 评估模式下不需要计算梯度
            alpha = self.actor(test_state)
        alpha = alpha.cpu().numpy().item()  # 转换为标量
        
        # 生成出价
        bids = alpha * np.array(pValues)

        return bids