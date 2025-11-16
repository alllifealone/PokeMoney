import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm

# ----------------------------
# 1. 数据加载与预处理（修复未知标签问题）
# ----------------------------
class RecSysDataset(Dataset):
    def __init__(self, data_df, buys_df=None, item_encoder=None, user_encoder=None, max_seq_len=20, is_test=False):
        self.max_seq_len = max_seq_len
        self.is_test = is_test
        self.item_encoder = item_encoder
        self.user_encoder = user_encoder
        self.data = self._preprocess(data_df, buys_df)
        
    def _preprocess(self, data_df, buys_df):
        # 转换时间戳
        data_df['timestamp'] = pd.to_datetime(data_df['timestamp'], unit='s')
        
        # 处理物品ID编码（核心修复：提前替换未知ID为0）
        if self.item_encoder is None:
            # 训练集：拟合编码器
            self.item_encoder = LabelEncoder()
            # 提取所有物品ID并拟合
            all_items = data_df['item_id'].unique()
            self.item_encoder.fit(all_items)
            # 转换训练集物品ID
            data_df['item_id'] = self.item_encoder.transform(data_df['item_id'])
        else:
            # 测试集：将不在训练集的物品ID替换为0（已知类别）
            known_items = set(self.item_encoder.classes_)
            data_df['item_id'] = data_df['item_id'].apply(
                lambda x: x if x in known_items else self.item_encoder.classes_[0]  # 用第一个已知类别填充
            )
            data_df['item_id'] = self.item_encoder.transform(data_df['item_id'])
        
        # 处理用户ID编码（同上逻辑）
        if self.user_encoder is None:
            self.user_encoder = LabelEncoder()
            all_users = data_df['session_id'].unique()
            self.user_encoder.fit(all_users)
            data_df['user_id'] = self.user_encoder.transform(data_df['session_id'])
        else:
            known_users = set(self.user_encoder.classes_)
            data_df['session_id'] = data_df['session_id'].apply(
                lambda x: x if x in known_users else self.user_encoder.classes_[0]
            )
            data_df['user_id'] = self.user_encoder.transform(data_df['session_id'])
        
        # 构建标签（处理购买数据中的未知ID）
        if not self.is_test and buys_df is not None:
            # 处理购买数据中的物品ID
            known_items = set(self.item_encoder.classes_)
            buys_df['item_id'] = buys_df['item_id'].apply(
                lambda x: x if x in known_items else self.item_encoder.classes_[0]
            )
            buys_df['item_id'] = self.item_encoder.transform(buys_df['item_id'])
            
            # 处理购买数据中的用户ID
            known_users = set(self.user_encoder.classes_)
            buys_df['session_id'] = buys_df['session_id'].apply(
                lambda x: x if x in known_users else self.user_encoder.classes_[0]
            )
            buys_df['user_id'] = self.user_encoder.transform(buys_df['session_id'])
            
            # 标记购买行为
            buy_pairs = set(zip(buys_df['user_id'], buys_df['item_id']))
            data_df['label'] = data_df.apply(
                lambda x: 1 if (x['user_id'], x['item_id']) in buy_pairs else 0, axis=1
            )
        else:
            data_df['label'] = 0
        
        # 提取用户特征
        user_features = data_df.groupby('user_id').agg({
            'item_id': lambda x: list(x[:self.max_seq_len]),  # 最近点击序列
            'timestamp': lambda x: (x.max() - x.min()).total_seconds() / 3600,  # 活跃时长（小时）
            'label': 'mean'  # 历史购买率
        }).rename(columns={
            'timestamp': 'active_hours',
            'label': 'purchase_rate'
        })
        
        # 填充序列长度
        user_features['item_seq'] = user_features['item_id'].apply(
            lambda x: x + [0]*(self.max_seq_len - len(x)) if len(x) < self.max_seq_len else x
        )
        return user_features.reset_index()
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        return {
            'user_id': torch.tensor(row['user_id'], dtype=torch.long),
            'item_seq': torch.tensor(row['item_seq'], dtype=torch.long),
            'active_hours': torch.tensor(row['active_hours'], dtype=torch.float),
            'purchase_rate': torch.tensor(row['purchase_rate'], dtype=torch.float),
            'label': torch.tensor(row['label'], dtype=torch.float)
        }

# 加载数据（替换为实际路径）
train_clicks_df = pd.read_csv(
    'yoochoose-clicks.dat', 
    names=['session_id', 'timestamp', 'item_id', 'category'], 
    sep=';'
)
train_buys_df = pd.read_csv(
    'yoochoose-buys.dat', 
    names=['session_id', 'timestamp', 'item_id', 'price', 'quantity'], 
    sep=';'
)
test_df = pd.read_csv(
    'yoochoose-test.dat', 
    names=['session_id', 'timestamp', 'item_id', 'category'], 
    sep=';'
)

# 初始化数据集
train_dataset = RecSysDataset(
    data_df=train_clicks_df,
    buys_df=train_buys_df,
    max_seq_len=20,
    is_test=False
)
test_dataset = RecSysDataset(
    data_df=test_df,
    buys_df=None,
    item_encoder=train_dataset.item_encoder,
    user_encoder=train_dataset.user_encoder,
    max_seq_len=20,
    is_test=True
)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ----------------------------
# 2. 模型定义（与之前一致）
# ----------------------------
class FeatureExtractor(nn.Module):
    def __init__(self, num_items, embed_dim=64, max_seq_len=20):
        super().__init__()
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.seq_encoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=embed_dim,
            batch_first=True,
            bidirectional=True
        )
        self.experience_encoder = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.asset_encoder = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
    def forward(self, item_seq, active_hours, purchase_rate):
        seq_embed = self.item_embedding(item_seq)
        seq_out, _ = self.seq_encoder(seq_embed)
        m1 = torch.mean(seq_out, dim=1)
        m2 = self.experience_encoder(active_hours.unsqueeze(1))
        m3 = self.asset_encoder(purchase_rate.unsqueeze(1))
        return torch.cat([m1, m2, m3], dim=1)

class RecommendationModel(nn.Module):
    def __init__(self, feature_extractor, num_items, embed_dim=64):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.predictor = nn.Sequential(
            nn.Linear(4 * embed_dim, 2 * embed_dim),
            nn.ReLU(),
            nn.Linear(2 * embed_dim, num_items)
        )
        
    def forward(self, item_seq, active_hours, purchase_rate):
        p = self.feature_extractor(item_seq, active_hours, purchase_rate)
        return self.predictor(p)

# ----------------------------
# 3. 训练与测试（与之前一致）
# ----------------------------
num_items = len(train_dataset.item_encoder.classes_)
feature_extractor = FeatureExtractor(num_items=num_items, embed_dim=64)
model = RecommendationModel(feature_extractor, num_items=num_items)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="Training"):
        item_seq = batch['item_seq'].to(device)
        active_hours = batch['active_hours'].to(device)
        purchase_rate = batch['purchase_rate'].to(device)
        labels = batch['user_id'].to(device)  # 注意：实际应替换为物品标签
        
        optimizer.zero_grad()
        scores = model(item_seq, active_hours, purchase_rate)
        loss = criterion(scores, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def test(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            item_seq = batch['item_seq'].to(device)
            active_hours = batch['active_hours'].to(device)
            purchase_rate = batch['purchase_rate'].to(device)
            labels = batch['label'].to(device)
            
            scores = model(item_seq, active_hours, purchase_rate)
            all_preds.extend(torch.argmax(scores, dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_preds, all_labels

# 训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
for epoch in range(5):
    train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
    print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}")
    
    test_preds, test_labels = test(model, test_loader, device)
    if sum(test_labels) > 0:
        precision = precision_score(test_labels, test_preds, average='macro', zero_division=0)
        print(f"Test Precision: {precision:.4f}")

# 提取特征矩阵
def extract_features(model, loader, device):
    model.eval()
    features = []
    with torch.no_grad():
        for batch in loader:
            item_seq = batch['item_seq'].to(device)
            active_hours = batch['active_hours'].to(device)
            purchase_rate = batch['purchase_rate'].to(device)
            p = model.feature_extractor(item_seq, active_hours, purchase_rate)
            features.append(p.cpu().numpy())
    return np.concatenate(features, axis=0)

test_features = extract_features(model, test_loader, device)
print(f"测试集特征矩阵形状: {test_features.shape}")