import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import DebertaV2Model, DebertaV2Tokenizer, CLIPVisionModel, CLIPImageProcessor
import torch_geometric
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, to_hetero
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder

# ----------------------------
# 1. 配置与初始化
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = 768  # 融合特征维度（与预训练模型维度对齐）
N_q = 16  # Query Token数量
d_t = 1024  # DeBERTa-v3-large隐藏维度
d_i = 768  # CLIP-ViT隐藏维度
d_m = 512  # 元数据图编码维度
batch_size = 8
epochs = 10

# 多任务类别定义
authority_classes = ["高权威", "中等权威", "低权威", "不可信"]
logic_classes = ["逻辑严谨", "部分合理", "存在矛盾", "严重不合理"]
bias_labels = ["情绪化", "夸大表述", "片面观点", "利益相关"]  # 多标签
alpha, beta, gamma, delta = 0.3, 0.25, 0.25, 0.2  # 综合可信度权重


# ----------------------------
# 2. 多模态特征编码器
# ----------------------------
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-large")
        self.model = DebertaV2Model.from_pretrained("microsoft/deberta-v3-large").to(device)
        # 投影到融合维度d
        self.proj = nn.Linear(d_t, d).to(device)

    def forward(self, text):
        # 文本token化
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)
        # DeBERTa编码
        outputs = self.model(**inputs)
        H_t = outputs.last_hidden_state  # (batch, L_t, d_t)
        # 投影到d维度
        H_t = self.proj(H_t)  # (batch, L_t, d)
        return H_t


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        # 投影到融合维度d
        self.proj = nn.Linear(d_i, d).to(device)

    def forward(self, images):
        # 图像预处理
        inputs = self.processor(images=images, return_tensors="pt").to(device)
        # CLIP编码
        outputs = self.model(** inputs)
        H_i = outputs.last_hidden_state  # (batch, L_i, d_i)
        # 投影到d维度
        H_i = self.proj(H_i)  # (batch, L_i, d)
        return H_i


class MetadataGATEncoder(nn.Module):
    def __init__(self, hidden_dim=d_m, out_dim=d):
        super().__init__()
        # 基础GAT层（处理同构图）
        self.gat1 = GATConv(hidden_dim, hidden_dim)
        self.gat2 = GATConv(hidden_dim, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index):
        # x: 节点特征 (num_nodes, hidden_dim)
        # edge_index: 边索引 (2, num_edges)
        x = self.gat1(x, edge_index)
        x = self.relu(x)
        H_m = self.gat2(x, edge_index)  # (num_nodes, d)
        return H_m

    def encode_hetero(self, hetero_data):
        # 适配异质图：为每个节点类型初始化嵌入
        node_types = hetero_data.node_types
        for node_type in node_types:
            if 'x' not in hetero_data[node_type]:
                # 若节点无特征，初始化随机嵌入
                hetero_data[node_type].x = torch.randn(hetero_data[node_type].num_nodes, d_m).to(device)
        
        # 将GAT转换为异质图版本
        hetero_gat = to_hetero(self, hetero_data.metadata(), aggr='sum').to(device)
        # 编码异质图
        H_m_dict = hetero_gat(hetero_data.x_dict, hetero_data.edge_index_dict)
        # 合并所有节点类型的特征（取均值）
        H_m_list = [H_m_dict[nt] for nt in node_types]
        H_m = torch.cat(H_m_list, dim=0).mean(dim=0, keepdim=True)  # (1, d) → 扩展为(batch, L_m, d)
        return H_m


# ----------------------------
# 3. 跨模态融合模块（三阶段注意力）
# ----------------------------
class CrossAttention(nn.Module):
    def __init__(self, d_model=d):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=8,
            batch_first=True
        ).to(device)
        self.norm = nn.LayerNorm(d_model).to(device)

    def forward(self, query, key_value):
        # query: (batch, N_q, d)
        # key_value: (batch, L, d)
        attn_output, _ = self.attention(query, key_value, key_value)
        return self.norm(query + attn_output)  # 残差+层归一化


class MultimodalFusion(nn.Module):
    def __init__(self, d_model=d, N_q=N_q):
        super().__init__()
        # 可学习Query Token
        self.Q0 = nn.Parameter(torch.randn(1, N_q, d_model)).to(device)
        # 三阶段交叉注意力
        self.ca_text = CrossAttention(d_model)  # Q→文本
        self.ca_image = CrossAttention(d_model)  # Q→图像
        self.ca_meta = CrossAttention(d_model)  # Q→元数据

    def forward(self, H_t, H_i, H_m):
        batch_size = H_t.shape[0]
        # 初始化Query（扩展到batch_size）
        Q0 = self.Q0.repeat(batch_size, 1, 1)  # (batch, N_q, d)
        
        # 三阶段交互
        Q1 = self.ca_text(Q0, H_t)  # 文本-Query
        Q2 = self.ca_image(Q1, H_i)  # 图像-Query
        Q3 = self.ca_meta(Q2, H_m)  # 元数据-Query
        
        # 平均池化得到融合特征
        f_fusion = torch.mean(Q3, dim=1)  # (batch, d)
        return f_fusion


# ----------------------------
# 4. 多任务可信度评估头
# ----------------------------
class CredibilityHead(nn.Module):
    def __init__(self, d_model=d):
        super().__init__()
        # a. 信源权威性评估（4分类）
        self.authority_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, len(authority_classes))
        ).to(device)
        
        # b. 事实一致性评估（0-100分）
        self.consistency_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()  # 输出[0,1]后×100
        ).to(device)
        
        # c. 逻辑合理性评估（4分类）
        self.logic_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, len(logic_classes))
        ).to(device)
        
        # d. 偏见检测（4标签多分类）
        self.bias_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, len(bias_labels)),
            nn.Sigmoid()  # 每个标签独立预测
        ).to(device)

    def forward(self, f_fusion):
        # 信源权威性
        s_authority = self.authority_head(f_fusion)  # (batch, 4)
        
        # 事实一致性（×100映射到0-100）
        s_consistency = self.consistency_head(f_fusion) * 100  # (batch, 1)
        
        # 逻辑合理性
        s_logic = self.logic_head(f_fusion)  # (batch, 4)
        
        # 偏见检测
        s_bias = self.bias_head(f_fusion)  # (batch, 4)
        
        return s_authority, s_consistency, s_logic, s_bias

    def compute_credibility(self, s_authority, s_consistency, s_logic, s_bias):
        # 综合可信度计算
        # 权威性和逻辑性取softmax后的最大概率作为得分
        s_authority_score = torch.softmax(s_authority, dim=1).max(dim=1)[0]  # (batch,)
        s_logic_score = torch.softmax(s_logic, dim=1).max(dim=1)[0]  # (batch,)
        # 偏见取均值作为惩罚项
        s_bias_score = s_bias.mean(dim=1)  # (batch,)
        # 综合得分
        s_credibility = (alpha * s_authority_score +
                         beta * s_consistency.squeeze() / 100 +  # 归一化到[0,1]
                         gamma * s_logic_score -
                         delta * s_bias_score)
        return s_credibility.clamp(0, 1)  # 限制在0-1之间


# ----------------------------
# 5. 完整模型
# ----------------------------
class MultimodalCredibilityModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_encoder = TextEncoder()
        self.image_encoder = ImageEncoder()
        self.meta_encoder = MetadataGATEncoder()
        self.fusion = MultimodalFusion()
        self.cred_head = CredibilityHead()

    def forward(self, text, images, hetero_data_list):
        # 1. 多模态特征编码
        H_t = self.text_encoder(text)  # (batch, L_t, d)
        
        H_i = self.image_encoder(images)  # (batch, L_i, d)
        
        # 元数据图编码（逐个处理batch中的异质图）
        H_m_list = []
        for hetero_data in hetero_data_list:
            H_m = self.meta_encoder.encode_hetero(hetero_data)  # (1, d)
            H_m_list.append(H_m)
        H_m = torch.cat(H_m_list, dim=0)  # (batch, d) → 扩展为(batch, 1, d)以匹配注意力维度
        H_m = H_m.unsqueeze(1)  # (batch, 1, d)
        
        # 2. 跨模态融合
        f_fusion = self.fusion(H_t, H_i, H_m)  # (batch, d)
        
        # 3. 多任务评估
        s_authority, s_consistency, s_logic, s_bias = self.cred_head(f_fusion)
        
        # 4. 综合可信度
        s_credibility = self.cred_head.compute_credibility(
            s_authority, s_consistency, s_logic, s_bias
        )
        
        return {
            "authority": s_authority,
            "consistency": s_consistency,
            "logic": s_logic,
            "bias": s_bias,
            "credibility": s_credibility
        }


# ----------------------------
# 6. 数据集与训练逻辑
# ----------------------------
class MultimodalDataset(Dataset):
    def __init__(self, data_df):
        self.data = data_df
        # 标签编码
        self.authority_le = LabelEncoder()
        self.authority_le.fit(authority_classes)
        self.logic_le = LabelEncoder()
        self.logic_le.fit(logic_classes)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        return {
            "text": item["text"],  # 文本内容
            "image": item["image"],  # PIL图像对象
            "hetero_data": item["hetero_data"],  # 异质图数据（HeteroData）
            "authority_label": self.authority_le.transform([item["authority"]])[0],
            "consistency_label": torch.tensor(item["consistency"], dtype=torch.float32),  # 0-100
            "logic_label": self.logic_le.transform([item["logic"]])[0],
            "bias_label": torch.tensor(item["bias"], dtype=torch.float32)  # 4维0-1向量
        }


# 损失函数（多任务联合损失）
def multitask_loss(outputs, labels):
    # 信源权威性损失（交叉熵）
    authority_loss = nn.CrossEntropyLoss()(
        outputs["authority"], labels["authority_label"].to(device)
    )
    # 事实一致性损失（MSE）
    consistency_loss = nn.MSELoss()(
        outputs["consistency"].squeeze(), labels["consistency_label"].to(device)
    )
    # 逻辑合理性损失（交叉熵）
    logic_loss = nn.CrossEntropyLoss()(
        outputs["logic"], labels["logic_label"].to(device)
    )
    # 偏见检测损失（BCE）
    bias_loss = nn.BCELoss()(
        outputs["bias"], labels["bias_label"].to(device)
    )
    # 联合损失（加权求和）
    total_loss = (0.3 * authority_loss +
                  0.2 * consistency_loss +
                  0.3 * logic_loss +
                  0.2 * bias_loss)
    return total_loss


# 训练函数
def train(model, dataloader, optimizer, epoch):
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
        optimizer.zero_grad()
        # 模型输出
        outputs = model(
            text=batch["text"],
            images=batch["image"],
            hetero_data_list=batch["hetero_data"]
        )
        # 计算损失
        loss = multitask_loss(outputs, batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


# ----------------------------
# 7. 示例运行（需替换为实际数据）
# ----------------------------
if __name__ == "__main__":
    # 示例：假设已构建包含text、image、hetero_data和标签的DataFrame
    # 实际使用时需替换为真实数据集
    dummy_data = pd.DataFrame({
        "text": ["这是一则财经新闻...", "央行发布最新政策..."],
        "image": [np.random.randint(0, 255, (224, 224, 3)), np.random.randint(0, 255, (224, 224, 3))],
        "hetero_data": [HeteroData(), HeteroData()],  # 实际需构建真实异质图
        "authority": ["高权威", "中等权威"],
        "consistency": [85.0, 60.0],
        "logic": ["逻辑严谨", "部分合理"],
        "bias": [[0, 0, 1, 0], [1, 0, 0, 0]]  # 多标签
    })
    dataset = MultimodalDataset(dummy_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 初始化模型与优化器
    model = MultimodalCredibilityModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-5)

    # 训练
    for epoch in range(epochs):
        avg_loss = train(model, dataloader, optimizer, epoch)
        print(f"Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}")