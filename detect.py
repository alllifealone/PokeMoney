import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.io import read_image
from torchtext.data import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
import pandas as pd
import os
from tqdm import tqdm

# ----------------------------
# 1. 配置与初始化
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = 128  # 隐藏维度
L_t = 20  # 文本token最大长度（根据poket文本长度调整）
L_i = 16  # 图像patch数量（4x4 for 32x32图像）
N_q = 8  # Query Token数量
m = 0.3  # ArcFace角度边距
s = 30  # ArcFace缩放因子
batch_size = 32
epochs = 15
data_dir = "./poket_data"  # 存放csv和images的文件夹


# ----------------------------
# 2. 数据集与预处理（适配poket.csv）
# ----------------------------
class PoketDataset(Dataset):
    def __init__(self, csv_path, transform=None, tokenizer=None, vocab=None, max_len=L_t):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.max_len = max_len
        self.pad_idx = vocab["<pad>"] if vocab else 0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 加载图像
        img_path = os.path.join(data_dir, self.df.iloc[idx]["image_path"])
        image = read_image(img_path).float()  # (C, H, W)，自动转换为tensor
        if self.transform:
            image = self.transform(image)
        
        # 处理文本
        text = self.df.iloc[idx]["text"]
        tokens = self.tokenizer(text)
        token_ids = self.vocab(tokens)
        # 填充/截断至固定长度
        if len(token_ids) < self.max_len:
            token_ids += [self.pad_idx] * (self.max_len - len(token_ids))
        else:
            token_ids = token_ids[:self.max_len]
        
        # 标签
        label = self.df.iloc[idx]["label"]
        return torch.tensor(token_ids, dtype=torch.long), image, torch.tensor(label, dtype=torch.long)

# 图像预处理（根据实际图像尺寸调整）
transform = transforms.Compose([
    transforms.Resize((32, 32)),  # 缩放到32x32
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 假设RGB图像
])

# 文本预处理
tokenizer = get_tokenizer("basic_english")

# 加载CSV并构建词汇表
train_csv = os.path.join(data_dir, "poket_train.csv")  # 假设划分了训练集
test_csv = os.path.join(data_dir, "poket_test.csv")    # 测试集
df_train = pd.read_csv(train_csv)

# 生成词汇表
def yield_tokens():
    for text in df_train["text"]:
        yield tokenizer(text)
vocab = build_vocab_from_iterator(yield_tokens(), specials=["<pad>", "<unk>"])
vocab.set_default_index(vocab["<unk>"])

# 构建数据集
train_dataset = PoketDataset(
    train_csv, transform=transform, tokenizer=tokenizer, vocab=vocab
)
test_dataset = PoketDataset(
    test_csv, transform=transform, tokenizer=tokenizer, vocab=vocab
)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 获取类别数（从训练集标签中提取）
num_classes = len(df_train["label"].unique())


# ----------------------------
# 3. 模型定义（与之前一致，仅调整图像通道数）
# ----------------------------
class TextEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=d, max_len=L_t):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=vocab["<pad>"])
        self.pos_encoder = nn.Embedding(max_len, d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=256),
            num_layers=2
        )

    def forward(self, text_tokens):  # (batch, L_t)
        batch_size, seq_len = text_tokens.shape
        embed = self.embedding(text_tokens)  # (batch, L_t, d)
        pos = torch.arange(seq_len, device=device).unsqueeze(0).repeat(batch_size, 1)
        pos_embed = self.pos_encoder(pos)
        x = embed + pos_embed
        x = x.permute(1, 0, 2)  # (L_t, batch, d)
        H_t = self.transformer(x).permute(1, 0, 2)  # (batch, L_t, d)
        return H_t

class ImageEncoder(nn.Module):
    def __init__(self, d_model=d, patch_size=8, img_size=32):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2  # 4x4=16
        self.conv = nn.Conv2d(
            in_channels=3,  # 改为RGB通道（poket图像通常为彩色）
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size
        )
        self.pos_encoder = nn.Embedding(self.num_patches, d_model)

    def forward(self, img):  # (batch, 3, 32, 32)
        batch_size = img.shape[0]
        patches = self.conv(img)  # (batch, d, 4, 4)
        patches = patches.flatten(2).transpose(1, 2)  # (batch, 16, d)
        pos = torch.arange(self.num_patches, device=device).unsqueeze(0).repeat(batch_size, 1)
        pos_embed = self.pos_encoder(pos)
        H_i = patches + pos_embed  # (batch, L_i=16, d)
        return H_i

class CrossAttention(nn.Module):
    def __init__(self, d_model=d):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query, key_value):
        attn_output, _ = self.attention(query, key_value, key_value)
        return self.norm(query + attn_output)

class QFormer(nn.Module):
    def __init__(self, d_model=d, N_q=N_q):
        super().__init__()
        self.Q0 = nn.Parameter(torch.randn(1, N_q, d_model))  # 可学习Query
        self.cross_attn_img = CrossAttention(d_model)
        self.cross_attn_text = CrossAttention(d_model)

    def forward(self, H_i, H_t):
        batch_size = H_i.shape[0]
        Q0 = self.Q0.repeat(batch_size, 1, 1)  # (batch, N_q, d)
        Q1 = self.cross_attn_img(Q0, H_i)
        Q2 = self.cross_attn_text(Q1, H_t)
        return Q2

class ArcFace(nn.Module):
    def __init__(self, d_model=d, num_classes=num_classes, s=s, m=m):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, d_model))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, f, label):
        f_norm = torch.norm(f, dim=1, keepdim=True)
        f_normalized = f / (f_norm + 1e-8)
        weight_norm = torch.norm(self.weight, dim=1, keepdim=True)
        weight_normalized = self.weight / (weight_norm + 1e-8)

        cos_theta = torch.matmul(f_normalized, weight_normalized.t())

        if self.training:
            one_hot = torch.zeros_like(cos_theta)
            one_hot.scatter_(1, label.view(-1, 1), 1.0)
            theta = torch.acos(torch.clamp(cos_theta, -1.0 + 1e-8, 1.0 - 1e-8))
            phi = torch.cos(theta + self.m * one_hot)
            logits = self.s * (phi * one_hot + cos_theta * (1 - one_hot))
        else:
            logits = self.s * cos_theta
        return logits

class TextImageModel(nn.Module):
    def __init__(self, vocab_size, num_classes=num_classes):
        super().__init__()
        self.text_encoder = TextEncoder(vocab_size)
        self.image_encoder = ImageEncoder()
        self.q_former = QFormer()
        self.arcface = ArcFace(num_classes=num_classes)

    def forward(self, text_tokens, img, label=None):
        H_t = self.text_encoder(text_tokens)
        H_i = self.image_encoder(img)
        Q2 = self.q_former(H_i, H_t)
        f = torch.mean(Q2, dim=1)  # 平均池化
        if self.training:
            return self.arcface(f, label)
        else:
            logits = self.arcface(f, label=None)
            return torch.softmax(logits, dim=1)


# ----------------------------
# 4. 训练与测试
# ----------------------------
vocab_size = len(vocab)
model = TextImageModel(vocab_size, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for text, img, label in tqdm(loader, desc="Training"):
        text, img, label = text.to(device), img.to(device), label.to(device)
        optimizer.zero_grad()
        logits = model(text, img, label)
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, pred = torch.max(logits, 1)
        correct += (pred == label).sum().item()
        total += label.size(0)
    return total_loss / len(loader), correct / total

def test(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for text, img, label in tqdm(loader, desc="Testing"):
            text, img, label = text.to(device), img.to(device), label.to(device)
            probs = model(text, img)
            _, pred = torch.max(probs, 1)
            correct += (pred == label).sum().item()
            total += label.size(0)
    return correct / total

# 开始训练
for epoch in range(epochs):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    test_acc = test(model, test_loader)
    print(f"Epoch {epoch+1}/{epochs}")
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"Test Acc: {test_acc:.4f}\n")