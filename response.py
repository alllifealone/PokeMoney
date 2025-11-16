import torch
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    CLIPVisionModel, CLIPImageProcessor,
    BertTokenizer, BertModel,
    T5Tokenizer, T5ForConditionalGeneration,
    LLaVAProcessor, LLaVAModel
)
from PIL import Image
import requests
from io import BytesIO
import json

# ----------------------------
# 1. 配置与初始化
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型加载
# 1.1 用户水平判定模型（LightGBM）
user_level_model = None  # 后续训练或加载

# 1.2 多模态编码器
# CLIP（图像编码）
clip_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

# BERT（结构化数据编码）
bert_tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
bert_model = BertModel.from_pretrained("bert-base-chinese").to(device)

# LLaVA（多模态融合分析）
llava_processor = LLaVAProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
llava_model = LLaVAModel.from_pretrained("llava-hf/llava-1.5-7b-hf").to(device)

# T5（风格化文本生成）
t5_tokenizer = T5Tokenizer.from_pretrained("uer/t5-small-chinese-cluecorpussmall")
t5_model = T5ForConditionalGeneration.from_pretrained("uer/t5-small-chinese-cluecorpussmall").to(device)


# ----------------------------
# 2. 用户水平判定（LightGBM）
# ----------------------------
class UserLevelClassifier:
    def __init__(self):
        self.model = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42
        )
        self.le = LabelEncoder()  # 标签编码器（beginner→0, expert→1）

    def train(self, user_profile_df):
        # 用户画像特征（示例：投资年限、风险评级、交易频率等）
        features = [
            "investment_years", "risk_rating", "trade_frequency",
            "asset_scale", "product_diversity"
        ]
        X = user_profile_df[features]
        y = self.le.fit_transform(user_profile_df["user_level"])  # 原始标签为"beginner"/"expert"
        
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="binary_logloss",
            early_stopping_rounds=10
        )
        print(f"用户水平判定模型训练完成，验证准确率：{self.model.score(X_val, y_val):.4f}")

    def predict(self, user_profile):
        # 输入单条用户画像，返回"beginner"或"expert"
        features = [
            "investment_years", "risk_rating", "trade_frequency",
            "asset_scale", "product_diversity"
        ]
        X = pd.DataFrame([user_profile])[features]
        pred = self.model.predict(X)[0]
        return self.le.inverse_transform([pred])[0]


# ----------------------------
# 3. 多模态信息编码与融合
# ----------------------------
class MultimodalEncoder:
    def encode_image(self, image_path_or_url):
        # 编码市场图像（如K线预测图）
        if image_path_or_url.startswith("http"):
            # 从URL加载图像
            response = requests.get(image_path_or_url)
            image = Image.open(BytesIO(response.content)).convert("RGB")
        else:
            # 从本地加载图像
            image = Image.open(image_path_or_url).convert("RGB")
        
        inputs = clip_processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            image_emb = clip_model(**inputs).last_hidden_state.mean(dim=1)  # (1, 768)
        return image_emb

    def encode_structured_data(self, structured_data):
        # 编码ABCD模块结构化数据（如指标文本描述）
        # structured_data示例："MACD金叉，RSI超买，成交量放大，布林带开口"
        inputs = bert_tokenizer(
            structured_data,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            text_emb = bert_model(** inputs).last_hidden_state.mean(dim=1)  # (1, 768)
        return text_emb

    def fuse_and_analyze(self, image_emb, text_emb, prompt):
        # 融合图像与文本特征，用LLaVA生成市场分析
        # 构造LLaVA输入（图像+文本prompt）
        # 注：实际使用时需按LLaVA格式构造prompt（含图像标记）
        fused_emb = torch.cat([image_emb, text_emb], dim=1)  # (1, 1536)
        
        # 简化：用融合特征生成分析文本（实际可调用LLaVA生成更详细内容）
        inputs = llava_processor(
            text=prompt,
            images=None,  # 实际需传入图像，此处简化
            return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            outputs = llava_model(**inputs)
        # 提取分析结果（简化为特征向量，实际需解码文本）
        return fused_emb


# ----------------------------
# 4. 风格化文本生成（T5）
# ----------------------------
class StyleTextGenerator:
    def generate_report(self, user_level, market_analysis, products, risk_analysis):
        # 构造带风格标签的Prompt
        style_tag = f"<{user_level}>"
        prompt = f"""
        {style_tag}
        请根据以下信息生成投资报告：
        市场分析：{market_analysis}
        推荐产品：{[p['name'] for p in products]}
        风险等级：{risk_analysis['level']}
        要求：
        - 若为{user_level}，语言简洁通俗，避免专业术语
        - 若为expert，需包含具体指标和数据支持
        """
        
        # T5生成文本
        inputs = t5_tokenizer(
            prompt,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)
        outputs = t5_model.generate(
            **inputs,
            max_length=1024,
            num_beams=4,
            early_stopping=True
        )
        text_report = t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text_report


# ----------------------------
# 5. 多媒体与标注融合 + JSON打包
# ----------------------------
def pack_to_json(
    user_level, text_report, products, image_url, turning_points, risk_analysis
):
    """将所有信息打包为指定JSON格式"""
    return {
        "user_level": user_level,
        "text_report": text_report,
        "products": products,
        "market_analysis": {
            "image_url": image_url,
            "turning_points": turning_points
        },
        "risk_analysis": risk_analysis
    }


# ----------------------------
# 6. 完整流程示例
# ----------------------------
def main():
    # 6.1 准备输入数据
    # 示例用户画像
    user_profile = {
        "investment_years": 1,  # 投资年限1年（新手）
        "risk_rating": 3,  # 风险评级（1-5，越低越保守）
        "trade_frequency": 2,  # 月交易次数
        "asset_scale": 50000,  # 资产规模（元）
        "product_diversity": 1  # 持有的产品种类数
    }
    
    # 示例市场图像URL和结构化数据
    market_image_url = "https://cdn.example.com/kline_pred.png"
    structured_data = "MACD金叉，RSI=65（偏强），成交量较昨日增加30%，布林带上轨压力位3200点"
    
    # 示例产品推荐和风险分析
    products = [
        {"name": "科技ETF", "trend": "上涨概率75%", "expected_return": "12%"},
        {"name": "新能源基金", "trend": "上涨概率68%", "expected_return": "9%"}
    ]
    turning_points = ["2024-07-15：看涨反转", "2024-07-29：阻力位3200点"]
    risk_analysis = {
        "level": "中风险",
        "sharpe_ratio": 1.42,
        "max_drawdown": "6%"
    }

    # 6.2 训练用户水平判定模型（实际可用已有数据训练）
    # 生成示例训练数据
    train_data = pd.DataFrame([
        {"investment_years": 0.5, "risk_rating": 2, "trade_frequency": 1, "asset_scale": 10000, "product_diversity": 1, "user_level": "beginner"},
        {"investment_years": 5, "risk_rating": 4, "trade_frequency": 10, "asset_scale": 500000, "product_diversity": 5, "user_level": "expert"},
        # 更多样本...
    ])
    user_classifier = UserLevelClassifier()
    user_classifier.train(train_data)

    # 6.3 判定用户水平
    user_level = user_classifier.predict(user_profile)
    print(f"用户水平判定：{user_level}")

    # 6.4 多模态编码与融合分析
    multimodal_encoder = MultimodalEncoder()
    image_emb = multimodal_encoder.encode_image(market_image_url)
    text_emb = multimodal_encoder.encode_structured_data(structured_data)
    market_analysis = "近期市场呈现震荡上行趋势，科技板块表现强势，建议关注高成长赛道。"  # 实际由LLaVA生成

    # 6.5 风格化文本生成
    generator = StyleTextGenerator()
    text_report = generator.generate_report(
        user_level, market_analysis, products, risk_analysis
    )
    print(f"\n生成报告：\n{text_report}")

    # 6.6 打包为JSON
    result_json = pack_to_json(
        user_level, text_report, products, market_image_url, turning_points, risk_analysis
    )
    print("\nJSON输出：")
    print(json.dumps(result_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()