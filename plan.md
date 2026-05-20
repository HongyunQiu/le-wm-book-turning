# LEWM "看书翻页"模型实验计划

## 一、项目概述

### 核心想法
将 LeCun 的 LEWM (LeWorldModel) 架构从物理世界扩展到语言世界：
- **输入**：N页中文文字图像序列
- **输出**：预测下一页的 embedding
- **验证**：预测的 embedding 是否能解码为符合上下文的后继文字

### 与传统 LLM 的区别
| 方面 | 传统 LLM | 翻页模型 |
|------|----------|----------|
| 输入 | 离散token序列 | 连续图像序列 |
| 预测 | 下一个token | 下一页embedding |
| 训练 | 自回归，串行 | 非自回归，并行 |
| 学习 | 统计相关性 | 因果结构（叙事逻辑） |

### 预期成果
1. 验证 LEWM 架构能否学习语言的"世界模型"
2. 探索非自回归语言模型的新范式
3. 为后续多模态研究奠定基础

## 二、环境准备

### 1. 服务器：双A100服务器
- **IP**：172.24.217.58
- **用户**：bjtc
- **GPU**：2x A100 80GB
- **工作目录**：~/workspace/LEWM_TEST

### 2. 依赖安装
```bash
# 创建虚拟环境
conda create -n lewm_text python=3.10 -y
conda activate lewm_text

# 安装 PyTorch
cuda 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 安装 LEWM 依赖
pip install stable-worldmodel[train,env]
pip install einops hydra-core wandb

# 安装图像处理
pip install Pillow opencv-python
```

### 3. 代码克隆
```bash
cd ~/workspace
mkdir -p LEWM_TEST
cd LEWM_TEST
git clone https://github.com/lucas-maes/le-wm.git lewm_original
```

## 三、数据准备

### 1. 数据来源
- **ChangSi 训练集**：8GB 中文文学书籍 TXT
- **位置**：需从远程服务器传输到双A100
- **内容**：大量中文文学作品

### 2. 数据预处理

#### 步骤1：文本清洗
```python
import re

def clean_text(text):
    """清洗文本：去除特殊字符、标准化空格"""
    text = re.sub(r'[^\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\n\r\t]', '', text)
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()
```

#### 步骤2：分页
```python
def split_to_pages(text, chars_per_page=300):
    """将文本分割为固定长度的页面"""
    pages = []
    paragraphs = text.split('\n\n')
    current_page = []
    current_len = 0
    
    for para in paragraphs:
        if current_len + len(para) > chars_per_page:
            if current_page:
                pages.append('\n'.join(current_page))
            current_page = [para]
            current_len = len(para)
        else:
            current_page.append(para)
            current_len += len(para)
    
    if current_page:
        pages.append('\n'.join(current_page))
    
    return pages
```

#### 步骤3：文本→图像渲染
```python
from PIL import Image, ImageDraw, ImageFont
import os

def render_page_to_image(text, output_path, width=512, height=768, font_size=18):
    """将文本渲染为书页图像"""
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    
    # 加载中文字体（需提前下载）
    font_path = '/path/to/simhei.ttf'
    font = ImageFont.truetype(font_path, font_size)
    
    margin = 40
    line_height = font_size + 6
    x = margin
    y = margin
    max_width = width - 2 * margin
    
    for char in text:
        bbox = draw.textbbox((0, 0), char, font=font)
        char_width = bbox[2] - bbox[0]
        
        if x + char_width > max_width:
            x = margin
            y += line_height
        
        if y + font_size > height - margin:
            break
        
        draw.text((x, y), char, font=font, fill='black')
        x += char_width
    
    img.save(output_path, 'PNG')
    return output_path
```

### 3. 数据集结构

```
~/workspace/LEWM_TEST/data/
├── raw/                    # 原始TXT文件
├── processed/              # 预处理后的数据
│   ├── pages/              # 页面图像
│   └── metadata.jsonl      # 元数据
└── splits/                 # 训练/验证/测试分割
```

## 四、模型修改

### 1. 基于 LEWM 原代码修改

#### 主要修改点：
1. **图像分辨率**：224x224 → 512x512
2. **历史帧数**：3 → 5（5页历史）
3. **动作编码**：简化为固定"翻页"向量
4. **Encoder**：ViT-Base（支持512x512）

### 2. 数据加载器

```python
class PageDataset(Dataset):
    def __init__(self, data_dir, metadata_path, history_size=5):
        self.data_dir = data_dir
        self.history_size = history_size
        self.samples = []
        with open(metadata_path, 'r') as f:
            for line in f:
                self.samples.append(json.loads(line))
    
    def __getitem__(self, idx):
        pages = []
        for i in range(self.history_size):
            page_path = self.samples[idx + i]['path']
            img = Image.open(page_path).convert('RGB')
            img = img.resize((512, 512))
            pages.append(torch.tensor(np.array(img), dtype=torch.float32).permute(2, 0, 1))
        
        pages = torch.stack(pages)
        
        target_path = self.samples[idx + self.history_size]['path']
        target_img = Image.open(target_path).convert('RGB')
        target_img = target_img.resize((512, 512))
        target = torch.tensor(np.array(target_img), dtype=torch.float32).permute(2, 0, 1)
        
        return {
            'pages': pages,
            'target': target,
            'texts': [self.samples[idx + i]['text'] for i in range(self.history_size + 1)]
        }
```

## 五、训练流程

### 1. 训练脚本

```python
# train_text.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from jepa import JEPA
from module import ARPredictor, Embedder, MLP
from dataset import PageDataset

def train():
    model = JEPA(
        encoder=vit_base(),
        predictor=ARPredictor(...),
        action_encoder=Embedder(...),
        projector=MLP(...),
        pred_proj=MLP(...),
    )
    
    train_dataset = PageDataset('data/processed', 'data/processed/metadata.jsonl')
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    for epoch in range(100):
        for batch in train_loader:
            emb = model.encode({'pixels': batch['pages']})
            pred_emb = model.predict(emb['emb'], emb['act_emb'])
            target_emb = model.encode({'pixels': batch['target'].unsqueeze(1)})
            loss = nn.MSELoss()(pred_emb, target_emb['emb']) + sigreg_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        print(f'Epoch {epoch}: loss={loss.item():.4f}')
```

### 2. 训练参数

| 参数 | 值 | 说明 |
|------|-----|------|
| Batch size | 16 | 根据 GPU 显存调整 |
| Learning rate | 1e-4 | AdamW |
| Epochs | 100 | 早期停止 |
| History size | 5 | 5页历史 |
| Image size | 512x512 | 保留文字细节 |
| Embedding dim | 192 | 潜空间维度 |

## 六、验证方法

### 1. Embedding 相似度
```python
from torch.nn.functional import cosine_similarity

def evaluate_similarity(model, val_loader):
    similarities = []
    for batch in val_loader:
        emb = model.encode({'pixels': batch['pages']})
        pred_emb = model.predict(emb['emb'], emb['act_emb'])
        target_emb = model.encode({'pixels': batch['target'].unsqueeze(1)})
        sim = cosine_similarity(pred_emb.flatten(1), target_emb['emb'].flatten(1))
        similarities.append(sim.cpu().numpy())
    
    return np.mean(similarities)
```

### 2. 检索验证
```python
def retrieve_next_page(pred_emb, database, k=5):
    scores = pred_emb @ database.T
    top_k = torch.topk(scores, k=k)
    return top_k
```

### 3. 人工评估
- 随机采样100个预测样本
- 人工检查预测的 embedding 是否能解码为合理的后继文字
- 评估叙事连贯性、语法正确性

## 七、实验时间表

### 阶段1：环境准备（1天）
- [ ] 在双A100服务器创建虚拟环境
- [ ] 安装依赖
- [ ] 克隆 LEWM 代码
- [ ] 传输 ChangSi 数据集

### 阶段2：数据预处理（2-3天）
- [ ] 实现文本清洗脚本
- [ ] 实现分页脚本
- [ ] 实现文本→图像渲染
- [ ] 生成训练/验证/测试数据集

### 阶段3：模型实现（2-3天）
- [ ] 修改 LEWM 配置
- [ ] 实现数据加载器
- [ ] 实现训练脚本
- [ ] 小规模测试（1000页）

### 阶段4：训练验证（5-7天）
- [ ] 全规模训练
- [ ] 监控训练曲线
- [ ] 评估预测质量
- [ ] 分析结果

### 阶段5：总结报告（1-2天）
- [ ] 整理实验结果
- [ ] 撰写技术报告
- [ ] 规划后续工作

## 八、风险与应对

### 风险1：中文字体问题
- **问题**：Linux 服务器可能没有中文字体
- **应对**：提前下载 simhei.ttf 或思源黑体

### 风险2：显存不足
- **问题**：512x512 图像可能占用较多显存
- **应对**：减小 batch size 或使用梯度累积

### 风险3：训练不稳定
- **问题**：JEPA 训练可能不稳定
- **应对**：调整 SIGReg 参数，使用学习率预热

### 风险4：数据量不足
- **问题**：8GB TXT 可能不够
- **应对**：数据增强（随机字体、颜色、排版）

## 九、后续扩展

### 1. 多模态扩展
- 加入插图、图表
- 支持不同语言

### 2. 生成能力
- 训练 Decoder 从 embedding 生成图像
- 实现文本生成

### 3. 应用探索
- 自动续写故事
- 书籍推荐系统
- 阅读辅助工具

## 十、参考资源

- LEWM 论文：https://arxiv.org/abs/2603.19312
- LEWM 代码：https://github.com/lucas-maes/le-wm
- ChangSi 数据集：待确认位置
- 中文字体：https://github.com/adobe-fonts/source-han-cn
