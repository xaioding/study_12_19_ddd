from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from transform.project_1.model import build_vocab, tokenize, preprocess, Transformer

torch.manual_seed(42)

train_data = [
    ("我喜欢这部电影", 1),
    ("这部电影非常好看", 1),
    ("电影剧情很精彩", 1),
    ("演员表演非常出色", 1),
    ("这是一部好电影", 1),
    ("我非常喜欢这个故事", 1),
    ("电影内容很有趣", 1),
    ("这部电影值得推荐", 1),
    ("这个故事非常感人", 1),
    ("这部电影太精彩了", 1),
    ("演员的表演很棒", 1),
    ("我对这部电影很满意", 1),

    ("我讨厌这部电影", 0),
    ("这部电影非常难看", 0),
    ("电影剧情很无聊", 0),
    ("演员表演非常糟糕", 0),
    ("这是一部烂电影", 0),
    ("我非常讨厌这个故事", 0),
    ("电影内容很乏味", 0),
    ("这部电影不值得推荐", 0),
    ("这个故事非常无聊", 0),
    ("这部电影太糟糕了", 0),
    ("演员的表演很差", 0),
    ("我对这部电影很失望", 0)
]

# 测试数据集：不参与模型训练，用于评估模型的泛化能力
test_data = [
    ("这部电影很好看", 1),
    ("我喜欢这个故事", 1),
    ("演员表演很出色", 1),
    ("电影内容非常有趣", 1),

    ("电影剧情非常无聊", 0),
    ("这部电影很难看", 0),
    ("演员表演很糟糕", 0),
    ("电影内容非常乏味", 0)
]

vocab = build_vocab(train_data)
MAX_LEN = 10
print("词表大小：",len(vocab))
print("词表内容：",vocab)

sample = "我非常喜欢这部电影"
print("原始⽂本:", sample)
print("分词结果:", tokenize(sample))
print("编码结果:", preprocess(sample, vocab, MAX_LEN))

def create_dataset(data):
    X = torch.tensor([
        preprocess(text,vocab,MAX_LEN)for text,label in data
    ],dtype=torch.long)

    y = torch.tensor([label for text,label in data],dtype=torch.long)
    return TensorDataset(X,y)
train_dataset = create_dataset(train_data)
test_dataset = create_dataset(test_data)
train_loader = DataLoader(train_dataset,batch_size=4,shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=4,shuffle=True)

config = {
    "vocab_size":len(vocab),
    "d_model":64,
    "n_heads":4,
    "num_layers":2,
    "d_ff":128,
    "num_classes":2,
    "pad_id":vocab["<PAD>"]
}

model = Transformer(**config)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
print(model)

epochs = 100
loss_history = []
accuracy_history = []
for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for X,y in train_loader:
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits,y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()*X.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == y).sum().item()
        total += y.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    loss_history.append(avg_loss)
    accuracy_history.append(accuracy)

    if (epoch +1 ) %10 == 0:
        print(
            f"Epoch [{epoch + 1:3d}/{epochs}], "
            f"Loss: {avg_loss:.4f}, "
            f"Accuracy: {accuracy:.2%}"
        )

model.eval()
total_loss = 0
correct = 0
total = 0
with torch.no_grad():
    for X,y in test_loader:
        logits = model(X)
        loss = criterion(logits,y)
        total_loss += loss.item()*X.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == y).sum().item()
        total += y.size(0)

print("=" * 50)
print(f"测试集损失: {total_loss / total:.4f}")
print(f"测试集准确率: {correct / total:.2%}")

model_path = (
    Path(__file__).resolve().parent/"transformer.pth"
)
torch.save({
    "model_state_dict": model.state_dict(),
    "config": config,
    "vocab": vocab,
    "max_len": MAX_LEN,
    "labels": {
        0: "负⾯评价",
        1: "正⾯评价"
    }
},model_path)

print(f"模型保存成功: {model_path}")
