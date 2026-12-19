"""
丁爱熙

"""
from pathlib import Path

import torch

from transform.project_1.model import Transformer, tokenize, preprocess

model_path = (
    Path(__file__).resolve().parent / "transformer.pth"
)
checkpoint = torch.load(model_path,
                        map_location=torch.device("cpu"),
                        weights_only=True
            )

config = checkpoint["config"]
vocab = checkpoint["vocab"]
max_len = checkpoint["max_len"]
labels = checkpoint["labels"]
model = Transformer(**config)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("模型加载成功！")
print("词表⼤⼩:", len(vocab))
print("最⼤序列⻓度:", max_len)

def predict(text):
    words = tokenize(text)
    tokens = preprocess(text,vocab,max_len)
    X = torch.tensor(
        [tokens],
        dtype=torch.long,
    )

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=-1)
        label = probabilities.argmax(dim=-1).item()

    return {
        "text": text,  # 原始⽂本
        "words": words,  # 分词结果
        "tokens": tokens,  # Token ID 序列
        "label": label,  # 预测类别索引
        "sentiment": labels[label],  # 情感类别名称
        "positive": probabilities[0, 1].item(),  # 正⾯评价概率
        "negative": probabilities[0, 0].item()  # 负⾯评价概率
    }

if __name__ == "__main__":
    print("Transformer 电影评论情感分类系统")
    print("⽀持中⽂⾃动分词")
    print("请输⼊电影评论，输⼊ exit 退出系统")

    while True:
        text = input("\n请输入您的电影观后感：").strip()
        if text.lower() == "exit":
            print("系统已退出")
            break

        if not text:
            continue

        result = predict(text)
        print(f"原始⽂本: {result['text']}")
        print(f"分词结果: {result['words']}")
        print(f"编码结果: {result['tokens']}")
        print(f"预测类别: {result['label']}")
        print(f"情感倾向: {result['sentiment']}")
        print(f"正⾯概率: {result['positive']:.2%}")
        print(f"负⾯概率: {result['negative']:.2%}")