import math

import jieba
import torch
import torch.nn.functional as F
from torch import nn


def scaled_dot_product_attention(Q,K,V,mask=None):
    return F.scaled_dot_product_attention(Q,K,V,attn_mask = mask.bool()if mask is not None else None)

class MultiHeadAttention(nn.Module):
    def __init__(self,n_heads,d_model):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.W_out = nn.Linear(d_model,d_model)

    def split_head(self,x):
        batch_size,seq_len,_=x.shape
        x = x.view(
            batch_size,seq_len,
            self.n_heads,
            self.d_k
        )
        return x.transpose(1,2)

    def combine_heads(self,x):
        batch_size = x.size(0)
        return x.transpose(1,2).contiguous().view(batch_size,-1,self.d_model)

    def forward(self,Q,K,V,mask=None):
        Q = self.split_head(self.W_q(Q))
        K = self.split_head(self.W_k(K))
        V = self.split_head(self.W_v(V))

        output = scaled_dot_product_attention(Q,K,V,mask)
        output = self.combine_heads(output)
        output = self.W_out(output)
        return output

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len,d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *(-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe',pe)

    def forward(self,x):
        return x + self.pe[:,:x.size(1),:]

class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model,d_ff)
        self.fc2 = nn.Linear(d_ff,d_model)

    def forward(self,x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x

class EncoderLayer(nn.Module):
    def __init__(self,d_model,n_heads,d_ff,dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(n_heads,d_model)
        self.ffn = FeedForward(d_model,d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self,x,mask = None):
        attn_output= self.mha(x,x,x,mask)
        x = self.norm1(x + self.dropout1(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        return x

class Encoder(nn.Module):
    def __init__(self,vocab_size,d_model,n_heads,num_layers,d_ff,pad_id=0,dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size,d_model,padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model,n_heads,d_ff,dropout) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self,x,mask = None):
        x = self.embedding(x)*math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x,mask)

        return x

class Transformer(nn.Module):
    def __init__(self,vocab_size,d_model=64,n_heads=4,num_layers=2,d_ff=128,pad_id=0,dropout=0.1,num_classes=2):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = Encoder(vocab_size,d_model,n_heads,num_layers,d_ff,pad_id)
        self.fc = nn.Linear(d_model,num_classes)

    def make_pad_mask(self,x):
        return (x != self.pad_id).unsqueeze(1).unsqueeze(2)

    def forward(self,x):
        pda_mask = self.make_pad_mask(x)
        h = self.encoder(x,pda_mask)
        valid = (x != self.pad_id).unsqueeze(-1).to(h.dtype)
        feature_sum = (h*valid).sum(dim=1)
        valid_sum = valid.sum(dim=1).clamp(min=1)
        sentence_features = feature_sum / valid_sum
        logits = self.fc(sentence_features)
        return logits

def tokenize(text):
    text = " ".join(text.split())
    words = jieba.lcut(text)
    return words

def build_vocab(data):
    vocab = {
        "<PAD>":0,
        "<UNK>":1
    }

    for text,label in data:
        words = tokenize(text)
        for word in words:
            if word not in vocab:
                vocab[word] = len(vocab)

    return vocab

def preprocess(text,vocab,max_len):
    words = tokenize(text)
    tokens = [
        vocab.get(word,vocab["<UNK>"])
        for word in words
    ]
    if not tokens:
        tokens = [vocab["<UNK>"]]
    tokens = tokens[:max_len]
    tokens += [vocab["<PAD>"]]*(max_len-len(tokens))
    return tokens

if __name__=="__main__":
    data = [
        ("我非常喜欢这部电影",1),
        ("这部电影很难看",0),
    ]
    vocab = build_vocab(data)
    MAX_LEN = 10
    print("词表：",vocab)
    print("分词结果：",tokenize("我非常喜欢这部电影"))

    X = torch.tensor([
        preprocess("我非常喜欢这部电影",vocab,MAX_LEN),
        preprocess("这部电影很难看",vocab,MAX_LEN),
    ],dtype=torch.long)

    model = Transformer(
        vocab_size=len(vocab),
        d_model=64,
        n_heads=4,
        num_layers=2,
        d_ff=128,
        num_classes=2
    )
    model.eval()

    with torch.no_grad():
        output = model(X)

    print("输入数据",X)
    print("输⼊形状:", X.shape)
    print("Padding Mask:\n", model.make_pad_mask(X))
    print("分类得分:\n", output)
    print("输出形状:", output.shape)
