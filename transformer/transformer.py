import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
	def __init__(self, d_model, num_heads, dropout=0.1):
		super().__init__()
		assert d_model % num_heads == 0
		self.d_model = d_model
		self.num_heads = num_heads
		self.d_k = d_model // num_heads
		self.q_linear = nn.Linear(d_model, d_model)
		self.k_linear = nn.Linear(d_model, d_model)
		self.v_linear = nn.Linear(d_model, d_model)
		self.out = nn.Linear(d_model, d_model)
		self.dropout = nn.Dropout(dropout)

	def forward(self, q, k, v, mask=None):
		bs = q.size(0)
		# 线性变换并分头
		q = self.q_linear(q).view(bs, -1, self.num_heads, self.d_k).transpose(1,2)
		k = self.k_linear(k).view(bs, -1, self.num_heads, self.d_k).transpose(1,2)
		v = self.v_linear(v).view(bs, -1, self.num_heads, self.d_k).transpose(1,2)
		# 注意力
		scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
		if mask is not None:
			scores = scores.masked_fill(mask == 0, float('-inf'))
		attn = F.softmax(scores, dim=-1)
		attn = self.dropout(attn)
		context = torch.matmul(attn, v)
		context = context.transpose(1,2).contiguous().view(bs, -1, self.d_model)
		return self.out(context)

class PositionwiseFeedForward(nn.Module):
	def __init__(self, d_model, d_ff, dropout=0.1):
		super().__init__()
		self.linear1 = nn.Linear(d_model, d_ff)
		self.linear2 = nn.Linear(d_ff, d_model)
		self.dropout = nn.Dropout(dropout)

	def forward(self, x):
		return self.linear2(self.dropout(F.relu(self.linear1(x))))

class EncoderLayer(nn.Module):
	def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
		super().__init__()
		self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
		self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
		self.norm1 = nn.LayerNorm(d_model)
		self.norm2 = nn.LayerNorm(d_model)
		self.dropout1 = nn.Dropout(dropout)
		self.dropout2 = nn.Dropout(dropout)

	def forward(self, src, src_mask=None):
		# 自注意力+残差
		src2 = self.self_attn(src, src, src, src_mask)
		src = self.norm1(src + self.dropout1(src2))
		# 前馈+残差
		src2 = self.ff(src)
		src = self.norm2(src + self.dropout2(src2))
		return src

class DecoderLayer(nn.Module):
	def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
		super().__init__()
		self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
		self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
		self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
		self.norm1 = nn.LayerNorm(d_model)
		self.norm2 = nn.LayerNorm(d_model)
		self.norm3 = nn.LayerNorm(d_model)
		self.dropout1 = nn.Dropout(dropout)
		self.dropout2 = nn.Dropout(dropout)
		self.dropout3 = nn.Dropout(dropout)

	def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
		# Masked Self-Attention + 残差
		tgt2 = self.self_attn(tgt, tgt, tgt, tgt_mask)
		tgt = self.norm1(tgt + self.dropout1(tgt2))
		# Cross Attention + 残差
		tgt2 = self.cross_attn(tgt, memory, memory, memory_mask)
		tgt = self.norm2(tgt + self.dropout2(tgt2))
		# 前馈+残差
		tgt2 = self.ff(tgt)
		tgt = self.norm3(tgt + self.dropout3(tgt2))
		return tgt

class Encoder(nn.Module):
	def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
		super().__init__()
		self.layers = nn.ModuleList([
			EncoderLayer(d_model, num_heads, d_ff, dropout)
			for _ in range(num_layers)
		])

	def forward(self, src, src_mask=None):
		for layer in self.layers:
			src = layer(src, src_mask)
		return src

class Decoder(nn.Module):
	def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
		super().__init__()
		self.layers = nn.ModuleList([
			DecoderLayer(d_model, num_heads, d_ff, dropout)
			for _ in range(num_layers)
		])

	def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
		for layer in self.layers:
			tgt = layer(tgt, memory, tgt_mask, memory_mask)
		return tgt
