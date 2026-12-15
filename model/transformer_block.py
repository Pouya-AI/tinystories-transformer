import torch.nn as nn
from model.attention import MultiHeadAttention


class TransformerBlock(nn.Module):
	def __init__(self,d_model=128,n_heads=4,context_length=256,dropout_value=0.1):
		super().__init__()

		self.ln1 = nn.LayerNorm(d_model)
		self.ln2 = nn.LayerNorm(d_model)

		self.multihead_attention = MultiHeadAttention(d_model=d_model,n_heads=n_heads,context_length=context_length)

		self.mlp = nn.Sequential(
			nn.Linear(d_model, 4*d_model),
			nn.GELU(),
			nn.Linear(4*d_model, d_model)
		)

		self.dropout = nn.Dropout(dropout_value)

	def forward(self,x):

		x = x + self.multihead_attention(self.ln1(x))
		x = x + self.dropout(self.mlp(self.ln2(x)))

		return x