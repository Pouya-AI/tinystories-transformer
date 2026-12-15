import torch
import torch.nn as nn

class Attention(nn.Module):
	def __init__(self,d_model=128):
		super().__init__()

		self.scale = d_model ** -0.5
		self.qkv = nn.Linear(d_model,3*d_model)
		
	def forward(self,x):

		q,k,v = self.qkv(x).chunk(3,dim=-1)
		
		T = x.size(1)
		mask = torch.ones((T,T),dtype=torch.bool,device=x.device).tril()
		scores = (q @ k.transpose(-2,-1)) * self.scale
		scores = scores.masked_fill(~mask,float('-inf'))
		
		weights = torch.softmax(scores,dim=-1)
		
		return weights@v



class MultiHeadAttention(nn.Module):
	def __init__(self,d_model=128,n_heads=4,context_length=256,dropout_value=0.1):
		super().__init__()

		assert d_model % n_heads == 0

		self.qkv_linear = nn.Linear(d_model,3*d_model)
		self.out_linear = nn.Linear(d_model,d_model)
		self.dropout = nn.Dropout(dropout_value)

		self.n_heads = n_heads
		self.scale = (d_model//n_heads) ** -0.5

		self.register_buffer(
			'mask',
			torch.ones(context_length, context_length, dtype=torch.bool).tril(),
			persistent=False
		)


	def forward(self,x):

		B, T, C = x.shape
		
		q,k,v = self.qkv_linear(x).chunk(3,dim=-1)
		q = q.reshape(B, T, self.n_heads, -1).transpose(1,2)
		k = k.reshape(B, T, self.n_heads, -1).transpose(1,2)
		v = v.reshape(B, T, self.n_heads, -1).transpose(1,2)
		
		scores = (q @ k.transpose(-2,-1)) * self.scale
		scores = scores.masked_fill(~self.mask[:T, :T],float('-inf'))
		weights = self.dropout(scores.softmax(dim=-1))
		
		attention = weights @ v
		attention = attention.transpose(1,2).flatten(-2)

		return self.out_linear(attention)