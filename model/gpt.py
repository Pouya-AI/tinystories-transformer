from model.transformer_block import TransformerBlock
from model.embeddings import Embedding
import torch.nn as nn 


class GPT(nn.Module):
	def __init__(self, n_layers=4, vocab_size=8000,
	             d_model=128, n_heads=4,
				 context_length=256, dropout_value=0.1):
		super().__init__()

		self.embedding = Embedding(vocab_size=vocab_size,context_length=context_length,
		                           d_model=d_model,dropout_value=dropout_value)
		
		self.blocks = nn.Sequential(*[
			TransformerBlock(d_model=d_model,n_heads=n_heads,
			                 context_length=context_length,
							 dropout_value=dropout_value)
			for _ in range(n_layers)
		])

		self.dropout = nn.Dropout(dropout_value)
		self.head = nn.Linear(d_model,vocab_size)

	def forward(self,x):

		x = self.embedding(x)
		x = self.blocks(x)
		x = self.dropout(x)

		return self.head(x)