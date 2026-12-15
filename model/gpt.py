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

		self.ln_final = nn.LayerNorm(d_model)
		self.head = nn.Linear(d_model,vocab_size,bias=False)
		self.head.weight = self.embedding.token_embedding.weight

		self.apply(self._init_weights)
		
	def _init_weights(self, module):
		if isinstance(module, (nn.Linear, nn.Embedding)):
			nn.init.normal_(module.weight, mean=0.0, std=0.02)

			if isinstance(module, nn.Linear) and module.bias is not None:
				nn.init.zeros_(module.bias)
	
	def forward(self,x):

		x = self.embedding(x)
		x = self.blocks(x)
		x = self.ln_final(x)

		return self.head(x)
	