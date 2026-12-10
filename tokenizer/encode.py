
from itertools import chain

t0 = time.time()
pattern = re.compile(
		r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
		)
chunks_list = []
for text in dataset['validation']['text'][:1000]:
	chunks_list.append(pattern.findall(text))
chunks_byte_list = []
for chunks in chunks_list:
	 chunks_byte_list.append([text_to_bytes(chunk) for chunk in chunks])
# chunk_bytes = [text_to_bytes(chunk) for chunk in chunks]

tokenized_chunks_list = []
for chunks_byte in chunks_byte_list:
	tokenized_chunks = []
	for chunk_byte in chunks_byte:
		while 1:
			merge_order = dict()
			# print(chunk_byte)
			for i in range(len(chunk_byte)-1):
				pair = (chunk_byte[i],chunk_byte[i+1])

				value = merges.get(pair)
				if value:
					merge_order[pair] = merges.get(pair)
					# print(pair)

			if not merge_order:
				break
				
			pair_min,value = min(merge_order.items(),key=lambda x:x[1])
			i = 0
			while i < (len(chunk_byte)-1):
				pair = (chunk_byte[i],chunk_byte[i+1])
				# print(pair)
				if pair == pair_min:
					chunk_byte = chunk_byte[:i] + [value] + chunk_byte[i+2:]
					i -= 1
				i += 1
		tokenized_chunks.append(chunk_byte)
	# tokenized_chunks_list.append(tokenized_chunks)
	tokenized_chunks = list(chain.from_iterable(tokenized_chunks))
	tokenized_chunks.append(256)
	tokenized_chunks_list.append(tokenized_chunks)

refined_text = ''.join([vocab[id_].decode() for tokenized_chunks in tokenized_chunks_list for id_ in tokenized_chunks])

t1 = time.time()
print(t1-t0)