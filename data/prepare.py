#%%
import random
import numpy as np
import numpy as np
import re
from datasets import DatasetDict, load_from_disk
import yaml
#%%
def random_samples(dataset,n_samples=3,label='train'):
	len_dataset = len(dataset[label])
	idataset = random.sample(range(len_dataset),n_samples)
	return dataset['train'][idataset]


def drop_empties(dataset):
    return dataset.filter(
        lambda b: [bool(t.strip()) for t in b["text"]],
        batched=True,
        batch_size=10000,
        num_proc=18
    )

def word_count(dataset):
    for key, ds in dataset.items():
        if "num_words" not in ds.column_names:
            dataset[key] = ds.map(
                lambda b: {"num_words": [len(t.split()) for t in b["text"]]},
                batched=True,
                batch_size=10000,
                num_proc=18
            )
    return dataset

def describe_dist(a, save=False):
    a = np.asarray(a)
    s = {"min": a.min(), "5th": np.percentile(a, 5, method="higher"), "median": np.median(a),
         "95th": np.percentile(a, 95, method="higher"), "max": a.max()}
    if save:
        open("data/stats.txt", "w").write("\n".join(f"{k}: {v}" for k, v in s.items()))
    return s


def clean_whitespace(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()

def clean_column(dataset, column, function):
	for key in dataset.keys():
		dataset[key] = dataset[key].map(lambda clean: {column:function(clean[column])})
	return dataset

def dedup(split, col="text"):
    seen = set()
    keep = [i for i, t in enumerate(split[col]) if not (t in seen or seen.add(t))]
    return split.select(keep)

def remove_val_overlap(dataset, col="text"):
    val = set(dataset["validation"][col])

    dataset["train"] = dataset["train"].filter(
        lambda b: [t not in val for t in b[col]],
        batched=True,
        batch_size=10000,
        num_proc=18
    )

    return dataset
#%%
def main():
	cfg = yaml.safe_load(open("configs/debug.yaml"))
	print('load from disk')
	dataset = load_from_disk("data/raw") 

	print('clean column')
	dataset = clean_column(dataset, "text", clean_whitespace)	
	print('filter')
	dataset = dataset.filter(
		lambda x: x["text"].isascii(),
		num_proc=18
	)
	print('drop empties')
	dataset = drop_empties(dataset)
	dataset = DatasetDict({k: dedup(v) for k, v in dataset.items()})
	print('delete val overlap')
	dataset = remove_val_overlap(dataset)
	print('word count')
	dataset = word_count(dataset)
	print(describe_dist(dataset["train"]["num_words"], save=True))
	print('split validation test')
	s = dataset["validation"].train_test_split(test_size=0.5, seed=cfg["data"]["seed"])
	dataset["validation"], dataset["test"] = s["train"], s["test"]
	print('saving')
	dataset.save_to_disk("data/processed")

#%%
if __name__ == "__main__":
    main()
# %%
