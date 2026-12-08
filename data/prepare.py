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
	
	empties = {'train':[], 'validation':[]}
	
	for key in empties.keys():
		dataset_temp = dataset[key]
		for i in range(len(dataset_temp)):
			if len(dataset_temp[i]['text'].split()) == 0:
				empties[key].append(i)
		dataset[key] = dataset_temp.select([i for i in range(len(dataset_temp)) if i not in empties[key]])
	
	return dataset


def word_count(dataset):
	for key in dataset.keys():
		if 'num_words' in dataset[key].column_names:
			print(f'num_words already exist in dataset {key}')
		else:
			dataset[key] = dataset[key].add_column('num_words',[len(sample.split()) for sample in dataset[key]['text']])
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
    keep = [i for i, t in enumerate(dataset["train"][col]) if t not in val]
    dataset["train"] = dataset["train"].select(keep)
    return dataset
#%%
def main():
    cfg = yaml.safe_load(open("configs/debug.yaml"))
    dataset = load_from_disk("data/raw") 

    dataset = clean_column(dataset, "text", clean_whitespace)
    dataset = drop_empties(dataset)
    dataset = DatasetDict({k: dedup(v) for k, v in dataset.items()})
    dataset = remove_val_overlap(dataset)
    dataset = word_count(dataset)
    print(describe_dist(dataset["train"]["num_words"], save=True))

    s = dataset["validation"].train_test_split(test_size=0.5, seed=cfg["data"]["seed"])
    dataset["validation"], dataset["test"] = s["train"], s["test"]
    dataset.save_to_disk("data/processed")

#%%
if __name__ == "__main__":
    main()
# %%

