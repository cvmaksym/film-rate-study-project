# Movie rating from review text

A neural network reads a movie review in English and predicts a rating from 1 to 10.
It is trained on the [Daksh0505/IMDB-Reviews](https://huggingface.co/datasets/Daksh0505/IMDB-Reviews) dataset.

## Installation

```
pip install -r requirements.txt
```

## Usage

Run the scripts in numerical order:

| Command | What it does | What it creates |
|---|---|---|
| `python 1_download_data.py` | downloads the reviews | `data/imdb_reviews.jsonl` |
| `python 2_clean_data.py` | cleans the text, removes duplicates | `data/imdb_reviews_clear.jsonl` |
| `python 3_build_vocab.py` | builds a vocabulary of 10,000 words and word pairs | `models/vocab.json` |
| `python 4_vectorize_data.py` | converts reviews into vocabulary indices | `data/binary_vocab_final.jsonl` |
| `python 5_train.py` | trains the model | `models/best_model.pth` |
| `python 6_predict.py` | rates sample reviews and your own | |

If the model is already trained, you only need step 6 (and the two files in `models/`).

Previously generated files can be reused: move `vocab.json` and `best_model.pth` to `models/`, and the `.jsonl` files to `data/`.

If you rebuild the vocabulary (step 3), run steps 4 and 5 again so the model matches it.

## Project structure

```
1_… 6_        pipeline steps, run in order
core/         shared code
  config.py     paths and vocabulary size
  text.py       text cleaning and vocabulary matching
  model.py      neural network architecture
data/         datasets (created by the scripts)
models/       vocabulary and trained model
```
