# ImageZipDataset

A PyTorch `Dataset` that reads images directly from a ZIP archive, driven by a
metadata table (file path inside the archive + label). No unpacking needed, which
keeps millions of small TIFF/PNG files manageable on network storage.

## Installation

```bash
pip install "git+https://github.com/CeadeS/ImageZipDataset@v0.1.0"
```

## Usage

```python
import pandas as pd
from zipdataset import ImageZipDataset

train = ImageZipDataset(
    "images.zip",                 # archive
    info_path="metadata.pkl",      # table with one row per image
    load_fn=lambda p, delimiter: pd.read_pickle(p),   # default: pd.read_csv(p, delimiter='\t')
    f_key="filename",              # column: path inside the archive
    l_key="label",                 # column: integer class label
    split="train",                 # 'train' or 'val'
    eval_proportion=0.05,          # fraction held out for 'val'
    random_seed=3,                 # same seed -> same split for 'train' and 'val'
)
image, label = train[0]
```

- `load_sample(file_obj)` turns an opened archive member into a sample; the default
  opens it with Pillow as RGB. Pass your own loader for e.g. multi-channel TIFFs.
- `transform` / `target_transform` work as in `torchvision`.
- `return_indexes=True` returns `(sample, (label, row_index))`, where `row_index` is
  the row in the metadata table, so predictions can be joined back to the metadata.
- `n_crossval` / `n_crossval_split` select a fold for k-fold cross-validation instead of
  the `eval_proportion` split.
- `custom_split_method` accepts a callable that sets `dataset.indices` itself.

The archive is opened lazily in each worker, so the dataset can be used with
`DataLoader(num_workers > 0)`.

## License

ISC, see [LICENSE](LICENSE).
