from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _parse_value_list(text):
    values = []
    for item in text.split(","):
        item = item.strip()
        if not item or item == "?":
            values.append(np.nan)
        else:
            values.append(float(item))
    return np.asarray(values, dtype=np.float32)


def _pad_to_length(values, length):
    if len(values) == length:
        return values
    if len(values) == 0:
        return np.zeros(length, dtype=np.float32)
    return np.pad(values, (0, length - len(values)), mode="edge")


def _interpolate_missing(values):
    if not np.isnan(values).any():
        return values
    idx = np.arange(len(values))
    valid = ~np.isnan(values)
    if not valid.any():
        return np.zeros_like(values)
    values = values.copy()
    values[~valid] = np.interp(idx[~valid], idx[valid], values[valid])
    return values


def read_ts_file(path):
    metadata = {}
    rows = []
    labels = []
    in_data = False

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("@"):
                parts = line.split()
                key = parts[0].lower()
                metadata[key] = parts[1:]
                if key == "@data":
                    in_data = True
                continue
            if not in_data:
                continue

            fields = line.split(":")
            if len(fields) < 2:
                raise ValueError(f"Invalid .ts row in {path}: {line[:80]}")
            label = fields[-1].strip()
            dims = [_parse_value_list(field) for field in fields[:-1]]
            max_len = max(len(dim) for dim in dims)
            dims = [_interpolate_missing(_pad_to_length(dim, max_len)) for dim in dims]
            rows.append(np.stack(dims, axis=-1))
            labels.append(label)

    if not rows:
        raise ValueError(f"No data rows found in {path}")
    return rows, labels, metadata


class UEADataset(Dataset):
    def __init__(self, root_path, flag):
        self.root_path = Path(root_path)
        self.flag = flag.upper()
        dataset_name = self.root_path.name
        file_path = self.root_path / f"{dataset_name}_{self.flag}.ts"
        if not file_path.exists():
            raise FileNotFoundError(f"Cannot find UEA file: {file_path}")

        rows, labels, metadata = read_ts_file(file_path)
        class_names = metadata.get("@classlabel", [])
        if class_names and class_names[0].lower() in {"true", "false"}:
            class_names = class_names[1:]
        self.class_names = np.asarray(class_names or sorted(set(labels)))
        label_to_id = {label: i for i, label in enumerate(self.class_names)}

        self.data = [torch.from_numpy(row.astype(np.float32)) for row in rows]
        self.labels = [torch.tensor([label_to_id[label]], dtype=torch.long) for label in labels]
        self.max_seq_len = max(row.shape[0] for row in rows)
        self.num_channels = rows[0].shape[1]
        self.feature_df = np.zeros((sum(row.shape[0] for row in rows), self.num_channels), dtype=np.float32)

        self._standardize()

    def _standardize(self):
        stacked = np.concatenate([row.numpy() for row in self.data], axis=0)
        mean = np.nanmean(stacked, axis=0, keepdims=True)
        std = np.nanstd(stacked, axis=0, keepdims=True)
        std = np.where(std < np.finfo(np.float32).eps, 1.0, std)

        normalized = []
        for row in self.data:
            values = (row.numpy() - mean) / std
            normalized.append(torch.from_numpy(values.astype(np.float32)))
        self.data = normalized

    def __getitem__(self, index):
        return self.data[index], self.labels[index]

    def __len__(self):
        return len(self.data)


def collate_fn(batch, max_len=None):
    features, labels = zip(*batch)
    lengths = torch.tensor([x.shape[0] for x in features], dtype=torch.long)
    max_len = int(max_len or lengths.max().item())
    channels = features[0].shape[-1]

    x = torch.zeros(len(batch), max_len, channels, dtype=torch.float32)
    for i, item in enumerate(features):
        end = min(item.shape[0], max_len)
        x[i, :end, :] = item[:end, :]

    y = torch.stack(labels, dim=0)
    padding_mask = torch.arange(max_len).repeat(len(batch), 1).lt(lengths[:, None])
    return x, y, padding_mask


def build_uea_loader(args, flag):
    shuffle = flag.upper() == "TRAIN"
    dataset = UEADataset(root_path=args.root_path, flag=flag)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=lambda batch: collate_fn(batch, max_len=args.seq_len),
    )
    return dataset, loader
