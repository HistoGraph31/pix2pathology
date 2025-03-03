import os
from pathlib import Path
import torch
import numpy as np
from torch_geometric.data import Data
import pandas as pd
import tqdm
import re

from src.utils import (
    merge_nodes,
    load_file_to_torch,
    save_file,
    get_mapping,
    get_grouped_edges,
)


def get_valid_samples(dir, features=["cnn", "nuclei", "radiomics", "handcrafted"]):
    tcga_id = os.path.basename(dir)
    assert len(tcga_id) == 23, "Invalid tcga_id: " + tcga_id

    # Only use diagnostic slides
    slide_type = tcga_id[-3]
    if slide_type != "D":
        return False

    if not os.path.exists(os.path.join(dir, "segments.npy")):
        return False
    if not os.path.exists(os.path.join(dir, "edge_index.pt")):
        return False
    if "cnn" in features and not os.path.exists(os.path.join(dir, "features.pt")):
        return False
    if "radiomics" in features and not os.path.exists(
        os.path.join(dir, "radiomics.npy")
    ):
        return False
    if "handcrafted" in features and not os.path.exists(
        os.path.join(dir, "handcrafted.npy")
    ):
        return False
    if "nuclei" in features and not os.path.exists(
        os.path.join(dir, "nuclei_features.npy")
    ):
        return False
    return True


def get_grouped_features(path, group_mapping, region_sizes):
    if os.path.exists(path):
        return load_file_to_torch(path)

    # if grouped features not exist, create them
    ungrouped_feature_path = path.parent.abosulte() / path.name
    ungrouped_features = load_file_to_torch(ungrouped_feature_path)
    grouped_features = merge_nodes(
        ungrouped_features, group_mapping, sizes=region_sizes
    )
    save_file(grouped_features, path)
    return grouped_features


def load_features(
    feature_type,
    path,
    group_mapping=None,
    sizes=None,
):
    features = []
    path = Path(path)
    if "cnn" in feature_type:
        feature_path = os.path.join(path, "features.pt")
        features.append(get_grouped_features(feature_path, group_mapping, sizes))
    if "handcrafted" in feature_type:
        handcrafted_path = os.path.join(path, "handcrafted.npy")
        features.append(get_grouped_features(handcrafted_path, group_mapping, sizes))
    if "nuclei" in feature_type:
        nuclei_path = os.path.join(path, "nuclei_features.npy")
        features.append(get_grouped_features(nuclei_path, group_mapping, sizes))
    if "radiomics" in feature_type:
        radiomics_path = os.path.join(path, "radiomics.npy")
        features.append(get_grouped_features(radiomics_path, group_mapping, sizes))

    if len(features) > 0:
        features = torch.cat(features, dim=1).to(dtype=torch.float32)
    else:
        print("Warning: Empty feature vector")
        features = torch.tensor([])
    return features


def read_graph(
    path,
    feature_type=["cnn"],
    group_by=[],
    group_similarity=1.0,
    merge_strategy="size",
):
    # Load base edge index in any case, since it might be required for grouping and takes no time
    edge_ix = torch.load(os.path.join(path, "edge_index.pt"), weights_only=True)

    mapping = None
    region_sizes = None
    if group_similarity < 1.0:
        group_features = load_features(group_by, path)
        group_features = (group_features - torch.mean(group_features, dim=0)) / (
            torch.std(group_features, dim=0) + 1e-10
        )
        # setup directory for grouped data
        group_path = os.path.join(
            path, f"{'_'.join(sorted(group_by))}_{group_similarity}"
        )
        os.makedirs(group_path, exist_ok=True)
        mapping = get_mapping(
            os.path.join(group_path, "mapping.pkl"),
            group_features,
            edge_ix,
            group_similarity,
        )
        edge_ix, _ = get_grouped_edges(
            os.path.join(group_path, "edge_index.pt"), edge_ix, None, mapping
        )
        # Also load region sizes, or calculate them from segments
        if merge_strategy == "size":
            size_path = os.path.join(path, "region_sizes.npy")
            if os.path.exists(size_path):
                region_sizes = np.load(size_path)
            else:
                segments = np.load(os.path.join(path, "segments.npy"))
                seg_indices = torch.from_numpy(np.unique(segments)).cuda()
                region_sizes = torch.zeros((seg_indices.shape[0]))
                segments_torch = torch.from_numpy(segments).cuda()
                for i in seg_indices:
                    region_sizes[i] = (segments_torch == i).sum()
                region_sizes = region_sizes.cpu().numpy()
                np.save(size_path, region_sizes)
        elif merge_strategy == "uniform":
            pass
        path = group_path

    features = load_features(
        feature_type, path, group_mapping=mapping, sizes=region_sizes
    )

    result = Data(
        x=features,
        edge_index=edge_ix,
    )
    return result, mapping


def get_paths_of_set(paths, set_type, config):
    label_csv = config["label_csv"]
    task = config["task"]

    tcga_id_re = re.compile(r"TCGA-..-....-...-..-...")
    tcga_ids = []
    for p in paths:
        m = tcga_id_re.search(os.path.basename(p))
        if m is not None:
            tcga_ids.append((p, m.group(0)))
    # patient_id,stage_label,stage_split_id
    df = pd.read_csv(label_csv, index_col=0)
    if task == "stage":
        result = {"paths": [], "label": []}
        if set_type == "test":
            for p, bn in tcga_ids:
                if bn[:12] in df.index and df.loc[bn[:12], "stage_split_id"] == 5.0:
                    result["paths"].append(p)
                    result["label"].append(int(df.loc[bn[:12], "stage_label"]))
            return result
        elif set_type == "train":
            for p, bn in tcga_ids:
                if bn[:12] in df.index and df.loc[bn[:12], "stage_split_id"] != 5.0:
                    result["paths"].append(p)
                    result["label"].append(int(df.loc[bn[:12], "stage_label"]))
            return result
    elif task == "survival":
        eps = 1e-6
        uncensored_patients = df[df["censorship"] == 0]
        disc_labels, q_bins = pd.qcut(
            uncensored_patients["survival_months"], q=4, retbins=True, labels=False
        )
        q_bins[-1] = df["survival_months"].max() + eps
        q_bins[0] = df["survival_months"].min() - eps
        disc_labels, q_bins = pd.cut(
            df["survival_months"],
            bins=q_bins,
            retbins=True,
            labels=False,
            right=False,
            include_lowest=True,
        )
        df.insert(2, "disc_label", disc_labels.values.astype(int))
        result = {"paths": [], "label": [], "event_time": [], "censorship": []}
        if set_type == "test":
            for p, bn in tcga_ids:
                if bn[:12] in df.index and df.loc[bn[:12], "survival_split_id"] == 5.0:
                    result["paths"].append(p)
                    result["label"].append(int(df.loc[bn[:12], "disc_label"]))
                    result["event_time"].append(int(df.loc[bn[:12], "survival_months"]))
                    result["censorship"].append(int(df.loc[bn[:12], "censorship"]))
            return result
        elif set_type == "train":
            for p, bn in tcga_ids:
                if bn[:12] in df.index and df.loc[bn[:12], "survival_split_id"] != 5.0:
                    result["paths"].append(p)
                    result["label"].append(int(df.loc[bn[:12], "disc_label"]))
                    result["event_time"].append(int(df.loc[bn[:12], "survival_months"]))
                    result["censorship"].append(int(df.loc[bn[:12], "censorship"]))
            return result
    raise NotImplementedError()


def get_fold_ixs(paths, config):
    label_csv = config["label_csv"]
    task = config["task"]

    tcga_id_re = re.compile(r"TCGA-..-....-...-..-...")
    tcga_ids = []
    for p in paths:
        m = tcga_id_re.search(os.path.basename(p))
        if m is not None:
            tcga_ids.append((p, m.group(0)))
    # patient_id,stage_label,stage_split_id
    df = pd.read_csv(label_csv, index_col=0)
    split_id_column = None
    if task == "stage":
        split_id_column = "stage_split_id"
    elif task == "survival":
        split_id_column = "survival_split_id"
    else:
        raise NotImplementedError()

    folds = [[] for _ in range(5)]
    for ix, (p, bn) in enumerate(tcga_ids):
        if (
            bn[:12] in df.index
            and df.loc[bn[:12], split_id_column] >= 0.0
            and df.loc[bn[:12], split_id_column] < 5.0
        ):
            folds[int(df.loc[bn[:12], split_id_column])].append(ix)

    fold_ix = []
    for i in range(5):
        train_ix = []
        for j in range(5):
            if i == j:
                continue
            train_ix.extend(folds[j])
        val_ix = folds[i]
        fold_ix.append((sorted(train_ix), val_ix))
    return fold_ix


class GraphWSIDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        path_details,
        config,
        noise=0.0,
        device=None,
    ):
        self.task = config["task"]
        self.feature_type = config["feature_type"]

        self.graphs = []
        self.paths = []
        self.merge_mappings = []
        self.y = []
        self.noise = noise
        self.group_by = config["group_by"]
        self.group_similarity = config["group_similarity"]
        self.device = device

        if self.task == "stage":
            self.n_classes = 4
        elif self.task == "survival":
            self.n_classes = 4
        else:
            raise Exception(f"Invalid task: {self.task}")
        self.label_distribution = torch.zeros(self.n_classes, device=device)
        self.c = []
        self.event_times = []

        for ix in tqdm.tqdm(range(len(path_details["paths"]))):
            y = int(path_details["label"][ix])
            p = path_details["paths"][ix]
            x, mapping = read_graph(
                p,
                self.feature_type,
                self.group_by,
                self.group_similarity,
                merge_strategy=config["merge_strategy"],
            )
            if x is None:
                continue
            self.merge_mappings.append(mapping)
            self.graphs.append(x.to(device))

            if "censorship" in path_details:
                self.c.append(path_details["censorship"][ix])
            if "event_time" in path_details:
                self.event_times.append(path_details["event_time"][ix])

            self.paths.append(p)
            self.y.append(y)
            self.label_distribution[y] += 1

        self.y = torch.tensor(self.y)
        self.c = torch.tensor(self.c)
        self.event_times = torch.tensor(self.event_times)
        self.label_distribution = torch.clamp(self.label_distribution, min=1)

        self.standard_mean = 0.0
        self.standard_std = 1.0

    def standardize(self, train_idx):
        # Calculate mean and standard deviation over train idx
        mean_sum = torch.zeros(self.graphs[0].x.shape[1], device="cuda")
        n_samples = 0
        for sample_ix in train_idx:
            sample = self.graphs[sample_ix]
            mean_sum += torch.sum(sample.x, dim=0)
            n_samples += sample.x.shape[0]
        self.standard_mean = mean_sum / n_samples

        var_sum = torch.zeros(self.graphs[0].x.shape[1], device="cuda")
        for sample_ix in train_idx:
            sample = self.graphs[sample_ix]
            var_sum += torch.sum((sample.x - self.standard_mean) ** 2, dim=0)
        self.standard_std = torch.sqrt(var_sum / n_samples)

    def get_label_distribution(self, indices=None):
        if indices is None:
            return self.label_distribution
        label_distribution = torch.zeros(self.n_classes, device=self.device)
        for ix in indices:
            label = self.y[ix].item()
            label_distribution[label] += 1

        return torch.clamp(label_distribution, min=1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        result = {
            "graph": self.graphs[idx],
            "y": self.y[idx],
        }
        if self.task == "survival":
            result["censorship"] = self.c[idx]
            result["event_time"] = self.event_times[idx]
        return result

    def add_noise(self, item):
        return item + torch.normal(0, self.noise, size=item.shape, device=item.device)
