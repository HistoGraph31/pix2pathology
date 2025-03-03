import os
import errno
import pickle
import torch
from collections import defaultdict
from pathlib import Path
import numpy as np


def load_file_to_torch(path: Path) -> torch.Tensor:
    if type(path) is not Path:
        path = Path(path)
    file_extension = path.suffix
    if file_extension == ".pt":
        return torch.load(path, weights_only=True)
    elif file_extension == ".npy":
        return torch.from_numpy(np.load(path))
    elif file_extension == ".pkl":
        with open(path, "rb") as f:
            data = pickle.load(f)
        return data

    raise NotImplementedError(f"Unknown file extension: {file_extension}")


def save_file(path, data):
    path = Path(path)
    if path.suffix == ".npy":
        np.save(path, data)
    elif path.suffix == ".pt":
        torch.save(data, path)  # why do they need to switch order?
    else:
        raise NotImplementedError("Unknown file type: ", path)


def merge_nodes(x, merge_mapping, sizes):
    # feature appropiate merging
    aggregation_methods = np.array(["avg"] * x.shape[1])
    if x.shape[1] == 18:  # handcrafted
        aggregation_methods[7] = "sum"  # size
    elif x.shape[1] == 77:  # nuclei
        for i in range(7):
            # nuclei_counts
            aggregation_methods[11 * i] = "sum"
            # min_area
            aggregation_methods[8 + 11 * i] = "min"
            # max_area
            aggregation_methods[9 + 11 * i] = "max"
    elif x.shape[1] == 93:
        aggregation_methods[4] = "sum"  # original_firstorder_energy
        aggregation_methods[8] = "max"  # original_firstorder_maximum
        aggregation_methods[12] = "min"  # original_firstorder_minimum
        aggregation_methods[13] = "max"  # original_firstorder_range
        aggregation_methods[45] = "sum"  # original_gldm_DependenceNonuniformity
        aggregation_methods[48] = "sum"  # original_gldm_GrayLevelNonUniformity
        aggregation_methods[55] = "min"  # original_gdlm_smallDependenceEmphasis
        aggregation_methods[58] = "sum"  # original_gdlm_graylevelNonUniformity
        aggregation_methods[67] = "sum"  # original_gdlm_RunLengthNonUniformity
        aggregation_methods[71] = "min"  # original_glrlm_shortRunEmphasis
        aggregation_methods[74] = "sum"  # original_glszm_GrayLevelNonUniformity
        aggregation_methods[82] = "sum"  # original_glzsm_SizeZoneNonUniformity
        aggregation_methods[86] = "min"  # original_glzsm_SmallAreaLowGrayLevelEmphasis
        aggregation_methods[88] = "min"  # original_glzsm_ZonePercentage
        aggregation_methods[90] = "sum"  # original_glzsm_Busyness
    else:
        raise NotImplementedError(
            f"Merge nodes operation is not implemented for data of shape {x.shape[1]}"
        )

    new_idx = max(list(merge_mapping.values())) + 1
    # Create new node features by averaging merged nodes
    avg_mask = torch.from_numpy(aggregation_methods == "avg").to(device=x.device)
    sum_mask = torch.from_numpy(aggregation_methods == "sum").to(device=x.device)
    min_mask = torch.from_numpy(aggregation_methods == "min").to(device=x.device)
    max_mask = torch.from_numpy(aggregation_methods == "max").to(device=x.device)

    new_x_avg = torch.zeros((new_idx, int(avg_mask.sum())), device=x.device)
    group_sizes = torch.zeros(new_idx, device=x.device)
    new_x_sum = torch.zeros((new_idx, int(sum_mask.sum())), device=x.device)
    new_x_min = torch.ones((new_idx, int(min_mask.sum())), device=x.device) * torch.inf
    new_x_max = torch.ones((new_idx, int(max_mask.sum())), device=x.device) * (
        -torch.inf
    )
    new_x = torch.zeros((new_idx, x.size(1)), device=x.device)

    for old_idx, new_idx in merge_mapping.items():
        new_x_avg[new_idx] += x[old_idx][avg_mask] * sizes[old_idx]
        group_sizes[new_idx] += sizes[old_idx]
        new_x_sum[new_idx] += x[old_idx][sum_mask]
        new_x_min[new_idx] = torch.min(new_x_min[new_idx], x[old_idx][min_mask])
        new_x_max[new_idx] = torch.max(new_x_max[new_idx], x[old_idx][max_mask])

    new_x[:, avg_mask] = new_x_avg / group_sizes.unsqueeze(1)
    new_x[:, sum_mask] = new_x_sum
    new_x[:, min_mask] = new_x_min
    new_x[:, max_mask] = new_x_max
    return new_x


def cos_similarity_adj(x, edge_index):
    x_normalized = torch.nn.functional.normalize(x, p=2, dim=1)

    row, col = edge_index
    x_source = x_normalized[row]
    x_target = x_normalized[col]

    similarities = torch.sum(x_source * x_target, dim=1)
    return similarities


def create_mapping(x, edge_index, similarity_threshold):
    similarities = cos_similarity_adj(x, edge_index)
    merge_pairs = torch.nonzero(similarities > similarity_threshold).squeeze()

    merge_groups = defaultdict(set)
    node_to_group = {}
    next_group_id = 0
    for idx in merge_pairs:
        src, dst = edge_index[:, idx]
        src, dst = src.item(), dst.item()

        src_group = node_to_group.get(src)
        dst_group = node_to_group.get(dst)

        if src_group is None and dst_group is None:
            # Create new group
            merge_groups[next_group_id] = {src, dst}
            node_to_group[src] = next_group_id
            node_to_group[dst] = next_group_id
            next_group_id += 1
        elif src_group is not None and dst_group is None:
            # Add dst to src's group
            merge_groups[src_group].add(dst)
            node_to_group[dst] = src_group
        elif dst_group is not None and src_group is None:
            # Add src to dst's group
            merge_groups[dst_group].add(src)
            node_to_group[src] = dst_group
        elif src_group != dst_group:
            # Merge groups
            merge_groups[src_group].update(merge_groups[dst_group])
            for node in merge_groups[dst_group]:
                node_to_group[node] = src_group
            del merge_groups[dst_group]

    # Create mapping from old to new indices
    merge_mapping = {}
    new_idx = 0

    # First, handle merged nodes
    for group in merge_groups.values():
        for old_idx in group:
            merge_mapping[old_idx] = new_idx
        new_idx += 1

    # Then, handle remaining nodes
    for i in range(x.size(0)):
        if i not in merge_mapping:
            merge_mapping[i] = new_idx
            new_idx += 1

    return merge_mapping


def get_mapping(file, group_features, edge_index, similarity):
    # Caching wrapper for create_mapping
    if os.path.exists(file):
        with open(file, "rb") as f:
            merge_mapping = pickle.load(f)
    else:
        merge_mapping = create_mapping(group_features, edge_index, similarity)
        with open(file, "wb") as f:
            pickle.dump(merge_mapping, f, protocol=-1)
    return merge_mapping


def get_grouped_edges(file, edge_index, edge_weight, merge_mapping):
    if os.path.exists(file):
        edge_data = load_file_to_torch(file)
        new_edge_index, new_edge_weight = edge_data
    else:
        new_edges = defaultdict(float)
        for i in range(edge_index.size(1)):
            src, dst = edge_index[:, i]
            src_new = merge_mapping[src.item()]
            dst_new = merge_mapping[dst.item()]

            if src_new != dst_new:
                edge_key = (min(src_new, dst_new), max(src_new, dst_new))
                if edge_weight is not None:
                    new_edges[edge_key] += edge_weight[i].item()

        # Convert new edges to tensor format
        if new_edges:
            new_edge_index = torch.tensor(list(new_edges.keys())).t()
            new_edge_weight = torch.tensor(list(new_edges.values()))
        else:
            new_edge_index = torch.zeros(
                (2, 0), dtype=torch.long, device=edge_index.device
            )
            if edge_weight is not None:
                new_edge_weight = torch.zeros(0, device=edge_weight.device)
            else:
                new_edge_weight = None

        save_file(file, [new_edge_index, new_edge_weight])
    return new_edge_index, new_edge_weight

def find_model_name(model_name):
    suffix = 0
    file_created = False
    while not file_created:
        while os.path.exists(f"models/{model_name}_{suffix}.pth"):
            suffix += 1
        model_name = f"{model_name}_{suffix}"
        try:
            # Try to create the file with O_EXCL flag - fails if file exists
            fd = os.open(
                f"models/{model_name}.pth", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
            )
            os.close(fd)
            file_created = True
        except OSError as e:
            if e.errno == errno.EEXIST:
                continue
            else:
                raise
    return model_name

# https://github.com/Vishwesh4/DGNN/blob/master/Trainer/utils/utils.py
def nll_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1)  # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float()  # censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(
            1 - hazards, dim=1
        )  # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat(
        [torch.ones_like(c), S], 1
    )  # S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    # h[y] = h(1)
    # S[1] = S(1)
    uncensored_loss = -(1 - c) * (
        torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps))
        + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps))
    )
    censored_loss = -c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss


# https://github.com/Vishwesh4/DGNN/blob/master/Trainer/utils/utils.py
class NLLSurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return nll_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return nll_loss(hazards, S, Y, c, alpha=alpha)


def get_correlated_features_mask(corr_threshold):
    if corr_threshold == 1.0:
        return torch.ones(188, dtype=torch.bool)
    elif corr_threshold == 0.99:
        corr099_mask = torch.ones(188, dtype=torch.bool)
        corr099_mask[103] = 0  # original_firstorder_Mean
        corr099_mask[32] = 0  # nolabe_5p_area
        corr099_mask[33] = 0  # nolabe_25p_area
        corr099_mask[34] = 0  # nolabe_50p_area
        corr099_mask[35] = 0  # nolabe_75p_area
        corr099_mask[36] = 0  # nolabe_95p_area
        corr099_mask[45] = 0  # neopla_50p_area
        corr099_mask[46] = 0  # neopla_75p_area
        corr099_mask[56] = 0  # inflam_50p_area
        corr099_mask[57] = 0  # inflam_75p_area
        corr099_mask[54] = 0  # inflam_5p_area
        corr099_mask[58] = 0  # inflam_95p_area
        corr099_mask[65] = 0  # connec_5p_area
        corr099_mask[78] = 0  # necros_50p_area
        corr099_mask[79] = 0  # necros_75p_area
        corr099_mask[76] = 0  # necros_5p_area
        corr099_mask[80] = 0  # necros_95p_area
        corr099_mask[89] = 0  # no-neo_50p_area
        corr099_mask[90] = 0  # no-neo_75p_area
        corr099_mask[87] = 0  # no-neo_5p_area
        corr099_mask[91] = 0  # no-neo_95p_area
        corr099_mask[136] = 0  # original_glcm_SumSquares
        corr099_mask[142] = 0  # original_gldm_GrayLevelVariance
        corr099_mask[129] = 0  # original_glcm_JointAverage
        corr099_mask[143] = 0  # original_gldm_HighGrayLevelEmphasis
        corr099_mask[110] = 0  # original_firstorder_TotalEnergy
        corr099_mask[123] = 0  # original_glcm_Idm
        return corr099_mask
    elif corr_threshold == 0.95:
        corr095_mask = torch.ones(188, dtype=torch.bool)
        corr095_mask[103] = 0  # original_firstorder_Mean
        corr095_mask[32] = 0  # nolabe_5p_area
        corr095_mask[33] = 0  # nolabe_25p_area
        corr095_mask[34] = 0  # nolabe_50p_area
        corr095_mask[35] = 0  # nolabe_75p_area
        corr095_mask[36] = 0  # nolabe_95p_area
        corr095_mask[45] = 0  # neopla_50p_area
        corr095_mask[46] = 0  # neopla_75p_area
        corr095_mask[56] = 0  # inflam_50p_area
        corr095_mask[57] = 0  # inflam_75p_area
        corr095_mask[54] = 0  # inflam_5p_area
        corr095_mask[58] = 0  # inflam_95p_area
        corr095_mask[65] = 0  # connec_5p_area
        corr095_mask[78] = 0  # necros_50p_area
        corr095_mask[79] = 0  # necros_75p_area
        corr095_mask[76] = 0  # necros_5p_area
        corr095_mask[80] = 0  # necros_95p_area
        corr095_mask[89] = 0  # no-neo_50p_area
        corr095_mask[90] = 0  # no-neo_75p_area
        corr095_mask[87] = 0  # no-neo_5p_area
        corr095_mask[91] = 0  # no-neo_95p_area
        corr095_mask[136] = 0  # original_glcm_SumSquares
        corr095_mask[142] = 0  # original_gldm_GrayLevelVariance
        corr095_mask[129] = 0  # original_glcm_JointAverage
        corr095_mask[143] = 0  # original_gldm_HighGrayLevelEmphasis
        corr095_mask[110] = 0  # original_firstorder_TotalEnergy
        corr095_mask[123] = 0  # original_glcm_Idm
        corr095_mask[3] = 0  # median_r
        corr095_mask[4] = 0  # median_g
        corr095_mask[5] = 0  # median_b
        corr095_mask[1] = 0  # mean_g
        corr095_mask[2] = 0  # mean_b
        corr095_mask[104] = 0  # original_firstorder_Median
        corr095_mask[108] = 0  # original_firstorder_RootMeanSquared
        corr095_mask[95] = 0  # original_firstorder_10Percentile
        corr095_mask[15] = 0  # mean_l
        corr095_mask[23] = 0  # all_50p_area
        corr095_mask[24] = 0  # all_75p_area
        corr095_mask[25] = 0  # all_95p_area
        corr095_mask[20] = 0  # all_std_area
        corr095_mask[37] = 0  # nolabe_min_area
        corr095_mask[38] = 0  # nolabe_max_area
        corr095_mask[44] = 0  # neopla_25p_area
        corr095_mask[47] = 0  # neopla_95p_area
        corr095_mask[43] = 0  # neopla_5p_area
        corr095_mask[55] = 0  # inflam_25p_area
        corr095_mask[60] = 0  # inflam_max_area
        corr095_mask[67] = 0  # connec_50p_area
        corr095_mask[68] = 0  # connec_75p_area
        corr095_mask[69] = 0  # connec_95p_area
        corr095_mask[77] = 0  # necros_25p_area
        corr095_mask[77] = 0  # necros_25p_area
        corr095_mask[88] = 0  # no-neo_25p_area
        corr095_mask[88] = 0  # no-neo_25p_area
        corr095_mask[93] = 0  # no-neo_max_area
        corr095_mask[88] = 0  # no-neo_25p_area
        corr095_mask[111] = 0  # original_firstorder_Uniformity
        corr095_mask[131] = 0  # original_glcm_JointEntropy
        corr095_mask[135] = 0  # original_glcm_SumEntropy
        corr095_mask[107] = 0  # original_firstorder_RobustMeanAbsoluteDeviation
        corr095_mask[102] = 0  # original_firstorder_MeanAbsoluteDeviation
        corr095_mask[106] = 0  # original_firstorder_Range
        corr095_mask[153] = 0  # original_glrlm_GrayLevelVariance
        corr095_mask[113] = 0  # original_glcm_Autocorrelation
        corr095_mask[130] = 0  # original_glcm_JointEnergy
        corr095_mask[158] = 0  # original_glrlm_LowGrayLevelRunEmphasis
        corr095_mask[162] = 0  # original_glrlm_RunPercentage
        corr095_mask[144] = 0  # original_gldm_LargeDependenceEmphasis
        corr095_mask[139] = 0  # original_gldm_DependenceNonUniformityNormalized
        corr095_mask[154] = 0  # original_glrlm_HighGrayLevelRunEmphasis
        return corr095_mask
    raise NotImplementedError(f"Invlaid correlation threshold of {corr_threshold}")


def feature_labels(feature_type: list):
    labels = []
    if "cnn" in feature_type:
        labels.extend([f"cnn_f{i}" for i in range(512)])
    if "handcrafted" in feature_type:
        labels.extend(
            [
                "mean_r",
                "mean_g",
                "mean_b",
                "median_r",
                "median_g",
                "median_b",
                "mean",
                "size",
                "ratio_bright",
                "ratio_dark",
                "10_dark",
                "10_bright",
                "mean_h",
                "mean_s",
                "mean_v",
                "mean_l",
                "mean_a",
                "mean_(la)b",
            ]
        )
    if "nuclei" in feature_type:
        names = ["all", "nolabe", "neopla", "inflam", "connec", "necros", "no-neo"]
        metrics = [
            "count",
            "mean_area",
            "std_area",
            "5p_area",
            "25p_area",
            "50p_area",
            "75p_area",
            "95p_area",
            "min_area",
            "max_area",
            "density",
        ]
        labels.extend([f"{name}_{metric}" for name in names for metric in metrics])
    if "radiomics" in feature_type:
        labels.extend(
            [
                "original_firstorder_10Percentile",
                "original_firstorder_90Percentile",
                "original_firstorder_Energy",
                "original_firstorder_Entropy",
                "original_firstorder_InterquartileRange",
                "original_firstorder_Kurtosis",
                "original_firstorder_Maximum",
                "original_firstorder_MeanAbsoluteDeviation",
                "original_firstorder_Mean",
                "original_firstorder_Median",
                "original_firstorder_Minimum",
                "original_firstorder_Range",
                "original_firstorder_RobustMeanAbsoluteDeviation",
                "original_firstorder_RootMeanSquared",
                "original_firstorder_Skewness",
                "original_firstorder_TotalEnergy",
                "original_firstorder_Uniformity",
                "original_firstorder_Variance",
                "original_glcm_Autocorrelation",
                "original_glcm_ClusterProminence",
                "original_glcm_ClusterShade",
                "original_glcm_ClusterTendency",
                "original_glcm_Contrast",
                "original_glcm_Correlation",
                "original_glcm_DifferenceAverage",
                "original_glcm_DifferenceEntropy",
                "original_glcm_DifferenceVariance",
                "original_glcm_Id",
                "original_glcm_Idm",
                "original_glcm_Idmn",
                "original_glcm_Idn",
                "original_glcm_Imc1",
                "original_glcm_Imc2",
                "original_glcm_InverseVariance",
                "original_glcm_JointAverage",
                "original_glcm_JointEnergy",
                "original_glcm_JointEntropy",
                "original_glcm_MCC",
                "original_glcm_MaximumProbability",
                "original_glcm_SumAverage",
                "original_glcm_SumEntropy",
                "original_glcm_SumSquares",
                "original_gldm_DependenceEntropy",
                "original_gldm_DependenceNonUniformity",
                "original_gldm_DependenceNonUniformityNormalized",
                "original_gldm_DependenceVariance",
                "original_gldm_GrayLevelNonUniformity",
                "original_gldm_GrayLevelVariance",
                "original_gldm_HighGrayLevelEmphasis",
                "original_gldm_LargeDependenceEmphasis",
                "original_gldm_LargeDependenceHighGrayLevelEmphasis",
                "original_gldm_LargeDependenceLowGrayLevelEmphasis",
                "original_gldm_LowGrayLevelEmphasis",
                "original_gldm_SmallDependenceEmphasis",
                "original_gldm_SmallDependenceHighGrayLevelEmphasis",
                "original_gldm_SmallDependenceLowGrayLevelEmphasis",
                "original_glrlm_GrayLevelNonUniformity",
                "original_glrlm_GrayLevelNonUniformityNormalized",
                "original_glrlm_GrayLevelVariance",
                "original_glrlm_HighGrayLevelRunEmphasis",
                "original_glrlm_LongRunEmphasis",
                "original_glrlm_LongRunHighGrayLevelEmphasis",
                "original_glrlm_LongRunLowGrayLevelEmphasis",
                "original_glrlm_LowGrayLevelRunEmphasis",
                "original_glrlm_RunEntropy",
                "original_glrlm_RunLengthNonUniformity",
                "original_glrlm_RunLengthNonUniformityNormalized",
                "original_glrlm_RunPercentage",
                "original_glrlm_RunVariance",
                "original_glrlm_ShortRunEmphasis",
                "original_glrlm_ShortRunHighGrayLevelEmphasis",
                "original_glrlm_ShortRunLowGrayLevelEmphasis",
                "original_glszm_GrayLevelNonUniformity",
                "original_glszm_GrayLevelNonUniformityNormalized",
                "original_glszm_GrayLevelVariance",
                "original_glszm_HighGrayLevelZoneEmphasis",
                "original_glszm_LargeAreaEmphasis",
                "original_glszm_LargeAreaHighGrayLevelEmphasis",
                "original_glszm_LargeAreaLowGrayLevelEmphasis",
                "original_glszm_LowGrayLevelZoneEmphasis",
                "original_glszm_SizeZoneNonUniformity",
                "original_glszm_SizeZoneNonUniformityNormalized",
                "original_glszm_SmallAreaEmphasis",
                "original_glszm_SmallAreaHighGrayLevelEmphasis",
                "original_glszm_SmallAreaLowGrayLevelEmphasis",
                "original_glszm_ZoneEntropy",
                "original_glszm_ZonePercentage",
                "original_glszm_ZoneVariance",
                "original_ngtdm_Busyness",
                "original_ngtdm_Coarseness",
                "original_ngtdm_Complexity",
                "original_ngtdm_Contrast",
                "original_ngtdm_Strength",
            ]
        )
    if len(labels) == 0:
        raise Exception(f"Unknown feature_type: {feature_type}")
    return labels
