import numpy as np
import os
import re
from tqdm import tqdm
import glob
import pandas as pd
import argparse

def csv2np(path):
    chunksize = 10**8
    bboxes = []
    centroids = []
    types = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        chunk_types = chunk.loc[:, "type"].values
        chunk_centroids = np.stack(
            [chunk.loc[:, "centroid_x"].values, chunk.loc[:, "centroid_y"].values],
            axis=1,
        )
        chunk_bboxes = np.stack(
            [
                np.stack(
                    [chunk.loc[:, "bboxes00"].values, chunk.loc[:, "bboxes01"].values],
                    axis=1,
                ),
                np.stack(
                    [chunk.loc[:, "bboxes10"].values, chunk.loc[:, "bboxes11"].values],
                    axis=1,
                ),
            ],
            axis=1,
        )

        bboxes.append(chunk_bboxes)
        centroids.append(chunk_centroids)
        types.append(chunk_types)

    bboxes = np.concatenate(bboxes)
    centroids = np.concatenate(centroids)
    types = np.concatenate(types)
    return bboxes, centroids, types


def construct_output_file(json_path, output_dir):
    tcga_id_re = re.compile(r"TCGA-..-....-...-..-...")
    m = tcga_id_re.search(json_path)
    if m:
        tcga_id = m.group(0)
    else:
        raise Exception("Invalid tcga ID")

    return output_dir + tcga_id + "/nuclei.npz"


def save_nuclei(out_file, centroids, bboxes, types):
    os.makedirs(os.path.dirname(out_file))
    np.savez(out_file, bboxes=bboxes, centroids=centroids, types=types)


def is_diagnostic(path):
    tcga_id_re = re.compile(r"TCGA-..-....-...-..-...")
    m = tcga_id_re.search(path)
    if m:
        return m.group(0)[:-1][20] == "D"
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", "Directory of hovernet output")
    parser.add_argument("feature_dir", "Directory of features for graph")
    args = parser.parse_args()
    wsi_directory = [
        p for p in glob.glob(args.input_dir + "*/*_nuclei.csv") if is_diagnostic(p)
    ]
    print(len(wsi_directory))
    print(wsi_directory[:3])
    for path in tqdm(wsi_directory):
        if os.path.getsize(path) == 0:
            continue
        out_path = construct_output_file(path, args.feature_dir)
        if os.path.exists(out_path):
            continue
        bbox, centroid, c_type = csv2np(path)
        if bbox is None:
            print(f"Empty files for {path}")
            continue
        save_nuclei(out_path, centroid, bbox, c_type)

