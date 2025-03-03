import re
from glob import glob
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torchvision import transforms
from collections import OrderedDict
import numpy as np
import cv2
import openslide
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.affinity import scale
from shapely.ops import unary_union
from PIL import ImageDraw
import h5py
from datetime import datetime
import pickle

from run_utils.utils import convert_pytorch_checkpoint
from models.hovernet.net_desc import HoVerNet
from models.hovernet.post_proc import process

from infer_simple import load_model, postprocess

if __name__ == "__main__":
    import os
    import argparse
    import time
    from multiprocessing import Pool, cpu_count
    import csv

    parser = argparse.ArgumentParser(description="HoVer-Net postprocess script")
    parser.add_argument("slide_dir", type=str, help="Path to input WSI file")
    parser.add_argument(
        "output_dir",
        type=str,
        help="Directory to save output data (and temporary files)",
    )
    parser.add_argument(
        "--model_path",
        default="./hovernet_fast_pannuke_type_tf2pytorch.tar",
        type=str,
        help="Path to the model checkpoint",
    )
    parser.add_argument(
        "--nr_types",
        type=int,
        help="Number of nuclei types to predict. Dependent on model checkpoint.",
        default=6,
    )
    parser.add_argument(
        "--model_mode",
        type=str,
        default="fast",
        help="Model architecture. Dependent on model checkpoint.",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--nr_inference_workers",
        type=int,
        default=32,
        help="Number of workers to use for the pytorch DataLoader",
    )
    parser.add_argument(
        "--nr_post_proc_workers",
        type=int,
        default=64,
        help="Number of workers to use for postprocessing (recommended: use all cores)",
    )
    parser.add_argument("-o", "--offset", default=0, type=int)
    parser.add_argument("-r", "--range", default=10000, type=int)
    args = parser.parse_args()

    slide_files = glob(os.path.join(args.slide_dir, "*.svs"))
    slide_files = sorted(slide_files)[args.offset : args.offset + args.range]

    for input_slide in slide_files:
        slide_id, _ = os.path.splitext(os.path.basename(input_slide))
        longname = os.path.basename(input_slide)[:-4]
        basename = os.path.basename(input_slide).split(".")[0]
        output_dir = os.path.join(args.output_dir, basename)
        print(basename)
        if not os.path.exists(output_dir):
            continue

        # Open the slide for reading
        wsi = openslide.open_slide(input_slide)

        chunk_size = 3000
        chunk_padding = 100
        if args.model_mode == "fast":
            # These params are hardcoded in the Hovernet model code.
            patch_input_shape = 256  # In pixels. Patches are squares.
            # Margin along each edge of the square. Hardcoded in the model architecture.
            patch_margin = 46
            patch_output_shape = 164
        else:
            patch_input_shape = 270
            patch_output_shape = 80
            # TODO: hardcode correct patch margin value
            patch_margin = (patch_input_shape - patch_output_shape) / 2

        # Decide on which slide level we want to base the segmentation
        seg_level = wsi.get_best_level_for_downsample(20)

        # Run the segmentation and tiling procedure
        start_time = time.time()
        output_file = os.path.join(output_dir, slide_id + "_nuclei.csv")
        if os.path.exists(output_file) and len(list(glob(output_dir + "*"))) == 0:
            continue

        tissue_mask_path = os.path.join(output_dir, "tissue_mask.pkl")
        if not os.path.exists(tissue_mask_path):
            continue
        with open(tissue_mask_path, "rb") as f:
            tissue_mask = pickle.load(f)

        patches_cache_path = os.path.join(output_dir, "patches_cache.pkl")
        if not os.path.exists(patches_cache_path):
            continue
        with open(patches_cache_path, "rb") as f:
            patches = pickle.load(f)

        chunks_cache_path = os.path.join(output_dir, "chunks_cache.pkl")
        if not os.path.exists(chunks_cache_path):
            continue
        with open(chunks_cache_path, "rb") as f:
            chunks = pickle.load(f)

        start_time = time.time()
        chunk_feature_files = []
        missing_chunks = False
        for chunk_id, chunk in enumerate(chunks):
            chunk_features_file_path = os.path.join(
                output_dir, slide_id + f"_chunk_{chunk_id}_features.h5"
            )
            if not os.path.exists(chunk_features_file_path):
                missing_chunks = True
                break
            chunk_feature_files.append(chunk_features_file_path)
        if missing_chunks:
            continue

        print(
            f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Postprocessing {len(chunk_feature_files)} chunk feature maps using {args.nr_post_proc_workers} workers for {basename}..."
        )
        model_args = dict(
            input_ch=3,
            freeze=True,  # disable gradients
            # Model checkpoint-specific
            nr_types=args.nr_types,
            mode=args.model_mode,
        )

        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        model = load_model(args.model_path, model_args, device)
        model.eval()

        # Use multiple workers if running on the GPU, otherwise we'll need all workers for
        # evaluating the model.
        loader_kwargs = (
            {"num_workers": args.nr_inference_workers, "pin_memory": True}
            if device.type == "cuda"
            else {}
        )

        def postproc_chunk(filename):
            return postprocess(
                filename,
                args.nr_types,
                chunk_padding,
                patch_margin,
                # wsi,
                # patches,
                # chunks,
                # loader_kwargs,
                # model,
                # device,
            )

        start_time = time.time()
        results = []
        # Overwrite old (partial) output file
        try:
            with open(output_file, "w", newline="") as csvfile:
                writer = csv.DictWriter(
                    csvfile,
                    fieldnames=[
                        "type",
                        "type_prob",
                        "centroid_x",
                        "centroid_y",
                        "bboxes00",
                        "bboxes01",
                        "bboxes10",
                        "bboxes11",
                    ],
                )
                writer.writeheader()
                with Pool(processes=args.nr_post_proc_workers) as pool:
                    for instances in pool.imap_unordered(
                        postproc_chunk, chunk_feature_files, 1
                    ):
                        # TODO: save complete results object in a streamlined format. Storing only nuclei coordinates and class for now.
                        writer.writerows(
                            [
                                {
                                    "type": i["type"],
                                    "type_prob": i["type_prob"],
                                    "centroid_x": int(i["centroid"][0]),
                                    "centroid_y": int(i["centroid"][1]),
                                    "bboxes00": int(i["bbox"][0][0]),
                                    "bboxes01": int(i["bbox"][0][1]),
                                    "bboxes10": int(i["bbox"][1][0]),
                                    "bboxes11": int(i["bbox"][1][1]),
                                }
                                for i in instances
                            ]
                        )

            # cleanup temporary files
            for f in chunk_feature_files:
                os.remove(f)

            print(
                f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Finished postprocessing of all chunks in {((time.time() - start_time) / 60):.2f} mins"
            )
        except:
            print(
                f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Error during postprocessing, probably due to corrupted file. Should be deleted now, please rerun inference"
            )
            continue
