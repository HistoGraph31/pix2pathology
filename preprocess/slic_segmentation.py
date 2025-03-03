import openslide
import numpy as np
from PIL import Image
import os
from skimage.segmentation import slic
import cv2
import re
import torch
import time
import argparse

from skimage.graph import rag_boundary
from skimage import color
from skimage import morphology

import glob


def color_segments(segments):
    colors = np.array(
        [
            [0, 0, 0],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [127, 0, 0],
            [0, 127, 0],
            [0, 0, 127],
            [127, 127, 0],
            [127, 0, 127],
            [0, 127, 127],
            [255, 127, 0],
            [255, 0, 127],
            [0, 255, 127],
            [127, 255, 0],
            [127, 0, 255],
            [0, 127, 255],
        ],
        dtype=np.uint8,
    )
    colored_segments = np.ones(segments.shape + (3,), dtype=np.uint8) * 255
    seg_mask = segments != 0
    colored_segments[seg_mask] = colors[segments[seg_mask] % len(colors)]
    return colored_segments


def create_mask(img, min_lum=0.9, small_area=500):
    if img.shape[-1] == 4:
        img = img[:, :, :3]
    lum = color.rgb2gray(img)
    mask = morphology.remove_small_holes(
        morphology.remove_small_objects(lum < min_lum, small_area), small_area
    )
    mask = morphology.opening(mask, morphology.disk(5))
    return mask


def resize(img, new_size=224):
    w, h, c = img.shape
    if w > h:
        new_h = int(h * new_size / w)
        img = cv2.resize(img, dsize=(new_size, new_h), interpolation=cv2.INTER_CUBIC)
        top = (new_size - new_h) // 2
        bottom = new_size - new_h - top
        img = cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_CONSTANT, None, 0)
    elif h > w:
        new_w = int(w * 224 / h)
        img = cv2.resize(img, dsize=(new_w, new_size), interpolation=cv2.INTER_CUBIC)
        left = (new_size - new_w) // 2
        right = new_size - new_w - left
        img = cv2.copyMakeBorder(img, 0, 0, left, right, cv2.BORDER_CONSTANT, None, 0)
    else:
        img = cv2.resize(img, dsize=(new_size, new_size), interpolation=cv2.INTER_CUBIC)

    return img

def segment_wsi(path, compactness, save_thumbnail=False, save_colored_segments=False):
    tcga_id_re = re.compile(r"TCGA-(.*?)(\.|_)")
    m = tcga_id_re.search(path)
    if m:
        tcga_id = m.group(0)[:-1]
        print(f"Processing {tcga_id}")
    else:
        print(f"Invalid tcga id in:{path}")
        return
    if os.path.exists(f"{output_dir}/{tcga_id}") and os.path.exists(f"{output_dir}/{tcga_id}/edge_index.pt"):
        print("Skipping, already exists")
        return
    slide = openslide.OpenSlide(path)
    level = slide.level_count - 1
    dimensions = slide.level_dimensions[-1]
    try:
        downsampled = slide.read_region((0, 0), level, dimensions)
        print(f"Loaded image with dimensions: {dimensions}")
    except:
        print(
            f"Error reading regions at (0, 0) with size {dimensions} at level {level}"
        )
        print("Skipping")
        slide.close()
        return
    np_downsampled = np.array(downsampled)

    os.makedirs(f"{output_dir}/{tcga_id}", exist_ok=True)
    if os.path.exists(f"{output_dir}/{tcga_id}/segments.npy"):
        slide.close()
        segments = np.load(f"{output_dir}/{tcga_id}/segments.npy")
    else:
        slide_mask = create_mask(np_downsampled)

        start = time.time()
        average_region_dim = 300
        n_cluster = int(
            slide.level_downsamples[-1] ** 2 * slide_mask.sum() / average_region_dim**2
        )
        slide.close()

        segments = slic(
            np_downsampled,
            n_segments=n_cluster,
            compactness=compactness,
            mask=slide_mask,
            enforce_connectivity=True,
            start_label=1,
        )
        print(
            f"Automatically determined number of clusters is {n_cluster} in {time.time()-start:.2f}s"
        )
        np.save(f"{output_dir}/{tcga_id}/segments.npy", segments, allow_pickle=False)

    start = time.time()
    rag = rag_boundary(segments, np.zeros_like(segments, dtype=np.float32))
    print(f"RAG construction in {time.time()-start:.2f}s")

    edge_index = torch.tensor(list(rag.edges())).t().contiguous()
    torch.save(edge_index, f"{output_dir}/{tcga_id}/edge_index.pt")
    if save_thumbnail:
        downsampled.save(f"{output_dir}/{tcga_id}/thumbnail.png")
    if save_colored_segments:
        colored_segments = color_segments(segments)
        Image.fromarray(colored_segments).save(f"{output_dir}/{tcga_id}/colors.png")

if __name__ is "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=str, help="Path to svs files")
    parser.add_argument("output_path", type=str, help="Output directory")
    parser.add_argument("-c", "--compactness", type=float, default=100, help="Compactness parameter for SLIC algorithm")
    parser.add_argument("--save_thumbnail", default=False, action="store_true", help="Save a thumbnail of the slide")
    parser.add_argument("--save_segments", default=False, action="store_true", help="Save a colored visualization of the slide's segmentation")
    parser.add_argument(
        "-o",
        "--offset",
        type=int,
        default=0,
        help="Offset for files, breaks if one is already in progress",
    )
    parser.add_argument(
        "-r", "--range", type=int, default=-1, help="Max number of files to try"
    )
    args = parser.parse_args()

    paths = glob.glob(os.path.join(args.path, "*.svs"))
    output_dir = args.output_path

    paths = sorted(paths)

    paths = paths[args.offset :]
    if args.range >= 0:
        paths = paths[: args.range]

    for path in paths:
        segment_wsi(path, args.compactness, save_thumbnail=args.save_thumbnail, save_colored_segments=args.save_segments)
    print("Finished with segmentations")
