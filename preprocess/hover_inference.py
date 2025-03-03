import os
import time
from tqdm import tqdm
import subprocess
from glob import glob
import argparse
import torch
from datetime import datetime
from pathlib import Path

print("Torch cuda: ", torch.cuda.is_available())

parser = argparse.ArgumentParser()
parser.add_argument("input_path")
parser.add_argument("output_path")
parser.add_argument("gpus")
parser.add_argument("-o", "--offset", default=0, type=int)
parser.add_argument("-r", "--range", default=10000, type=int)
parser.add_argument("--files")
args = parser.parse_args()

# read files
if args.files:
    files = []
    slide_dir = Path(args.input_path)
    with open(args.files, "r") as f:
        for line in f:
            if len(line) > 2:
                slide_file = list(slide_dir.glob(line.rstrip() + "*.svs"))
                if len(slide_file) > 0:
                    files.append(str(slide_file[0]))
else:
    files = sorted(glob(os.path.join(args.input_path, "*")))
files = files[args.offset : args.offset + args.range]
print(files[:3])

# find suitable slides and rank them
available_slides = []
for f in tqdm(files):
    longname = os.path.basename(f)[:-4]
    basename = os.path.basename(f).split(".")[0]
    output_dir = os.path.join(args.output_path, basename)

    if not os.path.exists(os.path.join(output_dir)):
        available_slides.append((f, -1))

    chunk_files = glob(os.path.join(output_dir, "*_chunk_*"))
    if (
        os.path.exists(os.path.join(output_dir, f"{longname}_nuclei.csv"))
        and len(chunk_files) == 0
    ):
        continue

    if (
        not os.path.exists(os.path.join(output_dir, "chunks_cache.pkl"))
        or not os.path.exists(os.path.join(output_dir, "patches_cache.pkl"))
        or not os.path.exists(os.path.join(output_dir, "tissue_mask.pkl"))
    ):
        print(f"Not preprocessed: {basename}")
        continue

    available_slides.append((f, len(chunk_files)))

available_slides = sorted(available_slides, key=lambda x: x[1], reverse=True)
print(f"Found {len(available_slides)} files")
print("First few slides and rank:")
print(available_slides[:3])
available_slide_files = [f[0] for f in available_slides]

for f in tqdm(available_slide_files):
    longname = os.path.basename(f)[:-4]
    basename = os.path.basename(f).split(".")[0]
    output_dir = os.path.join(args.output_path, basename)

    os.makedirs(output_dir, exist_ok=True)
    print(f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Starting to run {basename}")
    start = time.time()
    subprocess.run(
        [
            "python",
            "simple_distributed.py",
            f,
            output_dir,
            "./hovernet_fast_pannuke_type_tf2pytorch.tar",
            "6",
            "fast",
            "--batch_size",
            "32",
            "--nr_inference_workers",
            "32",
            "--nr_post_proc_workers",
            "32",
            "--gpus",
            args.gpus,
        ],
        check=True,
    )
    print(
        f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Finished in {time.time() - start}s"
    )
