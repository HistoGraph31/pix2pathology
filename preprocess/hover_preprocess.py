import openslide
from datetime import datetime
import pickle
from glob import glob
from pathlib import Path

from hover_infer import create_tissue_mask, create_tiles_in_mask


if __name__ == "__main__":
    import os
    import argparse
    import time

    parser = argparse.ArgumentParser(description="HoVer-Net preprocess script")
    parser.add_argument("slide_dir", type=str, help="Path to input WSI file")
    parser.add_argument(
        "output_dir",
        type=str,
        help="Directory to save output data (and temporary files)",
    )
    parser.add_argument("-o", "--offset", default=0, type=int)
    parser.add_argument("-r", "--range", default=10000, type=int)
    args = parser.parse_args()
    print(f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Started")

    slide_files = glob(os.path.join(args.slide_dir, "*.svs"))
    slide_files = sorted(slide_files)
    slide_files = slide_files[args.offset : args.offset + args.range]
    print(f"Found {len(slide_files)} files")

    for input_slide in slide_files:
        slide_id, _ = os.path.splitext(os.path.basename(input_slide))

        # Open the slide for reading
        wsi = openslide.open_slide(str(input_slide))

        chunk_size = 3000
        chunk_padding = 100
        # if args.model_mode == "fast":
        # These params are hardcoded in the Hovernet model code.
        patch_input_shape = 256  # In pixels. Patches are squares.
        # Margin along each edge of the square. Hardcoded in the model architecture.
        patch_margin = 46
        patch_output_shape = 164

        # Decide on which slide level we want to base the segmentation
        seg_level = wsi.get_best_level_for_downsample(20)
        print(f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Slide {slide_id} loaded")

        # Run the segmentation and tiling procedure
        start_time = time.time()
        longname = os.path.basename(input_slide)[:-4]
        basename = os.path.basename(input_slide).split(".")[0]
        output_dir = os.path.join(args.output_dir, basename)
        os.makedirs(output_dir, exist_ok=True)

        tissue_mask_path = os.path.join(output_dir, "tissue_mask.pkl")
        if os.path.exists(tissue_mask_path):
            with open(tissue_mask_path, "rb") as f:
                tissue_mask = pickle.load(f)
            print(
                f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Loaded tissue mask from cache"
            )

        else:
            tissue_mask = create_tissue_mask(wsi, seg_level)
            with open(tissue_mask_path, "wb") as f:
                pickle.dump(tissue_mask, f)
            print(f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Created tissue mask")

        patches_cache_path = os.path.join(output_dir, "patches_cache.pkl")
        if os.path.exists(patches_cache_path):
            with open(patches_cache_path, "rb") as f:
                patches = pickle.load(f)
            print(
                f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Loaded patches from cache"
            )
        else:
            patches = create_tiles_in_mask(
                tissue_mask, tile_size_pix=patch_input_shape, stride=patch_output_shape
            )
            with open(patches_cache_path, "wb") as f:
                pickle.dump(patches, f)
            print(f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Created patches")

        chunks_cache_path = os.path.join(output_dir, "chunks_cache.pkl")
        if os.path.exists(chunks_cache_path):
            with open(chunks_cache_path, "rb") as f:
                chunks = pickle.load(f)
            print(
                f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Loaded chunks from cache"
            )
        else:
            chunks = create_tiles_in_mask(
                tissue_mask,
                tile_size_pix=chunk_size,
                stride=chunk_size,
                padding=chunk_padding,
            )
            with open(chunks_cache_path, "wb") as f:
                pickle.dump(chunks, f)
            print(f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Created chunks")
        print(
            f"{datetime.now().strftime('%d/%m/%Y %H:%M:%S')} Finished creating tissue tiles in {time.time() - start_time}s"
        )
