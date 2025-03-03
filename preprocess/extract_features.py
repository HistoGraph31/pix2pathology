import openslide
import numpy as np
import os
import cv2
import re
from tqdm import tqdm
import torchvision.models as models
from torch import nn
import torch
from collections import OrderedDict
import time
import argparse
import glob
import pandas as pd

import SimpleITK as sitk
import radiomics
from radiomics import featureextractor

from utils.helper import resize
from utils.colors import batch_rgb2lab, batch_rgb2hsv

class IClassifier(nn.Module):
    def __init__(self, feature_extractor, feature_size, output_class):
        super(IClassifier, self).__init__()
        self.feature_extractor = feature_extractor
        self.fc = nn.Linear(feature_size, output_class)

    def forward(self, x):
        feats = self.feature_extractor(x)  # N x K
        c = self.fc(feats.view(feats.shape[0], -1))  # N x C
        return feats.view(feats.shape[0], -1), c


def get_feature_vector_cuda(images, masks, n_nodes, ixs, batch_size=1024):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = torch.zeros((n_nodes, 18), device=device)

    def process_batch(batch_images, batch_masks, batch_ixs):
        batch_images_tensor = [
            torch.tensor(image, dtype=torch.float32).to(device)
            for image in batch_images
        ]
        batch_masks_tensor = [torch.tensor(mask).to(device) for mask in batch_masks]

        for i in range(len(batch_images)):
            ix = batch_ixs[i]
            masked_indices = torch.nonzero(
                batch_masks_tensor[i][:, :, 0], as_tuple=False
            ).to(device)
            masked_image = batch_images_tensor[i][
                masked_indices[:, 0], masked_indices[:, 1]
            ]
            masked_grayscale = torch.matmul(
                masked_image, torch.tensor([0.299, 0.587, 0.114], device=device)
            )

            features[ix, 0:3] = torch.mean(masked_image, dim=0)
            features[ix, 3:6] = torch.median(masked_image, dim=0)[0]
            features[ix, 6] = torch.mean(masked_image)
            features[ix, 7] = masked_image.shape[0]
            features[ix, 8] = torch.sum(masked_grayscale > 230) / masked_image.shape[0]
            features[ix, 9] = torch.sum(masked_grayscale < 50) / masked_image.shape[0]
            features[ix, 10] = torch.quantile(masked_grayscale, 0.10)
            features[ix, 11] = torch.quantile(masked_grayscale, 0.90)

            features[ix, 12:15] = torch.mean(batch_rgb2hsv(masked_image), dim=0)
            features[ix, 15:18] = torch.mean(batch_rgb2lab(masked_image), dim=0)

    total_images = len(images)
    for start in range(0, total_images, batch_size):
        end = min(start + batch_size, total_images)
        process_batch(images[start:end], masks[start:end], ixs[start:end])

    return features.cpu().numpy()


if __name__ == "__main__":
    torch.set_num_threads(10)
    MAX_REGION_AREA = 800 * 800

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=str, help="Path to svs files")
    parser.add_argument("output_path", type=str, help="Output directory")
    parser.add_argument(
        "-o",
        "--offset",
        type=int,
        default=0,
        help="Offset for files",
    )
    parser.add_argument(
        "-r", "--range", type=int, default=-1, help="Max number of files to try"
    )
    parser.add_argument(
        "-d",
        "--diagnostic",
        action="store_false",
        help="Also process tissue slides (default: False)",
    )
    args = parser.parse_args()

    paths = glob.glob(os.path.join(args.path, "*.svs"))
    if args.diagnostic:
        paths = [p for p in paths if os.path.basename(p).split(".")[0][-3] == "D"]
    paths = sorted(paths, key=lambda f: os.path.getsize(f))
    output_dir = args.output_path

    batch_size = 256
    start = time.time()
    resnet = models.resnet18(pretrained=False, norm_layer=nn.InstanceNorm2d)
    resnet.fc = nn.Identity()
    i_classifier = IClassifier(resnet, 512, output_class=2).cuda()
    state_dict_weights = torch.load("feature_encoder.pth", weights_only=True)
    state_dict_init = i_classifier.state_dict()
    new_state_dict = OrderedDict()
    for (k, v), (k_0, v_0) in zip(state_dict_weights.items(), state_dict_init.items()):
        name = k_0
        new_state_dict[name] = v
    i_classifier.load_state_dict(new_state_dict, strict=False)

    extractor = featureextractor.RadiomicsFeatureExtractor()
    logger = radiomics.logging.getLogger("radiomics")
    logger.setLevel(radiomics.logging.ERROR)

    print(f"Loading model took {time.time() - start:.2f}s")

    tcga_id_re = re.compile(r"TCGA-(.*?)(\.|_)")

    paths = paths[args.offset :]
    if args.range > 0:
        paths = paths[: args.range]

    for path_ix, path in tqdm(enumerate(paths)):
        m = tcga_id_re.search(path)
        if m:
            tcga_id = m.group(0)[:-1]
            print(
                f"[{path_ix}/{len(paths)}] (+{args.offset}) {tcga_id} \t({args.path})"
            )
        else:
            print(f"Could not identify tcga ID in {path}")
            continue
        if not os.path.exists(os.path.join(output_dir, tcga_id, "segments.npy")):
            print("Segments.npy does not exist")
            continue
        try:
            segments = np.load(os.path.join(output_dir, tcga_id, "segments.npy"))
            slide = openslide.OpenSlide(path)
        except:
            print(f"Error for {path}")
            if slide:
                slide.close()
            continue

        todo = []
        if (
            not os.path.exists(os.path.join(output_dir, tcga_id, "handcrafted.npy"))
        ):
            todo.append("handcrafted")
        if (
            not os.path.exists(os.path.join(output_dir, tcga_id, "features.pt"))
        ):
            todo.append("cnn")
        if (
            not os.path.exists(os.path.join(output_dir, tcga_id, "radiomics.npy"))
        ):
            todo.append("radiomics")

        if len(todo) == 0:
            print(f"Skipping {tcga_id}, everything done")
            continue

        print(f"{tcga_id}: {todo}")

        # crop region
        patches = []
        masks = []
        ixs = []
        batch_images = []
        batch_indices = []
        if "radiomics" in todo:
            radiomics_vectors = np.zeros((len(np.unique(segments)), 93))
        if "cnn" in todo:
            features = torch.zeros((len(np.unique(segments)), 512))
        if "handcrafted" in todo:
            features_handcrafted = np.zeros((len(np.unique(segments)), 18))
        slide_max_region = MAX_REGION_AREA / slide.level_downsamples[-1] ** 2
        len_unique = np.unique(segments).shape[0]
        for segment in tqdm(np.unique(segments)):
            location = np.argwhere(segments == segment)
            min_x, min_y = location.min(axis=0)
            max_x, max_y = location.max(axis=0)
            if (max_x - min_x) * (max_y - min_y) > slide_max_region:
                continue
            size_x = max_x - min_x + 1
            size_y = max_y - min_y + 1
            mask = np.zeros((size_x, size_y, 3), dtype=np.uint8)
            location_centered = location - location.min(axis=0)
            mask[location_centered[:, 0], location_centered[:, 1], :] = 1

            min_x, min_y = (
                (min_x * slide.level_downsamples[-1]).astype(np.int64),
                (min_y * slide.level_downsamples[-1]).astype(np.int64),
            )
            size_x, size_y = (
                (size_x * slide.level_downsamples[-2]).astype(np.int64),
                (size_y * slide.level_downsamples[-2]).astype(np.int64),
            )

            region = slide.read_region(
                location=(min_y, min_x),
                level=1,
                size=(size_y, size_x),
            )
            region = np.array(region)
            big_mask = cv2.resize(
                mask,
                dsize=(region.shape[1], region.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )

            if "handcrafted" in todo:
                patches.append(region[..., :3])
                masks.append(big_mask)
                ixs.append(segment)
                if len(ixs) >= batch_size:
                    ixs = np.stack(ixs)
                    feat = get_feature_vector_cuda(
                        patches, masks, len(ixs), list(range(len(ixs)))
                    )
                    features_handcrafted[ixs] = feat
                    patches = []
                    masks = []
                    ixs = []

            if "radiomics" in todo:
                img = sitk.GetImageFromArray(resize(region)[:, :, :3])
                mask = sitk.GetImageFromArray(resize(big_mask))
                result = extractor.computeFeatures(img, mask, "original")
                radiomics_vectors[segment, :] = np.array(list(result.values()))

            if "cnn" in todo:
                masked_region = region * big_mask[:, :, 0:1]
                masked_region = resize(masked_region)
                region_tensor = torch.tensor(
                    masked_region[:, :, :3].transpose(2, 0, 1), dtype=torch.float32
                )
                batch_indices.append(segment)
                batch_images.append(region_tensor)

                if len(batch_images) >= batch_size:
                    for start_ix in range(0, len(batch_images), batch_size):
                        end_ix = min(len(batch_images), start_ix + batch_size)
                        images = (
                            torch.stack(batch_images[start_ix:end_ix]).cuda() / 255.0
                        )
                        with torch.no_grad():
                            feat, c = i_classifier(images)
                            features[batch_indices[start_ix:end_ix]] = feat.cpu()
                    batch_indices = []
                    batch_images = []

        if "handcrafted" in todo:
            if len(ixs) > 0:
                ixs = np.stack(ixs)
                feat = get_feature_vector_cuda(
                    patches, masks, len(ixs), list(range(len(ixs)))
                )
                features_handcrafted[ixs] = feat
            np.save(
                os.path.join(output_dir, tcga_id, "handcrafted.npy"),
                features_handcrafted,
                allow_pickle=False,
            )
        if "radiomics" in todo:
            np.save(
                os.path.join(output_dir, tcga_id, "radiomics.npy"),
                radiomics_vectors,
                allow_pickle=False,
            )

        if "cnn" in todo:
            if len(batch_images) >= 0:
                for start_ix in range(0, len(batch_images), batch_size):
                    end_ix = min(len(batch_images), start_ix + batch_size)
                    images = torch.stack(batch_images[start_ix:end_ix]).cuda() / 255.0
                    with torch.no_grad():
                        feat, c = i_classifier(images)
                        features[batch_indices[start_ix:end_ix]] = feat.cpu()
            torch.save(features, os.path.join(output_dir, tcga_id, "features.pt"))

        slide.close()
