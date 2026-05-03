# From Pixels to Histopathology: A Graph-Based Framework for Interpretable Whole Slide Image Analysis

![Overview of our method for transforming Whole Slide Images (WSIs) into graph representations aligning with natural tissue borders.](images/method.png)

> [!NOTE]  
> **Accepted at MIDL 2026** 🥳
> 
> Link to paper: [OpenReview](https://openreview.net/pdf?id=KIFtYLgd7r)

The histopathological analysis of whole-slide images (WSIs) is fundamental to cancer diagnosis but is a time-consuming, expert-driven process.
While deep learning methods show promising results, dominant patch-based methods artificially fragment tissue, ignore biological boundaries, and produce black-box predictions.
We overcome these limitations with a novel framework that transforms gigapixel WSIs into biologically-informed graph representations.
Our approach builds graph nodes from tissue regions that respect natural structures, not arbitrary grids.

We introduce an adaptive graph coarsening technique, guided by learned embeddings, to efficiently merge homogeneous regions while preserving diagnostically critical details in heterogeneous areas.
Each node is enriched with a compact, interpretable feature set capturing clinically-motivated priors.
A graph attention network then performs diagnosis on this compact representation.
We demonstrate strong performance on challenging cancer staging and survival prediction tasks.

Crucially, our resource-efficient model (**>13x fewer parameters** and **>300x less data**) achieves results competitive with a massive foundation model, while offering full interpretability through feature attribution.


# Performance Results

## Performance on TCGA-BRCA (n=1133)

Best performance among comparable baselines is shown in **bold**.  
The foundation model UNI2-h is listed separately for context, as it was pretrained on over 350,000 external WSIs.  
An asterisk (*) indicates a statistically significant difference (p < 0.05) when compared to our method.

AUC, F1ₘ, and Balanced Accuracy are for cancer staging task, C-Index for survival prediction.

| Method            | AUC ↑         | F1ₘ ↑         | Balanced Acc ↑ | C-Index ↑     |
|-------------------|---------------|---------------|----------------|---------------|
| **Comparable Baselines** |||||
| DeepSets          | 52.3* (3.05)  | 15.8* (5.50)  | 25.4 (0.10)    | 48.9* (2.47)  |
| ABMIL             | 61.8* (5.64)  | _20.2* (2.13)_| _26.0 (1.11)_  | _61.7 (1.81)_ |
| GraphTransformer  | _63.3 (2.33)_ | 18.6* (0.89)  | 24.9 (0.14)    | 52.7* (5.61)  |
| **Ours**          | **67.2 (3.08)** | **28.0 (8.24)** | **27.0 (2.54)** | **62.9 (3.67)** |
| **Foundation model** |||||
| UNI2-h            | 69.8 (3.05)   | 30.1 (4.45)   | 31.0* (2.78)   | 62.1 (6.90)   |

## Performance on TCGA-UCEC (n=566)

Best performance among comparable baselines is shown in **bold**.  
The foundation model UNI2-h is listed separately for context, as it was pretrained on over 350,000 external WSIs.  
An asterisk (*) indicates a statistically significant difference (p < 0.05) when compared to our method.

AUC, F1ₘ, and Balanced Accuracy are for cancer staging task, C-Index for survival prediction.

| Method            | AUC ↑         | F1ₘ ↑         | Balanced Acc ↑ | C-Index ↑     |
|-------------------|---------------|---------------|----------------|---------------|
| **Comparable Baselines** |||||
| DeepSets          | 49.4* (1.48)  | 9.46* (6.47)  | 24.4 (1.67)    | 50.3* (0.60)  |
| ABMIL             | 49.0* (2.61)  | _18.8 (0.00)_ | 25.0 (0.00)    | _58.3 (5.31)_ |
| GraphTransformer  | _54.1 (4.51)_ | 18.7 (1.18)   | _25.2 (0.58)_  | 57.5 (7.84)   |
| **Ours**          | **56.4 (4.17)** | **19.5 (1.19)** | **26.5 (2.37)** | **60.0 (0.97)** |
| **Foundation Model** |||||
| UNI2-h            | 62.7* (5.03)  | 28.0* (4.67)  | 30.4* (2.92)   | 62.8 (5.38)   |


# Qualitative Analysis and Clinical Insights

![Examples of the attribution to the most influential tissue regions for the staging decision for two WSIs of TCGA-BRCA.](images/explainability.png)

**Figure**: Interpretable explanations for two Stage 2 cancer samples from TCGA-BRCA. The overlay highlights the most influential tissue
regions (red=high importance). Additionally, we provide feature explanations for both predictions, by naming the most attributed features
for the prediction, as well as a comparison to dataset statistics.

A key advantage of our method is its ability to provide interpretable explanations through Integrated Gradients that align with pathological assessment practices. 
For instance, in the Figure above (left), the model identifies regions with a high density of necrotic nuclei as drivers for a high-grade prediction.
In another (Figure above right), it focuses on abnormal nuclear size and unusual color distributions, both key indicators used in practice.
We also compare the most attributed features to statistics derived from the training dataset. This can help to provide insights into the reasons for a given prediction and to contextualize the explanation. By understanding whether the prediction is driven by a deviation from common patterns or by the presence of a specific, rare indicator, experts can better validate and build confidence in the model's findings.

Furthermore, our region-based approach provides a clearer delineation of relevant areas compared to traditional heat maps.

This capability to generate feature-level explanations for specific, biologically coherent regions of interest is a significant step towards building trust with clinicians and provides a powerful tool for validating model behavior.

# Setup

To run the code, clone the repository and install the required packages in a pip virual environment:
```
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

Download the pretrained feature encoder from [here](https://github.com/vkola-lab/tmi2022) and store it in the `preprocessing/` directory.
Install the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool) to download the WSIs.

## Download data

To download the WSIs that were used for this project, go to your installation of GDC Data Transfer Tool and run the following commands:
```
./gdc_client download -m ./gdc_manifests/brca.txt -d /path/to/brca-slides
./gdc_client download -m ./gdc_manifests/ucec.txt -d /path/to/ucec-slides
```
After successfully downloading the data, move all slides into one, unnested directory.

## Segment superpixels and construct fine-grained Region adjacency graph

To segment the superpixels using SLIC run the following command:
```
python preprocess/slic_segmentation.py /path/to/slides /path/to/feature_dir
```
Using the optional commands `--offset` and `--range` you may distribute the work across multiple cores to significantly speed up the process.

## Feature extraction (Embedding, Radiomics and Handcrafted)

To extract the features for each region, run the following command:
```
python preprocess/extract_features.py /path/to/slides /path/to/feature_dir
```
Again, it is highly recommended to distribute the work using the optional commands `--offset` and `--range`.

## Feature extraction (Nuclei)

To extract nuclei features, we use [HoVerNet](https://github.com/vqdang/hover_net). The work is distributed in three seperate processes (preprocessing: CPU heavy, inference: GPU heavy, postprocessing: CPU heavy) to significantly speed up the work.
To start the hover preprocessing, run this command (optionally distribute the work again with `--offset` and `--range`):
```
python preprocess/hover_preprocess.py /path/to/slides /path/to/hover-output
```

After the first few slides (or all of them) are preprocessed, you can start the next two processes. The GPU-heavy inference task is done with this command:
```
python preprocess/hover_inference.py /path/to/slides /path/to/hover-output
```
This script creates a lot of temporary files that are required for the postprocessing, so it is recommended to start the postproccessing proccess in parallel, such that the occupied space is minimized:
```
./preprocess/hover_postprocess.py /path/to/slides /path/to/hover-output 64
```
The last argument is the number of (CPU) workers that is used and can be modified.
This agent will run forever, checking if new slides are fully processed by the inference worker and then postprocess them and delete the temporary files.

To finally merge the nuclei features with the other features, these commands should be run after the hovernet processing is finished:
```
python preprocess/hover_to_npz.py /path/to/hover-output /path/to/feature_dir
python preprocess/npz_to_features.py empty_arg /path/to/feature_dir
```
The second script should again be distributed.

# Training
To train a model just run this command:
```
python src/train.py --config config.yaml
```
To modify hyperparameter or settings, directly modify the [config file](config.yml).

# Citation
```
@inproceedings{
weers2026from,
title={From Pixels to Histopathology: A Graph-Based Framework for Interpretable Whole Slide Image Analysis},
author={Alexander Weers and Alexander H Berger and Laurin Lux and Peter J. Sch{\"u}ffler and Daniel Rueckert and Johannes C. Paetzold},
booktitle={Medical Imaging with Deep Learning},
year={2026},
url={https://openreview.net/forum?id=KIFtYLgd7r}
}
```
