# From Pixels to Histopathology: A Graph-Based Framework for Interpretable Whole Slide Image Analysis

![Overview of our method for transforming Whole Slide Images (WSIs) into graph representations aligning with natural tissue borders.](images/method.png)

The histopathological classification of whole-slide images (WSIs) is a fundamental task in digital pathology; yet it requires extensive time and expertise from specialists. While deep learning methods show promising results, they typically process WSIs by dividing them into artificial patches, which inherently prevents a network from learning from the entire image context, disregards natural tissue structures and compromises interpretability. Our method overcomes this limitation through a novel graph-based framework that constructs WSI graph representations. The WSI-graph efficiently captures essential histopathological information in a compact form. We build tissue representations (nodes) that follow biological boundaries rather than arbitrary patches all while providing interpretable features for explainability.
Through adaptive graph coarsening guided by learned embeddings, we progressively merge regions while maintaining discriminative local features and enabling efficient global information exchange. In our method's final step, we solve the diagnostic task through a graph attention network. We empirically demonstrate strong performance on multiple challenging tasks such as cancer stage classification and survival prediction, while also identifying predictive factors using Integrated Gradients.

# Performance Results

**Performance comparison of different baselines and our method across two tasks on TCGA-BRCA (1133 WSIs).**  
Best performance is **bold**, second best _underlined_, and statistical significance (\( p \)-value \( <0.05 \)) compared to our method is indicated with an * . UNI2 is trained on an extra 350,000 WSIs compared to all other methods.

| Method            | AUC ↑      | F1ₘ ↑      | Balanced Acc ↑ | C-Index ↑  |
|------------------|------------|------------|----------------|------------|
| DeepSets        | 52.3* (3.05) | 15.8* (5.50) | 25.4 (0.10)    | 48.9* (2.47) |
| ABMIL          | 61.8* (5.64) | 20.2* (2.13) | 26.0 (1.11)    | 61.7 (1.81)  |
| GraphTransformer | 63.3 (2.33) | 18.6* (0.89) | 24.9 (0.14)    | 52.7* (5.61) |
| UNI2-h         | **69.8** (3.05) | **30.1** (4.45) | **31.0*** (2.78) | _62.1_ (6.90) |
| Ours           | _67.2_ (3.08) | _28.0_ (8.24) | _27.0_ (2.54) | **62.9** (3.67) |

# From Model Predictions to Clinical Insights

![Examples of the attribution to the most influential tissue regions for the staging decision for two WSIs of TCGA-BRCA.](images/explainability.png)

**Figure**: Examples (both: cancer stage 2) of the attribution to the most influential tissue regions for the staging decision for two WSIs of TCGA-BRCA. Red to blue indicates decreasing relevance. Only the most important tissue regions are marked with an overlay. Moreover, the text boxes describe decisive tissue characteristics for the model decision.

A key advantage of our method is its ability to provide interpretable explanations through Integrated Gradients that align with pathological assessment practices. 
The figure above highlights regions that are highly important for the prediction, along with their corresponding feature importance scores. In the left tumor sample, the models prediction is highly driven by the increased density of Necrotic (necros) nuclei and the absence of non-Neoplastic (no-neo) nuclei in the highlighted regions. 
This closely aligns with clinical practice, as pathologists routinely use these features for grading.
In the second example the mean size of unlabeled nuclei (no-label) is one of the most important features for the classification, showing that our method utilizes a rich set of interpretable features. 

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
