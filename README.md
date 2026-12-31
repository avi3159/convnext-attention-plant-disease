# Code and data for the attention-enhanced ConvNeXt plant disease paper

Supporting material for:

> Chaudhari, A., Jani, K., Pandya, D. and Sheth, R. (2026) "Attention-Enhanced ConvNeXt for Plant Disease
> Classification on a Large and Diverse Dataset", *AGRIS on-line Papers in Economics and Informatics*, Vol. 18,
> No. 4, pp. 27-39. ISSN 1804-1930. DOI [10.7160/aol.2026.180403](https://doi.org/10.7160/aol.2026.180403).

The paper compares three channel attention modules (ECA, SE and CBAM) inserted at the same position in ConvNeXt-Tiny,
trained with one protocol over several random seeds and compared with paired significance tests. The proposed model,
ConvNeXt-SE, adds Squeeze-and-Excitation to every block of Stages 3 and 4.

The paper uses the same 120-class corpus and the same train, validation and test split as our companion paper on a
weighted soft-voting ensemble (https://github.com/avi3159/plant-disease-weighted-ensemble). The dataset metadata is
repeated here so that this repository is complete on its own.

## Main results (120-class test set, 20,118 images)

| Model | Seeds | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
|---|---|---|---|---|---|
| ConvNeXt-Tiny | 42, 1, 2 | 93.74 | 92.76 | 89.60 | 90.26 |
| ConvNeXt-Tiny + ECA | 42, 1 | 93.61 | 92.85 | 90.24 | 90.70 |
| ConvNeXt-SE (proposed) | 42, 1, 2 | 93.73 | 93.02 | 91.26 | 91.75 |
| ConvNeXt-Tiny + CBAM | 42 | 93.68 | 93.11 | 91.16 | 91.46 |

Values are means over the seeds listed. Every run, with its own seed, is in `results/ablation_summary.csv`.
`code/reproduce_ablation.py` recomputes these numbers, the paired tests and the duplicate analysis from the stored
predictions. On PlantVillage (38 classes, 54,304 images, 10,884 test images) a separately trained ConvNeXt-SE reaches
99.88% accuracy (`results/plantvillage/`).

## Contents

```
code/
  run_ablation.py              trains ConvNeXt-Tiny with no attention, ECA, SE or CBAM and evaluates it
  reproduce_ablation.py        recomputes the ablation, duplicate and significance results (needs only numpy)
data/
  dataset_splits.csv           the 60:20:20 split of all 100,149 images (class, file, split)
  class_statistics.csv         images per class, with the laboratory and field counts
  dataset_composition_by_plant.csv   the same summarised for each of the 44 plants
  dataset_composition_by_class.csv   the same for each of the 120 classes, with normalised plant names
  test_domain_tags.csv         laboratory or field tag of each of the 20,118 test images
  duplicates/
    test_exact_duplicates.txt        257 test images with a byte-identical copy in the training or validation set
    test_phash0_duplicates.txt       568 test images with a perceptual-hash match at Hamming distance 0
    byte_identical_label_conflicts.csv   89 pairs of identical images filed under two different classes
results/
  ablation_summary.csv         one row per run: parameters, GFLOPs, latency, accuracy and macro P, R, F1
  efficiency_benchmark.csv     parameters, GFLOPs, latency (batch 1) and throughput (batch 32) of all models
  predictions/                 per-image test predictions (image, true class, predicted class) of all nine runs
  plantvillage/                predictions, class report and summary of the ConvNeXt-SE PlantVillage run
  ecanext_reported_run_class_report.csv   per-class report of the ECANeXt run in the originally submitted
                               version of the paper, kept for reference; superseded by the controlled runs above
```

## Dataset

- 100,149 images, 120 classes, 44 plants, compiled from sixteen public datasets and the authors' own field images.
- 71,801 images (71.7%) were taken under laboratory conditions on a plain background and 28,348 (28.3%) in the field.
- 46 classes contain only laboratory images, 40 only field images and 34 both.
- Class-wise split: 60,046 training, 19,985 validation and 20,118 test images.

The images are not redistributed here. The authors' own field images are published as the KhetLeaf dataset,
doi:10.5281/zenodo.22937994 (CC BY 4.0). The sixteen public sources are listed, with their licences, in the
companion repository and in A. Chaudhari, K. Jani and S. Patel, Proc. 14th ICCCNT, 2023,
doi:10.1109/ICCCNT56998.2023.10307170.

`(class, file)` is the unique key of an image, because a few file names occur in more than one class. The class
folder `Cassava_Greem_Mite` of the original corpus is spelt `Cassava_Green_Mite` in every file here.

The PlantVillage experiment uses the 38-class PlantVillage dataset (54,304 images in our copy), split class-wise in
the same 60/20/20 proportions into 32,571 training, 10,849 validation and 10,884 test images.

## Reproducing the results

```bash
python3 code/reproduce_ablation.py
```

It prints accuracy and macro-averaged precision, recall and F1 for every run, on the full test set and with the
duplicate images removed, followed by McNemar tests and paired bootstrap 95% confidence intervals against the model
without attention of the same seed.

## Training

`code/run_ablation.py` trains one or more variants in sequence, for example

```bash
python3 code/run_ablation.py --runs "none:1,se:1" --data-dir /path/to/AVI-Dataset_60_20_20
```

Every variant uses ImageNet-pretrained ConvNeXt-Tiny from timm. The attention module (ECA with k = 3, SE with
reduction ratio 16, or CBAM) is inserted after the second pointwise linear layer of every block in Stages 3 and 4
(twelve modules). Training settings: 224 × 224 input, horizontal flip (p = 0.5), vertical flip (p = 0.1) and rotation
up to 15°; AdamW, learning rate 3 × 10⁻⁵, weight decay 10⁻⁴, cosine schedule over 20 epochs; batch size 32;
cross-entropy with label smoothing 0.1; mixed precision; no layers frozen; the checkpoint with the highest validation
accuracy is tested. An interrupted run resumes from its last completed epoch. `--bench` measures parameters, GFLOPs,
latency and throughput of all models.

Model weights are not included; they are available from the corresponding author on request.

## Environment

WSL2 on Windows 11 with an NVIDIA T1000 8 GB GPU: Python 3.10, PyTorch 2.7.1 (CUDA 11.8), timm 1.0.22.
See `requirements.txt`.

## Licence and citation

Code: MIT licence (`LICENSE`). Data and prediction files: CC BY 4.0. Please cite the paper above, and the KhetLeaf
dataset if you use the authors' images.

```bibtex
@article{chaudhari2026attention,
  author  = {Chaudhari, Avinash and Jani, Kuntesh and Pandya, Deven and Sheth, Ravi},
  title   = {Attention-Enhanced {ConvNeXt} for Plant Disease Classification on a Large and Diverse Dataset},
  journal = {AGRIS on-line Papers in Economics and Informatics},
  year    = {2026},
  volume  = {18},
  number  = {4},
  pages   = {27--39},
  issn    = {1804-1930},
  doi     = {10.7160/aol.2026.180403}
}
```
