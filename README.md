# ECANeXt: channel attention in ConvNeXt for large-scale plant disease classification

Supplementary material for the manuscript submitted to *AGRIS on-line Papers in Economics and Informatics*
(Chaudhari, Jani, Pandya and Sheth). The citation will be added after publication.

## Contents

| Path | Description |
|---|---|
| `dataset/dataset_composition_by_plant.csv` | Composition of the 120-class corpus for each of the 44 plants: number of classes, images, laboratory images, field images and field share (%) |
| `dataset/dataset_composition_by_class.csv` | The same information for each of the 120 classes |

## Dataset summary

- 100,149 images, 120 classes, 44 plants.
- 71,801 images (71.7%) taken under laboratory conditions on a plain background, and 28,348 (28.3%) photographed in the field.
- 46 classes contain only laboratory images, 40 only field images, and 34 both.
- Class-wise split into 60,046 training, 19,985 validation and 20,118 test images (about 60/20/20).

The corpus was compiled from sixteen public plant disease datasets and images captured on farms in Gujarat, India,
as described in: A. Chaudhari, K. Jani and S. Patel, "Plant pathology detection for massive heterogeneous data
using deep learning", Proc. 14th ICCCNT, 2023, doi:10.1109/ICCCNT56998.2023.10307170.
The field images captured by the authors are published as the KhetLeaf dataset (CC BY 4.0):
https://doi.org/10.5281/zenodo.22937994

## Contact

Avinash Chaudhari, Gujarat Technological University, Ahmedabad, India: avinash.chaudhari@gecmodasa.ac.in
