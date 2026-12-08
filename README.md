# ACME

Single-source domain generalization for medical image segmentation.

ACME learns appearance perturbation directions and selects challenging samples
using boundary, EMA prediction and DINO feature constraints. Training uses
labeled source images; inference requires only the segmentation network.

## Implementation

The appearance renderer, direction-bank optimizer and candidate selection are
implemented in `wheels/trajguard.py` within each dataset module. Direction
updates use differentiable rendering; candidate qualification combines boundary
visibility, EMA soft-mask agreement and DINO patch-feature distances. The
selected image is detached before the segmentation update.

`acme/cli.py` provides the training and evaluation interface. Dataset-specific
modules under `acme/recipes/` contain the data loaders, network and optimization
loop; JSON files under `configs/` specify experiment parameters.

## Installation

```bash
conda env create -f environment.yml
conda activate acme
```

The environment uses Python 3.9, PyTorch 1.11.0 and torchvision 0.12.0.
Training and evaluation require a CUDA GPU. Alternatively, install a matching
PyTorch/torchvision pair for your CUDA version and run:

```bash
pip install -r requirements.txt
```

For training, obtain the DINO ViT-S/8 implementation from `facebookresearch/dino`
and its `dino_deitsmall8_pretrain.pth` checkpoint. The DINO code directory must
contain `vision_transformer.py`. The DINO encoder is used only during training.

## Datasets

Prepare the datasets as described in [docs/DATASETS.md](docs/DATASETS.md).

| Dataset | Training data | Target domains | Input |
|---|---|---|---|
| Fundus | ORIGA | BinRushed, Drishti-GS, Magrabia, REFUGE | RGB, 256 x 256 |
| MSCMR | C0 or LGE | LGE or C0 | Grayscale, 256 x 256 |
| Prostate | RUNMC | BIDMC, BMC, HK, I2CVB, UCL | Grayscale, 256 x 256 |
| Polyp | Kvasir-SEG + CVC-ClinicDB | CVC-300, CVC-ColonDB, ETIS-LaribPolypDB | RGB, 256 x 256 |

MSCMR and Prostate use 2D axial slices for training and reconstruct 3D volumes
for evaluation. Prostate predicts a single whole-prostate foreground class.
Polyp validation uses held-out Kvasir and CVC-ClinicDB images.

### Data sources

- **Fundus:** [ORIGA-light](https://doi.org/10.6084/m9.figshare.20123235), [RIGA (BinRushed and Magrabia)](https://deepblue.lib.umich.edu/data/concern/data_sets/3b591905z), [Drishti-GS](https://cvit.iiit.ac.in/projects/mip/drishti-gs/), and [REFUGE](https://refuge.grand-challenge.org/).
- **MSCMR:** [Multi-Sequence Cardiac MR Segmentation Challenge](https://zmic.org.cn/mscmrseg/), with C0 (bSSFP) and LGE modalities.
- **Prostate:** six-center prostate MRI data, using RUNMC as source and BIDMC, BMC, HK, I2CVB and UCL as target centers; see the [Medical Segmentation Decathlon](https://medicaldecathlon.com/) and [PROMISE12 challenge](https://promise12.grand-challenge.org/) data resources.
- **Polyp:** the [PraNet benchmark package](https://github.com/DengPingFan/PraNet), assembled from [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) and CVC-ClinicDB for training/validation, with CVC-300, CVC-ColonDB and ETIS-LaribPolypDB as test domains.

The Polyp training split contains 900 Kvasir-SEG and 550 CVC-ClinicDB images;
validation uses 100 Kvasir-SEG and 62 CVC-ClinicDB images. The PraNet package
provides the split directories and file lists used by this recipe.

## Configuration

Configuration files are in `configs/`. All supplied configurations use 100
epochs, batch size 16, AdamW, segmentation learning rate `1e-4`, and seed 2025.
Checkpoints are selected by minimum source-validation segmentation loss.

## Training

Run commands from the repository root. Set `CUDA_VISIBLE_DEVICES` to the GPU
to use and replace the dataset and DINO paths below.

```bash
# Fundus
CUDA_VISIBLE_DEVICES=0 python -m acme train --config configs/fundus.json --data-path /path/to/data_fundus --output runs/fundus --dino-repo /path/to/dino --dino-weights /path/to/dino_deitsmall8_pretrain.pth

# MSCMR: C0 to LGE
CUDA_VISIBLE_DEVICES=0 python -m acme train --config configs/mscmr_c0_to_lge.json --data-path /path/to/data_mscmr_prepared --output runs/mscmr_c0_to_lge --dino-repo /path/to/dino --dino-weights /path/to/dino_deitsmall8_pretrain.pth

# MSCMR: LGE to C0
CUDA_VISIBLE_DEVICES=0 python -m acme train --config configs/mscmr_lge_to_c0.json --data-path /path/to/data_mscmr_prepared --output runs/mscmr_lge_to_c0 --dino-repo /path/to/dino --dino-weights /path/to/dino_deitsmall8_pretrain.pth

# Prostate
CUDA_VISIBLE_DEVICES=0 python -m acme train --config configs/prostate.json --data-path /path/to/data_prostate --output runs/prostate --dino-repo /path/to/dino --dino-weights /path/to/dino_deitsmall8_pretrain.pth

# Polyp
CUDA_VISIBLE_DEVICES=0 python -m acme train --config configs/polyp.json --data-path /path/to/data_polyp --output runs/polyp --dino-repo /path/to/dino --dino-weights /path/to/dino_deitsmall8_pretrain.pth
```

In PowerShell, set `$env:CUDA_VISIBLE_DEVICES = '0'` before running Python.
Use `--dry-run` to print a command without starting training.

Polyp and Prostate save the best checkpoint at `<output>/weights/best.pth`.
Fundus and MSCMR append `_UNet_label_1.0_trainmodal_<SOURCE>` to the output
prefix and save checkpoints in that directory's `weights/` folder.
`best.pth` is the source-validation-selected model; `last.pth` is the final model.

## Evaluation

```bash
python -m acme evaluate --config configs/fundus.json --data-path /path/to/data_fundus --checkpoint /path/to/best.pth --output outputs/fundus.json
python -m acme evaluate --config configs/mscmr_c0_to_lge.json --data-path /path/to/data_mscmr_prepared --checkpoint /path/to/best.pth --output outputs/mscmr_c0_to_lge.json
python -m acme evaluate --config configs/mscmr_lge_to_c0.json --data-path /path/to/data_mscmr_prepared --checkpoint /path/to/best.pth --output outputs/mscmr_lge_to_c0.json
python -m acme evaluate --config configs/prostate.json --data-path /path/to/data_prostate --checkpoint /path/to/best.pth --output outputs/prostate.json
python -m acme evaluate --config configs/polyp.json --data-path /path/to/data_polyp --checkpoint /path/to/best.pth --output outputs/polyp.json
```

| Dataset | Evaluation |
|---|---|
| Fundus | Per-image mean of class-1 and class-2 metrics; singleton batch axis for surface distances |
| MSCMR | One largest combined foreground component in 3D; mean over three foreground classes and 45 cases |
| Prostate | 6-connected 3D largest component for BIDMC/BMC/HK/I2CVB; raw prediction for UCL |
| Polyp | Binary metrics on 256 x 256 masks; no connected-component postprocessing |

ASD uses MedPy `binary.asd`, the directed prediction-to-reference surface
distance. Prostate uses physical voxel spacing, normally in mm. MSCMR uses
voxel-index units, and Polyp uses pixels on the resized grid. Fundus retains
the singleton batch axis in the surface-distance calculation.

Polyp and Prostate assign the image or physical volume diagonal as the ASD
penalty for an empty mask. Fundus and MSCMR return zero metrics for an empty
prediction. Domain macro averages give equal weight to each target domain.

