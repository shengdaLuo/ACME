# Datasets

## Source datasets

- Fundus: [ORIGA-light](https://doi.org/10.6084/m9.figshare.20123235), [RIGA](https://deepblue.lib.umich.edu/data/concern/data_sets/3b591905z) (BinRushed and Magrabia), [Drishti-GS](https://cvit.iiit.ac.in/projects/mip/drishti-gs/), and [REFUGE](https://refuge.grand-challenge.org/).
- Cardiac MRI: [MSCMRSeg Challenge](https://zmic.org.cn/mscmrseg/); modalities are C0/bSSFP and LGE.
- Prostate MRI: RUNMC, BIDMC, BMC, HK, I2CVB and UCL multi-center data; related public challenge resources include [PROMISE12](https://promise12.grand-challenge.org/) and the [Medical Segmentation Decathlon](https://medicaldecathlon.com/).
- Polyp: [PraNet benchmark package](https://github.com/DengPingFan/PraNet), based on [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) and CVC-ClinicDB for training/validation, and CVC-300, CVC-ColonDB and ETIS-LaribPolypDB for testing.

## Fundus

The data root must contain `ORIGA_train.list`, `ORIGA_test.list`, and
`BinRushed_test.list`, `Drishti_GS_test.list`, `Magrabia_test.list`,
`REFUGE_test.list`. Each line is `relative_image_path,relative_mask_path`.
Reference lists are under `acme/recipes/fundus/exp_fundus/data/`.
ORIGA has 500 source training images; its test list supplies source validation.
Target counts are 39, 51, 19 and 80 respectively.

Masks use 255=background, 128=disc, 0=cup, converted by the loader to 0/1/2.
Mask paths use the `.tif` -> `-1.tif` filename convention. Prepare matching
filenames according to the data loader. Images are bilinearly
resized to 256 x 256 and mapped to [0,1]; labels use nearest-neighbor resize.
Paired flips/rotation and photometric jitter, posterization, sharpness,
autocontrast and blur are used for training. No extra mean/std normalization.

## MSCMR

```text
data_mscmr_prepared/
  train36.list
  val9.list
  test45.list
  MS_CMR_OriSize_h5py/<patient>_<modality>_<slice>.h5
  MS_CMR_OriSize_h5py_3D/<patient>_C0.h5
  MS_CMR_OriSize_h5py_3D/<patient>_LGE.h5
```

Each HDF5 has `image` and `label`. Slice images are 2D, test arrays are [Z,H,W],
images are already normalized to [0,1], and labels are 0..3. Reference patient
lists are under `acme/recipes/mscmr/exp_mscmr/data/`. Train36 expands source
patients to slices; val9 is evaluated in the source modality; test45 in the
opposite target modality. C0 denotes the bSSFP modality.

Training uses 256 x 256 slices, paired flips/rotation, jitter, autocontrast,
equalization and blur. The test evaluator uses cubic slice interpolation and
nearest-neighbor prediction restoration. It does not read physical spacing.
Prepare the HDF5 data before training.

## Prostate

```text
data_prostate/
  RUNMC/Case00.nii.gz
  RUNMC/Case00_segmentation.nii.gz
  BIDMC/<case>.nii.gz
  BIDMC/<case>_segmentation.nii.gz
  BMC/...
  HK/...
  I2CVB/...
  UCL/...
```

RUNMC has 30 patients. Sorted filenames are shuffled by Python Random(2025),
then split into 21 train / 3 validation / 6 source-test patients. This yields
286 training and 48 validation foreground-containing axial slices.
Target case counts: BIDMC 12, BMC 30, HK 12, I2CVB 19, UCL 13.

This is single-channel **2D axial slice training**, with whole-prostate binary
labels (`mask > 0`). Nonzero-voxel per-volume 0.2/99.8 percentiles define
clipping and min-max normalization to [0,1]. Slices are quantized to uint8,
resized to 256 x 256 and converted to tensors. Training uses paired flips and
rotation, brightness/contrast jitter, random autocontrast/equalization and
Gaussian blur. There is no crop or added spatial resampling. Inference covers
all slices and restores logits to the native in-plane size. SimpleITK spacing
is reordered from XYZ to ZYX for physical surface metrics.

## Polyp

```text
data_polyp/
  TrainDataset/image/<image>
  TrainDataset/masks/<mask with matching stem>
  TestDataset/<domain>/images/<image>
  TestDataset/<domain>/masks/<mask with matching stem>
```

TrainDataset has 1,450 images: 900 Kvasir-SEG and 550 CVC-ClinicDB images.
Validation uses a held-out 100 Kvasir-SEG and 62 CVC-ClinicDB images. Unseen
target folders are `CVC-300` (60), `CVC-ColonDB` (380) and
`ETIS-LaribPolypDB` (196). These splits follow the PraNet benchmark package.

RGB images are directly resized to 256 x 256, converted to [0,1] tensors,
without crop or mean/std normalization. Masks use nearest-neighbor resize and
threshold >0. Training uses paired horizontal/vertical flips (p=0.5 each),
rotation uniform in [-180,180] degrees, ColorJitter(0.5,0.5,0.5,0.05),
autocontrast (p=0.2) and Gaussian blur radius uniform in [0.1,2.0]. Validation
and testing omit random augmentation.
