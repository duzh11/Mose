<div align="center">
  <h1>MOSE: Monocular Semantic Reconstruction Using NeRF-Lifted Noisy Priors</h1>
  <h3>IEEE RA-L 2024</h3>
  <p>
    <strong>Zhenhua Du</strong> ·
    <a href="https://binbin-xu.github.io/"><strong>Binbin Xu</strong></a> ·
    <strong>Haoyu Zhang</strong> ·
    <strong>Kai Huo</strong> ·
    <a href="https://shuaifengzhi.com/"><strong>Shuaifeng Zhi</strong></a>
  </p>
  <p>
    <a href="https://arxiv.org/abs/2409.14019">
      <img src="https://img.shields.io/badge/arXiv-MOSE-red" alt="Paper PDF">
    </a>
    <a href="https://ieeexplore.ieee.org/document/10685078">
      <img src="https://img.shields.io/badge/IEEE-MOSE-blue" alt="IEEE Xplore">
    </a>
  </p>
</div>

## Overview

<div align="center">
  <img src="media/teaser.png" alt="MOSE teaser" width="720">
</div>

MOSE is a NeRF-based semantic reconstruction pipeline that lifts noisy monocular priors (2D semantics, segment masks, normals) into a neural field to jointly recover geometry and semantics in both 3D and 2D.

## Installation

We use [uv](https://github.com/astral-sh/uv) to manage the Python environment:

```bash
pip install uv
uv sync
```

The `uv sync` command creates a virtual environment under `.venv` and installs all
dependencies specified in `pyproject.toml`.

## Data Preparation

<details>
<summary>ScanNet Scenes</summary>

1. Download the [ScanNetv2](http://www.scan-net.org/) scenes and update the dataset path in the config file.
2. Convert the raw scenes to the MOSE format:
   ```bash
   python exp_preprocess.py --data_type scannet
   ```
3. We select the following scenes for evaluation: `scene0050_00`, `scene0616_00`, `scene0378_00`, `scene0435_02`, `scene0084_00`, `scene0426_00`, `scene0025_00`, and `scene0169_00`.

</details>

<details>
<summary>Monocular Priors</summary>

- **Semantic priors:** we employ [DeepLabV3+](https://github.com/VainF/DeepLabV3Plus-Pytorch) with a ResNet-101 backbone to generate 2D semantic predictions. The checkpoint can be downloaded [here](https://drive.google.com/file/d/1rDmNt_gCmTWizHZ3BeJb4JyQp5mDvv7M/view?usp=sharing)
- **Segmentation priors:** run [`preprocess/preprocess_spp.py`](preprocess/preprocess_spp.py) for superpixel priors and [`preprocess/preprocess_sam.py`](preprocess/preprocess_sam.py) for SAM priors (stored under `grids/`).
- **Normal priors:** follow the NeuRIS preprocessing steps described [here](https://github.com/jiepengwang/NeuRIS/blob/main/preprocess/README.md).

</details>

<details>
<summary>Data Organization</summary>

Each scene directory should follow the structure below:

```text
<scene_name>
|-- cameras_sphere.npz          # camera intrinsics/extrinsics
|-- image/train/0000.png        # RGB images (train/test)
|-- depth/train/0000.png        # metric depth maps
|-- pose/train/0000.txt         # camera-to-world poses
|-- normal/pred_normal/0000.npz # normal priors
|-- semantic
|   |-- semantic_GT/0000.png
|   |-- predicted_semantic/0000.png
|-- grids
|   |-- sam/0000.png            # SAM segments
|   |-- spp_seg/0000.png        # superpixels
|-- xxx.ply                     # ground-truth mesh
|-- xxx.labels.ply              # ground-truth semantic mesh
|-- trans_n2w.txt               # normalization-to-world transform
```

</details>

## Training

```bash
python exp_runner.py --mode train --conf ./confs/demo.conf --scene_name scene0050_00
```

## Mesh Extraction

```bash
python exp_runner.py --mode validate_mesh --conf ./confs/demo.conf --is_continue
```

This generates both geometric and semantic meshes.

## Rendering 2D Images

```bash
python exp_runner.py --mode validate_image --conf ./confs/demo.conf --is_continue
```

## Evaluation

```bash
python exp_evaluation.py --mode eval_3D_mesh_TSDF --exp_name demo
python exp_evaluation.py --mode eval_semantic_3D --exp_name demo
python exp_evaluation.py --mode eval_semantic_2D --exp_name demo
```

## Acknowledgements

- Our work is built on [NeuRIS](https://github.com/jiepengwang/NeuRIS) and [Manhattan-SDF](https://github.com/zju3dv/manhattan_sdf).
- Parts of the code are adapted from [Semantic-NeRF](https://github.com/Harry-Zhi/semantic_nerf) and [MonoSDF](https://github.com/autonomousvision/monosdf).

## Citation
```bibtex
@article{du2024mose,
  title     = {MOSE: Monocular Semantic Reconstruction Using NeRF-Lifted Noisy Priors},
  author    = {Du, Zhenhua and Xu, Binbin and Zhang, Haoyu and Huo, Kai and Zhi, Shuaifeng},
  journal   = {IEEE Robotics and Automation Letters},
  year      = {2024},
  volume    = {9},
  number    = {11},
  pages     = {10343--10350},
  publisher = {IEEE}
}
```
