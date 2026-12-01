# Supervision Propagation for Weakly Supervised Point Cloud Semantic Segmentation

[Zhiyi Pan](https://scholar.google.com/citations?user=Mdtik3oAAAAJ), [Yupeng Li](https://openreview.net/profile?id=~Yupeng_Li5), [Nan Li](https://scholar.google.com/citations?user=WvB7B18AAAAJ), [Peng Jiang](https://scholar.google.com/citations?user=buQktfIAAAAJ), [Liang Wan](https://scholar.google.com/citations?user=QEmCbtoAAAAJ), [Wei Feng](https://scholar.google.com/citations?user=7ory1i8AAAAJ)

**Accepted at AAAI 2027.**

This repository is the official code implementation of SuperPro. SuperPro revisits propagation from the perspective of gradient diffusion for weakly supervised point cloud semantic segmentation. Instead of propagating discrete labels, SuperPro propagates the gradients induced by sparsely labeled points to unlabeled regions during backpropagation, enabling joint optimization of propagation and training.

![SuperPro network architecture](assets/network.png)

## Main Results

Results on S3DIS, ScanNetV2, and SemanticKITTI (mIoU, %).

| Dataset           | Sparse annotations | Backbone  | SuperPro mIoU (%) | Log                                                       |
| :----------------: | :----------------: | :-------: | :---------------: | :-------------------------------------------------------: |
| S3DIS Area 5      | 0.1%               | PointNeXt | 68.94             | [Run log](logs/superpro-s3dis-01.log)                     |
| S3DIS Area 5      | 0.01%              | PointNeXt | 64.28             | [Run log](logs/superpro-s3dis-001.log)                    |
| ScanNetV2 val     | 20 points (OTOC)   | PointNeXt | 64.83             | [Run log](logs/superpro-scannet-20pts-otoc-pointnext.log) |
| ScanNetV2 val     | 1%                 | PTv3      | 76.32             | [Run log](logs/superpro-scannet-1pct-ptv3.log)            |
| SemanticKITTI val | 0.1%               | PTv3      | 65.32             | [Run log](logs/superpro-semantickitti-01-ptv3.log)        |

## Environment Setup
For environment setup and dependency installation, please refer to [PointNeXt](https://github.com/guochengqian/PointNeXt#installation).

## Usage for S3DIS
### Dataset

We provide the annotated S3DIS dataset, which you can download using the link below.

```bash
mkdir -p data/S3DIS/
cd data/S3DIS
gdown https://drive.google.com/u/2/uc?id=1uMA58XjKjkmxwIq3dyIrMCIFWnZ0j_41
unzip s3dis.zip
```

### Training

For example, train SuperPro on the S3DIS dataset with 0.01% annotations.

```bash
CUDA_VISIBLE_DEVICES=0 python examples/segmentation/main.py --cfg cfgs/s3dis/pointnext-l-uni-001.yaml
```

### Test on Area 5

```bash
CUDA_VISIBLE_DEVICES=0 python examples/segmentation/main.py --cfg cfgs/s3dis/<YOUR_CONFIG> wandb.use_wandb=False mode=test --pretrained_path <YOUR_CHECKPOINT_PATH>
```

## Acknowledgements

This repository is built on [OpenPoints](https://github.com/guochengqian/openpoints) and [Pointcept](https://github.com/Pointcept/Pointcept). We thank their authors for their outstanding work and contributions to the community.
