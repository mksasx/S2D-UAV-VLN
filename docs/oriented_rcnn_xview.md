# Oriented R-CNN (Swin-Tiny + xView)

The paper's `O-RCNN` is **Oriented R-CNN** (ICCV 2021), not Occlusion R-CNN. The reproducible statement for this project is:

> reproduce an Oriented R-CNN detector with Swin-Tiny on xView following FELA, using the official MMRotate/Oriented R-CNN implementation.

There is no public FELA xView checkpoint in the authors' repository as of the pinned audit commit. Do not describe a locally trained weight as an “official FELA checkpoint.” The original Oriented R-CNN author implementation publishes DOTA/HRSC R50/R101 weights; MMRotate supplies the Swin-Tiny recipe used here.

## Environment

Use MMRotate's `dev-1.x`/`1.x` stack in a dedicated environment whose CUDA/PyTorch/MMCV versions match. OpenMMLab packages have a strict compatibility matrix, so install the correct MMCV wheel rather than allowing an arbitrary source build.

```bash
conda create -n s2d-orcnn python=3.10 -y
conda activate s2d-orcnn
pip install -U openmim
mim install 'mmengine>=0.10,<1.0'
mim install 'mmcv>=2.0.0rc4,<2.2.0'
mim install 'mmdet>=3.0.0rc6,<3.4.0'
git clone --branch dev-1.x https://github.com/open-mmlab/mmrotate.git external/mmrotate
pip install -v -e external/mmrotate
```

Pin the exact MMRotate commit in the experiment log. The audited upstream references are:

- Oriented R-CNN paper: <https://openaccess.thecvf.com/content/ICCV2021/html/Xie_Oriented_R-CNN_for_Object_Detection_ICCV_2021_paper.html>
- author implementation: <https://github.com/jbwang1997/OBBDetection>
- MMRotate recipe: <https://github.com/open-mmlab/mmrotate/tree/dev-1.x/configs/oriented_rcnn>
- FELA placeholder repository: <https://github.com/yifeisu/FELA>

## Data and training

Download xView from its official distribution and convert the axis-aligned GeoJSON boxes into zero-angle DOTA quadrilaterals:

```bash
python scripts/convert_xview_to_dota.py \
  --geojson /datasets/xview/xView_train.geojson \
  --images /datasets/xview/train_images \
  --output data/xview_dota --val-fraction 0.1 --seed 42
```

Train on four GPUs. `batch_size=2` per process gives the FELA total batch size 8:

```bash
torchrun --nproc-per-node=4 external/mmrotate/tools/train.py \
  configs/mmrotate/oriented_rcnn_swin_tiny_fpn_1x_xview_le90.py \
  --work-dir work_dirs/oriented_rcnn_swin_tiny_xview
```

The config fixes Swin-Tiny, AdamW, 12 epochs, total batch size 8, and LR `2e-4`. It does not invent detector accuracy or weights. Set `model.oriented_rcnn_checkpoint` to the selected `best_*.pth`/`epoch_12.pth`; evaluation records SHA-256 hashes for the policy checkpoint and both detector artifacts.

At runtime the provider accepts both legacy MMRotate class-wise arrays and modern `DetDataSample` output, converts rotated boxes to enclosing `xyxy` boxes for RGB-D back-projection, keeps score-sorted Top-K detections, and maps class names to deterministic semantic descriptors of `data.proposal_dim` dimensions.
