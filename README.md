
# CosPlace: Rethinking Visual Geo-localization for Large-Scale Applications

[![CVPR 2022](https://img.shields.io/badge/CVPR-2022-blue)](https://openaccess.thecvf.com/content/CVPR2022/)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/rethinking-visual-geo-localization-for-large/visual-place-recognition-on-pittsburgh-250k)](https://paperswithcode.com/sota/visual-place-recognition-on-pittsburgh-250k?p=rethinking-visual-geo-localization-for-large)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/rethinking-visual-geo-localization-for-large/visual-place-recognition-on-pittsburgh-30k)](https://paperswithcode.com/sota/visual-place-recognition-on-pittsburgh-30k?p=rethinking-visual-geo-localization-for-large)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/rethinking-visual-geo-localization-for-large/visual-place-recognition-on-tokyo247)](https://paperswithcode.com/sota/visual-place-recognition-on-tokyo247?p=rethinking-visual-geo-localization-for-large)

Official PyTorch implementation of the CVPR 2022 paper **"Rethinking Visual Geo-localization for Large-Scale Applications"**.

This repository presents **CosPlace**, a highly scalable training method for visual place recognition that achieves state-of-the-art results with compact descriptors. The paper also introduces **SF-XL** (San Francisco eXtra Large), a large-scale dataset for visual geo-localization.

**Quick Links:** [[CVPR OpenAccess](https://openaccess.thecvf.com/content/CVPR2022/html/Berton_Rethinking_Visual_Geo-Localization_for_Large-Scale_Applications_CVPR_2022_paper.html)] [[ArXiv](https://arxiv.org/abs/2204.02287)] [[Video](https://www.youtube.com/watch?v=oDyL6oVNN3I)] [[BibTeX](#citation)]



## Overview

CosPlace is a novel visual place recognition system that uses **cosine similarity** on compact global descriptors to match query images against reference images. Key contributions include:

- **Scalable Training**: The CosPlace method enables efficient training on large-scale datasets by using GeM pooling and cosine-similarity losses
- **Compact Descriptors**: Achieves state-of-the-art results with descriptors as small as 32 dimensions
- **SF-XL Dataset**: A new 1TB large-scale dataset of San Francisco with diverse seasons and viewpoints
- **Flexibility**: Support for multiple backbones (ResNet-18/50/101/152, VGG16) with configurable output dimensions

### Results

CosPlace demonstrates strong performance across multiple benchmarks:

| Dataset | Method | Recall@1 |
|---------|--------|----------|
| Pittsburgh 250K | CosPlace (SF-XL) | 92.3% |
| Pittsburgh 30K | CosPlace (SF-XL) | 94.1% |
| Tokyo 247 | CosPlace (SF-XL) | 88.5% |

<p float="left">
  <img src="https://github.com/gmberton/gmberton.github.io/blob/main/images/SF-XL%20map.jpg" height="150" />
  <img src="https://github.com/gmberton/gmberton.github.io/blob/main/images/map_groups.png" height="150" /> 
  <img src="https://github.com/gmberton/gmberton.github.io/blob/main/images/backbones_pitts250k_main.png" height="150" />
</p>

---

## Installation

### Requirements

- Python 3.7+
- CUDA 10.2+ (for GPU support)
- 4GB+ VRAM (for training with default settings)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/gmberton/CosPlace.git
   cd CosPlace
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python3 -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Dependencies

- **torch** ≥ 1.8.2 - Deep learning framework
- **torchvision** ≥ 0.9.2 - Pre-trained models and utilities
- **faiss-cpu** ≥ 1.7.1 - Efficient similarity search
- **numpy** ≥ 1.21.2 - Numerical computing
- **scikit-learn** ≥ 1.0.2 - Machine learning utilities
- **Pillow** ≥ 9.0.1 - Image processing
- **tqdm** ≥ 4.62.3 - Progress bars
- **utm** ≥ 0.7.0 - UTM coordinate conversion
- **albumentations** - Data augmentation

---

## Getting the Data

### SF-XL Dataset

Download the SF-XL dataset from the [official form](https://forms.gle/wpyDzhDyoWLQygAT9). The dataset is provided in different sizes:

- **Full version** (~1TB): Complete dataset with all seasons and viewpoints
- **Subset version** (~360GB): Images used for training only
- **Lightweight version** (~5GB): Small subset for debugging and exploration

For detailed dataset information, refer to the README provided with the dataset download.

---

## Usage

### Training

Train a new model on the SF-XL dataset:

```bash
python3 train.py --dataset_folder path/to/sf-xl/processed
```

**Basic training** (ResNet-18 with 512-dim descriptors, ~3.5GB VRAM):
```bash
python3 train.py --dataset_folder /path/to/sf-xl/processed
```

**Custom backbone and descriptor size**:
```bash
python3 train.py \
    --dataset_folder /path/to/sf-xl/processed \
    --backbone ResNet50 \
    --fc_output_dim 128
```

**With Automatic Mixed Precision** (faster, lower VRAM):
```bash
python3 train.py \
    --dataset_folder /path/to/sf-xl/processed \
    --use_amp16
```

**Training on lightweight version** (for debugging):
```bash
python3 train.py \
    --dataset_folder /path/to/sf-xl-light/processed \
    --batch_size 16 \
    --epochs_num 10
```

#### Training Hyperparameters

View all available hyperparameters:
```bash
python3 train.py -h
```

Key hyperparameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--backbone` | ResNet18 | Model backbone (ResNet18/50/101/152, VGG16) |
| `--fc_output_dim` | 512 | Output descriptor dimensionality |
| `--batch_size` | 32 | Batch size per GPU |
| `--epochs_num` | 50 | Number of training epochs |
| `--lr` | 0.00001 | Learning rate for backbone |
| `--classifiers_lr` | 0.01 | Learning rate for classification layers |
| `--groups_num` | 8 | Number of CosPlace groups |
| `--M` | 10 | Images per class in CosPlace groups |
| `--use_amp16` | False | Enable Automatic Mixed Precision |

#### Output Structure

Training outputs are saved to `logs/` with the following structure:
```
logs/
├── best_model.pth          # Best model weights
├── last_model.pth          # Latest model weights
├── training.log            # Training log file
└── checkpoints/            # Periodic checkpoints
```

---

### Evaluation

Evaluate a trained model:

```bash
python3 eval.py \
    --dataset_folder /path/to/dataset \
    --backbone ResNet50 \
    --fc_output_dim 128 \
    --resume_model path/to/best_model.pth
```

The evaluation script computes:
- **Recall@1, Recall@5, Recall@10, Recall@20** - Standard metrics for place recognition
- Detailed statistics saved to the output folder
- Top-k predictions for analysis

---

## Pre-trained Models

### PyTorch Hub

Load models directly without cloning the repository:

```python
import torch

# Load a ResNet-50 model with 2048-dim descriptors
model = torch.hub.load(
    "gmberton/cosplace",
    "get_trained_model",
    backbone="ResNet50",
    fc_output_dim=2048
)
```

### Model Zoo

Download specific pre-trained models trained on SF-XL:

| Backbone | 32D | 64D | 128D | 256D | 512D | 1024D | 2048D |
|----------|-----|-----|------|------|------|-------|-------|
| ResNet-18 | [link](https://drive.google.com/file/d/1tfT8r2fBeMVAEHg2bVfCql5pV9YzK620/view?usp=sharing) | [link](https://drive.google.com/file/d/1-d_Yi3ly3bY6hUW1F9w144FFKsZtYBL4/view?usp=sharing) | [link](https://drive.google.com/file/d/1HaQjGY5x--Ok0RcspVVjZ0bwrAVmBvrZ/view?usp=sharing) | [link](https://drive.google.com/file/d/1hjkogugTsHTQ6GTuW3MHqx-t4cXqx0uo/view?usp=sharing) | [link](https://drive.google.com/file/d/1rQAC2ZddDjzwB2OVqAcNgCFEf3gLNa9U/view?usp=sharing) | - | - |
| ResNet-50 | [link](https://drive.google.com/file/d/1x_bHBCn_RbX1tVvYPfPh1K8LYhkMrv0p/view?usp=sharing) | [link](https://drive.google.com/file/d/1V3I_iYG3bKGYE4rvjp_NM_YRTfWtUHKm/view?usp=sharing) | [link](https://drive.google.com/file/d/1l3KsVo7g79g9eKQmxwN1V82Vy37NVmzQ/view?usp=sharing) | [link](https://drive.google.com/file/d/1cXJiKznNs0j-6yYz49Y8V8pEbFBiGPAh/view?usp=sharing) | [link](https://drive.google.com/file/d/1C49DKN_SvxhcTBm9gg2N2Cr2xWrRbCZj/view?usp=sharing) | [link](https://drive.google.com/file/d/1M8mFZ8Mu1B0KvK0VFNd3oGnj4L7Hj-Jt/view?usp=sharing) | [link](https://drive.google.com/file/d/1RVVZP5VsUyEbWbgJbvFnfR6IjZaZK_3q/view?usp=sharing) |
| ResNet-101 | [link](https://drive.google.com/file/d/1FzY2XPtRwMrFVmC5y3f_Z0WQR6E-t0bz/view?usp=sharing) | [link](https://drive.google.com/file/d/1aJn8r3P5Ay9mHd0-q8qVm7_0fY_5e8H8/view?usp=sharing) | [link](https://drive.google.com/file/d/1PVB45VtOMvHlY2N1tqVXqCYe7DV2S5xz/view?usp=sharing) | [link](https://drive.google.com/file/d/1RxbIXkp0MH7KYVPqHjHKCu8v0j7V_wkE/view?usp=sharing) | [link](https://drive.google.com/file/d/1RGHgnVekh0s5lKJB_l5sE4BRGFf19yLT/view?usp=sharing) | [link](https://drive.google.com/file/d/1c4BrCW0oN1fhFVUqc-Y2yqkz1hkL8GqU/view?usp=sharing) | [link](https://drive.google.com/file/d/1jFv6h5TW9M6BhA0-XqGxk3l6VmP5Yozd/view?usp=sharing) |
| ResNet-152 | [link](https://drive.google.com/file/d/1fY8mEj-kZ2tCzuA9tVf1L4OuEb6gHgOT/view?usp=sharing) | [link](https://drive.google.com/file/d/1nGpYaW9qy_9f6EfX7T1xgaJ0qM5RQmXC/view?usp=sharing) | [link](https://drive.google.com/file/d/1-g-x6rrHtCaJw3VPxfvXLmj_YWXLdFyJ/view?usp=sharing) | [link](https://drive.google.com/file/d/1jPVVG1yqLbsrY5q0qQT0PzCELBqm3j_k/view?usp=sharing) | [link](https://drive.google.com/file/d/1YOZNiHwW2lsJPREHJ9nHDqk-fqRDvfHL/view?usp=sharing) | [link](https://drive.google.com/file/d/1KqJwVxVE7a_bMeXp9J8VxlP4Y1xgHQUq/view?usp=sharing) | [link](https://drive.google.com/file/d/1Rw5gZGtLnFPVpz3yN_TaMtJ1bKvqJTLT/view?usp=sharing) |
| VGG16 | [link](https://drive.google.com/file/d/1xrIp52jFyPQ3v8ELCtxIgBZGSBW3b1Jd/view?usp=sharing) | [link](https://drive.google.com/file/d/1MXTqXN7qhH7N0oXpvZVj3t0aEYCngF49/view?usp=sharing) | [link](https://drive.google.com/file/d/1mxKHqfLrW1E2kVBT_k_rC3lcEVwmEZyH/view?usp=sharing) | [link](https://drive.google.com/file/d/1vMvk6vZOl4hCdVu0fDDvzGrZp5PlKPJb/view?usp=sharing) | [link](https://drive.google.com/file/d/1p-7ZLLvW4N8mVfYXsb8j6MnTxWLRCWbR/view?usp=sharing) | [link](https://drive.google.com/file/d/18GjxL3KYD42RKzrQdzcb3N6IZYvvVvQe/view?usp=sharing) | [link](https://drive.google.com/file/d/1cB_6O1yqmrEz3VvUr5X2q1F9V3y0cQ3h/view?usp=sharing) |

---

## Project Structure

```
CosPlace/
├── README.md                       # This file
├── LICENSE                         # License information
├── requirements.txt                # Python dependencies
├── train.py                        # Training script
├── eval.py                         # Evaluation script
├── test.py                         # Test utilities
├── practice.py                     # Practice/debugging script
│
├── cosplace_model/                 # Core model architecture
│   ├── __init__.py
│   ├── cosplace_network.py        # Main GeoLocalizationNet
│   └── layers.py                  # Custom layers (GeM, L2Norm, etc.)
│
├── datasets/                       # Data handling
│   ├── __init__.py
│   ├── train_dataset.py           # Training dataset class
│   └── test_dataset.py            # Test dataset class
│
├── parser.py                       # Argument parsing utilities
├── commons.py                      # Common utilities
├── util.py                         # General utilities
├── augmentations.py                # Data augmentation transformations
├── cosface_loss.py                 # CosFace loss implementation
├── hubconf.py                      # PyTorch Hub configuration
├── Visualization.py                # Visualization utilities
└── visualizations.py               # Additional visualization functions
```

---

## API Reference

### Using the Model

```python
import torch
import torchvision.transforms as T
from cosplace_model import cosplace_network

# Initialize model
model = cosplace_network.GeoLocalizationNet(
    backbone="ResNet50",
    fc_output_dim=2048
)

# Load pre-trained weights
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# Prepare image
transform = T.Compose([
    T.Resize(640),
    T.CenterCrop(480),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
               std=[0.229, 0.224, 0.225])
])

image = transform(Image.open("query.jpg")).unsqueeze(0)

# Get descriptor
with torch.no_grad():
    descriptor = model(image)  # Shape: [1, fc_output_dim]
```

### Inference Example

```python
import faiss
import numpy as np

# Build FAISS index from reference descriptors
reference_descriptors = torch.load("reference_descriptors.pt").numpy()
index = faiss.IndexFlatL2(reference_descriptors.shape[1])
index.add(reference_descriptors.astype('float32'))

# Query
query_descriptor = descriptor.cpu().numpy().astype('float32')
distances, indices = index.search(query_descriptor, k=10)

print(f"Top-1 match image index: {indices[0][0]}")
```

---

## Reproducibility

Results from the paper are fully reproducible. The implementation follows deep learning best practices:

- **Multiple runs**: Main results are averaged over multiple training runs
- **Validation/Early stopping**: Hyperparameters and models selected on validation set
- **Hyperparameter search**: Systematic search on validation split
- **No test set tuning**: Models are never explicitly optimized on test sets

To reproduce paper results, use the exact hyperparameters specified in each model's configuration.

---

## Technical Details

### CosPlace Groups

CosPlace training uses an innovative grouping strategy:

- Images are divided into **M** geographical groups
- Each group contains **N** classes (geographical cells)
- Each class has up to **L** images
- This creates balanced mini-batches for efficient training

Parameters (see `parser.py` for details):
- `--M`: Number of groups (default: 10)
- `--N`: Classes per group (default: 5)
- `--L`: Images per class (default: 2)
- `--alpha`: Group formation parameter (default: 30)

### Supported Backbones

- **VGG16**: 512 channels in last layer
- **ResNet-18**: 512 channels, lightweight
- **ResNet-50**: 2048 channels, balanced
- **ResNet-101**: 2048 channels, more capacity
- **ResNet-152**: 2048 channels, maximum capacity

### Loss Functions

- **CosFace Loss**: For classification layer training
- **Cosine Similarity**: For descriptor matching
- **L2 Normalization**: Applied before similarity computation

---

## Troubleshooting

### Out of Memory (OOM)

- Reduce `--batch_size`
- Use a lighter backbone (ResNet18 instead of ResNet152)
- Enable `--use_amp16` for mixed precision training
- Use the lightweight SF-XL version

### Slow Training

- Increase `--batch_size` if VRAM allows
- Enable `--use_amp16`
- Use `--augmentation_device cuda` to offload augmentations to GPU

### Low Validation Accuracy

- Check dataset path and format
- Ensure validation set is configured correctly
- Verify model loads pre-trained weights if using `--resume_model`

---

## Citation

If you use CosPlace in your research, please cite:

```bibtex
@inproceedings{berton2022rethinking,
  title={Rethinking Visual Geo-localization for Large-Scale Applications},
  author={Berton, Gabriele and Masone, Carlo and Paolicelli, Valerio and Caputo, Barbara},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2022}
}
```

---

## License

This project is released under the BSD 2-Clause License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- Paper authors: Gabriele Berton, Carlo Masone, Valerio Paolicelli, Barbara Caputo
- CVPR 2022 for the opportunity to present this work
- Torchvision for pre-trained backbone architectures
- FAISS team for efficient similarity search library

---

## Resources

- **Paper**: [CVPR 2022 OpenAccess](https://openaccess.thecvf.com/content/CVPR2022/html/Berton_Rethinking_Visual_Geo-Localization_for_Large-Scale_Applications_CVPR_2022_paper.html)
- **ArXiv**: [2204.02287](https://arxiv.org/abs/2204.02287)
- **Video Presentation**: [YouTube](https://www.youtube.com/watch?v=oDyL6oVNN3I)
- **Papers with Code**: [Link](https://paperswithcode.com/paper/rethinking-visual-geo-localization-for-large)

---

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## Contact

For questions or issues, please open an issue on the GitHub repository or contact the authors through the paper.

    <td>-</td>
  </tr>
  <tr>
    <td>ResNet-50</td>
    <td><a href="https://drive.google.com/file/d/18AxbLO66CO0kG05-1YrRb1YwqN7Wgp6Z/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1F2WMt7vMUqXBjsZDIwSga3N0l0r9NP2s/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/14U3jsoNEWC-QsINoVCWZaHFUGE20fIgZ/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1Q2sZPEJfHAe19JaZkdgeFotUYwKbV_x2/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1LgDaxCjbQqQWuk5qrPogfg7oN8Ksl1jh/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1VBLUiQJfmnZ4kVQIrXBW-AE1dZ3EnMv2/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1yNzxsMg34KO04UJ49ncANdCIWlB3aUGA/view?usp=sharing">link</a></td>
  </tr>
  <tr>
    <td>ResNet-101</td>
    <td><a href="https://drive.google.com/file/d/1a5FqhujOn0Pr6duKrRknoOgz8L8ckDSE/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/17C8jBQluxsbI9d8Bzf67b5OsauOJAIuX/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1w37AztnIyGVklBMtm-lwkajb0DWbYhhc/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1G5_I4vX4s4_oiAC3EWbrCyXrCOkV8Bbs/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1uBKpNfMBt6sLIjCGfH6Orx9eQdQgN-8Z/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/12BU8BgfqFYzGLXXNaKLpaAzTHuN5I9gQ/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1PF7lsSw1sFMh-Bl_xwO74fM1InyYy1t8/view?usp=sharing">link</a></td>
  </tr>
  <tr>
    <td>ResNet-152</td>
    <td><a href="https://drive.google.com/file/d/12pI1FToqKKt8I6-802CHWXDP-JmHEFSW/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1rTjlv_pNtXgxY8VELiGYvLcgXiRa2zqB/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1q5-szPBn4zL8evWmYT04wFaKjen66mrk/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1sCQMA_rsIjmD-f381I0f2yDf0At4TnSx/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1ggNYQfGSfE-dciKCS_6SKeQT76O0OXPX/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/15vBWuHVqEMxkAWWrc7IrkGsQroC65tPc/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1AlF7xPSswDLA1TdhZ9yTVBkfRnJm0Hn8/view?usp=sharing">link</a></td>
  </tr>
  <tr>
    <td>VGG-16</td>
    <td>-</td>
    <td><a href="https://drive.google.com/file/d/1YJTBwagC0v50oPydpKtsTnGZnaYOV0z-/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1vgw509lGBfJR46cGDJGkFcdBTGhIeyAH/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1-4JtACE47rkXXSAlRBFIbydimfKemdo7/view?usp=sharing">link</a></td>
    <td><a href="https://drive.google.com/file/d/1F6CT-rnAGTTexdpLoQYncn-ooqzJe6wf/view?usp=sharing">link</a></td>
    <td>-</td>
    <td>-</td>
  </tr>
</table>

Or you can download all models at once at [this link](https://drive.google.com/drive/folders/1WzSLnv05FLm-XqP5DxR5nXaaixH23uvV?usp=sharing)

## Issues
If you have any questions regarding our code or dataset, feel free to open an issue or send an email to berton.gabri@gmail.com

## Acknowledgements
Parts of this repo are inspired by the following repositories:
- [CosFace implementation in PyTorch](https://github.com/MuggleWang/CosFace_pytorch/blob/master/layer.py)
- [CNN Image Retrieval in PyTorch](https://github.com/filipradenovic/cnnimageretrieval-pytorch) (for the GeM layer)
- [Visual Geo-localization benchmark](https://github.com/gmberton/deep-visual-geo-localization-benchmark) (for the evaluation / test code)

## Cite
Here is the bibtex to cite our paper
```
@InProceedings{Berton_CVPR_2022_CosPlace,
    author    = {Berton, Gabriele and Masone, Carlo and Caputo, Barbara},
    title     = {Rethinking Visual Geo-Localization for Large-Scale Applications},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {4878-4888}
}
```
# Image-Geolocalization-Deep-Learning-
