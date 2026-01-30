# DeiT: Data-Efficient Image Transformer

A PyTorch implementation of the **Data-Efficient Image Transformer (DeiT)** trained on MNIST using knowledge distillation from a pre-trained ResNet50 teacher model.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

This project implements a Vision Transformer (ViT) variant that uses **knowledge distillation** to achieve high accuracy with less training data. The key innovation is the addition of a **distillation token** that learns to mimic a teacher network's predictions.

### Key Features

- **Vision Transformer architecture** adapted for small images (28x28)
- **Knowledge distillation** from pre-trained ResNet50
- **Dual-head prediction** using both classification and distillation tokens
- Achieves **~97-98% accuracy** on MNIST

## Architecture

```
Input Image (28x28x3)
        │
        ▼
┌─────────────────────┐
│   Patch Embedding   │  ← 7x7 patches → 16 tokens
│   (Conv2d 7x7)      │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│ [CLS] + Patches +   │  ← Prepend CLS token, append DIST token
│      [DIST]         │
│  + Positional Emb   │  ← Add learnable positional embeddings
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│    Transformer      │
│  Encoder (6 layers) │  ← Multi-head self-attention + FFN
└─────────────────────┘
        │
        ├───────────────────┐
        ▼                   ▼
┌──────────────┐    ┌──────────────┐
│  CLS Token   │    │  DIST Token  │
│     Head     │    │     Head     │
└──────────────┘    └──────────────┘
        │                   │
        └─────────┬─────────┘
                  ▼
           Final Prediction
           (Average of both)
```

## Requirements

```bash
torch>=2.0.0
torchvision>=0.15.0
numpy
matplotlib
```

## Quick Start

### Option 1: Google Colab (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/DeiT_Data_Efficient_Image_Transformer.ipynb)

1. Click the badge above to open in Colab
2. Enable GPU: `Runtime` → `Change runtime type` → `T4 GPU`
3. Run all cells

### Option 2: Local Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/DeiT-MNIST.git
cd DeiT-MNIST

# Install dependencies
pip install torch torchvision numpy matplotlib

# Run the notebook
jupyter notebook DeiT_Data_Efficient_Image_Transformer.ipynb
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `IMG_SIZE` | 28 | Input image size |
| `PATCH_SIZE` | 7 | Size of image patches |
| `EMBED_DIM` | 128 | Embedding dimension |
| `ATTENTION_HEADS` | 4 | Number of attention heads |
| `TRANSFORMER_LAYERS` | 6 | Number of transformer layers |
| `BATCH_SIZE` | 256 | Training batch size |
| `EPOCHS_STUDENT` | 15 | Training epochs |
| `TEMPERATURE` | 4 | Distillation temperature |
| `ALPHA` | 0.5 | KD loss weight |

## Knowledge Distillation

The model uses a combined loss function:

$$\mathcal{L} = \alpha \cdot T^2 \cdot \text{KL}(p_s \| p_t) + (1-\alpha) \cdot \text{CE}(z_s, y)$$

Where:
- $p_s$ = softmax(student_logits / T)
- $p_t$ = softmax(teacher_logits / T)
- $T$ = temperature (softens distributions)
- $\alpha$ = weight between distillation and classification loss

## Results

| Model | Parameters | Test Accuracy |
|-------|------------|---------------|
| Teacher (ResNet50) | 23.5M | ~99% |
| Student (DeiT) | ~0.5M | ~97-98% |

The student model achieves competitive accuracy with **~50x fewer parameters** than the teacher!

## Project Structure

```
DeiT-MNIST/
├── DeiT_Data_Efficient_Image_Transformer.ipynb  # Main notebook
├── README.md                                     # This file
├── requirements.txt                              # Dependencies
└── images/                                       # (Optional) Result images
```

## References

- [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877) - Original DeiT paper
- [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) - Original ViT paper
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) - Knowledge distillation paper

## Citation

If you use this code in your research, please cite:

```bibtex
@article{touvron2021training,
  title={Training data-efficient image transformers & distillation through attention},
  author={Touvron, Hugo and Cord, Matthieu and Douze, Matthijs and Massa, Francisco and Sablayrolles, Alexandre and J{\'e}gou, Herv{\'e}},
  journal={International Conference on Machine Learning},
  year={2021}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for transformer implementations
- [PyTorch](https://pytorch.org/) team for the amazing framework
- [Google Colab](https://colab.research.google.com/) for free GPU access
