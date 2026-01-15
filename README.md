# GPU Image Classification Training Project

A PyTorch project for training image classification models on GPU using the CIFAR-10 dataset.

## 🚀 Quick Start

### 1. Create Conda Environment

```bash
# Create and activate the environment
conda env create -f environment.yml
conda activate gpu-training
```

**Alternative (pip):**
```bash
# Install PyTorch with CUDA first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Then install other requirements
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
python download_dataset.py
```

### 3. Train Model

```bash
# Train CNN model for 20 epochs (default)
python train.py

# Train ResNet model for 50 epochs
python train.py --model resnet --epochs 50

# Quick test (1 epoch)
python train.py --epochs 1
```

### 4. Make Predictions

```bash
# Demo with CIFAR-10 test set
python predict.py --demo

# Predict single image
python predict.py --image path/to/image.jpg

# Batch prediction
python predict.py --image-dir path/to/images/
```

## 📁 Project Structure

```
├── environment.yml      # Conda environment with PyTorch CUDA
├── requirements.txt     # Pip dependencies
├── model.py            # CNN and ResNet model definitions
├── train.py            # Main training script
├── predict.py          # Inference script
├── download_dataset.py # Dataset downloader
├── utils.py            # Helper utilities
├── data/               # Downloaded datasets (created automatically)
└── outputs/            # Training outputs and checkpoints
```

## 🎯 Features

- **GPU Acceleration**: Automatic GPU detection and CUDA support
- **Two Model Options**: CNN and ResNet architectures
- **Data Augmentation**: Random crop, flip, color jitter
- **Checkpointing**: Save/resume training from checkpoints
- **Progress Tracking**: tqdm progress bars and training curves
- **Visualization**: Sample images and training history plots

## ⚙️ Training Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | cnn | Model: `cnn` or `resnet` |
| `--epochs` | 20 | Number of training epochs |
| `--batch-size` | 128 | Batch size |
| `--lr` | 0.001 | Learning rate |
| `--resume` | None | Path to checkpoint to resume |
| `--data-dir` | ./data | Dataset directory |
| `--output-dir` | ./outputs | Output directory |

## 🖥️ GPU Verification

Check GPU is being used during training:

```bash
# In a separate terminal
nvidia-smi

# Or watch continuously
nvidia-smi --loop=1
```

## 📊 Expected Results

| Model | Epochs | Test Accuracy |
|-------|--------|---------------|
| CNN | 20 | ~80-85% |
| ResNet | 50 | ~90-92% |

## 🐛 Troubleshooting

**CUDA not available:**
- Ensure NVIDIA drivers are installed
- Check PyTorch CUDA version matches your GPU drivers
- Verify with: `python -c "import torch; print(torch.cuda.is_available())"`

**Out of memory:**
- Reduce batch size: `--batch-size 64`
- Use the smaller CNN model instead of ResNet
