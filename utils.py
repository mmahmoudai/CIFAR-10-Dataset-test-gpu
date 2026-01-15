"""
Utility functions for data transforms, visualization, and helpers.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from typing import Tuple, List, Optional


# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# Normalization values for CIFAR-10
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_train_transforms() -> transforms.Compose:
    """Get data augmentation transforms for training."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_test_transforms() -> transforms.Compose:
    """Get transforms for testing/validation (no augmentation)."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_inference_transforms() -> transforms.Compose:
    """Get transforms for inference on new images."""
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Denormalize a tensor for visualization."""
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return tensor * std + mean


def show_images(images: torch.Tensor, 
                labels: Optional[List[int]] = None,
                predictions: Optional[List[int]] = None,
                num_images: int = 16,
                save_path: Optional[str] = None) -> None:
    """Display a grid of images with optional labels."""
    
    num_images = min(num_images, len(images))
    cols = 4
    rows = (num_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()
    
    for idx in range(num_images):
        ax = axes[idx]
        
        # Denormalize and convert to numpy
        img = denormalize(images[idx]).clamp(0, 1)
        img = img.permute(1, 2, 0).numpy()
        
        ax.imshow(img)
        ax.axis('off')
        
        # Add title with label/prediction
        title = ""
        if labels is not None:
            title = f"True: {CIFAR10_CLASSES[labels[idx]]}"
        if predictions is not None:
            pred_label = CIFAR10_CLASSES[predictions[idx]]
            if labels is not None:
                color = 'green' if labels[idx] == predictions[idx] else 'red'
                title += f"\nPred: {pred_label}"
                ax.set_title(title, color=color, fontsize=10)
            else:
                ax.set_title(f"Pred: {pred_label}", fontsize=10)
        elif title:
            ax.set_title(title, fontsize=10)
    
    # Hide unused axes
    for idx in range(num_images, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_training_history(train_losses: List[float],
                          val_losses: List[float],
                          train_accs: List[float],
                          val_accs: List[float],
                          save_path: Optional[str] = None) -> None:
    """Plot training and validation loss/accuracy curves."""
    
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, train_accs, 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, val_accs, 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training & Validation Accuracy', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history to {save_path}")
    
    plt.show()


def get_device() -> torch.device:
    """Get the best available device (CUDA > CPU)."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        print("CUDA not available, using CPU")
    return device


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    loss: float,
                    accuracy: float,
                    path: str) -> None:
    """Save a training checkpoint."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model: torch.nn.Module,
                    optimizer: Optional[torch.optim.Optimizer],
                    path: str,
                    device: torch.device) -> Tuple[int, float, float]:
    """Load a training checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    accuracy = checkpoint['accuracy']
    
    print(f"Loaded checkpoint from epoch {epoch} (loss: {loss:.4f}, acc: {accuracy:.2f}%)")
    return epoch, loss, accuracy


if __name__ == '__main__':
    # Test utilities
    print("Testing utilities...")
    
    device = get_device()
    print(f"\nDevice: {device}")
    
    print(f"\nCIFAR-10 classes: {CIFAR10_CLASSES}")
    
    # Test transforms
    train_tf = get_train_transforms()
    test_tf = get_test_transforms()
    print(f"\nTrain transforms: {train_tf}")
    print(f"Test transforms: {test_tf}")
