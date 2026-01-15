"""
Download CIFAR-10 Dataset
This script downloads the CIFAR-10 dataset using torchvision.
"""

import os
import argparse
from torchvision import datasets
from utils import get_train_transforms, get_test_transforms, show_images, CIFAR10_CLASSES


def download_cifar10(data_dir: str = './data', show_samples: bool = True) -> None:
    """
    Download CIFAR-10 dataset and optionally display sample images.
    
    Args:
        data_dir: Directory to save the dataset
        show_samples: Whether to display sample images after download
    """
    print("=" * 60)
    print("CIFAR-10 Dataset Downloader")
    print("=" * 60)
    
    os.makedirs(data_dir, exist_ok=True)
    
    # Download training set
    print("\nDownloading training set...")
    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=get_test_transforms()  # Use test transforms for visualization
    )
    print(f"  Training samples: {len(train_dataset):,}")
    
    # Download test set
    print("\nDownloading test set...")
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=get_test_transforms()
    )
    print(f"  Test samples: {len(test_dataset):,}")
    
    # Dataset info
    print("\n" + "=" * 60)
    print("Dataset Information")
    print("=" * 60)
    print(f"  Image size: 32x32 RGB")
    print(f"  Number of classes: {len(CIFAR10_CLASSES)}")
    print(f"  Classes: {', '.join(CIFAR10_CLASSES)}")
    print(f"  Total training images: {len(train_dataset):,}")
    print(f"  Total test images: {len(test_dataset):,}")
    print(f"  Data directory: {os.path.abspath(data_dir)}")
    
    # Show sample images
    if show_samples:
        print("\nDisplaying sample images...")
        import torch
        
        # Get sample images from each class
        samples_per_class = 1
        sample_images = []
        sample_labels = []
        
        class_counts = {i: 0 for i in range(10)}
        
        for img, label in train_dataset:
            if class_counts[label] < samples_per_class:
                sample_images.append(img)
                sample_labels.append(label)
                class_counts[label] += 1
            
            if all(c >= samples_per_class for c in class_counts.values()):
                break
        
        sample_images = torch.stack(sample_images)
        show_images(sample_images, sample_labels, num_images=10, 
                   save_path=os.path.join(data_dir, 'sample_images.png'))
    
    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Download CIFAR-10 dataset')
    parser.add_argument('--data-dir', type=str, default='./data',
                        help='Directory to save dataset (default: ./data)')
    parser.add_argument('--no-show', action='store_true',
                        help='Do not display sample images')
    
    args = parser.parse_args()
    
    download_cifar10(
        data_dir=args.data_dir,
        show_samples=not args.no_show
    )


if __name__ == '__main__':
    main()
