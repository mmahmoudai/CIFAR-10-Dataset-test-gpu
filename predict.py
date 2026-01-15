"""
Image Prediction/Inference Script
Make predictions on new images using a trained model.
"""

import os
import argparse
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms

from model import get_model
from utils import (
    get_device, get_inference_transforms, load_checkpoint,
    CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD
)


def predict_image(model: torch.nn.Module,
                  image_path: str,
                  device: torch.device,
                  transform: transforms.Compose) -> tuple[str, float, list]:
    """
    Predict class for a single image.
    
    Returns:
        tuple: (predicted_class, confidence, all_probabilities)
    """
    # Load and transform image
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Get prediction
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
        confidence, predicted_idx = probabilities.max(0)
    
    predicted_class = CIFAR10_CLASSES[predicted_idx.item()]
    confidence_pct = confidence.item() * 100
    
    return predicted_class, confidence_pct, probabilities.cpu().tolist()


def predict_batch(model: torch.nn.Module,
                  image_paths: list,
                  device: torch.device,
                  transform: transforms.Compose) -> list:
    """Predict classes for multiple images."""
    results = []
    
    for path in image_paths:
        try:
            pred_class, confidence, probs = predict_image(
                model, path, device, transform
            )
            results.append({
                'path': path,
                'predicted_class': pred_class,
                'confidence': confidence,
                'probabilities': {
                    CIFAR10_CLASSES[i]: probs[i] * 100 
                    for i in range(len(CIFAR10_CLASSES))
                }
            })
        except Exception as e:
            results.append({
                'path': path,
                'error': str(e)
            })
    
    return results


def demo_with_cifar(model: torch.nn.Module,
                    device: torch.device,
                    num_samples: int = 10) -> None:
    """Demo predictions using CIFAR-10 test set."""
    from torchvision import datasets
    from utils import get_test_transforms, show_images
    
    print("\nLoading CIFAR-10 test set for demo...")
    test_dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=get_test_transforms()
    )
    
    # Get random samples
    import random
    indices = random.sample(range(len(test_dataset)), num_samples)
    
    images = []
    true_labels = []
    pred_labels = []
    
    model.eval()
    with torch.no_grad():
        for idx in indices:
            image, label = test_dataset[idx]
            images.append(image)
            true_labels.append(label)
            
            # Predict
            output = model(image.unsqueeze(0).to(device))
            pred = output.argmax(1).item()
            pred_labels.append(pred)
    
    # Calculate accuracy
    correct = sum(1 for t, p in zip(true_labels, pred_labels) if t == p)
    accuracy = 100 * correct / len(true_labels)
    
    print(f"\nDemo Results ({num_samples} samples):")
    print(f"  Correct: {correct}/{num_samples}")
    print(f"  Accuracy: {accuracy:.1f}%")
    
    print("\nPredictions:")
    for i, idx in enumerate(indices):
        true_name = CIFAR10_CLASSES[true_labels[i]]
        pred_name = CIFAR10_CLASSES[pred_labels[i]]
        match = "✓" if true_labels[i] == pred_labels[i] else "✗"
        print(f"  {match} True: {true_name:12} | Predicted: {pred_name:12}")
    
    # Show images
    images_tensor = torch.stack(images)
    show_images(images_tensor, true_labels, pred_labels, 
                num_images=num_samples)


def main():
    parser = argparse.ArgumentParser(description='Make predictions with trained model')
    
    parser.add_argument('--model-path', type=str, default='./outputs/best_model.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'resnet'],
                        help='Model architecture (default: cnn)')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to image for prediction')
    parser.add_argument('--image-dir', type=str, default=None,
                        help='Directory of images for batch prediction')
    parser.add_argument('--demo', action='store_true',
                        help='Run demo with CIFAR-10 test set')
    parser.add_argument('--demo-samples', type=int, default=10,
                        help='Number of samples for demo (default: 10)')
    
    args = parser.parse_args()
    
    # Get device
    print("=" * 60)
    print("Image Prediction")
    print("=" * 60)
    device = get_device()
    
    # Load model
    print(f"\nLoading model from: {args.model_path}")
    model = get_model(args.model, num_classes=10)
    model = model.to(device)
    
    if os.path.exists(args.model_path):
        load_checkpoint(model, None, args.model_path, device)
    else:
        print(f"Warning: Checkpoint not found at {args.model_path}")
        print("Using randomly initialized model (for testing only)")
    
    # Get transform
    transform = get_inference_transforms()
    
    # Run predictions
    if args.demo:
        # Demo mode with CIFAR-10
        demo_with_cifar(model, device, args.demo_samples)
    
    elif args.image:
        # Single image prediction
        if not os.path.exists(args.image):
            print(f"Error: Image not found at {args.image}")
            return
        
        print(f"\nPredicting: {args.image}")
        pred_class, confidence, probs = predict_image(
            model, args.image, device, transform
        )
        
        print(f"\n  Predicted class: {pred_class}")
        print(f"  Confidence: {confidence:.2f}%")
        print(f"\n  All probabilities:")
        for i, (cls, prob) in enumerate(zip(CIFAR10_CLASSES, probs)):
            bar = '█' * int(prob * 100 / 5)
            print(f"    {cls:12}: {prob*100:6.2f}% {bar}")
    
    elif args.image_dir:
        # Batch prediction
        if not os.path.isdir(args.image_dir):
            print(f"Error: Directory not found at {args.image_dir}")
            return
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        image_paths = [
            os.path.join(args.image_dir, f) 
            for f in os.listdir(args.image_dir)
            if os.path.splitext(f)[1].lower() in image_extensions
        ]
        
        if not image_paths:
            print(f"No images found in {args.image_dir}")
            return
        
        print(f"\nPredicting {len(image_paths)} images from {args.image_dir}")
        results = predict_batch(model, image_paths, device, transform)
        
        print("\nResults:")
        for result in results:
            if 'error' in result:
                print(f"  ✗ {result['path']}: {result['error']}")
            else:
                print(f"  ✓ {os.path.basename(result['path'])}: "
                      f"{result['predicted_class']} ({result['confidence']:.1f}%)")
    
    else:
        # Default: run demo
        print("\nNo input specified. Running demo mode...")
        demo_with_cifar(model, device, args.demo_samples)


if __name__ == '__main__':
    main()
