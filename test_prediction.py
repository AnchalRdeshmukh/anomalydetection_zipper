#!/usr/bin/env python3
"""
Test your trained model on individual images
"""

import torch
from PIL import Image
import torchvision.transforms as transforms
import json
from pathlib import Path
from zipper_classifier import ZipperDefectClassifier

def predict_image(image_path, model_path="processed_zipper_data/best_zipper_model.pth"):
    """Predict defect type for a single zipper image"""
    
    # Load metadata
    metadata_path = Path("processed_zipper_data/metadata.json")
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Initialize classifier
    classifier = ZipperDefectClassifier(
        num_classes=len(metadata['classes']),
        processed_data_path="processed_zipper_data"
    )
    
    # Load trained model
    classifier.model.load_state_dict(torch.load(model_path))
    classifier.model.eval()
    
    # Prepare transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load and transform image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        outputs = classifier.model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    # Get results
    predicted_class = metadata['classes'][predicted.item()]
    confidence_score = confidence.item()
    
    return predicted_class, confidence_score

def main():
    """Test prediction on sample images"""
    print("Testing Zipper Defect Prediction")
    print("=" * 40)
    
    # Check if model exists
    model_path = Path("processed_zipper_data/best_zipper_model.pth")
    if not model_path.exists():
        print(" Trained model not found!")
        print("Please run 'python run_pipeline.py' first to train the model.")
        return
    
    # Test on sample images from test set
    test_dir = Path("processed_zipper_data/test")
    if not test_dir.exists():
        print(" Test data not found!")
        return
    
    # Find sample images from each class
    for class_dir in test_dir.iterdir():
        if class_dir.is_dir():
            images = list(class_dir.glob("*.png"))
            if images:
                sample_image = images[0]  # Take first image
                try:
                    predicted_class, confidence = predict_image(sample_image)
                    actual_class = class_dir.name
                    
                    status = " CORRECT" if predicted_class == actual_class else "❌ WRONG"
                    
                    print(f"\nImage: {sample_image.name}")
                    print(f"Actual: {actual_class}")
                    print(f"Predicted: {predicted_class} (confidence: {confidence:.3f})")
                    print(f"Status: {status}")
                    
                except Exception as e:
                    print(f"Error predicting {sample_image}: {e}")

if __name__ == "__main__":
    main()