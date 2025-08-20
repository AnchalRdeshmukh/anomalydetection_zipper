#!/usr/bin/env python3
"""
MVTec Zipper Defect Classification Pipeline

A complete pipeline for training and evaluating a zipper defect classification model
using the MVTec Anomaly Detection dataset with ResNet18 architecture.
"""

import os
import sys
import json
from pathlib import Path
import logging
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from zipper_classifier import ZipperDatasetProcessor, ZipperDefectClassifier, ZipperDataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def validate_dataset():
    """Validate that the dataset exists and has the correct structure"""
    current_dir = Path.cwd()
    zipper_path = current_dir / 'data' / 'zipper'
    
    if not zipper_path.exists():
        print("Error: Dataset folder 'data/zipper' not found.")
        print("Please extract zipper.tar.xz to the data folder.")
        return False
    
    required_folders = [
        zipper_path / 'train' / 'good',
        zipper_path / 'test' / 'good',
        zipper_path / 'test' / 'broken_teeth',
        zipper_path / 'test' / 'fabric_border',
        zipper_path / 'test' / 'fabric_interior',
        zipper_path / 'test' / 'rough',
        zipper_path / 'test' / 'split_teeth'
    ]
    
    missing_folders = [f for f in required_folders if not f.exists()]
    
    if missing_folders:
        print("Error: Missing required folders:")
        for folder in missing_folders:
            print(f"  - {folder}")
        return False
    
    print("Dataset validation successful")
    return True


def setup_project_directories():
    """Create necessary project directories"""
    directories = ['docs', 'metadata', 'src', 'results']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)


def save_comprehensive_results(processor, metadata, summary, report, history, cm):
    """Save all results and create project documentation"""
    setup_project_directories()
    
    # Compile all results
    results = {
        'project_info': {
            'title': 'MVTec Zipper Defect Classification',
            'dataset': 'MVTec AD - Zipper',
            'architecture': 'ResNet18',
            'framework': 'PyTorch',
            'classes': metadata['classes'],
            'approach': 'Transfer Learning + Class Balancing'
        },
        'dataset_summary': summary,
        'model_performance': {
            'overall_accuracy': report['accuracy'],
            'macro_avg_precision': report['macro avg']['precision'],
            'macro_avg_recall': report['macro avg']['recall'],
            'macro_avg_f1': report['macro avg']['f1-score']
        },
        'detailed_classification_report': report,
        'training_history': history,
        'model_path': str(processor.processed_path / 'best_zipper_model.pth'),
        'metadata': metadata,
        'confusion_matrix': cm.tolist()
    }
    
    # Save to multiple locations
    with open(processor.processed_path / 'final_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    with open('results/model_performance.json', 'w') as f:
        json.dump(results['model_performance'], f, indent=2)
    
    with open('metadata/class_mappings.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Create README
    create_readme(metadata, report)
    
    print("Results and documentation saved successfully")


def create_readme(metadata, report):
    """Generate project README file"""
    readme_content = f"""# MVTec Zipper Defect Classification

## Overview
This project implements an image classification model to identify defective and non-defective zippers 
from the MVTec Anomaly Detection dataset using multi-class classification.

## Project Structure
```
mvtec-zipper-detection/
├── data/                     # MVTec dataset
├── processed_zipper_data/    # Processed data and models
├── docs/                     # Documentation
├── metadata/                 # Class mappings and statistics
├── results/                  # Performance metrics
├── src/                      # Source code
├── requirements.txt          # Dependencies
└── README.md                # Documentation
```

## Dataset
- **Source**: MVTec Anomaly Detection - Zipper
- **Classes**: {len(metadata['classes'])} total (1 good + 5 defect types)
- **Types**: good, broken_teeth, fabric_border, fabric_interior, rough, split_teeth

## Model Architecture
- **Base Model**: ResNet18 pretrained on ImageNet
- **Framework**: PyTorch
- **Optimization**: Adam optimizer with class-weighted loss
- **Data Augmentation**: Rotation, flip, color jittering

## Performance Results
| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|"""
    
    for class_name in metadata['classes']:
        if class_name in report and isinstance(report[class_name], dict):
            metrics = report[class_name]
            class_display = class_name.replace('_', ' ').title()
            readme_content += f"\n| {class_display} | {metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1-score']:.3f} |"
    
    readme_content += f"""
| **Overall** | **{report['macro avg']['precision']:.3f}** | **{report['macro avg']['recall']:.3f}** | **{report['macro avg']['f1-score']:.3f}** |

**Accuracy**: {report['accuracy']:.1%}

## Usage
```bash
# Install dependencies
pip install -r requirements.txt

# Run training
python run_pipeline.py

# Test model
python test_prediction.py
```

## Output Files
- `best_zipper_model.pth` - Trained model weights
- `final_results.json` - Complete results
- `class_distribution.png` - Data visualization
"""
    
    with open('README.md', 'w', encoding='utf-8') as f:
        f.write(readme_content)


def display_results(metadata, summary, report):
    """Display comprehensive results"""
    print("\n" + "="*70)
    print("MVTec Zipper Defect Classification Results")
    print("="*70)
    
    print("\nProject Summary")
    print("-"*40)
    print("Dataset: MVTec AD - Zipper")
    print("Architecture: ResNet18 with transfer learning")
    print("Framework: PyTorch")
    print(f"Classes: {len(metadata['classes'])} total")
    
    print(f"\nDataset Information")
    print("-"*40)
    print(f"Training images: {summary['total_train']}")
    print(f"Test images: {summary['total_test']}")
    
    print(f"\nModel Performance")
    print("="*70)
    print(f"Overall Accuracy: {report['accuracy']:.1%}")
    print(f"Macro Precision: {report['macro avg']['precision']:.3f}")
    print(f"Macro Recall: {report['macro avg']['recall']:.3f}")
    print(f"Macro F1-Score: {report['macro avg']['f1-score']:.3f}")
    print("="*70)
    
    print(f"\nDetailed Performance by Class")
    print("="*70)
    print(f"{'Class':<18} {'Precision':<11} {'Recall':<11} {'F1-Score':<11} {'Support':<8}")
    print("-"*70)
    
    for class_name in metadata['classes']:
        if class_name in report and isinstance(report[class_name], dict):
            metrics = report[class_name]
            support = metrics.get('support', 0)
            class_display = class_name.replace('_', ' ').title()
            print(f"{class_display:<18} {metrics['precision']:<11.3f} {metrics['recall']:<11.3f} "
                  f"{metrics['f1-score']:<11.3f} {support:<8}")
    
    print("-"*70)
    print(f"{'Average':<18} {report['macro avg']['precision']:<11.3f} "
          f"{report['macro avg']['recall']:<11.3f} {report['macro avg']['f1-score']:<11.3f} "
          f"{report['macro avg']['support']:<8}")
    print("="*70)


def main():
    """Execute the complete training pipeline"""
    print("MVTec Zipper Classification Pipeline")
    print("="*50)
    
    # Dataset validation
    print("\nValidating dataset structure...")
    if not validate_dataset():
        return False
    
    # Initialize data processor
    print("Initializing data processor...")
    current_dir = Path.cwd()
    data_dir = current_dir / 'data'
    processor = ZipperDatasetProcessor(data_dir)
    
    # Analyze dataset
    print("Analyzing dataset...")
    summary = processor.analyze_dataset_structure()
    print(f"Found {summary['train']['good']} training images and {summary['total_test']} test images")
    
    # Create balanced dataset
    print("Creating balanced dataset splits...")
    processor.create_balanced_dataset()
    
    # Generate metadata
    print("Generating metadata and class weights...")
    metadata = processor.generate_metadata()
    print(f"Configured for {len(metadata['classes'])} classes")
    
    # Create visualizations
    print("Creating dataset visualizations...")
    try:
        import matplotlib
        matplotlib.use('Agg')
        processor.visualize_dataset()
        print("Visualizations saved")
    except Exception as e:
        print(f"Visualization creation failed: {e}")
        print("Continuing without visualizations...")
    
    # Initialize model
    print("Initializing neural network...")
    classifier = ZipperDefectClassifier(
        num_classes=len(metadata['classes']),
        processed_data_path=processor.processed_path
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Prepare data loaders
    print("Preparing data loaders...")
    train_loader, val_loader = classifier.prepare_dataloaders(batch_size=8)
    print(f"Training batches: {len(train_loader)}, Validation batches: {len(val_loader)}")
    
    # Show data distribution
    print("\nTraining data distribution:")
    for class_name in metadata['classes']:
        train_class_path = processor.processed_path / 'train' / class_name
        if train_class_path.exists():
            count = len(list(train_class_path.glob('*.png')))
            print(f"  {class_name}: {count} images")
    
    # Train model
    print("\nStarting model training...")
    print("This process will take 15-30 minutes depending on hardware")
    
    try:
        history = classifier.train(train_loader, val_loader, epochs=25, learning_rate=0.0005)
        print("Training completed successfully")
    except Exception as e:
        print(f"Training failed: {e}")
        return False
    
    # Prepare test evaluation
    print("Preparing test evaluation...")
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_dataset = ZipperDataset(
        processor.processed_path / 'test',
        transform=test_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    print(f"Test dataset: {len(test_dataset)} images")
    
    # Model evaluation
    print("Evaluating model performance...")
    classifier.model.load_state_dict(
        torch.load(processor.processed_path / 'best_zipper_model.pth')
    )
    report, cm = classifier.evaluate(test_loader)
    
    # Display and save results
    display_results(metadata, summary, report)
    save_comprehensive_results(processor, metadata, summary, report, history, cm)
    
    print(f"\nPipeline completed successfully")
    print("Generated files:")
    print("  - best_zipper_model.pth (trained model)")
    print("  - final_results.json (detailed results)")
    print("  - README.md (project documentation)")
    print("  - class_distribution.png (data visualization)")
    
    return True


if __name__ == "__main__":
    success = main()
    
    if not success:
        print("\nPipeline execution failed")
        print("Common solutions:")
        print("  - Verify dataset is extracted correctly")
        print("  - Check all dependencies are installed")
        print("  - Reduce batch_size if memory errors occur")
        sys.exit(1)
    
    print("\nZipper classification model ready for use")