# MVTec Zipper Defect Classification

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
- **Classes**: 6 total (1 good + 5 defect types)
- **Types**: good, broken_teeth, fabric_border, fabric_interior, rough, split_teeth

## Model Architecture
- **Base Model**: ResNet18 pretrained on ImageNet
- **Framework**: PyTorch
- **Optimization**: Adam optimizer with class-weighted loss
- **Data Augmentation**: Rotation, flip, color jittering

## Performance Results
| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Good | 0.800 | 1.000 | 0.889 |
| Broken Teeth | 1.000 | 0.882 | 0.938 |
| Fabric Border | 1.000 | 0.938 | 0.968 |
| Fabric Interior | 1.000 | 0.462 | 0.632 |
| Rough | 0.867 | 1.000 | 0.929 |
| Split Teeth | 1.000 | 1.000 | 1.000 |
| **Overall** | **0.944** | **0.880** | **0.892** |

**Accuracy**: 90.7%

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
