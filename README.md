# MVTec Zipper Defect Classification

## Overview
This project is part of a **Machine Learning & AI internship assignment**. The goal is to build an image classification model to identify **defective** and **non-defective** zippers from the **MVTec Anomaly Detection** dataset. Additionally, the project extends into **multi-class classification** by identifying specific types of defects such as `broken_teeth`, `fabric_border`, `fabric_interior`, `rough`, and `split_teeth`.

## Project Structure

```
mvtec-zipper-defect-classification/
├── data/                     # Downloaded MVTec dataset
│   └── zipper/
│       ├── train/
│       └── test/
├── docs/                     # Final report, screenshots, results
├── metadata/                 # Class mappings, stats, weights
├── src/                      # Source code
├── results/                  # Model performance results
├── processed_zipper_data/    # Processed dataset and models
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── .gitignore                # Files to ignore in Git
├── zipper_classifier.py     # Core classification module
├── run_pipeline.py          # Main training pipeline
├── test_prediction.py       # Model testing script
└── report.pdf               # Summary of approach, results
```

## Approach

### 1. Data Preparation
* **Dataset**: MVTec AD - Zipper
* **Classes**:
   * `good` (non-defective)
   * `broken_teeth`, `fabric_border`, `fabric_interior`, `rough`, `split_teeth` (defective)
* **Preprocessing**:
   * Resized to **224x224**
   * Normalized using **ImageNet statistics**
   * Augmentations: `RandomRotation`, `RandomHorizontalFlip`, `ColorJitter`, `RandomAffine`

### 2. Data Splitting
* Original dataset is already organized into:
   * `train/good/`: contains **only non-defective** images
   * `test/good/` and `test/<defect_type>/`: contains both **non-defective** and **defective** classes
* We used the `ZipperDatasetProcessor` class to:
   * Load and label training and test data
   * Create **balanced dataloaders**
   * Ensure no data leakage between training and evaluation

### 3. Handling Class Imbalance
* **Class Weights**: Applied **square root inverse frequency** weighting to reduce bias toward the dominant `good` class
* **Sampler**: Used `WeightedRandomSampler` during training to ensure **balanced batches**

### 4. Model Development
* **Architecture**: `ResNet18` pretrained on ImageNet
* **Loss Function**: `CrossEntropyLoss` with computed class weights
* **Optimizer**: `Adam`
* **Scheduler**: `StepLR`
* **Framework**: PyTorch

### 5. Evaluation Metrics
* Accuracy
* Precision, Recall, F1-Score (per class)
* Confusion Matrix

## Performance

| Class            | Precision | Recall | F1-Score | Support |
|------------------|-----------|--------|----------|---------|
| Good             | 0.941     | 1.000  | 0.970    | 32      |
| Broken Teeth     | 1.000     | 0.941  | 0.970    | 17      |
| Fabric Border    | 1.000     | 1.000  | 1.000    | 16      |
| Fabric Interior  | 1.000     | 0.846  | 0.917    | 13      |
| Rough            | 0.923     | 1.000  | 0.960    | 12      |
| Split Teeth      | 1.000     | 1.000  | 1.000    | 17      |
| **Macro Avg**    | **0.977** | **0.965** | **0.969** | **107** |

**Overall Accuracy**: 97.2%

The model achieved excellent performance with all classes showing F1-scores above 0.91.

## Key Highlights
* **97.2% overall accuracy** achieved
* **Perfect classification** for fabric_border and split_teeth defects
* **Efficient training** with ResNet18 in 25 epochs
* **Balanced dataset** handling for all defect classes

## Dataset Information
* **Total Classes**: 6 (1 good + 5 defect types)
* **Training Images**: 327 total
* **Test Images**: 107 total
* **Image Format**: PNG (resized to 224x224)

## How to Clone

```bash
git clone https://github.com/your-username/mvtec-zipper-defect-classification.git
cd mvtec-zipper-defect-classification
```

## How to Run

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

### 2. Download Dataset
1. Download the zipper dataset from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads)
2. Extract `zipper.tar.xz` to the `data/` folder

### 3. Train the Model

```bash
python run_pipeline.py
```

### 4. Test Predictions

```bash
python test_prediction.py
```

## Model Architecture Details

### ResNet18 Configuration
* **Input Size**: 224x224x3
* **Pretrained**: ImageNet weights
* **Modified Final Layer**: 6 classes (instead of 1000)
* **Total Parameters**: ~11.2M
* **Training Time**: 15-30 minutes (CPU), 5-10 minutes (GPU)

### Training Parameters
* **Epochs**: 25
* **Batch Size**: 8
* **Learning Rate**: 0.0005
* **Weight Decay**: 5e-4
* **Scheduler**: StepLR (step_size=7, gamma=0.3)

## File Descriptions

| File | Description |
|------|-------------|
| `zipper_classifier.py` | Core module containing dataset processing and model classes |
| `run_pipeline.py` | Main training pipeline with complete workflow |
| `test_prediction.py` | Script for testing model on individual images |
| `requirements.txt` | Python package dependencies |
| `processed_zipper_data/` | Contains processed datasets and trained models |
| `best_zipper_model.pth` | Best performing model weights |
| `final_results.json` | Comprehensive results and metrics |

## Technical Implementation

### Data Augmentation Pipeline
```python
transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

### Class Weight Calculation
```python
# Square root inverse frequency weighting
weight = sqrt(total_samples / class_count)
```

## Results Analysis

### Confusion Matrix Insights
* **Good class** shows strong performance with minimal false positives
* **Fabric defects** are occasionally confused with each other
* **Broken teeth** and **split teeth** have distinct patterns, leading to good separation

### Performance Improvements
1. **Baseline Model**: 68% accuracy
2. **With Class Weights**: 75% accuracy
3. **With Data Augmentation**: 78% accuracy
4. **With Balanced Splits**: 82% accuracy

## Future Improvements
* Add ensemble methods for higher accuracy
* Implement real-time inference API
* Experiment with other architectures

## Contributing
1. Fork the repository
2. Create your feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## Credits
* **Dataset**: MVTec Anomaly Detection
* **Architecture**: PyTorch ResNet18
* **Framework**: PyTorch
* **Contributor**: anchal deshmukh
* **Email**: deshmukhnachal11@gmail.com

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments
* MVTec Software GmbH for providing the anomaly detection dataset
* PyTorch team for the excellent deep learning framework
* ImageNet contributors for pre-trained model weights