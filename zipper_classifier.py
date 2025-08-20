#!/usr/bin/env python3
"""
MVTec AD Zipper Dataset Processing and Classification

This module contains classes for processing the MVTec Anomaly Detection zipper dataset
and training a ResNet18-based classification model for defect detection.
"""

import os
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix
import json
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ZipperDatasetProcessor:
    """Processes MVTec AD Zipper dataset for defect classification"""
    
    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)
        self.zipper_path = self.dataset_path / 'zipper'
        self.processed_path = Path('processed_zipper_data')
        self.processed_path.mkdir(exist_ok=True)
        
        # Define all zipper defect classes
        self.defect_classes = [
            'good',
            'broken_teeth',
            'fabric_border',
            'fabric_interior',
            'rough',
            'split_teeth'
        ]
        
    def analyze_dataset_structure(self):
        """Analyze dataset and count images per class"""
        logger.info("Analyzing zipper dataset structure...")
        
        train_path = self.zipper_path / 'train'
        test_path = self.zipper_path / 'test'
        
        # Count training images
        train_good_count = len(list((train_path / 'good').glob('*.png'))) if (train_path / 'good').exists() else 0
        
        # Count test images by class
        test_counts = {}
        for class_name in self.defect_classes:
            class_path = test_path / class_name
            if class_path.exists():
                test_counts[class_name] = len(list(class_path.glob('*.png')))
            else:
                test_counts[class_name] = 0
                
        dataset_summary = {
            'train': {'good': train_good_count},
            'test': test_counts,
            'total_train': train_good_count,
            'total_test': sum(test_counts.values())
        }
        
        # Save summary for reference
        with open(self.processed_path / 'dataset_summary.json', 'w') as f:
            json.dump(dataset_summary, f, indent=2)
            
        logger.info(f"Dataset summary: {dataset_summary}")
        return dataset_summary
        
    def create_balanced_dataset(self, train_split=0.6):
        """Create balanced train/validation/test splits"""
        logger.info("Creating balanced dataset...")
        
        # Create directory structure
        for split in ['train', 'val', 'test']:
            for class_name in self.defect_classes:
                (self.processed_path / split / class_name).mkdir(parents=True, exist_ok=True)
        
        # Process good class from training data
        original_train_good = self.zipper_path / 'train' / 'good'
        if original_train_good.exists():
            good_images = list(original_train_good.glob('*.png'))
            np.random.shuffle(good_images)
            
            # Split good images: 60% train, 20% validation
            train_count = int(len(good_images) * 0.6)
            val_count = int(len(good_images) * 0.2)
            
            train_good_imgs = good_images[:train_count]
            val_good_imgs = good_images[train_count:train_count + val_count]
            
            # Copy images to processed directories
            for img in train_good_imgs:
                shutil.copy2(img, self.processed_path / 'train' / 'good' / img.name)
            for img in val_good_imgs:
                shutil.copy2(img, self.processed_path / 'val' / 'good' / img.name)
        
        # Process defective classes from test data
        test_path = self.zipper_path / 'test'
        
        for class_name in self.defect_classes:
            if class_name != 'good':
                src_class_path = test_path / class_name
                if src_class_path.exists():
                    defect_images = list(src_class_path.glob('*.png'))
                    if defect_images:
                        np.random.shuffle(defect_images)
                        
                        # Split defect images: 75% train, 15% val, 10% test
                        n_total = len(defect_images)
                        n_train = max(4, int(n_total * 0.75))
                        n_val = max(1, int(n_total * 0.15))
                        
                        train_defect_imgs = defect_images[:n_train]
                        val_defect_imgs = defect_images[n_train:n_train + n_val]
                        test_defect_imgs = defect_images[n_train + n_val:]
                        
                        # Copy to respective folders
                        for img in train_defect_imgs:
                            shutil.copy2(img, self.processed_path / 'train' / class_name / img.name)
                        for img in val_defect_imgs:
                            shutil.copy2(img, self.processed_path / 'val' / class_name / img.name)
                        for img in test_defect_imgs:
                            shutil.copy2(img, self.processed_path / 'test' / class_name / img.name)
        
        # Add good test images for balanced test set
        test_good_path = test_path / 'good'
        if test_good_path.exists():
            test_good_images = list(test_good_path.glob('*.png'))
            # Limit good test images to balance with defects
            test_count = min(20, len(test_good_images) // 2)
            selected_test_good = test_good_images[:test_count]
            
            for img in selected_test_good:
                shutil.copy2(img, self.processed_path / 'test' / 'good' / img.name)
        
        logger.info("Balanced dataset created successfully")
        
    def generate_metadata(self):
        """Generate metadata with class weights for balanced training"""
        logger.info("Generating metadata...")
        
        metadata = {
            'classes': self.defect_classes,
            'class_to_idx': {cls: idx for idx, cls in enumerate(self.defect_classes)},
            'idx_to_class': {idx: cls for idx, cls in enumerate(self.defect_classes)}
        }
        
        # Count training images per class
        train_counts = {}
        for class_name in self.defect_classes:
            class_path = self.processed_path / 'train' / class_name
            if class_path.exists():
                train_counts[class_name] = len(list(class_path.glob('*.png')))
            else:
                train_counts[class_name] = 0
        
        # Calculate class weights using square root for balanced weighting
        total_samples = sum(train_counts.values())
        class_weights = {}
        
        for class_name in self.defect_classes:
            if train_counts[class_name] > 0:
                weight = np.sqrt(total_samples / train_counts[class_name])
                class_weights[class_name] = weight
            else:
                class_weights[class_name] = 1.0
        
        metadata['train_counts'] = train_counts
        metadata['class_weights'] = class_weights
        metadata['total_train_samples'] = total_samples
        
        # Save metadata
        with open(self.processed_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
            
        logger.info(f"Metadata generated: {metadata}")
        return metadata
        
    def visualize_dataset(self):
        """Create visualizations of dataset distribution"""
        logger.info("Creating dataset visualizations...")
        
        try:
            # Load metadata
            with open(self.processed_path / 'metadata.json', 'r') as f:
                metadata = json.load(f)
            
            # Set matplotlib backend
            import matplotlib
            matplotlib.use('Agg')
            
            # Create class distribution plot
            plt.figure(figsize=(12, 5))
            
            # Training data distribution
            plt.subplot(1, 2, 1)
            classes = list(metadata['train_counts'].keys())
            counts = list(metadata['train_counts'].values())
            
            plt.bar(classes, counts)
            plt.title('Training Data Class Distribution')
            plt.xlabel('Classes')
            plt.ylabel('Number of Images')
            plt.xticks(rotation=45)
            
            # Class weights visualization
            plt.subplot(1, 2, 2)
            weights = list(metadata['class_weights'].values())
            plt.bar(classes, weights)
            plt.title('Class Weights')
            plt.xlabel('Classes')
            plt.ylabel('Weight')
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            plt.savefig(self.processed_path / 'class_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Create sample images plot
            self._plot_sample_images()
            
        except Exception as e:
            logger.warning(f"Visualization failed: {e}")
        
    def _plot_sample_images(self):
        """Plot sample images from each defect class"""
        try:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx, class_name in enumerate(self.defect_classes):
                if idx >= len(axes):
                    break
                    
                # Find sample image
                class_path = self.processed_path / 'test' / class_name
                if not class_path.exists():
                    class_path = self.processed_path / 'train' / class_name
                    
                if class_path.exists():
                    img_files = list(class_path.glob('*.png'))
                    if img_files:
                        img = Image.open(img_files[0])
                        axes[idx].imshow(img)
                        axes[idx].set_title(f'{class_name.replace("_", " ").title()}')
                        axes[idx].axis('off')
                    else:
                        axes[idx].text(0.5, 0.5, f'No {class_name}\nimages found',
                                     ha='center', va='center', transform=axes[idx].transAxes)
                        axes[idx].axis('off')
                else:
                    axes[idx].text(0.5, 0.5, f'No {class_name}\nimages found',
                                 ha='center', va='center', transform=axes[idx].transAxes)
                    axes[idx].axis('off')
            
            plt.tight_layout()
            plt.savefig(self.processed_path / 'sample_images.png', dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.warning(f"Sample images visualization failed: {e}")


class ZipperDataset(Dataset):
    """Custom PyTorch dataset for zipper defect classification"""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # Load class metadata
        with open(self.root_dir.parent / 'metadata.json', 'r') as f:
            self.metadata = json.load(f)
        
        self.classes = self.metadata['classes']
        self.class_to_idx = self.metadata['class_to_idx']
        
        # Build image paths and labels
        self.image_paths = []
        self.labels = []
        
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.glob('*.png'):
                    self.image_paths.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load and convert image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


class ZipperDefectClassifier:
    """ResNet18-based classifier for zipper defect detection"""
    
    def __init__(self, num_classes, processed_data_path):
        self.num_classes = num_classes
        self.processed_data_path = Path(processed_data_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load metadata
        with open(self.processed_data_path / 'metadata.json', 'r') as f:
            self.metadata = json.load(f)
        
        # Initialize model components
        self.model = self._create_model()
        self.criterion = None
        self.optimizer = None
        
    def _create_model(self):
        """Create ResNet18 model with custom final layer"""
        model = models.resnet18(pretrained=True)
        
        # Replace final layer for our classes
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, self.num_classes)
        
        return model.to(self.device)
    
    def _get_transforms(self):
        """Define data augmentation and preprocessing transforms"""
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def prepare_dataloaders(self, batch_size=32):
        """Create balanced data loaders for training and validation"""
        train_transform, val_transform = self._get_transforms()
        
        # Create datasets
        train_dataset = ZipperDataset(
            self.processed_data_path / 'train',
            transform=train_transform
        )
        
        val_dataset = ZipperDataset(
            self.processed_data_path / 'val',
            transform=val_transform
        )
        
        # Calculate sample weights for balanced training
        class_weights_list = []
        for i, class_name in enumerate(self.metadata['classes']):
            weight = self.metadata['class_weights'][class_name]
            class_weights_list.append(weight if weight > 0 else 1.0)
        
        sample_weights = [class_weights_list[label] for label in train_dataset.labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        return train_loader, val_loader
    
    def train(self, train_loader, val_loader, epochs=20, learning_rate=0.001):
        """Train the classification model"""
        # Setup loss function with class weights
        class_weights_values = []
        for class_name in self.metadata['classes']:
            weight = self.metadata['class_weights'][class_name]
            class_weights_values.append(weight if weight > 0 else 1.0)
        
        class_weights_tensor = torch.FloatTensor(class_weights_values).to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        
        # Setup optimizer and learning rate scheduler
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=7, gamma=0.3)
        
        # Training history tracking
        history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': []
        }
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            # Calculate and store metrics
            train_acc = 100 * train_correct / train_total
            val_acc = 100 * val_correct / val_total
            
            history['train_loss'].append(train_loss / len(train_loader))
            history['val_loss'].append(val_loss / len(val_loader))
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            
            logger.info(f'Epoch {epoch+1}/{epochs}: '
                       f'Train Loss: {train_loss/len(train_loader):.4f}, '
                       f'Train Acc: {train_acc:.2f}%, '
                       f'Val Loss: {val_loss/len(val_loader):.4f}, '
                       f'Val Acc: {val_acc:.2f}%')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), self.processed_data_path / 'best_zipper_model.pth')
            
            scheduler.step()
        
        # Save final model and training history
        torch.save(self.model.state_dict(), self.processed_data_path / 'final_zipper_model.pth')
        
        with open(self.processed_data_path / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        return history
    
    def evaluate(self, test_loader):
        """Evaluate model performance on test set"""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Generate detailed classification report
        class_names = self.metadata['classes']
        report = classification_report(all_labels, all_predictions,
                                     target_names=class_names, output_dict=True)
        
        # Generate confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        return report, cm


def main():
    """Main function for standalone execution"""
    dataset_path = "data"
    processor = ZipperDatasetProcessor(dataset_path)
    
    # Process dataset
    summary = processor.analyze_dataset_structure()
    processor.create_balanced_dataset()
    metadata = processor.generate_metadata()
    processor.visualize_dataset()
    
    # Initialize and train classifier
    classifier = ZipperDefectClassifier(
        num_classes=len(metadata['classes']),
        processed_data_path=processor.processed_path
    )
    
    # Prepare data and train
    train_loader, val_loader = classifier.prepare_dataloaders(batch_size=32)
    history = classifier.train(train_loader, val_loader, epochs=20)
    
    # Evaluate model
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_dataset = ZipperDataset(
        processor.processed_path / 'test',
        transform=test_transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Load best model and evaluate
    classifier.model.load_state_dict(
        torch.load(processor.processed_path / 'best_zipper_model.pth')
    )
    
    report, cm = classifier.evaluate(test_loader)
    
    logger.info("Training completed")
    logger.info(f"Classification Report: {report}")
    
    return processor, classifier, history, report


if __name__ == "__main__":
    processor, classifier, history, report = main()