"""
Evaluation and comparison utilities for sentiment analysis models
Project: LSTM vs ULMFiT Sentiment Analysis
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, auc,
    classification_report, average_precision_score
)
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path


class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self, device: torch.device = torch.device('cpu')):
        self.device = device
        self.metrics = {}
    
    def evaluate(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        criterion: Optional[nn.Module] = None
    ) -> Dict[str, float]:
        """
        Evaluate model and compute metrics
        
        Args:
            model: Neural network model
            data_loader: Data loader
            criterion: Loss function (optional)
        
        Returns:
            Dictionary with metrics
        """
        model.eval()
        all_preds = []
        all_probs = []
        all_labels = []
        total_loss = 0.0
        
        with torch.no_grad():
            for texts, labels in data_loader:
                texts, labels = texts.to(self.device), labels.to(self.device)
                
                # Forward pass
                logits = model(texts)
                
                # Loss
                if criterion is not None:
                    loss = criterion(logits, labels)
                    total_loss += loss.item()
                
                # Probabilities
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='weighted'),
            'recall': recall_score(all_labels, all_preds, average='weighted'),
            'f1': f1_score(all_labels, all_preds, average='weighted'),
            'roc_auc': roc_auc_score(all_labels, all_probs[:, 1]),
        }
        
        if criterion is not None:
            metrics['loss'] = total_loss / len(data_loader)
        
        self.metrics = metrics
        self.all_preds = all_preds
        self.all_probs = all_probs
        self.all_labels = all_labels
        
        return metrics
    
    def get_classification_report(self) -> str:
        """Get detailed classification report"""
        return classification_report(
            self.all_labels,
            self.all_preds,
            target_names=['Negative', 'Positive']
        )
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix"""
        return confusion_matrix(self.all_labels, self.all_preds)
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None) -> None:
        """Plot confusion matrix"""
        cm = self.get_confusion_matrix()
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix')
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, save_path: Optional[str] = None) -> None:
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(self.all_labels, self.all_probs[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(alpha=0.3)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_metrics(self) -> None:
        """Print metrics"""
        print("\n" + "="*50)
        print("EVALUATION METRICS")
        print("="*50)
        for metric, value in self.metrics.items():
            print(f"{metric:15s}: {value:.4f}")
        print("="*50)


class ModelComparison:
    """Compare multiple models"""
    
    def __init__(self):
        self.comparisons = {}
        self.evaluators = {}
    
    def add_model(
        self,
        name: str,
        model: nn.Module,
        data_loader: DataLoader,
        criterion: Optional[nn.Module] = None,
        device: torch.device = torch.device('cpu')
    ) -> None:
        """Add a model for comparison"""
        evaluator = ModelEvaluator(device=device)
        metrics = evaluator.evaluate(model, data_loader, criterion)
        
        self.comparisons[name] = metrics
        self.evaluators[name] = evaluator
    
    def compare_metrics(self, metric: str = 'f1') -> None:
        """Compare specific metric across models"""
        print(f"\n{'='*60}")
        print(f"COMPARISON: {metric.upper()}")
        print(f"{'='*60}")
        print(f"{'Model':<20} {metric.upper():<20} Rank")
        print(f"{'-'*60}")
        
        sorted_models = sorted(
            self.comparisons.items(),
            key=lambda x: x[1].get(metric, 0),
            reverse=True
        )
        
        for rank, (name, metrics) in enumerate(sorted_models, 1):
            value = metrics.get(metric, 'N/A')
            if isinstance(value, float):
                print(f"{name:<20} {value:<20.4f} {rank}")
            else:
                print(f"{name:<20} {str(value):<20} {rank}")
        print(f"{'='*60}")
    
    def plot_comparison(
        self,
        metrics: list = ['accuracy', 'precision', 'recall', 'f1'],
        save_path: Optional[str] = None
    ) -> None:
        """Plot comparison of metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            if idx < len(axes):
                values = [self.comparisons[name].get(metric, 0) for name in self.comparisons.keys()]
                names = list(self.comparisons.keys())
                
                axes[idx].bar(names, values, color=['#1f77b4', '#ff7f0e'])
                axes[idx].set_ylabel(metric.upper())
                axes[idx].set_title(f'{metric.upper()} Comparison')
                axes[idx].set_ylim([0.8, 1.0])
                axes[idx].grid(axis='y', alpha=0.3)
                
                # Add value labels on bars
                for i, v in enumerate(values):
                    axes[idx].text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_comparison_table(self) -> None:
        """Print comparison table"""
        if not self.comparisons:
            print("No models to compare")
            return
        
        # Get all metrics
        all_metrics = set()
        for metrics in self.comparisons.values():
            all_metrics.update(metrics.keys())
        all_metrics = sorted(list(all_metrics))
        
        # Print table
        header = "Model" + "".join(f"{metric:>12}" for metric in all_metrics)
        print("\n" + "="*100)
        print(header)
        print("="*100)
        
        for model_name, metrics in self.comparisons.items():
            row = f"{model_name:<15}"
            for metric in all_metrics:
                value = metrics.get(metric, 0)
                if isinstance(value, float):
                    row += f"{value:>12.4f}"
                else:
                    row += f"{str(value):>12}"
            print(row)
        
        print("="*100)
    
    def save_comparison(self, save_path: str) -> None:
        """Save comparison results to JSON"""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(self.comparisons, f, indent=4)
        print(f"Comparison saved to {save_path}")


def plot_training_history(
    history: Dict[str, list],
    save_path: Optional[str] = None
) -> None:
    """
    Plot training history
    
    Args:
        history: Dictionary with train/val loss and accuracy
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    epochs = range(1, len(history['train_loss']) + 1)
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', marker='o')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, history['val_accuracy'], 'g-', label='Val Accuracy', marker='o')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    print("Evaluation utilities module loaded successfully!")