"""
Training utilities for sentiment analysis models
Project: LSTM vs ULMFiT Sentiment Analysis
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from typing import Tuple, Dict, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 3, min_delta: float = 0.0, restore_best_weights: bool = True):
        """
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            restore_best_weights: Whether to restore best weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_score = None
        self.best_weights = None
        self.early_stop = False
    
    def __call__(self, val_loss: float, model: nn.Module) -> None:
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.best_weights = model.state_dict()
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            self.best_weights = model.state_dict()
    
    def load_best_weights(self, model: nn.Module) -> None:
        if self.restore_best_weights and self.best_weights is not None:
            model.load_state_dict(self.best_weights)


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    clip_grad: Optional[float] = 1.0
) -> float:
    """
    Train for one epoch
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on (cpu/cuda)
        clip_grad: Gradient clipping value
    
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    
    progress_bar = tqdm(train_loader, desc="Training")
    for batch_idx, (texts, labels) in enumerate(progress_bar):
        texts, labels = texts.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(texts)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluate model on a dataset
    
    Args:
        model: Neural network model
        data_loader: Data loader
        criterion: Loss function
        device: Device to evaluate on
    
    Returns:
        Tuple of (loss, accuracy, predictions, ground_truth)
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for texts, labels in tqdm(data_loader, desc="Evaluating"):
            texts, labels = texts.to(device), labels.to(device)
            
            # Forward pass
            logits = model(texts)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            # Get predictions
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(data_loader)
    accuracy = total_correct / total_samples
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_epochs: int = 15,
    early_stopping_patience: int = 3,
    save_dir: Optional[str] = None,
    clip_grad: Optional[float] = 1.0
) -> Dict[str, list]:
    """
    Train model with validation and early stopping
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        num_epochs: Number of epochs
        early_stopping_patience: Patience for early stopping
        save_dir: Directory to save checkpoints
        clip_grad: Gradient clipping value
    
    Returns:
        Dictionary with training history
    """
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    early_stopping = EarlyStopping(patience=early_stopping_patience)
    
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, clip_grad)
        history['train_loss'].append(train_loss)
        
        # Validation
        val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion, device)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")
        
        # Early stopping
        early_stopping(val_loss, model)
        
        # Save checkpoint
        if save_dir:
            checkpoint_path = Path(save_dir) / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), checkpoint_path)
        
        if early_stopping.early_stop:
            print(f"\nEarly stopping at epoch {epoch+1}")
            early_stopping.load_best_weights(model)
            break
    
    return history


def train_with_scheduler(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    num_epochs: int = 15,
    early_stopping_patience: int = 3,
    save_dir: Optional[str] = None,
    clip_grad: Optional[float] = 1.0
) -> Dict[str, list]:
    """
    Train model with learning rate scheduler
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        criterion: Loss function
        device: Device to train on
        num_epochs: Number of epochs
        early_stopping_patience: Patience for early stopping
        save_dir: Directory to save checkpoints
        clip_grad: Gradient clipping value
    
    Returns:
        Dictionary with training history
    """
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'learning_rate': []
    }
    
    early_stopping = EarlyStopping(patience=early_stopping_patience)
    
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, clip_grad)
        history['train_loss'].append(train_loss)
        
        # Validation
        val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion, device)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        
        # Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rate'].append(current_lr)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")
        print(f"Learning Rate: {current_lr:.2e}")
        
        # Step scheduler
        if scheduler is not None:
            scheduler.step(val_loss)
        
        # Early stopping
        early_stopping(val_loss, model)
        
        # Save checkpoint
        if save_dir:
            checkpoint_path = Path(save_dir) / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), checkpoint_path)
        
        if early_stopping.early_stop:
            print(f"\nEarly stopping at epoch {epoch+1}")
            early_stopping.load_best_weights(model)
            break
    
    return history


if __name__ == "__main__":
    print("Training utilities module loaded successfully!")