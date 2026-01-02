"""
Main training script for Custom LSTM
Project: Sentiment Analysis Using LSTM and ULMFiT
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import random
from pathlib import Path
import json
import argparse
import logging
from datetime import datetime

from data_loader_project1 import prepare_dataloaders
from models_project1 import SentimentLSTM
from train_project1 import train_model, train_with_scheduler, evaluate
from evaluate_project1 import ModelEvaluator, plot_training_history

# Set random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training_lstm.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train Custom LSTM for Sentiment Analysis')
    parser.add_argument('--epochs', type=int, default=15, help='Number of training epochs')
    parser.add_argument('--batch_size_train', type=int, default=32, help='Training batch size')
    parser.add_argument('--batch_size_eval', type=int, default=32, help='Evaluation batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--max_seq_length', type=int, default=256, help='Maximum sequence length')
    parser.add_argument('--vocab_size', type=int, default=5000, help='Vocabulary size')
    parser.add_argument('--embedding_dim', type=int, default=100, help='Embedding dimension')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--n_layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout probability')
    parser.add_argument('--clip_grad', type=float, default=1.0, help='Gradient clipping value')
    parser.add_argument('--early_stopping_patience', type=int, default=3, help='Early stopping patience')
    parser.add_argument('--model_dir', type=str, default='models/', help='Directory to save models')
    parser.add_argument('--results_dir', type=str, default='results/', help='Directory to save results')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto/cuda/cpu)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Create directories
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data
    logger.info("Loading data...")
    train_loader, val_loader, test_loader, vocab = prepare_dataloaders(
        batch_size_train=args.batch_size_train,
        batch_size_eval=args.batch_size_eval,
        max_seq_length=args.max_seq_length,
        vocab_size=args.vocab_size
    )
    
    # Initialize model
    logger.info("Initializing model...")
    model = SentimentLSTM(
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        output_dim=2,
        n_layers=args.n_layers,
        dropout=args.dropout,
        bidirectional=True,
        pad_idx=vocab['<pad>']
    ).to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=2,
        verbose=True,
        min_lr=1e-6
    )
    
    # Training configuration
    config = {
        'epochs': args.epochs,
        'batch_size_train': args.batch_size_train,
        'batch_size_eval': args.batch_size_eval,
        'learning_rate': args.learning_rate,
        'max_seq_length': args.max_seq_length,
        'vocab_size': len(vocab),
        'embedding_dim': args.embedding_dim,
        'hidden_dim': args.hidden_dim,
        'n_layers': args.n_layers,
        'dropout': args.dropout,
        'optimizer': 'Adam',
        'criterion': 'CrossEntropyLoss',
        'scheduler': 'ReduceLROnPlateau',
        'seed': SEED,
        'timestamp': datetime.now().isoformat()
    }
    
    # Save configuration
    config_path = Path(args.results_dir) / 'config_lstm.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    logger.info(f"Configuration saved to {config_path}")
    
    # Train model
    logger.info("Starting training...")
    history = train_with_scheduler(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        num_epochs=args.epochs,
        early_stopping_patience=args.early_stopping_patience,
        save_dir='checkpoints/lstm/',
        clip_grad=args.clip_grad
    )
    
    # Save model
    model_path = Path(args.model_dir) / 'custom_lstm.pth'
    torch.save(model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Save training history
    history_path = Path(args.results_dir) / 'training_history_lstm.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    logger.info(f"Training history saved to {history_path}")
    
    # Plot training history
    plot_path = Path(args.results_dir) / 'training_curves_lstm.png'
    plot_training_history(history, save_path=str(plot_path))
    logger.info(f"Training curves saved to {plot_path}")
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    evaluator = ModelEvaluator(device=device)
    metrics = evaluator.evaluate(model, test_loader, criterion)
    evaluator.print_metrics()
    
    # Save evaluation metrics
    metrics_path = Path(args.results_dir) / 'metrics_lstm.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Metrics saved to {metrics_path}")
    
    # Plot evaluation visualizations
    confusion_matrix_path = Path(args.results_dir) / 'confusion_matrix_lstm.png'
    evaluator.plot_confusion_matrix(save_path=str(confusion_matrix_path))
    
    roc_curve_path = Path(args.results_dir) / 'roc_curve_lstm.png'
    evaluator.plot_roc_curve(save_path=str(roc_curve_path))
    
    # Print classification report
    logger.info("\nClassification Report:")
    logger.info("\n" + evaluator.get_classification_report())
    
    logger.info("Training completed successfully!")


if __name__ == '__main__':
    main()