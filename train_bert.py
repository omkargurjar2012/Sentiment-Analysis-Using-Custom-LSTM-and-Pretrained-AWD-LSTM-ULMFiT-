"""
Main training script for BERT fine-tuning
Project: Transformer-Based Sentiment Analysis Using BERT
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup
)
from datasets import load_dataset
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import argparse
import json
from pathlib import Path
from datetime import datetime


def compute_metrics(eval_preds):
    """Compute metrics for evaluation"""
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)
    
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='weighted')
    recall = recall_score(labels, predictions, average='weighted')
    f1 = f1_score(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def main():
    parser = argparse.ArgumentParser(description='Fine-tune BERT for Sentiment Analysis')
    parser.add_argument('--model_name', type=str, default='bert-base-uncased', 
                       help='Pretrained model name')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--max_length', type=int, default=512, help='Max sequence length')
    parser.add_argument('--warmup_steps', type=int, default=500, help='Warmup steps')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--output_dir', type=str, default='results_bert/', 
                       help='Output directory')
    parser.add_argument('--model_dir', type=str, default='models/bert_sentiment/', 
                       help='Model directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create directories
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("BERT SENTIMENT ANALYSIS FINE-TUNING")
    print("="*80)
    print(f"Model: {args.model_name}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print("="*80)
    
    # Load dataset
    print("\nLoading dataset...")
    dataset = load_dataset('imdb')
    
    # Sample the dataset if needed (for faster training during testing)
    # dataset['train'] = dataset['train'].select(range(5000))
    # dataset['test'] = dataset['test'].select(range(2000))
    
    # Tokenize dataset
    print("Tokenizing dataset...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            padding='max_length',
            truncation=True,
            max_length=args.max_length
        )
    
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        desc='Tokenizing'
    )
    
    # Split train into train and validation
    train_testval = tokenized_datasets['train'].train_test_split(test_size=0.1, seed=args.seed)
    train_dataset = train_testval['train']
    val_dataset = train_testval['test']
    test_dataset = tokenized_datasets['test']
    
    # Load model
    print("Loading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2
    )
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        warmup_steps=args.warmup_steps,
        logging_steps=100,
        save_total_limit=3,
        seed=args.seed,
        dataloader_pin_memory=True,
        optim='adamw_torch'
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer
    )
    
    # Train
    print("\nStarting training...")
    train_result = trainer.train()
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    
    # Save model
    print(f"\nSaving model to {args.model_dir}...")
    model.save_pretrained(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)
    
    # Save results
    results = {
        'training_args': {
            'model_name': args.model_name,
            'learning_rate': args.learning_rate,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'max_length': args.max_length,
            'warmup_steps': args.warmup_steps,
            'weight_decay': args.weight_decay,
            'seed': args.seed
        },
        'train_results': train_result.metrics,
        'test_results': test_results,
        'timestamp': datetime.now().isoformat()
    }
    
    results_path = Path(args.output_dir) / 'results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    # Print results
    print("\n" + "="*80)
    print("TRAINING RESULTS")
    print("="*80)
    for key, value in train_result.metrics.items():
        if isinstance(value, float):
            print(f"{key:30s}: {value:.4f}")
    
    print("\n" + "="*80)
    print("TEST RESULTS")
    print("="*80)
    for key, value in test_results.items():
        if isinstance(value, float):
            print(f"{key:30s}: {value:.4f}")
    
    print(f"\nResults saved to {results_path}")
    print("="*80)


if __name__ == '__main__':
    main()