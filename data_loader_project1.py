"""
Data loading and preprocessing utilities for sentiment analysis
Project: LSTM vs ULMFiT Sentiment Analysis
"""

import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import nltk
from nltk.tokenize import word_tokenize
from collections import Counter
import pickle
import os
from tqdm import tqdm
from typing import Tuple, List, Dict

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class IMDbDataset(Dataset):
    """Custom Dataset class for IMDb sentiment analysis"""
    
    def __init__(self, texts: List[str], labels: List[int], vocab: Dict[str, int], 
                 max_seq_length: int = 256):
        """
        Args:
            texts: List of review texts
            labels: List of sentiment labels (0: negative, 1: positive)
            vocab: Vocabulary mapping (word -> index)
            max_seq_length: Maximum sequence length for padding/truncation
        """
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_seq_length = max_seq_length
        self.pad_idx = vocab.get('<pad>', 1)
        self.unk_idx = vocab.get('<unk>', 0)
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize text
        tokens = word_tokenize(text.lower())
        
        # Convert tokens to indices
        indices = [self.vocab.get(token, self.unk_idx) for token in tokens]
        
        # Truncate if necessary
        if len(indices) > self.max_seq_length:
            indices = indices[:self.max_seq_length]
        
        # Pad to max_seq_length
        if len(indices) < self.max_seq_length:
            indices = indices + [self.pad_idx] * (self.max_seq_length - len(indices))
        
        return torch.tensor(indices, dtype=torch.long), label


class TextPreprocessor:
    """Text preprocessing utilities"""
    
    def __init__(self, vocab_size: int = 5000, min_freq: int = 2):
        self.vocab_size = vocab_size
        self.min_freq = min_freq
        self.vocab = {}
        self.word_freq = Counter()
    
    def build_vocab(self, texts: List[str]) -> Dict[str, int]:
        """Build vocabulary from texts"""
        print("Building vocabulary...")
        
        # Count word frequencies
        for text in tqdm(texts, desc="Counting word frequencies"):
            tokens = word_tokenize(text.lower())
            self.word_freq.update(tokens)
        
        # Create vocabulary
        self.vocab = {
            '<unk>': 0,
            '<pad>': 1,
        }
        
        # Add most common words
        for word, freq in self.word_freq.most_common(self.vocab_size - 2):
            if freq >= self.min_freq:
                self.vocab[word] = len(self.vocab)
        
        print(f"Vocabulary size: {len(self.vocab)}")
        return self.vocab
    
    def save_vocab(self, filepath: str) -> None:
        """Save vocabulary to file"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.vocab, f)
        print(f"Vocabulary saved to {filepath}")
    
    def load_vocab(self, filepath: str) -> Dict[str, int]:
        """Load vocabulary from file"""
        with open(filepath, 'rb') as f:
            self.vocab = pickle.load(f)
        print(f"Vocabulary loaded from {filepath} (size: {len(self.vocab)})")
        return self.vocab


def collate_fn(batch: List[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate function for DataLoader"""
    texts, labels = zip(*batch)
    texts = torch.stack(texts)
    labels = torch.tensor(labels, dtype=torch.long)
    return texts, labels


def load_imdb_dataset(split: str = 'train', cache_dir: str = None) -> Tuple[List[str], List[int]]:
    """
    Load IMDb dataset from HuggingFace
    
    Args:
        split: 'train' or 'test'
        cache_dir: Directory to cache the dataset
    
    Returns:
        Tuple of (texts, labels)
    """
    print(f"Loading IMDb {split} dataset...")
    
    dataset = load_dataset('imdb', cache_dir=cache_dir)
    split_data = dataset[split]
    
    texts = split_data['text']
    labels = split_data['label']
    
    print(f"Loaded {len(texts)} samples from {split} split")
    return texts, labels


def prepare_dataloaders(
    batch_size_train: int = 32,
    batch_size_eval: int = 32,
    max_seq_length: int = 256,
    vocab_size: int = 5000,
    train_val_split: float = 0.9,
    num_workers: int = 0,
    cache_dir: str = None
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """
    Prepare train, validation, and test dataloaders
    
    Args:
        batch_size_train: Training batch size
        batch_size_eval: Evaluation batch size
        max_seq_length: Maximum sequence length
        vocab_size: Vocabulary size
        train_val_split: Train/validation split ratio
        num_workers: Number of workers for DataLoader
        cache_dir: Directory to cache the dataset
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, vocab)
    """
    
    # Load datasets
    train_texts, train_labels = load_imdb_dataset('train', cache_dir)
    test_texts, test_labels = load_imdb_dataset('test', cache_dir)
    
    # Build vocabulary
    preprocessor = TextPreprocessor(vocab_size=vocab_size)
    vocab = preprocessor.build_vocab(train_texts)
    
    # Split train into train and validation
    num_train = int(len(train_texts) * train_val_split)
    
    train_texts_split = train_texts[:num_train]
    train_labels_split = train_labels[:num_train]
    val_texts = train_texts[num_train:]
    val_labels = train_labels[num_train:]
    
    # Create datasets
    train_dataset = IMDbDataset(train_texts_split, train_labels_split, vocab, max_seq_length)
    val_dataset = IMDbDataset(val_texts, val_labels, vocab, max_seq_length)
    test_dataset = IMDbDataset(test_texts, test_labels, vocab, max_seq_length)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size_eval,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size_eval,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader, vocab


def get_class_weights(labels: List[int], num_classes: int = 2) -> torch.Tensor:
    """Calculate class weights for imbalanced dataset"""
    class_counts = np.bincount(labels, minlength=num_classes)
    total = len(labels)
    class_weights = total / (num_classes * class_counts)
    class_weights = torch.FloatTensor(class_weights)
    return class_weights


if __name__ == "__main__":
    # Example usage
    train_loader, val_loader, test_loader, vocab = prepare_dataloaders(
        batch_size_train=32,
        batch_size_eval=32,
        max_seq_length=256,
        vocab_size=5000
    )
    
    print(f"\nVocabulary size: {len(vocab)}")
    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of validation batches: {len(val_loader)}")
    print(f"Number of test batches: {len(test_loader)}")
    
    # Test by iterating through one batch
    for texts, labels in train_loader:
        print(f"\nSample batch shapes:")
        print(f"Texts shape: {texts.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Unique labels: {labels.unique()}")
        break