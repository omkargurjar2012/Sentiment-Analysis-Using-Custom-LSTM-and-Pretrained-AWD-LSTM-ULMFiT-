"""
BERT-based sentiment classifier
Project: Transformer-Based Sentiment Analysis
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import numpy as np


class BertSentimentClassifier:
    """BERT-based sentiment classification wrapper"""
    
    def __init__(
        self,
        model_name: str = 'bert-base-uncased',
        num_labels: int = 2,
        device: Optional[torch.device] = None,
        max_length: int = 512
    ):
        """
        Initialize BERT classifier
        
        Args:
            model_name: Pretrained model name from HuggingFace
            num_labels: Number of output classes
            device: Device to load model on
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        ).to(self.device)
        
        self.label_map = {0: 'negative', 1: 'positive'}
    
    def tokenize(self, texts: List[str], padding: bool = True, truncation: bool = True) -> Dict:
        """
        Tokenize input texts
        
        Args:
            texts: List of input texts
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
        
        Returns:
            Dictionary with token IDs and attention masks
        """
        return self.tokenizer(
            texts,
            padding=padding,
            truncation=truncation,
            max_length=self.max_length,
            return_tensors='pt'
        )
    
    def predict(self, texts: List[str]) -> List[Dict[str, any]]:
        """
        Predict sentiment for input texts
        
        Args:
            texts: List of input texts (or single string)
        
        Returns:
            List of predictions with sentiment and confidence
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Tokenize
        encodings = self.tokenize(texts)
        input_ids = encodings['input_ids'].to(self.device)
        attention_mask = encodings['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)
        
        # Format results
        results = []
        for pred, prob in zip(predictions.cpu().numpy(), probs.cpu().numpy()):
            results.append({
                'sentiment': self.label_map[pred],
                'confidence': float(prob[pred]),
                'probabilities': {
                    'negative': float(prob[0]),
                    'positive': float(prob[1])
                }
            })
        
        return results
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings from [CLS] token
        
        Args:
            texts: List of input texts
        
        Returns:
            Embeddings array of shape (len(texts), 768)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        encodings = self.tokenize(texts)
        input_ids = encodings['input_ids'].to(self.device)
        attention_mask = encodings['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            # Get [CLS] token representation from last layer
            embeddings = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
        
        return embeddings
    
    def save_pretrained(self, save_directory: str) -> None:
        """Save model and tokenizer"""
        self.model.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
    
    @classmethod
    def from_pretrained(cls, model_directory: str, **kwargs):
        """Load from saved directory"""
        model = cls(**kwargs)
        model.model = AutoModelForSequenceClassification.from_pretrained(model_directory)
        model.tokenizer = AutoTokenizer.from_pretrained(model_directory)
        return model


class DistilBertSentimentClassifier:
    """
    DistilBERT-based sentiment classifier
    
    Smaller and faster than BERT while retaining ~95% of performance
    """
    
    def __init__(
        self,
        model_name: str = 'distilbert-base-uncased',
        num_labels: int = 2,
        device: Optional[torch.device] = None,
        max_length: int = 512
    ):
        """Initialize DistilBERT classifier"""
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        ).to(self.device)
        
        self.label_map = {0: 'negative', 1: 'positive'}
    
    def predict(self, texts: List[str]) -> List[Dict[str, any]]:
        """Predict sentiment"""
        if isinstance(texts, str):
            texts = [texts]
        
        encodings = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encodings['input_ids'].to(self.device)
        attention_mask = encodings['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)
        
        results = []
        for pred, prob in zip(predictions.cpu().numpy(), probs.cpu().numpy()):
            results.append({
                'sentiment': self.label_map[pred],
                'confidence': float(prob[pred]),
                'probabilities': {
                    'negative': float(prob[0]),
                    'positive': float(prob[1])
                }
            })
        
        return results


class RobertaSentimentClassifier:
    """
    RoBERTa-based sentiment classifier
    
    Improved training procedure over BERT
    """
    
    def __init__(
        self,
        model_name: str = 'roberta-base',
        num_labels: int = 2,
        device: Optional[torch.device] = None,
        max_length: int = 512
    ):
        """Initialize RoBERTa classifier"""
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        ).to(self.device)
        
        self.label_map = {0: 'negative', 1: 'positive'}
    
    def predict(self, texts: List[str]) -> List[Dict[str, any]]:
        """Predict sentiment using RoBERTa"""
        if isinstance(texts, str):
            texts = [texts]
        
        encodings = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encodings['input_ids'].to(self.device)
        attention_mask = encodings['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)
        
        results = []
        for pred, prob in zip(predictions.cpu().numpy(), probs.cpu().numpy()):
            results.append({
                'sentiment': self.label_map[pred],
                'confidence': float(prob[pred]),
                'probabilities': {
                    'negative': float(prob[0]),
                    'positive': float(prob[1])
                }
            })
        
        return results


if __name__ == "__main__":
    # Example usage
    print("Testing BERT Sentiment Classifier...")
    
    classifier = BertSentimentClassifier(model_name='bert-base-uncased')
    
    test_texts = [
        "This movie was absolutely amazing! I loved every minute.",
        "Terrible film. Waste of time and money.",
        "It was okay, nothing special but not bad either."
    ]
    
    results = classifier.predict(test_texts)
    
    for text, result in zip(test_texts, results):
        print(f"\nText: {text}")
        print(f"Sentiment: {result['sentiment']} (confidence: {result['confidence']:.4f})")
        print(f"Probabilities: {result['probabilities']}")