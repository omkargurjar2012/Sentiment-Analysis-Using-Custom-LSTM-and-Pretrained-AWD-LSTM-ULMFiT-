"""
Model architectures for sentiment analysis
Project: LSTM vs ULMFiT Sentiment Analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class SentimentLSTM(nn.Module):
    """
    Custom LSTM model for sentiment analysis trained from scratch
    
    Architecture:
    - Embedding Layer
    - Dropout
    - Bidirectional LSTM (multiple layers)
    - Dropout
    - Fully Connected Layer
    - Output Layer
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 256,
        output_dim: int = 2,
        n_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        pad_idx: int = 1
    ):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of embeddings
            hidden_dim: Dimension of LSTM hidden state
            output_dim: Number of output classes
            n_layers: Number of LSTM layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
            pad_idx: Index of padding token
        """
        super(SentimentLSTM, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim)
        )
    
    def forward(
        self,
        text: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Args:
            text: Input tensor of shape (batch_size, seq_length)
            hidden: Initial hidden state
        
        Returns:
            Output logits of shape (batch_size, output_dim)
        """
        # text: (batch_size, seq_length)
        embedded = self.dropout(self.embedding(text))
        # embedded: (batch_size, seq_length, embedding_dim)
        
        lstm_out, (hidden_state, cell_state) = self.lstm(embedded, hidden)
        # lstm_out: (batch_size, seq_length, hidden_dim * num_directions)
        # hidden_state: (num_layers * num_directions, batch_size, hidden_dim)
        
        # Use the last hidden state from both directions if bidirectional
        # Stack the last hidden states from both directions
        if self.lstm.bidirectional:
            # hidden_state shape: (num_layers * 2, batch_size, hidden_dim)
            # Take the last layer's hidden states from both directions
            forward_hidden = hidden_state[-2]  # (batch_size, hidden_dim)
            backward_hidden = hidden_state[-1]  # (batch_size, hidden_dim)
            hidden_concat = torch.cat((forward_hidden, backward_hidden), dim=1)
            # hidden_concat: (batch_size, hidden_dim * 2)
        else:
            hidden_concat = hidden_state[-1]  # (batch_size, hidden_dim)
        
        output = self.dropout(hidden_concat)
        output = self.fc(output)
        # output: (batch_size, output_dim)
        
        return output


class AttentionLSTM(nn.Module):
    """
    LSTM with attention mechanism for sentiment analysis
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 256,
        output_dim: int = 2,
        n_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 1
    ):
        super(AttentionLSTM, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout_layer = nn.Dropout(dropout)
        
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        self.attention = nn.Linear(hidden_dim * 2, 1)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim)
        )
    
    def forward(self, text: torch.Tensor) -> torch.Tensor:
        """Forward pass with attention"""
        embedded = self.dropout_layer(self.embedding(text))
        
        lstm_out, _ = self.lstm(embedded)
        # lstm_out: (batch_size, seq_length, hidden_dim * 2)
        
        # Attention weights
        attention_scores = self.attention(lstm_out)
        # attention_scores: (batch_size, seq_length, 1)
        
        attention_weights = torch.softmax(attention_scores, dim=1)
        # attention_weights: (batch_size, seq_length, 1)
        
        # Weighted sum of LSTM outputs
        context = torch.sum(lstm_out * attention_weights, dim=1)
        # context: (batch_size, hidden_dim * 2)
        
        output = self.fc(context)
        # output: (batch_size, output_dim)
        
        return output


class CNNLSTMSentiment(nn.Module):
    """
    Hybrid CNN-LSTM model for sentiment analysis
    Combines local feature extraction (CNN) with sequence modeling (LSTM)
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        n_filters: int = 32,
        filter_sizes: Tuple[int, ...] = (3, 4, 5),
        hidden_dim: int = 128,
        output_dim: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 1
    ):
        super(CNNLSTMSentiment, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout_layer = nn.Dropout(dropout)
        
        # CNN layers
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, n_filters, filter_size)
            for filter_size in filter_sizes
        ])
        
        # LSTM layer
        cnn_output_dim = len(filter_sizes) * n_filters
        self.lstm = nn.LSTM(cnn_output_dim, hidden_dim, batch_first=True)
        
        # Output layer
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim)
        )
    
    def forward(self, text: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        embedded = self.dropout_layer(self.embedding(text))
        # embedded: (batch_size, seq_length, embedding_dim)
        
        # Transpose for CNN: (batch_size, embedding_dim, seq_length)
        embedded_transposed = embedded.transpose(1, 2)
        
        # Apply convolutions
        conv_outs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded_transposed))
            # conv_out: (batch_size, n_filters, seq_length - filter_size + 1)
            pooled = F.max_pool1d(conv_out, conv_out.shape[2])
            # pooled: (batch_size, n_filters, 1)
            conv_outs.append(pooled.squeeze(2))
        
        # Concatenate CNN outputs
        cnn_output = torch.cat(conv_outs, dim=1)
        # cnn_output: (batch_size, len(filters) * n_filters)
        
        # Reshape for LSTM
        cnn_output = cnn_output.unsqueeze(1)
        # cnn_output: (batch_size, 1, cnn_output_dim)
        
        # Apply LSTM
        lstm_out, (hidden, _) = self.lstm(cnn_output)
        
        # Use final hidden state
        output = self.fc(hidden.squeeze(0))
        # output: (batch_size, output_dim)
        
        return output


class ULMFiTSentiment(nn.Module):
    """
    ULMFiT-style sentiment classifier using pretrained AWD-LSTM
    
    This model uses a pretrained language model and fine-tunes it
    for sentiment classification using discriminative fine-tuning.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 400,
        hidden_dim: int = 1150,
        n_layers: int = 3,
        output_dim: int = 2,
        dropout: float = 0.4,
        pad_idx: int = 1
    ):
        super(ULMFiTSentiment, self).__init__()
        
        # Pretrained-style LSTM encoder
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        self.encoder = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 50),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(50, output_dim)
        )
    
    def forward(self, text: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        embedded = self.embedding(text)
        # embedded: (batch_size, seq_length, embedding_dim)
        
        lstm_out, (hidden, _) = self.encoder(embedded)
        # lstm_out: (batch_size, seq_length, hidden_dim)
        # hidden: (num_layers, batch_size, hidden_dim)
        
        # Use the last layer's hidden state
        pooled = hidden[-1]
        # pooled: (batch_size, hidden_dim)
        
        output = self.classifier(pooled)
        # output: (batch_size, output_dim)
        
        return output


if __name__ == "__main__":
    # Test models with random inputs
    batch_size = 16
    seq_length = 256
    vocab_size = 5000
    
    x = torch.randint(0, vocab_size, (batch_size, seq_length))
    
    # Test SentimentLSTM
    print("Testing SentimentLSTM...")
    lstm_model = SentimentLSTM(vocab_size=vocab_size)
    output = lstm_model(x)
    print(f"Output shape: {output.shape}")
    assert output.shape == (batch_size, 2)
    
    # Test AttentionLSTM
    print("\nTesting AttentionLSTM...")
    attn_model = AttentionLSTM(vocab_size=vocab_size)
    output = attn_model(x)
    print(f"Output shape: {output.shape}")
    assert output.shape == (batch_size, 2)
    
    # Test CNNLSTMSentiment
    print("\nTesting CNNLSTMSentiment...")
    cnnlstm_model = CNNLSTMSentiment(vocab_size=vocab_size)
    output = cnnlstm_model(x)
    print(f"Output shape: {output.shape}")
    assert output.shape == (batch_size, 2)
    
    # Test ULMFiTSentiment
    print("\nTesting ULMFiTSentiment...")
    ulmfit_model = ULMFiTSentiment(vocab_size=vocab_size)
    output = ulmfit_model(x)
    print(f"Output shape: {output.shape}")
    assert output.shape == (batch_size, 2)
    
    print("\n✓ All models tested successfully!")