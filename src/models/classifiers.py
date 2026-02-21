import torch
import torch.nn as nn
from typing import Dict, Type


class CNNClassifier(nn.Module):
    
    def __init__(
        self, 
        input_dim: int = 768,
        channels: int = 64,
        dropout: float = 0.2
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(1, channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2, stride=2)
        pooled_size = input_dim // 2
        
        self.fc1 = nn.Linear(pooled_size * channels * 2, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.dim() > 2:
            x1 = x1.reshape(x1.size(0), -1)
        if x2.dim() > 2:
            x2 = x2.reshape(x2.size(0), -1)
        
        x1 = x1.unsqueeze(1)
        x2 = x2.unsqueeze(1)
        
        x1 = self.pool(self.relu(self.conv1(x1)))
        x2 = self.pool(self.relu(self.conv1(x2)))
        
        x1 = x1.reshape(x1.size(0), -1)
        x2 = x2.reshape(x2.size(0), -1)
        
        x = torch.cat([x1, x2], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc3(x))
        
        return x


class MLPClassifier(nn.Module):
    
    def __init__(
        self, 
        input_dim: int = 768,
        hidden1: int = 256,
        hidden2: int = 64,
        dropout: float = 0.2
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim * 2, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.dim() > 2:
            x1 = x1.reshape(x1.size(0), -1)
        if x2.dim() > 2:
            x2 = x2.reshape(x2.size(0), -1)
        
        x = torch.cat([x1, x2], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc3(x))
        
        return x


class GRUClassifier(nn.Module):
    
    def __init__(
        self, 
        input_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.2
    ):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.dim() > 2:
            x1 = x1.reshape(x1.size(0), -1)
        if x2.dim() > 2:
            x2 = x2.reshape(x2.size(0), -1)
        
        x1 = x1.unsqueeze(1)
        x2 = x2.unsqueeze(1)
        
        _, h1 = self.gru(x1)
        _, h2 = self.gru(x2)
        
        x = torch.cat([h1.squeeze(0), h2.squeeze(0)], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        
        return x


class LSTMClassifier(nn.Module):
    
    def __init__(
        self, 
        input_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.2
    ):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.dim() > 2:
            x1 = x1.reshape(x1.size(0), -1)
        if x2.dim() > 2:
            x2 = x2.reshape(x2.size(0), -1)
        
        x1 = x1.unsqueeze(1)
        x2 = x2.unsqueeze(1)
        
        _, (h1, _) = self.lstm(x1)
        _, (h2, _) = self.lstm(x2)
        
        x = torch.cat([h1.squeeze(0), h2.squeeze(0)], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        
        return x


class BiLSTMClassifier(nn.Module):
    
    def __init__(
        self, 
        input_dim: int = 768,
        hidden_dim: int = 128,
        dropout: float = 0.2
    ):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_dim, hidden_dim, 
            batch_first=True, 
            bidirectional=True
        )
        self.fc1 = nn.Linear(hidden_dim * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.dim() > 2:
            x1 = x1.reshape(x1.size(0), -1)
        if x2.dim() > 2:
            x2 = x2.reshape(x2.size(0), -1)
        
        x1 = x1.unsqueeze(1)
        x2 = x2.unsqueeze(1)
        
        _, (h1, _) = self.bilstm(x1)
        _, (h2, _) = self.bilstm(x2)
        
        h1 = h1.transpose(0, 1).contiguous().view(h1.size(1), -1)
        h2 = h2.transpose(0, 1).contiguous().view(h2.size(1), -1)
        
        x = torch.cat([h1, h2], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        
        return x


class RNNClassifier(nn.Module):
    
    def __init__(
        self, 
        input_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.2
    ):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        if x1.dim() > 2:
            x1 = x1.reshape(x1.size(0), -1)
        if x2.dim() > 2:
            x2 = x2.reshape(x2.size(0), -1)
        
        x1 = x1.unsqueeze(1)
        x2 = x2.unsqueeze(1)
        
        _, h1 = self.rnn(x1)
        _, h2 = self.rnn(x2)
        
        x = torch.cat([h1.squeeze(0), h2.squeeze(0)], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        
        return x


CLASSIFIER_REGISTRY: Dict[str, Type[nn.Module]] = {
    "CNN": CNNClassifier,
    "MLP": MLPClassifier,
    "GRU": GRUClassifier,
    "LSTM": LSTMClassifier,
    "BiLSTM": BiLSTMClassifier,
    "RNN": RNNClassifier
}


def get_classifier(name: str, input_dim: int = 768, **kwargs) -> nn.Module:
    if name not in CLASSIFIER_REGISTRY:
        raise ValueError(f"Unknown classifier: {name}")
    return CLASSIFIER_REGISTRY[name](input_dim, **kwargs)
