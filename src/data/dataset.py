import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_samples_from_jsonl(
    file_path: str, 
    max_samples: int = None
) -> List[Dict[str, Any]]:
    samples = []
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error(f"数据文件不存在: {file_path}")
        return samples
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line.strip())
            samples.append(record)
            if max_samples and len(samples) >= max_samples:
                break
    
    logger.info(f"从 {file_path} 加载了 {len(samples)} 个样本")
    return samples


def encode_sample(
    sample: Dict[str, Any],
    tokenizer,
    model,
    device: torch.device,
    max_length: int = 512
) -> Dict[str, torch.Tensor]:
    code_inputs = tokenizer(
        sample["code"],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length
    ).to(device)
    
    with torch.no_grad():
        code_embedding = model(**code_inputs).last_hidden_state.mean(dim=1).cpu()
    
    positive_embeddings = []
    for positive_sample in sample["positive"]["code_positive"]:
        pos_inputs = tokenizer(
            positive_sample["code"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length
        ).to(device)
        
        with torch.no_grad():
            pos_embedding = model(**pos_inputs).last_hidden_state.mean(dim=1).cpu()
        positive_embeddings.append(pos_embedding)
    
    negative_embeddings = []
    for negative_sample in sample["negative"]["code_negative"]:
        neg_inputs = tokenizer(
            negative_sample["code"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length
        ).to(device)
        
        with torch.no_grad():
            neg_embedding = model(**neg_inputs).last_hidden_state.mean(dim=1).cpu()
        negative_embeddings.append(neg_embedding)
    
    return {
        "code_embedding": code_embedding,
        "positive_embeddings": positive_embeddings,
        "negative_embeddings": negative_embeddings
    }


class CodeCloneDataset(Dataset):
    
    def __init__(self, samples: List[Dict[str, torch.Tensor]]):
        self.samples = samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(
        self, 
        idx: int
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        sample = self.samples[idx]
        anchor = sample["code_embedding"].view(1, -1)
        positives = [pos.view(1, -1) for pos in sample["positive_embeddings"]]
        negatives = [neg.view(1, -1) for neg in sample["negative_embeddings"]]
        return anchor, positives, negatives


class CloneClassifierDataset(Dataset):
    
    def __init__(
        self,
        samples: List[Dict[str, torch.Tensor]],
        contrastive_model: torch.nn.Module,
        device: torch.device = None
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.contrastive_model = contrastive_model
        self.contrastive_model.eval()
        self.code_pairs = []
        self.labels = []
        
        with torch.no_grad():
            for sample in samples:
                anchor = sample["code_embedding"].to(device)
                anchor_emb, _ = self.contrastive_model(anchor)
                
                for pos in sample["positive_embeddings"]:
                    pos = pos.to(device)
                    pos_emb, _ = self.contrastive_model(pos)
                    self.code_pairs.append((anchor_emb.cpu(), pos_emb.cpu()))
                    self.labels.append(1)
                
                for neg in sample["negative_embeddings"]:
                    neg = neg.to(device)
                    neg_emb, _ = self.contrastive_model(neg)
                    self.code_pairs.append((anchor_emb.cpu(), neg_emb.cpu()))
                    self.labels.append(0)
        
        logger.info(
            f"已创建分类器数据集: {len(self.labels)} 对 "
            f"(正样本: {sum(self.labels)}, 负样本: {len(self.labels) - sum(self.labels)})"
        )
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(
        self, 
        idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        return self.code_pairs[idx][0], self.code_pairs[idx][1], self.labels[idx]


def create_data_loaders(
    train_samples: List[Dict[str, torch.Tensor]],
    val_samples: List[Dict[str, torch.Tensor]],
    test_samples: List[Dict[str, torch.Tensor]],
    contrastive_model: torch.nn.Module,
    batch_size: int = 64,
    device: torch.device = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = CloneClassifierDataset(train_samples, contrastive_model, device)
    val_dataset = CloneClassifierDataset(val_samples, contrastive_model, device)
    test_dataset = CloneClassifierDataset(test_samples, contrastive_model, device)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
