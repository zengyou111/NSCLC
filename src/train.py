import os
import json
import argparse
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.utils.logger import setup_logger, get_logger
from src.utils.metrics import compute_metrics, log_metrics
from src.models.cen import CodeEnhanceNet, SimCLRWithCEN
from src.models.ablation import ABLATION_VARIANTS, SimpleBaseline
from src.models.classifiers import CLASSIFIER_REGISTRY, get_classifier
from src.data.dataset import (
    load_samples_from_jsonl,
    encode_sample,
    CodeCloneDataset,
    CloneClassifierDataset
)
from src.data.noise_injection import CodeNoiseInjector, create_noisy_dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def simclr_contrastive_loss(
    anchor: torch.Tensor,
    positives: List[torch.Tensor],
    negatives: List[torch.Tensor],
    temperature: float = 0.2
) -> torch.Tensor:
    anchor = F.normalize(anchor, dim=1)
    positives = [F.normalize(pos, dim=1) for pos in positives]
    negatives = [F.normalize(neg, dim=1) for neg in negatives]
    
    positive_loss = 0
    for pos in positives:
        pos_similarity = torch.exp(torch.mm(anchor, pos.t()) / temperature)
        neg_similarity = sum(
            torch.exp(torch.mm(anchor, neg.t()) / temperature) 
            for neg in negatives
        )
        positive_loss += -torch.log(
            pos_similarity / (pos_similarity + neg_similarity)
        ).mean()
    
    return positive_loss / len(positives)


class Trainer:
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger(__name__)
        
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and config["device"] == "cuda" 
            else "cpu"
        )
        self.logger.info(f"使用设备: {self.device}")
        
        set_seed(config["experiment"]["random_seed"])
        
        self.all_results = {}
        self.best_performance = 0
        self.best_config = None
    
    def train_contrastive_model(
        self,
        train_samples: List[Dict],
        val_samples: List[Dict],
        contrastive_model: nn.Module,
        epochs: int = None,
        temperature: float = None,
        patience: int = None,
        exp_name: str = ""
    ) -> Tuple[List[float], List[float], float]:
        if epochs is None:
            epochs = self.config["contrastive_learning"]["epochs"]
        if temperature is None:
            temperature = self.config["contrastive_learning"]["temperature"]
        if patience is None:
            patience = self.config["contrastive_learning"]["patience"]
        
        batch_size = self.config["contrastive_learning"]["batch_size"]
        lr = self.config["contrastive_learning"]["learning_rate"]
        
        self.logger.info(f"训练对比学习模型: {exp_name}")
        self.logger.info(
            f"轮次: {epochs}, 温度: {temperature}, "
            f"学习率: {lr}, 早停耐心: {patience}"
        )
        
        train_dataset = CodeCloneDataset(train_samples)
        val_dataset = CodeCloneDataset(val_samples)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        optimizer = optim.Adam(contrastive_model.parameters(), lr=lr)
        
        train_losses = []
        val_losses = []
        best_val_loss = float("inf")
        no_improvement_count = 0
        
        for epoch in range(epochs):
            contrastive_model.train()
            total_loss = 0
            
            for anchor, positives, negatives in train_loader:
                optimizer.zero_grad()
                
                anchor = anchor.to(self.device)
                positives = [pos.to(self.device) for pos in positives]
                negatives = [neg.to(self.device) for neg in negatives]
                
                anchor, _ = contrastive_model(anchor)
                positives = [contrastive_model(pos)[0] for pos in positives]
                negatives = [contrastive_model(neg)[0] for neg in negatives]
                
                anchor = anchor.view(anchor.size(0), -1)
                positives = [pos.view(pos.size(0), -1) for pos in positives]
                negatives = [neg.view(neg.size(0), -1) for neg in negatives]
                
                loss = simclr_contrastive_loss(anchor, positives, negatives, temperature)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            avg_train_loss = total_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            contrastive_model.eval()
            total_val_loss = 0
            
            with torch.no_grad():
                for anchor, positives, negatives in val_loader:
                    anchor = anchor.to(self.device)
                    positives = [pos.to(self.device) for pos in positives]
                    negatives = [neg.to(self.device) for neg in negatives]
                    
                    anchor, _ = contrastive_model(anchor)
                    positives = [contrastive_model(pos)[0] for pos in positives]
                    negatives = [contrastive_model(neg)[0] for neg in negatives]
                    
                    anchor = anchor.view(anchor.size(0), -1)
                    positives = [pos.view(pos.size(0), -1) for pos in positives]
                    negatives = [neg.view(neg.size(0), -1) for neg in negatives]
                    
                    val_loss = simclr_contrastive_loss(
                        anchor, positives, negatives, temperature
                    )
                    total_val_loss += val_loss.item()
            
            avg_val_loss = total_val_loss / len(val_loader)
            val_losses.append(avg_val_loss)
            
            self.logger.info(
                f"Epoch {epoch + 1:03d}/{epochs} | "
                f"训练损失: {avg_train_loss:.4f} | "
                f"验证损失: {avg_val_loss:.4f}"
            )
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                if no_improvement_count >= patience:
                    self.logger.info(f"早停于 epoch {epoch + 1}")
                    break
        
        return train_losses, val_losses, best_val_loss
    
    def train_classifier(
        self,
        train_dataset: CloneClassifierDataset,
        val_dataset: CloneClassifierDataset,
        classifier: nn.Module,
        epochs: int = None,
        batch_size: int = None,
        patience: int = None,
        exp_name: str = ""
    ) -> float:
        if epochs is None:
            epochs = self.config["classifier_training"]["epochs"]
        if batch_size is None:
            batch_size = self.config["classifier_training"]["batch_size"]
        if patience is None:
            patience = self.config["classifier_training"]["patience"]
        
        lr = self.config["classifier_training"]["learning_rate"]
        
        self.logger.info(f"训练分类器: {exp_name}")
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        criterion = nn.BCELoss()
        optimizer = optim.Adam(classifier.parameters(), lr=lr)
        
        best_val_loss = float("inf")
        no_improvement_count = 0
        
        for epoch in range(epochs):
            classifier.train()
            total_loss = 0
            correct = 0
            total = 0
            
            for code1, code2, labels in train_loader:
                code1 = code1.to(self.device)
                code2 = code2.to(self.device)
                labels = labels.float().to(self.device)
                
                optimizer.zero_grad()
                outputs = classifier(code1, code2).squeeze()
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            avg_train_loss = total_loss / len(train_loader)
            train_acc = correct / total
            
            classifier.eval()
            total_val_loss = 0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for code1, code2, labels in val_loader:
                    code1 = code1.to(self.device)
                    code2 = code2.to(self.device)
                    labels = labels.float().to(self.device)
                    
                    outputs = classifier(code1, code2).squeeze()
                    loss = criterion(outputs, labels)
                    total_val_loss += loss.item()
                    
                    predicted = (outputs > 0.5).float()
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            avg_val_loss = total_val_loss / len(val_loader)
            val_acc = correct / total
            
            self.logger.info(
                f"Epoch {epoch + 1:03d}/{epochs} | "
                f"训练损失: {avg_train_loss:.4f} | "
                f"验证损失: {avg_val_loss:.4f} | "
                f"训练准确率: {train_acc:.4f} | "
                f"验证准确率: {val_acc:.4f}"
            )
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                if no_improvement_count >= patience:
                    self.logger.info(f"早停于 epoch {epoch + 1}")
                    break
        
        return best_val_loss
    
    def evaluate_classifier(
        self,
        test_dataset: CloneClassifierDataset,
        classifier: nn.Module
    ) -> Dict[str, float]:
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        classifier.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        with torch.no_grad():
            for code1, code2, labels in test_loader:
                code1 = code1.to(self.device)
                code2 = code2.to(self.device)
                
                outputs = classifier(code1, code2).squeeze()
                probs = outputs.cpu().numpy()
                preds = (probs > 0.5).astype(int)
                
                all_labels.extend(labels.numpy())
                all_preds.extend(preds)
                all_probs.extend(probs)
        
        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs)
        )
        
        return metrics
    
    def run_baseline_comparison(
        self,
        encoder_paths: Dict[str, str],
        dataset_paths: Dict[str, str]
    ) -> None:
        self.logger.info("开始基准对比实验")
        
        for encoder_name, encoder_path in encoder_paths.items():
            self.logger.info(f"测试编码器: {encoder_name}")
            encoder_results = {}
            
            for lang_pair, lang_path in dataset_paths.items():
                self.logger.info(f"测试: {encoder_name} 在 {lang_pair} 上")
                
                try:
                    if not os.path.exists(lang_path):
                        self.logger.warning(f"数据文件不存在: {lang_path}")
                        continue
                    
                    tokenizer = AutoTokenizer.from_pretrained(encoder_path)
                    model = AutoModel.from_pretrained(encoder_path).to(self.device)
                    
                    samples = load_samples_from_jsonl(
                        lang_path, 
                        self.config["data"]["train_size"]
                    )
                    
                    if len(samples) == 0:
                        self.logger.warning(f"未从 {lang_path} 加载到样本")
                        continue
                    
                    encoded_samples = [
                        encode_sample(sample, tokenizer, model, self.device)
                        for sample in samples
                    ]
                    
                    train_samples, remaining = train_test_split(
                        encoded_samples, test_size=0.4, random_state=42
                    )
                    val_samples, test_samples = train_test_split(
                        remaining, test_size=0.5, random_state=42
                    )
                    
                    contrastive_model = SimCLRWithCEN(
                        CodeEnhanceNet,
                        input_dim=self.config["model"]["embedding_dim"]
                    ).to(self.device)
                    
                    self.train_contrastive_model(
                        train_samples, val_samples, contrastive_model,
                        exp_name=f"{encoder_name}-{lang_pair}"
                    )
                    
                    train_cls_dataset = CloneClassifierDataset(
                        train_samples, contrastive_model, self.device
                    )
                    val_cls_dataset = CloneClassifierDataset(
                        val_samples, contrastive_model, self.device
                    )
                    test_cls_dataset = CloneClassifierDataset(
                        test_samples, contrastive_model, self.device
                    )
                    
                    config_results = {}
                    
                    for cls_name in CLASSIFIER_REGISTRY.keys():
                        self.logger.info(f"测试 {cls_name} 分类器")
                        
                        classifier = get_classifier(
                            cls_name,
                            self.config["model"]["embedding_dim"]
                        ).to(self.device)
                        
                        self.train_classifier(
                            train_cls_dataset, val_cls_dataset, classifier,
                            exp_name=f"{encoder_name}-{lang_pair}-{cls_name}"
                        )
                        
                        metrics = self.evaluate_classifier(
                            test_cls_dataset, classifier
                        )
                        config_results[cls_name] = metrics
                        log_metrics(metrics, prefix=cls_name)
                        
                        if metrics["f1_score"] > self.best_performance:
                            self.best_performance = metrics["f1_score"]
                            self.best_config = {
                                "encoder": encoder_name,
                                "language_pair": lang_pair,
                                "classifier": cls_name,
                                "performance": metrics
                            }
                    
                    encoder_results[lang_pair] = config_results
                    
                except Exception as e:
                    self.logger.error(f"{encoder_name} 在 {lang_pair} 上出错: {e}")
                    continue
            
            self.all_results[encoder_name] = encoder_results
        
        self._save_results("baseline_comparison")
    
    def run_ablation_study(
        self,
        encoder_path: str,
        data_path: str,
        classifier_class
    ) -> Dict[str, Dict[str, float]]:
        self.logger.info("开始消融实验")
        
        tokenizer = AutoTokenizer.from_pretrained(encoder_path)
        model = AutoModel.from_pretrained(encoder_path).to(self.device)
        
        samples = load_samples_from_jsonl(
            data_path, self.config["data"]["train_size"]
        )
        encoded_samples = [
            encode_sample(sample, tokenizer, model, self.device)
            for sample in samples
        ]
        
        train_samples, remaining = train_test_split(
            encoded_samples, test_size=0.4, random_state=42
        )
        val_samples, test_samples = train_test_split(
            remaining, test_size=0.5, random_state=42
        )
        
        ablation_results = {}
        ablation_epochs = self.config["ablation"]["epochs"]
        
        for variant_name, variant_class in ABLATION_VARIANTS.items():
            self.logger.info(f"测试消融变体: {variant_name}")
            
            if variant_class is None:
                layer_class = CodeEnhanceNet
            else:
                layer_class = variant_class
            
            contrastive_model = SimCLRWithCEN(
                layer_class,
                input_dim=self.config["model"]["embedding_dim"]
            ).to(self.device)
            
            self.train_contrastive_model(
                train_samples, val_samples, contrastive_model,
                epochs=ablation_epochs,
                exp_name=f"Ablation-{variant_name}"
            )
            
            train_cls_dataset = CloneClassifierDataset(
                train_samples, contrastive_model, self.device
            )
            val_cls_dataset = CloneClassifierDataset(
                val_samples, contrastive_model, self.device
            )
            test_cls_dataset = CloneClassifierDataset(
                test_samples, contrastive_model, self.device
            )
            
            classifier = classifier_class(
                self.config["model"]["embedding_dim"]
            ).to(self.device)
            
            self.train_classifier(
                train_cls_dataset, val_cls_dataset, classifier,
                exp_name=f"Ablation-{variant_name}"
            )
            
            metrics = self.evaluate_classifier(test_cls_dataset, classifier)
            ablation_results[variant_name] = metrics
            log_metrics(metrics, prefix=variant_name)
        
        return ablation_results
    
    def run_noise_robustness_test(
        self,
        encoder_path: str,
        data_path: str,
        classifier_class
    ) -> Dict[str, Dict[float, Dict[str, Any]]]:
        self.logger.info("开始噪声鲁棒性测试")
        
        tokenizer = AutoTokenizer.from_pretrained(encoder_path)
        model = AutoModel.from_pretrained(encoder_path).to(self.device)
        
        samples = load_samples_from_jsonl(
            data_path, self.config["data"]["train_size"]
        )
        
        noise_injector = CodeNoiseInjector(
            seed=self.config["experiment"]["random_seed"]
        )
        
        noise_types = self.config["noise_test"]["noise_types"]
        noise_ratios = self.config["noise_test"]["noise_ratios"]
        contrastive_epochs = self.config["noise_test"]["contrastive_epochs"]
        classifier_epochs = self.config["noise_test"]["classifier_epochs"]
        
        noise_results = {}
        
        for noise_type in noise_types:
            self.logger.info(f"测试噪声类型: {noise_type}")
            noise_results[noise_type] = {}
            
            for noise_ratio in noise_ratios:
                self.logger.info(f"噪声强度: {noise_ratio}")
                
                noisy_samples = create_noisy_dataset(
                    samples, noise_injector, noise_type, noise_ratio
                )
                
                encoded_noisy_samples = [
                    encode_sample(sample, tokenizer, model, self.device)
                    for sample in noisy_samples
                ]
                
                train_samples, remaining = train_test_split(
                    encoded_noisy_samples, test_size=0.4, random_state=42
                )
                val_samples, test_samples = train_test_split(
                    remaining, test_size=0.5, random_state=42
                )
                
                cen_model = SimCLRWithCEN(
                    CodeEnhanceNet,
                    input_dim=self.config["model"]["embedding_dim"]
                ).to(self.device)
                
                self.train_contrastive_model(
                    train_samples, val_samples, cen_model,
                    epochs=contrastive_epochs,
                    exp_name=f"CEN-{noise_type}-{noise_ratio}"
                )
                
                cen_train_ds = CloneClassifierDataset(
                    train_samples, cen_model, self.device
                )
                cen_val_ds = CloneClassifierDataset(
                    val_samples, cen_model, self.device
                )
                cen_test_ds = CloneClassifierDataset(
                    test_samples, cen_model, self.device
                )
                
                cen_classifier = classifier_class(
                    self.config["model"]["embedding_dim"]
                ).to(self.device)
                
                self.train_classifier(
                    cen_train_ds, cen_val_ds, cen_classifier,
                    epochs=classifier_epochs,
                    exp_name=f"CEN-{noise_type}-{noise_ratio}"
                )
                
                cen_metrics = self.evaluate_classifier(cen_test_ds, cen_classifier)
                
                baseline_model = SimCLRWithCEN(
                    SimpleBaseline,
                    input_dim=self.config["model"]["embedding_dim"]
                ).to(self.device)
                
                self.train_contrastive_model(
                    train_samples, val_samples, baseline_model,
                    epochs=contrastive_epochs,
                    exp_name=f"Baseline-{noise_type}-{noise_ratio}"
                )
                
                baseline_train_ds = CloneClassifierDataset(
                    train_samples, baseline_model, self.device
                )
                baseline_val_ds = CloneClassifierDataset(
                    val_samples, baseline_model, self.device
                )
                baseline_test_ds = CloneClassifierDataset(
                    test_samples, baseline_model, self.device
                )
                
                baseline_classifier = classifier_class(
                    self.config["model"]["embedding_dim"]
                ).to(self.device)
                
                self.train_classifier(
                    baseline_train_ds, baseline_val_ds, baseline_classifier,
                    epochs=classifier_epochs,
                    exp_name=f"Baseline-{noise_type}-{noise_ratio}"
                )
                
                baseline_metrics = self.evaluate_classifier(
                    baseline_test_ds, baseline_classifier
                )
                
                improvement = {
                    key: cen_metrics[key] - baseline_metrics[key]
                    for key in cen_metrics.keys()
                }
                
                noise_results[noise_type][noise_ratio] = {
                    "cen": cen_metrics,
                    "baseline": baseline_metrics,
                    "improvement": improvement
                }
                
                self.logger.info(f"CEN F1: {cen_metrics['f1_score']:.4f}")
                self.logger.info(f"Baseline F1: {baseline_metrics['f1_score']:.4f}")
                self.logger.info(f"提升: {improvement['f1_score']:+.4f}")
        
        return noise_results
    
    def run_temperature_analysis(
        self,
        encoder_path: str,
        data_path: str,
        classifier_class
    ) -> Dict[float, Dict[str, float]]:
        self.logger.info("开始温度系数分析")
        
        tokenizer = AutoTokenizer.from_pretrained(encoder_path)
        model = AutoModel.from_pretrained(encoder_path).to(self.device)
        
        samples = load_samples_from_jsonl(
            data_path, self.config["data"]["train_size"]
        )
        encoded_samples = [
            encode_sample(sample, tokenizer, model, self.device)
            for sample in samples
        ]
        
        train_samples, remaining = train_test_split(
            encoded_samples, test_size=0.4, random_state=42
        )
        val_samples, test_samples = train_test_split(
            remaining, test_size=0.5, random_state=42
        )
        
        temperature_range = self.config["temperature_analysis"]["temperature_range"]
        temp_epochs = self.config["temperature_analysis"]["epochs"]
        
        temperature_results = {}
        
        for temp in temperature_range:
            self.logger.info(f"测试温度系数: {temp}")
            
            contrastive_model = SimCLRWithCEN(
                CodeEnhanceNet,
                input_dim=self.config["model"]["embedding_dim"]
            ).to(self.device)
            
            self.train_contrastive_model(
                train_samples, val_samples, contrastive_model,
                epochs=temp_epochs,
                temperature=temp,
                exp_name=f"Temperature-{temp}"
            )
            
            train_cls_dataset = CloneClassifierDataset(
                train_samples, contrastive_model, self.device
            )
            val_cls_dataset = CloneClassifierDataset(
                val_samples, contrastive_model, self.device
            )
            test_cls_dataset = CloneClassifierDataset(
                test_samples, contrastive_model, self.device
            )
            
            classifier = classifier_class(
                self.config["model"]["embedding_dim"]
            ).to(self.device)
            
            self.train_classifier(
                train_cls_dataset, val_cls_dataset, classifier,
                exp_name=f"Temperature-{temp}"
            )
            
            metrics = self.evaluate_classifier(test_cls_dataset, classifier)
            temperature_results[temp] = metrics
            log_metrics(metrics, prefix=f"温度 {temp}")
        
        return temperature_results
    
    def _save_results(self, stage: str) -> None:
        output_dir = Path(self.config["output"]["dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if stage == "baseline_comparison":
            results_file = output_dir / self.config["output"]["results_files"]["baseline_comparison"]
            with open(results_file, "w") as f:
                json.dump(self.all_results, f, indent=4)
            self.logger.info(f"结果已保存至 {results_file}")
            
            if self.best_config:
                best_config_file = output_dir / self.config["output"]["results_files"]["best_config"]
                with open(best_config_file, "w") as f:
                    json.dump(self.best_config, f, indent=4)
                self.logger.info(f"最佳配置已保存至 {best_config_file}")


def main():
    parser = argparse.ArgumentParser(description="NSCLC")
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/default.yaml",
        help="配置文件路径"
    )
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    logger = setup_logger(
        name="nsclc",
        level=config["logging"]["level"]
    )
    
    logger.info("=" * 80)
    logger.info("NSCLC")
    logger.info("=" * 80)
    
    trainer = Trainer(config)
    
    if config["experiment"]["run_baseline_comparison"]:
        trainer.run_baseline_comparison(
            config["encoders"],
            config["datasets"]
        )
    
    if config["experiment"]["run_ablation_study"] and trainer.best_config:
        encoder_path = config["encoders"][trainer.best_config["encoder"]]
        data_path = config["datasets"][trainer.best_config["language_pair"]]
        classifier_class = CLASSIFIER_REGISTRY[trainer.best_config["classifier"]]
        
        trainer.run_ablation_study(
            encoder_path, data_path, classifier_class
        )
    
    if config["experiment"]["run_noise_robustness"] and trainer.best_config:
        encoder_path = config["encoders"][trainer.best_config["encoder"]]
        data_path = config["datasets"][trainer.best_config["language_pair"]]
        classifier_class = CLASSIFIER_REGISTRY[trainer.best_config["classifier"]]
        
        trainer.run_noise_robustness_test(
            encoder_path, data_path, classifier_class
        )
    
    if config["experiment"]["run_temperature_analysis"] and trainer.best_config:
        encoder_path = config["encoders"][trainer.best_config["encoder"]]
        data_path = config["datasets"][trainer.best_config["language_pair"]]
        classifier_class = CLASSIFIER_REGISTRY[trainer.best_config["classifier"]]
        
        trainer.run_temperature_analysis(
            encoder_path, data_path, classifier_class
        )
    logger.info("所有实验已完成")


if __name__ == "__main__":
    main()
