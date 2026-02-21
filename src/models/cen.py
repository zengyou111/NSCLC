import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List


class MultiHeadCrossLayerAttention(nn.Module):
    
    def __init__(
        self,
        input_dim: int,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.head_dim = input_dim // num_heads
        
        self.layer_projections = nn.ModuleList([
            nn.ModuleDict({
                "query": nn.Linear(input_dim, input_dim),
                "key": nn.Linear(input_dim, input_dim),
                "value": nn.Linear(input_dim, input_dim),
            }) for _ in range(num_layers)
        ])
        
        self.cross_layer_fusion = nn.Sequential(
            nn.Linear(input_dim * num_layers, input_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim * 2, input_dim)
        )
        
        self.adaptive_weights = nn.Sequential(
            nn.Linear(input_dim, num_layers),
            nn.Softmax(dim=-1)
        )
        
        self.layer_norm = nn.LayerNorm(input_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        layer_outputs = []
        
        for layer_idx, projections in enumerate(self.layer_projections):
            Q = projections["query"](x).view(batch_size, self.num_heads, self.head_dim)
            K = projections["key"](x).view(batch_size, self.num_heads, self.head_dim)
            V = projections["value"](x).view(batch_size, self.num_heads, self.head_dim)
            
            attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
            attention_weights = torch.softmax(attention_scores, dim=-1)
            
            attention_output = torch.matmul(attention_weights, V)
            attention_output = attention_output.view(batch_size, -1)
            
            layer_outputs.append(attention_output)
        
        concatenated_features = torch.cat(layer_outputs, dim=-1)
        fused_features = self.cross_layer_fusion(concatenated_features)
        
        layer_weights = self.adaptive_weights(x)
        weighted_sum = sum(
            w.unsqueeze(-1) * output 
            for w, output in zip(layer_weights.unbind(-1), layer_outputs)
        )
        
        final_output = fused_features + weighted_sum
        output = self.layer_norm(x + final_output)
        
        return output


class AdaptiveNoiseSuppression(nn.Module):
    
    def __init__(self, input_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        
        self.noise_detector = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.GELU(),
            nn.Linear(input_dim // 4, input_dim),
            nn.Sigmoid()
        )
        
        self.signal_enhancer = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.LayerNorm(input_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim * 2, input_dim),
            nn.LayerNorm(input_dim)
        )
        
        self.adaptive_gate = nn.Sequential(
            nn.Linear(input_dim * 3, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        noise_confidence = self.noise_detector(x)
        enhanced_signal = self.signal_enhancer(x)
        clean_weight = 1.0 - noise_confidence
        gate_input = torch.cat([x, enhanced_signal, clean_weight], dim=-1)
        gate_weights = self.adaptive_gate(gate_input)
        output = x * clean_weight * gate_weights + enhanced_signal * (1 - gate_weights)
        return output, noise_confidence


class SemanticAwareEncoder(nn.Module):
    
    def __init__(self, input_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        
        self.semantic_extractor = nn.Sequential(
            nn.Linear(input_dim, input_dim * 3),
            nn.LayerNorm(input_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim * 3, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, input_dim),
            nn.LayerNorm(input_dim)
        )
        
        self.importance_network = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.GELU(),
            nn.Linear(input_dim // 4, input_dim),
            nn.Softmax(dim=-1)
        )
        
        self.context_modeler = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        semantic_features = self.semantic_extractor(x)
        importance_weights = self.importance_network(semantic_features)
        weighted_semantics = semantic_features * importance_weights
        context_input = torch.cat([semantic_features, weighted_semantics], dim=-1)
        contextualized_features = self.context_modeler(context_input)
        return contextualized_features, importance_weights


class FeatureTransformationEnhancement(nn.Module):
    
    def __init__(self, input_dim: int, enhancement_factor: float = 0.5):
        super().__init__()
        self.input_dim = input_dim
        self.enhancement_factor = enhancement_factor
        
        self.feature_projector = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.LayerNorm(input_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim * 2, input_dim),
            nn.LayerNorm(input_dim)
        )
        
        self.contrast_enhancer = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, input_dim),
            nn.Tanh()
        )
        
        self.dynamic_weights = nn.Sequential(
            nn.Linear(input_dim, input_dim // 4),
            nn.GELU(),
            nn.Linear(input_dim // 4, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected_features = self.feature_projector(x)
        contrast_features = self.contrast_enhancer(projected_features)
        dynamic_weights = self.dynamic_weights(projected_features)
        enhanced_features = (
            projected_features + 
            contrast_features * dynamic_weights * self.enhancement_factor
        )
        return enhanced_features


class DynamicFeatureFusion(nn.Module):
    
    def __init__(self, input_dim: int, num_features: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.num_features = num_features
        
        self.weight_network = nn.Sequential(
            nn.Linear(input_dim * num_features, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Linear(input_dim, num_features),
            nn.Softmax(dim=-1)
        )
        
        self.fusion_network = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.LayerNorm(input_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim * 2, input_dim),
            nn.LayerNorm(input_dim)
        )
    
    def forward(self, feature_list: List[torch.Tensor]) -> torch.Tensor:
        concatenated_features = torch.cat(feature_list, dim=-1)
        fusion_weights = self.weight_network(concatenated_features)
        weighted_sum = sum(
            w.unsqueeze(-1) * feat 
            for w, feat in zip(fusion_weights.unbind(-1), feature_list)
        )
        fused_features = self.fusion_network(weighted_sum)
        return fused_features


class CodeEnhanceNet(nn.Module):
    
    def __init__(
        self,
        input_dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
        residual_weight: float = 0.2,
        enhancement_factor: float = 0.5
    ):
        super().__init__()
        self.input_dim = input_dim
        self.residual_weight = residual_weight
        
        self.attention_module = MultiHeadCrossLayerAttention(
            input_dim, num_heads, num_layers, dropout
        )
        self.noise_suppressor = AdaptiveNoiseSuppression(input_dim, dropout)
        self.semantic_encoder = SemanticAwareEncoder(input_dim, dropout)
        self.feature_enhancer = FeatureTransformationEnhancement(
            input_dim, enhancement_factor
        )
        self.feature_fusion = DynamicFeatureFusion(input_dim, num_features=4)
        
        self.output_projector = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim)
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        previous_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, None]:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        residual = x
        attention_features = self.attention_module(x)
        denoised_features, noise_confidence = self.noise_suppressor(attention_features)
        semantic_features, importance_weights = self.semantic_encoder(denoised_features)
        enhanced_features = self.feature_enhancer(semantic_features)
        
        feature_list = [
            attention_features, 
            denoised_features, 
            semantic_features, 
            enhanced_features
        ]
        fused_features = self.feature_fusion(feature_list)
        output = self.output_projector(fused_features + residual * self.residual_weight)
        
        return output, None


class SimCLRWithCEN(nn.Module):
    
    def __init__(self, layer_class, input_dim: int = 768, **kwargs):
        super().__init__()
        self.layer = layer_class(input_dim, **kwargs)
    
    def forward(
        self, 
        x: torch.Tensor, 
        previous_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, None]:
        return self.layer(x, previous_state)
