import torch
import torch.nn as nn
from typing import Tuple, Optional

from src.models.cen import (
    MultiHeadCrossLayerAttention,
    AdaptiveNoiseSuppression,
    SemanticAwareEncoder,
    FeatureTransformationEnhancement,
    DynamicFeatureFusion
)


class CEN_NoAttention(nn.Module):
    
    def __init__(self, input_dim: int = 768, **kwargs):
        super().__init__()
        self.noise_suppressor = AdaptiveNoiseSuppression(input_dim)
        self.semantic_encoder = SemanticAwareEncoder(input_dim)
        self.feature_enhancer = FeatureTransformationEnhancement(input_dim)
        self.feature_fusion = DynamicFeatureFusion(input_dim, num_features=3)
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
        
        denoised_features, _ = self.noise_suppressor(x)
        semantic_features, _ = self.semantic_encoder(denoised_features)
        enhanced_features = self.feature_enhancer(semantic_features)
        
        feature_list = [denoised_features, semantic_features, enhanced_features]
        fused_features = self.feature_fusion(feature_list)
        output = self.output_projector(fused_features + residual * 0.1)
        
        return output, None


class CEN_NoNoiseSuppression(nn.Module):
    
    def __init__(self, input_dim: int = 768, **kwargs):
        super().__init__()
        self.attention_module = MultiHeadCrossLayerAttention(input_dim)
        self.semantic_encoder = SemanticAwareEncoder(input_dim)
        self.feature_enhancer = FeatureTransformationEnhancement(input_dim)
        self.feature_fusion = DynamicFeatureFusion(input_dim, num_features=3)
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
        semantic_features, _ = self.semantic_encoder(attention_features)
        enhanced_features = self.feature_enhancer(semantic_features)
        
        feature_list = [attention_features, semantic_features, enhanced_features]
        fused_features = self.feature_fusion(feature_list)
        output = self.output_projector(fused_features + residual * 0.05)
        
        return output, None


class CEN_NoSemanticEncoding(nn.Module):
    
    def __init__(self, input_dim: int = 768, **kwargs):
        super().__init__()
        self.attention_module = MultiHeadCrossLayerAttention(input_dim)
        self.noise_suppressor = AdaptiveNoiseSuppression(input_dim)
        self.feature_enhancer = FeatureTransformationEnhancement(input_dim)
        self.feature_fusion = DynamicFeatureFusion(input_dim, num_features=3)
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
        denoised_features, _ = self.noise_suppressor(attention_features)
        enhanced_features = self.feature_enhancer(denoised_features)
        
        feature_list = [attention_features, denoised_features, enhanced_features]
        fused_features = self.feature_fusion(feature_list)
        output = self.output_projector(fused_features + residual * 0.05)
        
        return output, None


class CEN_NoFeatureEnhancement(nn.Module):
    
    def __init__(self, input_dim: int = 768, **kwargs):
        super().__init__()
        self.attention_module = MultiHeadCrossLayerAttention(input_dim)
        self.noise_suppressor = AdaptiveNoiseSuppression(input_dim)
        self.semantic_encoder = SemanticAwareEncoder(input_dim)
        self.feature_fusion = DynamicFeatureFusion(input_dim, num_features=3)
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
        denoised_features, _ = self.noise_suppressor(attention_features)
        semantic_features, _ = self.semantic_encoder(denoised_features)
        
        feature_list = [attention_features, denoised_features, semantic_features]
        fused_features = self.feature_fusion(feature_list)
        output = self.output_projector(fused_features + residual * 0.05)
        
        return output, None


class CEN_NoFeatureFusion(nn.Module):
    
    def __init__(self, input_dim: int = 768, **kwargs):
        super().__init__()
        self.attention_module = MultiHeadCrossLayerAttention(input_dim)
        self.noise_suppressor = AdaptiveNoiseSuppression(input_dim)
        self.semantic_encoder = SemanticAwareEncoder(input_dim)
        self.feature_enhancer = FeatureTransformationEnhancement(input_dim)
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
        denoised_features, _ = self.noise_suppressor(attention_features)
        semantic_features, _ = self.semantic_encoder(denoised_features)
        enhanced_features = self.feature_enhancer(semantic_features)
        
        simple_fusion = (
            attention_features + 
            denoised_features + 
            semantic_features + 
            enhanced_features
        )
        output = self.output_projector(simple_fusion + residual * 0.03)
        
        return output, None


class SimpleBaseline(nn.Module):
    
    def __init__(self, input_dim: int = 768, **kwargs):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim, input_dim)
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        previous_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, None]:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        output = self.network(x)
        return output, None


ABLATION_VARIANTS = {
    "Full CEN": None,
    "w/o MA": CEN_NoAttention,
    "w/o NS": CEN_NoNoiseSuppression,
    "w/o SE": CEN_NoSemanticEncoding,
    "w/o TE": CEN_NoFeatureEnhancement,
    "w/o Fusion": CEN_NoFeatureFusion,
    "Baseline": SimpleBaseline
}
