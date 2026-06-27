from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models


def _make_model_with_weights(builder, weights_enum_name: str, pretrained: bool):
    try:
        weights_enum = getattr(models, weights_enum_name)
        weights = weights_enum.DEFAULT if pretrained else None
        return builder(weights=weights)
    except Exception:
        return builder(pretrained=pretrained)


def build_backbone(name: str, pretrained: bool = True):
    name = name.lower()

    if name == "resnet50":
        model = _make_model_with_weights(models.resnet50, "ResNet50_Weights", pretrained)
        feature_dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, feature_dim

    if name == "resnet18":
        model = _make_model_with_weights(models.resnet18, "ResNet18_Weights", pretrained)
        feature_dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, feature_dim

    if name == "mobilenet_v3_small":
        model = _make_model_with_weights(
            models.mobilenet_v3_small, "MobileNet_V3_Small_Weights", pretrained
        )
        # MobileNetV3 classifier is Sequential(Linear(576,1024), Hardswish, Dropout, Linear(1024,C))
        # The actual feature dim before classifier is 576 (first Linear's input)
        feature_dim = model.classifier[0].in_features
        model.classifier = nn.Identity()
        return model, feature_dim

    if name == "efficientnet_b0":
        model = _make_model_with_weights(models.efficientnet_b0, "EfficientNet_B0_Weights", pretrained)
        feature_dim = model.classifier[-1].in_features
        model.classifier = nn.Identity()
        return model, feature_dim

    if name == "swin_t":
        model = _make_model_with_weights(models.swin_t, "Swin_T_Weights", pretrained)
        feature_dim = model.head.in_features
        model.head = nn.Identity()
        return model, feature_dim

    raise ValueError(f"Unsupported backbone: {name}")


class BaselineClassifier(nn.Module):
    def __init__(self, num_classes: int, backbone: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.backbone, feature_dim = build_backbone(backbone, pretrained=pretrained)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, images):
        features = self.backbone(images)
        logits = self.head(features)
        return {"logits": logits}


class KGARNet(nn.Module):
    """Knowledge-Guided Attribute Reasoning Network.

    The model keeps the task as image-level classification. A lightweight disease
    knowledge table is encoded as class prototypes, then fused with visual features.
    """

    def __init__(
        self,
        num_classes: int,
        knowledge_attr: torch.Tensor,
        backbone: str = "resnet50",
        embedding_dim: int = 512,
        pretrained: bool = True,
    ):
        super().__init__()
        if knowledge_attr.dim() != 2:
            raise ValueError("knowledge_attr must have shape [num_classes, num_attributes].")
        if knowledge_attr.size(0) != num_classes:
            raise ValueError("knowledge_attr rows must match num_classes.")

        self.backbone, feature_dim = build_backbone(backbone, pretrained=pretrained)
        self.register_buffer("knowledge_attr", knowledge_attr.float())

        attr_dim = int(knowledge_attr.size(1))
        self.visual_proj = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.attr_encoder = nn.Sequential(
            nn.Linear(attr_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.attr_head = nn.Linear(embedding_dim, attr_dim)
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.head = nn.Linear(embedding_dim, num_classes)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))

    def encode_prototypes(self):
        prototypes = self.attr_encoder(self.knowledge_attr)
        return F.normalize(prototypes, dim=-1)

    def forward(self, images):
        visual = self.visual_proj(self.backbone(images))
        visual = F.normalize(visual, dim=-1)
        prototypes = self.encode_prototypes()

        similarity = visual @ prototypes.t()
        weights = torch.softmax(similarity, dim=-1)
        context = weights @ prototypes
        fused = torch.cat([visual, context, visual * context, torch.abs(visual - context)], dim=-1)
        fused = self.fusion(fused)

        logits = self.head(fused)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = logits + scale * similarity
        attr_logits = self.attr_head(visual)
        return {"logits": logits, "attr_logits": attr_logits, "prototypes": prototypes}
