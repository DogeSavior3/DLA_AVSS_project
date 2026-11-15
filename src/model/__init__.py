from transformers import AutoConfig, AutoModel

from src.model.baseline_model import BaselineConfig, BaselineModel
from src.model.swift_net import SwiftNet, SwiftNetConfig


def register_models():
    # Register all models and their configs
    AutoConfig.register(BaselineConfig.model_type, BaselineConfig)
    AutoModel.register(BaselineConfig, BaselineModel)
    AutoConfig.register(SwiftNetConfig.model_type, SwiftNetConfig)
    AutoModel.register(SwiftNetConfig, SwiftNet)
