import torch.nn as nn
import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, vmap, grad
import math
from shared_models.modules import get_mlp




class RuleSelector(nn.Module):
    def __init__(self, edge_feature_dim: int,  threshold: float,load_memory_path:str,device:str):
        super().__init__()
        self.device = device
        self.threshold = threshold
        load_ckpt = torch.load(load_memory_path, map_location=device)
        memory_args, memory_param = load_ckpt["args"], load_ckpt["model"]
        self.memory_predictor = get_mlp(input_dim=edge_feature_dim,
                                        hidden_dim=memory_args['hidden_dim'],
                                        num_layers=memory_args["num_layers"])
        self.memory_predictor.load_state_dict(memory_param)
        for param in self.memory_predictor.parameters():
            param.requires_grad = False
        

    def compute_logits_offline(self, edge_features, edge_logits):
        #[B,L]
        memory_logits = self.memory_predictor(edge_features).squeeze(dim=-1)
        embedding_logits = edge_logits
        mask = (memory_logits >= -1*self.threshold)
        logits = memory_logits
        if torch.sum(mask) > 0:
            logits[mask] = embedding_logits[mask]
        return mask,logits
