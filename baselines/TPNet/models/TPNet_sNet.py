import numpy as np
import torch.nn as nn
from models.TPNet import TPNet
from shared_models.supvd_sNet import supvd_sNet
import torch


class TPNet_sNet(nn.Module):
    def __init__(self, link_predictor:TPNet, sNet:supvd_sNet):
        super().__init__()
        self.link_predictor = link_predictor
        self.sNet = sNet
    
    def forward(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
    ):
        # [B,L,dim]
       edge_features = self.link_predictor.random_projections.get_pair_wise_feature(
           src_node_ids=src_node_ids.reshape(-1),
           dst_node_ids=dst_node_ids.reshape(-1)
       ).reshape(*src_node_ids.shape,-1)
       # [B,L], [B,L]
       need_embedding_mask, memory_logts = self.sNet.compute_logits_online(
           edge_features=edge_features
       )
       if torch.sum(need_embedding_mask) > 0:
            memory_logts[need_embedding_mask] = self.link_predictor(
                src_node_ids=src_node_ids[need_embedding_mask.cpu().numpy()].reshape(-1),
                dst_node_ids=dst_node_ids[need_embedding_mask.cpu().numpy()].reshape(-1),
                node_interact_times=node_interact_times[need_embedding_mask.cpu().numpy()].reshape(-1)
            )
       return memory_logts
       