from tgb.utils.utils import set_random_seed, save_results
from tgb.linkproppred.evaluate import Evaluator
from modules.decoder import LinkPredictor
from modules.emb_module import GraphAttentionEmbedding, TimeEmbedding, IdentityEmbedding
from modules.msg_func import IdentityMessage, MLPMessage
from modules.msg_agg import LastAggregator, MeanAggregator
from modules.neighbor_loader import (
    LastNeighborLoader,
)
import torch.nn as nn
from modules.memory_module import TGNMemory
from modules.NCNDecoder.NCNPred import NCNPredictor
import torch
from torch_geometric.data import TemporalData
from copy import deepcopy


def get_msg_func(msg_func, message_dim, memory_dim, time_dim):
    if msg_func == "identity":
        return IdentityMessage(message_dim, memory_dim, time_dim)
    elif msg_func == "mlp":
        return MLPMessage(message_dim, memory_dim, time_dim)
    else:
        raise ValueError(
            'Invalid message function! Function must be "identity" or "mlp".'
        )


def get_agg_module(agg_func):
    if agg_func == "last":
        return LastAggregator()
    elif agg_func == "mean":
        return MeanAggregator()
    else:
        raise ValueError(
            'Invalid aggregator function! Function must be "last" or "mean".'
        )


def get_emb_module(emb_func, message_dim, memory_dim, embedding_dim, time_encoder):
    if emb_func == "GraphAttention":
        return GraphAttentionEmbedding(
            in_channels=memory_dim,
            out_channels=embedding_dim,
            msg_dim=message_dim,
            time_enc=time_encoder,
        )
    elif emb_func == "Time":
        return TimeEmbedding(
            in_channels=memory_dim,
            out_channels=embedding_dim,
            msg_dim=message_dim,
            time_enc=time_encoder,
        )
    elif emb_func == "Identity":
        return IdentityEmbedding(
            in_channels=memory_dim,
            out_channels=embedding_dim,
            msg_dim=message_dim,
            time_enc=time_encoder,
        )
    else:
        raise ValueError(
            'Invalid embedding function! Function must be "GraphAttentionEmbedding", "TimeEmbedding", or "IdentityEmbedding".'
        )


def geg_neighbor_loader(neighbor_loader_type, num_nodes, num_neighbors, device):
    # neighhorhood sampler
    if neighbor_loader_type == "l":
        neighbor_loader = LastNeighborLoader(
            num_nodes, size=num_neighbors, device=device
        )
    else:
        raise ValueError('Invalid neighbor sampler! Sampler must be "l", "r", or "fr".')
    return neighbor_loader


class TNCN(nn.Module):
    def __init__(
        self,
        data: TemporalData,
        memory_dim,
        time_dim,
        embedding_dim,
        hidden_channels,
        neighbor_sampler_type,
        num_neighbors,
        message_function_type,
        aggregator_function_type,
        embedding_function_type,
        ncn_mode,
        hop_num,
        t_enc_grad,
        cn_time_decay,
        device,
    ):
        super().__init__()
        self.data = data
        self.num_nodes = data.num_nodes
        self.edge_feature_dim = data.msg.size(-1)
        self.memory_dim = memory_dim
        self.embedding_dim = embedding_dim
        self.time_dim = time_dim
        self.ncn_mode = ncn_mode
        self.hop_num = hop_num
        self.cn_time_decay = cn_time_decay
        self.device = device
        message_module = get_msg_func(
            msg_func=message_function_type,
            message_dim=self.edge_feature_dim,
            memory_dim=memory_dim,
            time_dim=time_dim,
        )
        aggregator_module = get_agg_module(agg_func=aggregator_function_type)
        self.memory = TGNMemory(
            self.num_nodes,
            self.edge_feature_dim,
            memory_dim,
            time_dim,
            message_module=message_module,
            aggregator_module=aggregator_module,
            t_enc_grad=t_enc_grad,
        )
        self.embedding_module = get_emb_module(
            emb_func=embedding_function_type,
            message_dim=self.edge_feature_dim,
            memory_dim=memory_dim,
            embedding_dim=embedding_dim,
            time_encoder=self.memory.time_enc,
        )
        self.neighbor_loader = geg_neighbor_loader(
            neighbor_sampler_type, self.num_nodes, num_neighbors, device
        )
        self.link_predictor = NCNPredictor(
            in_channels=embedding_dim,
            hidden_channels=hidden_channels,
            out_channels=1,
            NCN_mode=ncn_mode,
        )
        self.register_buffer("assoc", torch.empty(self.num_nodes, dtype=torch.long))

    def find_neighbor(self, n_id, k=1):
        for i in range(k - 1):
            n_id, _, _ = self.neighbor_loader(n_id)
        neighbor_info = self.neighbor_loader(n_id)
        return neighbor_info

    def forward(
        self,
        src_node_ids: torch.Tensor,
        dst_node_ids: torch.Tensor,
        node_interact_times: torch.Tensor,
    ):
        n_id = torch.cat([src_node_ids, dst_node_ids]).unique()
        # n_id, edge_index, e_id = neighbor_loader(n_id)
        n_id, edge_index, e_id = self.find_neighbor(n_id, self.hop_num)
        self.assoc[n_id] = torch.arange(n_id.size(0), device=self.device)
        z, last_update = self.memory(n_id)
        z = self.embedding_module(
            z,
            last_update,
            edge_index,
            self.data.t[e_id].to(self.device),
            self.data.msg[e_id].to(self.device),
        )

        time_info = (last_update, node_interact_times)
        y_pred = self.link_predictor(
            z,
            edge_index,
            torch.stack([self.assoc[src_node_ids], self.assoc[dst_node_ids]]),
            self.ncn_mode,
            cn_time_decay=self.cn_time_decay,
            time_info=time_info,
        )
        # the link logits
        return y_pred

    def get_edge_memory_representations(
        self, src_node_ids: torch.Tensor, dst_node_ids: torch.Tensor
    ):
        n_id = torch.cat([src_node_ids, dst_node_ids]).unique()
        self.assoc[n_id] = torch.arange(n_id.size(0), device=self.device)
        z, last_update = self.memory(n_id)
        src_memories = z[self.assoc[src_node_ids]]
        dst_memories = z[self.assoc[dst_node_ids]]
        return torch.cat([src_memories, dst_memories], dim=1)
    
    def reset_state(self):
        self.memory.reset_state()
        self.neighbor_loader.reset_state()

    def update_state(
        self,
        src_node_ids: torch.Tensor,
        dst_node_ids: torch.Tensor,
        node_interact_times: torch.Tensor,
        edge_features: torch.Tensor,
    ):
        self.memory.update_state(
            src=src_node_ids,
            dst=dst_node_ids,
            t=node_interact_times,
            raw_msg=edge_features,
        )
        self.memory.detach()
        self.neighbor_loader.insert(src=src_node_ids, dst=dst_node_ids)

    def state_dict(self, *args, **kwargs):
        # get the original state dict
        state = super().state_dict(*args, **kwargs)
        # add self-defined class
        state["neighbor_loader"] = self.neighbor_loader.__dict__
        state["message_src"] = self.memory.msg_s_store
        state["message_dst"] = self.memory.msg_d_store
        return state

    def load_state_dict(self, state_dict, strict=True):
        self.neighbor_loader.__dict__.update(state_dict.pop("neighbor_loader"))
        self.memory.msg_s_store = state_dict.pop("message_src")
        self.memory.msg_d_store = state_dict.pop("message_dst")
        # call the original load_state_dict
        return super().load_state_dict(state_dict, strict)

    def backup_state(self):
        return (self.memory.backup_memory(), self.neighbor_loader.backup_state())

    def restore_state(self, state):
        self.memory.restore_memory(state[0])
        self.neighbor_loader.restore_state(state[1])
    
    def mask_forward(
        self,
        src_node_ids: torch.Tensor,
        dst_node_ids: torch.Tensor,
        node_interact_times: torch.Tensor,
        mask_ratio:float
    ):
        memory_mask = torch.rand(len(src_node_ids)) < mask_ratio
        edge_logits = torch.zeros((len(src_node_ids), 1), device=self.device)

        # get memory logits
        if torch.sum(memory_mask) > 0:
            edge_memories = self.get_edge_memory_representations(
                src_node_ids=src_node_ids[memory_mask],
                dst_node_ids=dst_node_ids[memory_mask]
            )
            edge_logits[memory_mask] = self.memory_link_predictor(edge_memories)

        # get embedding logits
        if torch.sum(~memory_mask) > 0:
            edge_logits[~memory_mask] = self.forward(
                src_node_ids=src_node_ids[~memory_mask],
                dst_node_ids=dst_node_ids[~memory_mask],
                node_interact_times=node_interact_times[~memory_mask],
            )
        return edge_logits
        
