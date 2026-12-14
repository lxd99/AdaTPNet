import torch
import torch.nn as nn

from shared_models.modules import get_mlp


class AdaTPNetSelector(nn.Module):
    def __init__(self, hidden_dim, num_layer, not_set_embedding=False):
        super().__init__()
        self.not_set_embedding = not_set_embedding
        self.logit_feature_extractor = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU())
        self.selector = get_mlp(hidden_dim * 2, hidden_dim, num_layer)

    def compute_logits_offline(self, memory_logits, embedding_logits):
        logit_embeddings = self.logit_feature_extractor(memory_logits.sigmoid()[:, :, None])
        logit_set_embeddings = logit_embeddings.mean(dim=-2, keepdim=True).expand(
            *logit_embeddings.shape
        )
        if self.not_set_embedding:
            logit_set_embeddings = torch.zeros_like(logit_set_embeddings)

        selector_input = torch.cat([logit_embeddings, logit_set_embeddings], dim=2)
        memory_arm_logits = self.selector(selector_input).squeeze(dim=2)

        merged_logits = torch.where(memory_arm_logits >= 0, memory_logits, embedding_logits)
        return memory_arm_logits, memory_logits, embedding_logits, merged_logits

    def compute_logits_online(self, memory_logits):
        logit_embeddings = self.logit_feature_extractor(memory_logits.sigmoid()[:, :, None])
        logit_set_embeddings = logit_embeddings.mean(dim=-2, keepdim=True).expand(
            *logit_embeddings.shape
        )
        if self.not_set_embedding:
            logit_set_embeddings = torch.zeros_like(logit_set_embeddings)

        selector_input = torch.cat([logit_embeddings, logit_set_embeddings], dim=2)
        memory_arm_logits = self.selector(selector_input).squeeze(dim=2)
        mask = memory_arm_logits < 0
        return mask, memory_logits

    def parameter_state_update(self, epoch):
        return
