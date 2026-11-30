import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.layers.int8_lm_head import int8_lm_head, pack_lm_head
from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim)) 
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size) ## slice up
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx) ## mask token id not used by this GPU
            x = mask * (x - self.vocab_start_idx) ## offset + mask
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y ## unsequeeze: (num_tokens) -> (num_tokens, 1) 
            dist.all_reduce(y) ## add all results in GPUs
        return y


class ParallelLMHead(VocabParallelEmbedding):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)
        self.register_buffer("int8_weight", None, persistent=False)
        self.register_buffer("int8_scale", None, persistent=False)

    def enable_int8(self):
        if self.tp_size == 1 and self.weight.dtype == torch.bfloat16:
            self.int8_weight, self.int8_scale = pack_lm_head(self.weight)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1 ## last indice of every seq
            x = x[last_indices].contiguous() ## memory contiguous
        elif (
            self.int8_weight is not None
            and x.shape == (1, self.int8_weight.size(1))
            and x.is_cuda
            and x.device == self.int8_weight.device
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        ):
            return int8_lm_head(x, self.int8_weight, self.int8_scale)
        logits = F.linear(x, self.weight ) ## (token num, num_embeddings)
        if self.tp_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0) ## ordered by rank
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
