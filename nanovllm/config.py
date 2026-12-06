import os
from dataclasses import dataclass
from transformers import AutoConfig


LM_HEAD_BACKENDS = ("bf16", "w8a16")


def normalize_lm_head_backend(backend: str) -> str:
    return "w8a16" if backend == "int8" else backend


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    lm_head_backend: str = "bf16"

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.lm_head_backend = normalize_lm_head_backend(self.lm_head_backend)
        if self.lm_head_backend not in LM_HEAD_BACKENDS:
            raise ValueError("lm_head_backend must be 'bf16' or 'w8a16'")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
