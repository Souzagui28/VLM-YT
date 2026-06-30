from dataclasses import dataclass, field
from typing import Optional
import torch 

@dataclass
class Experiment:
    name: str
    description: str = ""
    tags: list = field(default_factory=list)

@dataclass
class DataArgs:
    data_path: str
    num_batch: int
    max_n: Optional[int]
    modality: str  # 'text', 'image', or 'text+image'

@dataclass
class MetricArgs:
    use_confusion_matrix: bool
    use_wilson_score: bool
    y_true_path: str

@dataclass
class PromptArgs:
    PROMPT_TEMPLATE: str
    SYSTEM_ROLE_PROMPT_TEMPLATE: str

DTYPE_MAP = {
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "torch.float32": torch.float32,
    "auto": "auto",

}

@dataclass
class ModelArgs:
    model_name: str
    temperature: float
    attn_implementation: str
    device_map: str
    paddin_side: str
    max_new_tokens: int
    torch_dtype: str = "auto"
    seed: int = 42
    
    def __post_init__(self):
        self.torch_dtype = DTYPE_MAP.get(self.torch_dtype, "auto")

@dataclass
class PipelineConfig:
    experiment: Experiment
    data_args: DataArgs
    metrics_args: MetricArgs
    prompt_args: PromptArgs
    model_args: ModelArgs

@dataclass
class SearchArgs:
    query: str
    max_results: int
    publishedBefore: str
    publishedAfter: str

@dataclass
class SearchConfig:
    folder_name: str
    search_args: SearchArgs