import importlib
import logging
import os

from utils.data_classes import ModelArgs, DataArgs, PromptArgs

logger = logging.getLogger(__name__)

_REGISTRY = {
    'Qwen/Qwen2.5-VL-3B-Instruct': 'models.qwen_2_5_VL_3B_Instruct',
}

def _get_module(model_name: str):
    module_path = _REGISTRY.get(model_name)
    if module_path is None:
        raise ValueError(f"Model '{model_name}' not registered. Available: {list(_REGISTRY)}")
    return importlib.import_module(module_path)


def load_model(model_args: ModelArgs):
    return _get_module(model_args.model_name).load_model(model_args)

def create_batches(model_args: ModelArgs, data_args: DataArgs, prompt_args: PromptArgs):
    batched_messages, batched_ids = _get_module(model_args.model_name).create_batches(data_args=data_args, prompt_args=prompt_args)
    n_instances = sum(len(ids) for ids in batched_ids)
    logger.info(f"Batches criados: {len(batched_messages)} batches, {n_instances} instâncias")
    return batched_messages, batched_ids

def inference(model_args: ModelArgs, model, processor, batched_messages, batched_ids, run_dir: str):
    module = _get_module(model_args.model_name)
    raw_ans, _ = module.inference(model_args=model_args, model=model, processor=processor, batched_messages=batched_messages, batched_ids=batched_ids)
    module.save_raw_results(raw_ans, os.path.join(run_dir, "raw_predictions.csv"))
    return raw_ans
