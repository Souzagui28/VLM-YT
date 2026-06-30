import json
import logging
import os
import shutil
import time
import yaml
from datetime import datetime

from tqdm.contrib.logging import logging_redirect_tqdm

from utils.data_classes import Experiment, DataArgs, MetricArgs, PromptArgs, ModelArgs, PipelineConfig

logger = logging.getLogger(__name__)


def _setup_logging(run_dir: str):
    fmt = logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)
    fh = logging.FileHandler(os.path.join(run_dir, "experiment.log"))
    fh.setFormatter(fmt)
    root.addHandler(fh)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_config(path: str) -> PipelineConfig:
    raw = load_config(path)
    return PipelineConfig(
        experiment=Experiment(**raw["EXPERIMENT"]),
        data_args=DataArgs(**raw["DATA_ARGS"]),
        metrics_args=MetricArgs(**raw["METRICS_ARGS"]),
        prompt_args=PromptArgs(**raw["PROMPT_ARGS"]),
        model_args=ModelArgs(**raw["MODEL_ARGS"]),
    )


def run_experiment(config_path: str):
    cfg = parse_config(config_path)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join("results", cfg.experiment.name, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    _setup_logging(run_dir)
    shutil.copy(config_path, os.path.join(run_dir, "config.yaml"))

    from transformers import set_seed
    set_seed(cfg.model_args.seed)

    start = time.time()
    logger.info(f"Experimento: {cfg.experiment.name} → {run_dir} (seed={cfg.model_args.seed})")

    from src.inference import create_batches
    logger.info(f"Criando batches (modality={cfg.data_args.modality})...")
    batched_messages, batched_ids = create_batches(model_args=cfg.model_args, data_args=cfg.data_args, prompt_args=cfg.prompt_args)

    from src.inference import load_model
    logger.info(f"Carregando modelo {cfg.model_args.model_name}...")
    model, processor = load_model(model_args=cfg.model_args)

    from src.inference import inference
    with logging_redirect_tqdm():
        raw_ans = inference(model_args=cfg.model_args, model=model, processor=processor, batched_messages=batched_messages, batched_ids=batched_ids, run_dir=run_dir)

    logger.info("Parseando predições...")
    from src.metrics import transform_prediction
    transform_prediction(raw_ans, run_dir)

    from src.metrics import calculate_metrics
    calculate_metrics(cfg.model_args, cfg.metrics_args, cfg.data_args, run_dir)

    elapsed = time.time() - start
    metrics_path = os.path.join(run_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            m = json.load(f)
        m["total_runtime_seconds"] = round(elapsed, 1)
        with open(metrics_path, "w") as f:
            json.dump(m, f, indent=2)

    logger.info(f"Experimento concluído em {elapsed:.1f}s → {run_dir}")


import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    run_experiment(args.config)
