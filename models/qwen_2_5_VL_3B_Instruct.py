import logging
import time

import pandas as pd
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

from utils.data_classes import DataArgs, PromptArgs, ModelArgs

logger = logging.getLogger(__name__)


def prepare_message(modality, prompt_args: PromptArgs, channel_name=None, title=None, video_description=None, thumbnail=None):
    system = prompt_args.SYSTEM_ROLE_PROMPT_TEMPLATE

    if modality == 'text':
        prompt = prompt_args.PROMPT_TEMPLATE.format(
            channel_name=channel_name, title=title, video_description=video_description
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]

    if modality == 'image':
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image", "image": thumbnail}, {"type": "text", "text": prompt_args.PROMPT_TEMPLATE}]},
        ]

    # text+image
    prompt = prompt_args.PROMPT_TEMPLATE.format(
        channel_name=channel_name, title=title, video_description=video_description
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "image", "image": thumbnail}, {"type": "text", "text": prompt}]},
    ]

def prepare_batch(dataset_path, num_batch, modality, prompt_args: PromptArgs, limit=None):
    df = pd.read_csv(dataset_path, sep=',')
    if limit:
        df = df.head(limit)

    all_messages, all_ids = [], []

    if modality == 'text':
        for row in df[['video_id', 'channel', 'title', 'video_description']].to_numpy().tolist():
            video_id, channel, title, desc = row
            all_messages.append(prepare_message('text', prompt_args, channel_name=channel, title=title, video_description=desc))
            all_ids.append(video_id)

    elif modality == 'image':
        for row in df[['video_id', 'thumbnail_path']].to_numpy().tolist():
            video_id, thumbnail = row
            all_messages.append(prepare_message('image', prompt_args, thumbnail=thumbnail))
            all_ids.append(video_id)

    else:  # text+image
        for row in df[['video_id', 'channel', 'title', 'video_description', 'thumbnail_path']].to_numpy().tolist():
            video_id, channel, title, desc, thumbnail = row
            all_messages.append(prepare_message('text+image', prompt_args, channel_name=channel, title=title, video_description=desc, thumbnail=thumbnail))
            all_ids.append(video_id)

    batched_messages = [all_messages[i:i+num_batch] for i in range(0, len(all_messages), num_batch)]
    batched_ids = [all_ids[i:i+num_batch] for i in range(0, len(all_ids), num_batch)]
    return batched_messages, batched_ids

def create_batches(data_args: DataArgs, prompt_args: PromptArgs):
    return prepare_batch(
        dataset_path=data_args.data_path,
        num_batch=data_args.num_batch,
        modality=data_args.modality,
        prompt_args=prompt_args,
        limit=data_args.max_n,
    )

def load_model(model_args: ModelArgs):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        torch_dtype=model_args.torch_dtype,
        attn_implementation=model_args.attn_implementation,
        device_map=model_args.device_map,
    )
    processor = AutoProcessor.from_pretrained(model_args.model_name, padding_side=model_args.paddin_side)
    return model, processor

def inference(model_args: ModelArgs, model, processor, batched_messages, batched_ids):
    answers = []
    n_instances = sum(len(ids) for ids in batched_ids)
    logger.info(f"Iniciando inferência: {len(batched_messages)} batches, {n_instances} vídeos")
    start = time.time()

    with tqdm(total=n_instances, unit="vídeo", desc="Inferência") as pbar:
        for messages, ids in zip(batched_messages, batched_ids):
            texts = [
                processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                for msg in messages
            ]
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")

            if model_args.temperature == 0:
                generated_ids = model.generate(**inputs, max_new_tokens=model_args.max_new_tokens, do_sample=False)
            else:
                generated_ids = model.generate(**inputs, max_new_tokens=model_args.max_new_tokens, do_sample=True, temperature=model_args.temperature)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_texts = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            for video_id, prediction in zip(ids, output_texts):
                answers.append((video_id, prediction))
            pbar.update(len(ids))

    elapsed = time.time() - start
    logger.info(f"Inferência concluída em {elapsed:.1f}s")
    return answers, elapsed

def save_raw_results(answers, results_path):
    df = pd.DataFrame(answers, columns=["video_id", "y_pred"])
    df.to_csv(results_path, index=False, encoding="utf-8")
