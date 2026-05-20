"""Offline Qwen2.5-VL caption worker.

Run this worker with a Python environment that can import the required Qwen VL classes.
It loads the model once, reads an input CSV manifest, and writes an output CSV with captions.
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype="auto",
        low_cpu_mem_usage=True,
    ).eval()
    model = model.to(device)

    df = pd.read_csv(args.input_csv)
    records = []
    for row in df.itertuples(index=False):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": row.image_path},
                    {"type": "text", "text": args.prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[row.image_path], return_tensors="pt")
        for key, value in list(inputs.items()):
            if isinstance(value, torch.Tensor):
                inputs[key] = value.to(device)
        output = model.generate(**inputs, max_new_tokens=40)
        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], output)]
        generated_caption = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()
        record = row._asdict()
        record["generated_caption"] = generated_caption
        records.append(record)

    pd.DataFrame(records).to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
