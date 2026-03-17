from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
import pandas as pd
import os
from transformers import TextStreamer

system_prompt = open("./system_prompt.md", "r").read()

CHECKPOINT_DIR = "/content/drive/MyDrive/qwen3_checkpoints/checkpoint-340/"
MAX_SEQ_LENGTH = 32768
MAX_NEW_TOKENS = 8192
OUTPUT_CSV = "/content/Qwen3-Document-Check/test_output.csv"


def load_model(checkpoint_dir: str):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=checkpoint_dir,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        load_in_8bit=False,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def run_inference(model, tokenizer, html: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": html},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            streamer = TextStreamer(tokenizer, skip_prompt=True),
        )
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


if __name__ == "__main__":
    model, tokenizer = load_model(CHECKPOINT_DIR)

    data_files = {"test": "/content/ver1/test.csv"}
    test_ds = load_dataset("csv", data_files=data_files)["test"]
    
    records = []
    for i, row in enumerate(test_ds):
        html = row["html"]
        expected = row.get("output", "")
        print(f"[{i+1}/{len(test_ds)}] Running inference...")
        prediction = run_inference(model, tokenizer, html)
        print(prediction)
        records.append({
            "index": i,
            "html": html,
            "expected_output": expected,
            "predicted_output": prediction,
        })
        

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(records)} predictions to {OUTPUT_CSV}")
    
    
    html = row["html"]
    expected = row.get("output", "")
    print(f"[{i+1}/{len(test_ds)}] Running inference...")
    prediction = run_inference(model, tokenizer, html)
    records.append({
        "index": i,
        "html": html,
        "expected_output": expected,
        "predicted_output": prediction,
    })