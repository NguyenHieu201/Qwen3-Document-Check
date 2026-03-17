from unsloth import FastLanguageModel
import torch
from datasets import load_dataset, Dataset
from unsloth.chat_templates import standardize_sharegpt
from trl import SFTTrainer, SFTConfig
import pandas as pd

from data_processing import generate_conversation


def get_dataset():
    data_files = {
        "train": "/content/ver1/train.csv",
        "test": "/content/ver1/test.csv"
    }
    dataset = load_dataset("csv", data_files=data_files)
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    
    train_ds = train_ds.map(generate_conversation, batched=True)
    test_ds = test_ds.map(generate_conversation, batched=True)
    return train_ds, test_ds

if __name__ == "__main__":
    fourbit_models = [
        "unsloth/Qwen3-1.7B-unsloth-bnb-4bit", # Qwen 14B 2x faster
        "unsloth/Qwen3-4B-unsloth-bnb-4bit",
        "unsloth/Qwen3-8B-unsloth-bnb-4bit",
        "unsloth/Qwen3-14B-unsloth-bnb-4bit",
        "unsloth/Qwen3-32B-unsloth-bnb-4bit",

        # 4bit dynamic quants for superior accuracy and low memory use
        "unsloth/gemma-3-12b-it-unsloth-bnb-4bit",
        "unsloth/Phi-4",
        "unsloth/Llama-3.1-8B",
        "unsloth/Llama-3.2-3B",
        "unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit" # [NEW] We support TTS models!
    ] # More models at https://huggingface.co/unsloth

    max_seq_length = 32768
    lora_rank = 32
    batch_size = 2
    grad_steps = 4
    num_epochs = 20
    
    

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "unsloth/Qwen3-4B-Instruct-2507",
        max_seq_length = max_seq_length,   # Context length - can be longer, but uses more memory
        load_in_4bit = True,     # 4bit uses much less memory
        load_in_8bit = False,    # A bit more accurate, uses 2x memory
        full_finetuning = False, # We have full finetuning now!
        # token = "YOUR_HF_TOKEN",      # HF Token for gated models
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r = lora_rank,           # Choose any number > 0! Suggested 8, 16, 32, 64, 128
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 2 * lora_rank,  # Best to choose alpha = rank or rank*2
        lora_dropout = 0, # Supports any, but = 0 is optimized
        bias = "none",    # Supports any, but = "none" is optimized
        # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
        random_state = 3407,
        use_rslora = False,   # We support rank stabilized LoRA
        loftq_config = None,  # And LoftQ
    )
    
    # get dataset
    train_ds, test_ds = get_dataset()
    train_ds = standardize_sharegpt(train_ds)
    test_ds = standardize_sharegpt(test_ds)
    
    train_conversations = tokenizer.apply_chat_template(
        list(train_ds["conversations"]),
        tokenize = False,
    )
    test_conversations = tokenizer.apply_chat_template(
        list(test_ds["conversations"]),
        tokenize = False,
    )
    
    train_ds = pd.DataFrame({"text": train_conversations})
    test_ds = pd.DataFrame({"text": test_conversations})
    train_ds = Dataset.from_pandas(train_ds)
    test_ds = Dataset.from_pandas(test_ds)
    
    # trainer
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = train_ds,
        eval_dataset = test_ds, # Can set up evaluation!
        args = SFTConfig(
            output_dir="/content/drive/MyDrive/qwen3_checkpoints/",
            dataset_text_field = "text",
            per_device_train_batch_size = batch_size,
            gradient_accumulation_steps = grad_steps, # Use GA to mimic batch size!
            warmup_steps = 5,
            num_train_epochs = num_epochs, # Set this for 1 full training run.
            # max_steps = 30,
            learning_rate = 2e-5, # Reduce to 2e-5 for long training runs
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.001,
            lr_scheduler_type = "linear",
            seed = 3407,
            report_to = "none", # Use TrackIO/WandB etc
            padding_free  = True, # Set to True if > 17 GB VRAM
            save_strategy="epoch"
        ),
    )
    
    trainer.train()