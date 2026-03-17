from unsloth import FastLanguageModel
import torch
from datasets import load_dataset, Dataset
from unsloth.chat_templates import standardize_sharegpt
from trl import SFTTrainer, SFTConfig
import pandas as pd



if __name__ == "__main__":
    max_seq_length = 32768
    lora_rank = 32
    batch_size = 16
    grad_steps = 4
    num_epochs = 20
    
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "/content/drive/MyDrive/qwen3_checkpoints/checkpoint-340/",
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
    
    model.save_pretrained_merged("qwen_finetune_16bit", tokenizer, save_method="merged_16bit")