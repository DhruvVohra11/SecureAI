import os
import torch
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)

# 1. Define configuration
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B")  # Or your chosen base model
DATA_DIR = "processed_slabs_data"
OUTPUT_DIR = "./guardrail_model_output"
MAX_LENGTH = 512  # Adjust based on agent context requirements

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="binary")
    return {"accuracy": acc, "f1": f1}

def main():
    # 2. Load the local standardized datasets
    print("Loading datasets...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "validation.csv"))
    
    # Handle any potential NaN strings that slipped through
    train_df['prompt'] = train_df['prompt'].astype(str)
    val_df['prompt'] = val_df['prompt'].astype(str)

    raw_datasets = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "validation": Dataset.from_pandas(val_df)
    })

    # Hardware detection (CUDA, MPS, CPU)
    is_cuda = torch.cuda.is_available()
    is_mps = torch.backends.mps.is_available()
    
    use_bf16 = (is_cuda and torch.cuda.is_bf16_supported()) or is_mps
    use_fp16 = is_cuda and not use_bf16

    if use_bf16:
        model_dtype = torch.bfloat16
    elif use_fp16:
        model_dtype = torch.float16
    else:
        model_dtype = torch.float32

    # Memory optimizations for local / constrained environments (e.g. Mac MPS or lower VRAM GPUs)
    is_constrained = is_mps or (is_cuda and torch.cuda.get_device_properties(0).total_memory < 16 * 1024**3)
    
    # With PEFT/LoRA or backbone freezing, memory footprint is much lower.
    # We can use a slightly larger batch size for faster training.
    train_batch_size = 4 if is_constrained else 8
    eval_batch_size = 4 if is_constrained else 8
    grad_accum_steps = 2 if is_constrained else 1
    grad_checkpointing = True if is_constrained else False
    optimizer_type = "adafactor" if is_constrained else "adamw_torch"

    if is_constrained:
        print(f"Enabling local memory optimizations (bfloat16, batch size={train_batch_size}, grad accum={grad_accum_steps})...")

    # 3. Initialize Tokenizer and Model
    print(f"Initializing tokenizer and model for {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    
    # Ensure pad token is set (essential for causal LLM architectures used as classifiers)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model with a binary classification head (num_labels=2)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=2,
        dtype=model_dtype
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    
    if grad_checkpointing:
        model.config.use_cache = False

    # Apply Parameter-Efficient Fine-Tuning (PEFT/LoRA) or freeze backbone
    try:
        from peft import LoraConfig, get_peft_model, TaskType
        print("PEFT library detected. Configuring LoRA...")
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
    except ImportError:
        print("\n[INFO] 'peft' library is not installed. To run with LoRA (recommended), run: pip install peft")
        print("Falling back to freezing the model backbone (only training the classification head)...")
        # Freeze all layers except classification head
        for param in model.parameters():
            param.requires_grad = False
        for param in model.score.parameters():
            param.requires_grad = True
            
        # Update training parameters dynamically for linear probing
        grad_checkpointing = False
        optimizer_type = "adamw_torch"

    # 4. Tokenization function
    def tokenize_function(examples):
        return tokenizer(
            examples["prompt"], 
            truncation=True, 
            max_length=MAX_LENGTH,
            padding=False # Handled dynamically by DataCollator
        )

    print("Tokenizing datasets...")
    tokenized_datasets = raw_datasets.map(tokenize_function, batched=True, remove_columns=["prompt"])

    # 5. Define Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=2e-5,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        gradient_checkpointing=grad_checkpointing,
        optim=optimizer_type,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=use_fp16,
        bf16=use_bf16,
        report_to="none" # Switch to "wandb" if tracking experiments
    )

    # 6. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    # 7. Execute Training
    print("Starting training...")
    trainer.train()

    # Save the final optimized model
    print("Saving best model configuration...")
    if hasattr(model, "merge_and_unload"):
        print("Merging LoRA adapters into base model for deployment...")
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(os.path.join(OUTPUT_DIR, "best_guardrail"))
    else:
        trainer.save_model(os.path.join(OUTPUT_DIR, "best_guardrail"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "best_guardrail"))

if __name__ == "__main__":
    main()