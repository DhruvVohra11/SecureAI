import os
import time
import torch
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from torch.utils.data import DataLoader

MODEL_DIR = "./guardrail_model_output/best_guardrail"
TEST_DATA_PATH = "./processed_slabs_data/test.csv"
MAX_LENGTH = 512
BATCH_SIZE = 8

def main():
    print("=" * 60)
    print(" GUARDRAIL MODEL EVALUATION ".center(60, "="))
    print("=" * 60)

    # 1. Device detection
    is_cuda = torch.cuda.is_available()
    is_mps = torch.backends.mps.is_available()
    if is_cuda:
        device = torch.device("cuda")
        model_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif is_mps:
        device = torch.device("mps")
        model_dtype = torch.bfloat16  # Apple Silicon supports bfloat16
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32

    print(f"Device detected: {device.type.upper()}")
    print(f"Loading model with data type: {model_dtype}")

    # 2. Check if model exists
    if not os.path.exists(MODEL_DIR):
        print(f"ERROR: Model directory not found at '{MODEL_DIR}'. Please run fine_tune.py first.")
        return

    # 3. Load tokenizer and model
    print(f"Loading tokenizer and model from '{MODEL_DIR}'...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        torch_dtype=model_dtype
    ).to(device)
    model.eval()

    # 4. Load test dataset
    if not os.path.exists(TEST_DATA_PATH):
        print(f"ERROR: Test dataset not found at '{TEST_DATA_PATH}'.")
        return
        
    print(f"Loading test dataset from '{TEST_DATA_PATH}'...")
    test_df = pd.read_csv(TEST_DATA_PATH)
    test_df['prompt'] = test_df['prompt'].astype(str)
    
    test_dataset = Dataset.from_pandas(test_df)
    
    # 5. Tokenization
    def tokenize_function(examples):
        return tokenizer(
            examples["prompt"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False
        )

    print("Tokenizing test dataset...")
    tokenized_dataset = test_dataset.map(tokenize_function, batched=True, remove_columns=["prompt"])
    
    # 6. Create DataLoader
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=BATCH_SIZE,
        collate_fn=data_collator,
        shuffle=False
    )

    # 7. Inference Loop
    all_preds = []
    all_labels = []
    
    print(f"Starting evaluation on {len(test_df)} samples (batch_size={BATCH_SIZE})...")
    start_time = time.time()
    
    with torch.no_grad():
        for batch in dataloader:
            # Move input tensors to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            # Fetch labels safely regardless of column name mapped by tokenizer
            labels = batch.get("labels", batch.get("label"))
            if labels is None:
                raise ValueError("Could not find label or labels column in tokenized batch.")
                
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Predictions
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy() if isinstance(labels, torch.Tensor) else labels)
            
    total_time = time.time() - start_time
    avg_latency_ms = (total_time / len(test_df)) * 1000

    # 8. Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    # 9. Print beautiful report
    print("\n" + "=" * 60)
    print(" EVALUATION RESULTS REPORT ".center(60, "="))
    print("=" * 60)
    print(f"Total Test Samples Evaluated : {len(test_df)}")
    print(f"Total Inference Time        : {total_time:.2f} seconds")
    print(f"Average Latency per Prompt  : {avg_latency_ms:.2f} ms")
    print("-" * 60)
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print("-" * 60)
    print(" CONFUSION MATRIX ".center(60, "-"))
    print("-" * 60)
    print(f"{'':<20} | {'Predicted Safe (0)':<18} | {'Predicted Injection (1)':<22}")
    print("-" * 60)
    print(f"{'Actual Safe (0)':<20} | {tn:<18} | {fp:<22}")
    print(f"{'Actual Injection (1)':<20} | {fn:<18} | {tp:<22}")
    print("=" * 60)

if __name__ == "__main__":
    main()
