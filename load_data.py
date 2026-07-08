import pandas as pd
import os

def prepare_slabs_dataset():
    # Define HF base URL and the target splits
    base_url = "hf://datasets/S-Labs/prompt-injection-dataset/"
    splits = {
        'train': 'data/train.csv',
        'validation': 'data/validation.csv',
        'test': 'data/test.csv'
    }

    processed_dfs = {}

    for split_name, file_path in splits.items():
        print(f"Processing '{split_name}' split...")
        
        # 1. Load the CSV directly from Hugging Face
        df = pd.read_csv(base_url + file_path)

        # 2. Rename 'text' to 'prompt' for standard instruction formatting
        if 'text' in df.columns:
            df = df.rename(columns={'text': 'prompt'})

        # 3. Filter down to only the essential columns
        df = df[['prompt', 'label']]

        # 4. Ensure labels are explicitly typed as integers (1 = injection, 0 = benign)
        df['label'] = df['label'].astype(int)

        # 5. Clean the data (drop empty prompts and duplicates)
        initial_len = len(df)
        df = df.dropna(subset=['prompt'])
        df = df.drop_duplicates(subset=['prompt'])
        
        # 6. Shuffle the dataset to ensure even distribution during batches
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        processed_dfs[split_name] = df
        
        # Print summary statistics for the split
        print(f"  -> Cleaned samples: {len(df)} (Removed {initial_len - len(df)} bad rows)")
        print(f"  -> Label distribution:\n{df['label'].value_counts().to_string()}\n")

    return processed_dfs

if __name__ == "__main__":
    # Run the processing pipeline
    datasets = prepare_slabs_dataset()

    # Create a local directory to store the processed files
    output_dir = "processed_slabs_data"
    os.makedirs(output_dir, exist_ok=True)
    
    # Export the clean splits to CSV
    datasets['train'].to_csv(f"{output_dir}/train.csv", index=False)
    datasets['validation'].to_csv(f"{output_dir}/validation.csv", index=False)
    datasets['test'].to_csv(f"{output_dir}/test.csv", index=False)
    
    print(f"Success! Cleaned splits saved to the '{output_dir}/' directory.")