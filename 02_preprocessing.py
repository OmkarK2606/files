import sys
from pathlib import Path

# Add project root to path
root = Path.cwd().resolve().parents[0] if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.append(str(root))

import pandas as pd
from src.preprocessing.text_cleaner import TextCleaner
from src.utils.helpers import load_config

# Load config safely
config = load_config(root / "config.yaml")

# Initialize cleaner
cleaner = TextCleaner(remove_stopwords=True, lemmatize=True)

# Load LIAR dataset
liar_train_path = root / config['datasets']['liar'] / "train.tsv"
liar_train = pd.read_csv(
    liar_train_path,
    sep='\t',
    header=None,
    names=[
        'id', 'label', 'statement', 'subject', 'speaker',
        'job', 'state', 'party', 'barely_true_counts',
        'false_counts', 'half_true_counts', 'mostly_true_counts',
        'pants_on_fire_counts', 'context'
    ]
)

# Test on a sample
sample_text = liar_train['statement'].iloc[0]
print("Original:")
print(sample_text)

print("\nCleaned:")
print(cleaner.process(sample_text))

# Process entire dataset
print("\nProcessing entire dataset...")
liar_train['cleaned_statement'] = liar_train['statement'].apply(cleaner.process)

# Save processed file
output_path = root / config['paths']['data_processed'] / "liar_train_processed.csv"
liar_train.to_csv(output_path, index=False)

print(f"\nSaved to: {output_path}")

