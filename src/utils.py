import pandas as pd
from transformers import AutoTokenizer

def load_long_text_from_parquet(parquet_path, book_index=0):
    df = pd.read_parquet(parquet_path)
    return df.iloc[book_index]['text']

def prepare_prompt(long_text, tokenizer, max_length=8192):
    tokenized = tokenizer(long_text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = tokenized.input_ids
    prompt_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    return prompt_text, input_ids