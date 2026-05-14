import pandas as pd, numpy as np, torch, os
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, f1_score

# ── CUDA check & setup ─────────────────────────
if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available. Fine-tuning requires GPU.")
device = torch.device("cuda")
print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")

# ── Load data ──────────────────────────────────
df = pd.read_csv('data/news_labeled.csv')[['text', 'label']].dropna()
df['text'] = df['text'].astype(str)
df['label'] = df['label'].astype(int)

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

# ── Tokenize ───────────────────────────────────
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
def tokenize_fn(examples):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)

train_ds = Dataset.from_pandas(train_df).map(tokenize_fn, batched=True, remove_columns=['__index_level_0__'] if '__index_level_0__' in train_df.columns else None)
val_ds   = Dataset.from_pandas(val_df).map(tokenize_fn, batched=True, remove_columns=['__index_level_0__'] if '__index_level_0__' in val_df.columns else None)

# ── Model ➔ GPU ────────────────────────────────
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased', num_labels=2,
    id2label={0: 'NEGATIVE', 1: 'POSITIVE'},
    label2id={'NEGATIVE': 0, 'POSITIVE': 1}
)
model.to(device)

# ── Metrics ────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {'accuracy': accuracy_score(labels, preds), 'f1': f1_score(labels, preds)}

# ── Training (FP16 + efficient batch size) ─────
training_args = TrainingArguments(
    output_dir='models/sentiment',
    eval_strategy='epoch',
    save_strategy='epoch',
    logging_strategy='steps',
    logging_steps=500,
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    fp16=True,                         # Auto mixed precision on RTX 5060
    gradient_accumulation_steps=2,    # Effective batch 32
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    save_total_limit=2,
    report_to='none',
    dataloader_pin_memory=True,       # Faster data transfer to GPU
    optim='adamw_torch'               # PyTorch native fused optimizer
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# ── Launch ─────────────────────────────────────
trainer.train()
trainer.save_model('models/sentiment/final')
tokenizer.save_pretrained('models/sentiment/final')
print("✅ Sentiment model saved.")