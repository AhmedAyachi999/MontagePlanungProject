import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from datasets import Dataset

# Load dataset
df = pd.read_csv("synth_errs_modified2.csv")

# Giving context
context = (
    "Ich gebe dir einen AVO-Kurztext, einen AVO Langtext, einen VD Kurztext "
    "und eine Ablaufbeschreibung. Sage mir, ob die Ablaufbeschreibung für diesen "
    "AVO-Kurztext, AVO-Langtext sinnvoll ist. Wird zum Beispiel ein Schritt vergessen? "
    "Deine Antwort darf nur aus 'Ja' oder 'Nein' bestehen.\n\n"
)

# Add the column by mapping
df["text"] = (
        context + "\n" +
        "AVO-Kurztext: " + df["AVO-Kurztext"].astype(str) + "\n" +
        "AVO-Langtext: " + df["AVO-Langtext"].astype(str) + "\n" +
        "VD-Kurztext: " + df["VD-Kurztext"].astype(str) + "\n" +
        "Ablaufbeschreibung: " + df["description_each_avo"]
)

# Convert all labels != 0 to 1
df.loc[df["label"] != 0, "label"] = 1
df["label"] = df["label"].astype(int)
# Keep only the context with the appropriate columns
df = df[["text", "label"]]

# Train-test split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# 2) Load tokenizer
model_name = "distilbert-base-multilingual-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def preprocess(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

train_dataset = train_dataset.map(preprocess, batched=True, remove_columns=["text"])
test_dataset = test_dataset.map(preprocess, batched=True, remove_columns=["text"])


train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# Load Model
num_labels = len(df["label"].unique())
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    ignore_mismatched_sizes=True
)

model.gradient_checkpointing_enable()

# 4) Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    weight_decay=0.01,
    fp16=True,
    logging_dir="./logs",
    logging_steps=10,
    save_total_limit=2,
)

# 5) Data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 6) Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
)

# 7) Train
trainer.train()

# 8) Evaluate
eval_results = trainer.evaluate()
print("Evaluation:", eval_results)
