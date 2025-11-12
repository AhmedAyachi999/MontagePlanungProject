from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# Put here the path to the saved model
model_path = "./results/checkpoint-224"  # <-- change if your folder name differs

# Load tokenizer and model from checkpoint
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# Create a text classification pipeline
classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    truncation=True,
    device=-1  # use 0 if you have a GPU, -1 if only CPU
)

print("✅ Model and tokenizer loaded successfully!")
print("Type 'exit' or 'quit' to stop.\n")

# Interactive prediction loop
while True:
    text = input("Gib einen Satz ein (oder 'exit' zum Beenden): ")
    if text.lower() in ["exit", "quit"]:
        print("👋 Programm beendet.")
        break

    # Run prediction
    result = classifier(text)

    # Output result
    label = result[0]['label']
    score = result[0]['score']
    print(f"Label: {label}, Score: {score:.4f}\n")
