import json
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, TrainingArguments, Trainer

# -----------------------------
# 1️⃣ Convert JSON to word-level BIO dataset
# -----------------------------
input_path = "labels.json"  
tokens_list, labels_list = [], []

with open(input_path, encoding="utf-8") as f:
    data = json.load(f)

for item in data:
    text = item["text"]
    labels = item.get("label", [])
    
    char_labels = ["O"] * len(text)
    for l in labels:
        entity_label = l["labels"][0]
        for i in range(l["start"], l["end"]):
            # Mark beginning and inside
            if i == l["start"]:
                char_labels[i] = f"B-{entity_label}"
            else:
                char_labels[i] = f"I-{entity_label}"
    
    words = text.split()
    word_labels = []
    idx = 0
    for word in words:
        word_len = len(word)
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if word_len == 1:
            word_labels.append(char_labels[idx])
        else:
            b_label = char_labels[idx]
            if b_label.startswith("B-") or b_label.startswith("I-"):
                entity = b_label[2:]
                word_labels.append(f"B-{entity}")
            else:
                word_labels.append("O")
        idx += word_len
    tokens_list.append(words)
    labels_list.append(word_labels)

# -----------------------------
# 2️⃣ Create Hugging Face Dataset
# -----------------------------
dataset = Dataset.from_dict({"tokens": tokens_list, "ner_tags": labels_list})

# -----------------------------
# 3️⃣ Prepare label maps
# -----------------------------
unique_labels = set()
for row in labels_list:
    for tag in row:
        unique_labels.add(tag)
        if tag.startswith("B-"):
            i_tag = "I-" + tag[2:]
            unique_labels.add(i_tag)

all_labels = sorted(list(unique_labels))
label_to_id = {label: i for i, label in enumerate(all_labels)}
id_to_label = {i: label for label, i in label_to_id.items()}

# -----------------------------
# 4️⃣ Tokenizer
# -----------------------------
model_name = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# -----------------------------
# 5️⃣ Tokenize and align labels
# -----------------------------
def tokenize_and_align_labels(batch):
    tokenized_inputs = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True)
    labels = []
    for i, label in enumerate(batch["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label_to_id[label[word_idx]])
            else:
                # For subwords, if label is B-XXX, convert to I-XXX
                l = label[word_idx]
                if l.startswith("B-"):
                    l = "I-" + l[2:]
                label_ids.append(label_to_id[l])
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# -----------------------------
# 6️⃣ Load model
# -----------------------------
model_path = "trained_ner_model"
model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    # model_path, uncomment this if you train old model and comment above line
    num_labels=len(all_labels),
    id2label=id_to_label,
    label2id=label_to_id
)

# -----------------------------
# 7️⃣ Training
# -----------------------------
data_collator = DataCollatorForTokenClassification(tokenizer)

training_args = TrainingArguments(
    output_dir="./ner-model",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    save_steps=500,
    logging_steps=100
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.train()

# -----------------------------
# 8️⃣ Save model
# -----------------------------
model.save_pretrained("full_trained_ner_model1")
tokenizer.save_pretrained("full_trained_ner_model1")

print("Training complete and model saved!")
