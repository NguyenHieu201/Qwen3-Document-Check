from datasets import load_dataset

system_prompt = open("./system_prompt.md", "r").read()

def generate_conversation(examples):
    problems  = examples["html"]
    solutions = examples["output"]
    conversations = []
    for problem, solution in zip(problems, solutions):
        conversations.append([
            {"role": "system", "content": system_prompt},
            {"role" : "user",      "content" : problem},
            {"role" : "assistant", "content" : solution},
        ])
    return { "conversations": conversations, }


if __name__ == "__main__":
    data_files = {
        "train": "/content/dataset/ver1/train.csv",
        "test": "/content/dataset/ver1/test.csv"
    }
    dataset = load_dataset("csv", data_files=data_files)
    train_dataset, test_dataset = dataset["train"], dataset["test"]
    
    train_conversations = train_dataset.map(generate_conversation, batched=True)