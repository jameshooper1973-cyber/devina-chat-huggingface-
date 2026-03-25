import os
import json
from mistralai import Mistral
import gradio as gr
from huggingface_hub import hf_hub_download, HfApi

# Configuration
REPO_ID = "Jhooper1973/devina-memory"
FILENAME = "memory.json"
HF_TOKEN = os.environ.get("HF_TOKEN")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")

client = Mistral(api_key=MISTRAL_API_KEY)
api = HfApi(token=HF_TOKEN)

def load_memory():
    try:
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            repo_type="dataset",
            token=HF_TOKEN
        )
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {"facts": []}

def save_memory(memory):
    with open(FILENAME, "w") as f:
        json.dump(memory, f)
    try:
        api.upload_file(
            path_or_fileobj=FILENAME,
            path_in_repo=FILENAME,
            repo_id=REPO_ID,
            repo_type="dataset"
        )
    except Exception as e:
        print(f"Error uploading to Hub: {e}")

def chat_fn(message, history):
    memory = load_memory()
    facts = memory.get("facts", [])

    if "remember" in message.lower():
        facts.append(message)
        memory["facts"] = facts
        save_memory(memory)

    last_10_facts = facts[-10:]
    facts_context = ". ".join(last_10_facts) if last_10_facts else "No specific facts remembered yet."

    system_prompt = f"You are a helpful assistant. Relevant facts you've been told to remember: {facts_context}"

    messages = [{"role": "system", "content": system_prompt}]
    for human, assistant in history:
        messages.append({"role": "user", "content": human})
        messages.append({"role": "assistant", "content": assistant})

    messages.append({"role": "user", "content": message})

    try:
        chat_response = client.chat.complete(
            model="mistral-large-latest",
            messages=messages
        )
        return chat_response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

demo = gr.ChatInterface(chat_fn)

if __name__ == "__main__":
    demo.launch()
