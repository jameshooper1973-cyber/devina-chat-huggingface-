import os
import json
import gradio as gr
from mistralai import Mistral
from huggingface_hub import hf_hub_download, HfApi

# Configuration
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
REPO_ID = "Jhooper1973/devina-memory"
# Note: Handle the discovered typo 'memory. json'
FILENAME = "memory. json"

client = Mistral(api_key=MISTRAL_API_KEY) if MISTRAL_API_KEY else None

def get_last_facts(n=10):
    try:
        path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, repo_type="dataset", token=HF_TOKEN)
        with open(path, 'r') as f:
            data = json.load(f)
            facts = data.get("facts", [])
            return facts[-n:]
    except Exception as e:
        print(f"Error fetching facts: {e}")
        return []

def save_fact(fact):
    try:
        path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, repo_type="dataset", token=HF_TOKEN)
        with open(path, 'r') as f:
            data = json.load(f)

        if "facts" not in data:
            data["facts"] = []
        data["facts"].append(fact)

        # Save locally and upload
        local_path = "memory.json"
        with open(local_path, 'w') as f:
            json.dump(data, f)

        api = HfApi(token=HF_TOKEN)
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=FILENAME,
            repo_id=REPO_ID,
            repo_type="dataset"
        )
    except Exception as e:
        print(f"Error saving fact: {e}")

def chat(message, history):
    if not client:
        return "Error: Mistral API key is not configured."

    # Fact storage
    if "remember" in message.lower():
        save_fact(message)

    # System prompt with last 10 facts
    facts = get_last_facts(10)
    system_prompt = "You are a helpful assistant. Here are some things I've learned about you recently:\n"
    if facts:
        for i, fact in enumerate(facts):
            system_prompt += f"{i+1}. {fact}\n"
    else:
        system_prompt += "No previous facts found."

    messages = [{"role": "system", "content": system_prompt}]
    for h in history:
        messages.append({"role": "user", "content": h[0]})
        messages.append({"role": "assistant", "content": h[1]})
    messages.append({"role": "user", "content": message})

    try:
        response = client.chat.complete(
            model="mistral-large-latest",
            messages=messages
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

demo = gr.ChatInterface(fn=chat, title="Mistral Chatbot with Persistent Memory")

if __name__ == "__main__":
    demo.launch()
