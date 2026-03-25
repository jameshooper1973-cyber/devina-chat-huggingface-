import os
import requests
import gradio as gr

API_KEY = os.environ.get("MISTRAL_API_KEY", "")

def chat(message):
    response = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "mistral-large-latest",
            "messages": [{"role": "user", "content": message}]
        },
        timeout=30
    )
    data = response.json()
    if "choices" in data:
        return data["choices"][0]["message"]["content"]
    return f"Error: {data}"

demo = gr.Interface(fn=chat, inputs="text", outputs="text", title="Mistral Chatbot")

if __name__ == "__main__":
    demo.launch()
