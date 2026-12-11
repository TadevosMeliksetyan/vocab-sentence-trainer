"""Web interface (Gradio). Run:  python app.py   then open http://127.0.0.1:7860"""
import gradio as gr
import httpx
from urllib.parse import quote
from dotenv import load_dotenv
import os

load_dotenv()
API = os.getenv("API", "http://127.0.0.1:8000")

def get_definition(word : str):
    word = word.strip()
    if not word:
        return "", "Type a word first."
    r = httpx.get(f"{API}/words/{quote(word, safe='')}", timeout=10)
    word_info = r.json()
    if 'definition' in word_info:
        return word_info["definition"], "Already in your list. Definition loaded."
    rm = httpx.post(f"{API}/definition", json={"word": word}, timeout=60)
    defin = rm.json()
    return defin['definition'], "Check the definition and edit it if it is wrong."


def make_sentence(word, definition):
    r = httpx.post(f"{API}/sentences",
                   json={"word": word, "definition": definition}, timeout=60)
    
   
    if r.status_code != 200:
        return "", gr.update(choices=[], value=[]), [], r.json()["detail"]  

    data = r.json()
    reviews = data["review_words"]

    return (data["sentence"],
            gr.update(choices=data["review_words"], value=[]), reviews,
            "Copy the sentence to your notebook.")


def save_unknown(unknown, reviewed):
    r = httpx.post(f"{API}/unknown", json={'unknown' : unknown, 'reviewed': reviewed}, timeout=10)
    
    
    return "", "", "", gr.update(choices=[], value=[]), [], \
        f"Saved. Marked as unknown: {', '.join(unknown) or 'nothing'}."


with gr.Blocks(title="Vocabulary sentence trainer") as demo:
    gr.Markdown("# Vocabulary sentence trainer\n"
                "Add a word, get one natural sentence that also reviews words you may forget.")
    word = gr.Textbox(label="New word or phrase")
    btn_def = gr.Button("1. Get definition")
    definition = gr.Textbox(label="Definition (edit if wrong)", lines=2)
    btn_sent = gr.Button("2. Make sentence")
    sentence = gr.Textbox(label="Sentence", lines=3)
    unknown = gr.CheckboxGroup(label="Which of these words did you NOT know?")
    reviewed = gr.State([]) 
    btn_save = gr.Button("3. Save")
    status = gr.Markdown()

    btn_def.click(get_definition, word, [definition, status])
    btn_sent.click(make_sentence, [word, definition], [sentence, unknown, reviewed, status])
    btn_save.click(save_unknown, [unknown, reviewed], [word, definition, sentence, unknown, reviewed, status])

if __name__ == "__main__":
    demo.launch()
    print('not crushed yay!')

