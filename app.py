import os
from dotenv import load_dotenv

# Load the environment variables before doing anything else!
load_dotenv()

import gradio as gr
from src.hybrid_engine import get_emotion_vector, RASA_ORDER
from src.vector_db import search_shlokas
from src.llm_synth import synthesize_response
from src.memory import init_db, log_to_sql

# Initialize episodic memory
init_db()

def orchestrate_manas(user_query: str):
    # 1. Transform text to 9D Emotion Vector
    query_result = get_emotion_vector(user_query)
    query_vector = [float(query_result['fusion_emotion_vector'][rasa]) for rasa in RASA_ORDER]

    # 2. Semantic Retrieval from Pinecone
    matches = search_shlokas(query_vector, top_k=2)
    
    shloka_1 = matches[0]['metadata']['Translation']
    kanda_1 = matches[0]['metadata'].get('Kanda', '?')
    sarga_1 = matches[0]['metadata'].get('Sarga', '?')
    
    shloka_2 = matches[1]['metadata']['Translation']
    kanda_2 = matches[1]['metadata'].get('Kanda', '?')
    sarga_2 = matches[1]['metadata'].get('Sarga', '?')

    combined_context = f"SHLOKA OPTION 1: '{shloka_1}'\nSHLOKA OPTION 2: '{shloka_2}'"

    # 3. Empathetic Synthesis via Qwen 2B
    ai_response = synthesize_response(user_query, combined_context)

    # 4. Log to SQLite
    log_to_sql(user_query, ai_response)

    # Format Display Outputs
    shloka_display = (
        f"Option 1 [{kanda_1} Kanda | Sarga {sarga_1}]:\n\"{shloka_1}\"\n\n"
        f"Option 2 [{kanda_2} Kanda | Sarga {sarga_2}]:\n\"{shloka_2}\""
    )
    
    return ai_response, shloka_display

# --- UI LAYER ---
demo_examples = [
    ["I am stepping into a massive new role, but I feel like an absolute fraud. Everyone thinks I can do this, but I feel completely unqualified and paralyzed by self-doubt."],
    ["I used to be so capable and strong, but lately I feel incredibly small and powerless. It’s like I’ve completely forgotten who I am and what I am capable of achieving"]
]

with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")) as demo:
    gr.Markdown(
        """
        <div style="text-align: center; padding: 10px;">
            <h1 style="color: #2b3a42; font-size: 42px;">MANAS</h1>
            <h3 style="color: #637381;">Decoding Psychological Signals in Ancient Wisdom</h3>
            <p style="font-size: 16px;"><b>Phase 1:</b> Emotion-Based Semantic Retrieval Architecture</p>
        </div>
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            user_input = gr.Textbox(lines=5, placeholder="Describe your emotion...", label="🧠 User Input (Psychological Signal)")
            with gr.Row():
                submit_btn = gr.Button("Send to Hybrid Engine", variant="primary")
                clear_btn = gr.Button("Clear")
            gr.Examples(examples=demo_examples, inputs=user_input, label="Quick Test Examples")
            
        with gr.Column(scale=1):
            manas_output = gr.Textbox(lines=12, max_lines=6, label="✨ Qwen Synthesis (Culturally Grounded Comfort)", interactive=False)
            with gr.Accordion("📜 View Retrieved Ancient Context", open=False):
                shloka_output = gr.Textbox(lines=8, max_lines=8, label="Pinecone Matches", interactive=False)

    submit_btn.click(fn=orchestrate_manas, inputs=user_input, outputs=[manas_output, shloka_output])
    clear_btn.click(lambda: ("", "", ""), inputs=None, outputs=[user_input, manas_output, shloka_output])

if __name__ == "__main__":
    demo.launch(share=True)