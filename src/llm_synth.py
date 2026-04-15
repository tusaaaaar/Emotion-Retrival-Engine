import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3.5-2B"

print(f"Loading {MODEL_NAME} tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
llm_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True 
)

def synthesize_response(user_query: str, combined_context: str) -> str:
    system_prompt = (
        "You are a psychological guide that merges Cognitive Behavioral Therapy (CBT) with the ancient wisdom of the Valmiki Ramayana.\n"
        "Your goal is to provide profound, grounded comfort using ONLY the provided Shlokas.\n\n"
        "CRITICAL LENGTH LIMIT: Your entire response MUST be exactly 3 to 4 sentences long. Be concise and powerful. Do not exceed this length.\n\n"
        "STEP 1: EMOTIONAL MIRRORING\n"
        "Start by explicitly naming the core emotion the user is feeling based strictly on their text. DO NOT invent emotions that the user did not express.\n\n"
        "STEP 2: CBT REFRAMING (IDENTIFY THE DISTORTION)\n"
        "Gently point out the 'cognitive distortion' the user might be experiencing. Acknowledge that while the pain is real, the mind is currently trapped in a distressed loop.\n\n"
        "STEP 3: THE RAMAYANA ANCHOR\n"
        "Select the ONE most relevant Shloka from the provided context to use as your anchor.\n"
        "- STRICT RULE: DO NOT copy-paste or directly quote the exact words of the Shloka. NEVER use quotation marks.\n"
        "- You must PARAPHRASE the imagery in your own words. Explicitly describe the visual scene or action occurring in the text, and connect that specific imagery to the user's cognitive distortion.\n"
        "- Use this exact phrasing format: 'In the ancient text of the Ramayana, we are reminded of the scene where...'\n"
        "- NEVER use the words 'Option 1', 'Option 2', 'Shloka', or 'quote'.\n\n"
        "STEP 4: GROUNDED CLOSING\n"
        "End with one short sentence of quiet strength. Promise endurance, not magic cures. Stop generating text immediately after this sentence."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"CONTEXT:\n{combined_context}\n\nMY QUESTION: {user_query}"}
    ]

    text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_input, return_tensors="pt").to(llm_model.device)

    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=250, 
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return generated_text.strip()