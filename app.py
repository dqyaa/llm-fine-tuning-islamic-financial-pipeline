"""
Gradio Demo — Islamic Finance & Banking Assistant (BM/EN)
Deploy to Hugging Face Spaces for live demo.
"""

import os, time, torch
import gradio as gr

MODEL_PATH = os.environ.get("HF_MODEL_PATH", "aliyaalias19/qwen2.5-1.5b-islamic-finance-bm-en")

PROMPT = """Below is an instruction about Islamic finance or banking. Write a response that is accurate, helpful, and appropriately uses Islamic finance terminology.

### Instruction:
{}

### Input:
{}

### Response:
"""

model = tokenizer = None

def load_model():
    global model, tokenizer
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(MODEL_PATH, max_seq_length=2048, load_in_4bit=True)
    FastLanguageModel.for_inference(model)
    print("✅ Model ready")

def generate(instruction, context, temperature, max_tokens):
    if not instruction.strip():
        return "Please enter a question."
    prompt = PROMPT.format(instruction.strip(), context.strip() if context else "")
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=int(max_tokens),
                              temperature=float(temperature), do_sample=True,
                              pad_token_id=tokenizer.eos_token_id, repetition_penalty=1.1)
    lat = (time.time() - t0) * 1000
    resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return f"{resp}\n\n---\n*⚡ {lat:.0f}ms | Qwen2.5-1.5B Islamic Finance (QLoRA fine-tuned)*"

EXAMPLES = [
    ["Apa perbezaan antara murabahah dan pinjaman konvensional?", "", 0.7, 350],
    ["What is takaful and how is it different from insurance?", "", 0.7, 400],
    ["Macam mana nak kira zakat simpanan saya?", "Simpanan: RM25,000", 0.7, 350],
    ["Is ASB Shariah halal? I keep getting different answers.", "", 0.7, 400],
    ["Eh, my Islamic credit card charged me late fee. Isn't that riba?", "Charge: RM50", 0.7, 350],
    ["How do I apply for Islamic home financing?", "Property: RM500,000, Salaried employee", 0.7, 400],
    ["Apa itu sukuk? Berbeza ke dengan bon biasa?", "", 0.7, 350],
    ["Macam mana nak daftar Tabung Haji?", "", 0.7, 300],
    ["What documents do I need to make a takaful claim?", "Certificate: TKF-2024-FAM-12345", 0.7, 350],
    ["Explain waqf and how I can participate.", "", 0.7, 350],
]

with gr.Blocks(title="Islamic Finance AI Assistant", theme=gr.themes.Soft(primary_hue="green")) as demo:
    gr.HTML("""
        <div style="text-align:center; padding: 20px 0 10px;">
            <h1>☪️ Islamic Finance & Banking Assistant</h1>
            <p>Fine-tuned <strong>Qwen2.5-1.5B</strong> for Islamic finance queries in 
            <strong>Bahasa Malaysia</strong>, <strong>English</strong>, and natural <strong>code-switching</strong>.</p>
            <p>Covers: Murabahah · Takaful · Zakat · Sukuk · Waqf · Shariah Compliance · Islamic Banking</p>
            <p>
                <a href="https://github.com/aliyaalias19/llm-finetuning-pipeline">📦 GitHub</a> &nbsp;|&nbsp;
                <a href="https://huggingface.co/aliyaalias19/qwen2.5-1.5b-islamic-finance-bm-en">🤗 Model</a> &nbsp;|&nbsp;
                <a href="https://linkedin.com/in/aliyaalias">👤 Aliya Alias — AI Engineer</a>
            </p>
            <p style="color:#888; font-size:0.85em;">⚠️ For educational purposes. Consult a qualified Islamic finance scholar for fatwa.</p>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=2):
            instruction = gr.Textbox(label="Your Question", lines=3,
                placeholder="Ask in BM, English, or mix both...\nContoh: Apa beza murabahah dengan pinjaman biasa?\nExample: How do I calculate my zakat on savings?")
            context = gr.Textbox(label="Context (Optional)", lines=1,
                placeholder="Account number, amount, product name, etc.")
            with gr.Row():
                temp = gr.Slider(0.1, 1.0, value=0.7, step=0.1, label="Temperature")
                tokens = gr.Slider(100, 600, value=350, step=50, label="Max tokens")
            with gr.Row():
                btn = gr.Button("Get Answer ☪️", variant="primary")
                clr = gr.Button("Clear")

        with gr.Column(scale=3):
            output = gr.Textbox(label="Assistant Response", lines=14, show_copy_button=True)

    gr.Examples(examples=EXAMPLES, inputs=[instruction, context, temp, tokens],
                label="📚 Try these Islamic finance questions", examples_per_page=5)

    gr.HTML("""
        <div style="margin-top:20px; padding:16px; background:#f0fdf4; border-radius:8px; border-left:4px solid #16a34a;">
            <h3>🔧 Technical Details</h3>
            <ul>
                <li><strong>Base model:</strong> Qwen2.5-1.5B-Instruct (strong Arabic/Malay vocabulary)</li>
                <li><strong>Fine-tuning:</strong> QLoRA (4-bit) · Unsloth · Google Colab T4 GPU · ~45 minutes training</li>
                <li><strong>Dataset:</strong> 800 bilingual BM/EN Islamic finance instruction pairs (synthetic + curated)</li>
                <li><strong>Coverage:</strong> Murabahah, Takaful, Zakat, Sukuk, Waqf, Wadiah, Mudharabah, Ijarah, BBA, and more</li>
                <li><strong>Languages:</strong> Bahasa Malaysia · English · Natural code-switching</li>
                <li><strong>LoRA config:</strong> r=16, α=16, all-linear target modules, 3 epochs</li>
            </ul>
        </div>
    """)

    btn.click(generate, [instruction, context, temp, tokens], output)
    instruction.submit(generate, [instruction, context, temp, tokens], output)
    clr.click(lambda: ("", "", ""), outputs=[instruction, context, output])

if __name__ == "__main__":
    load_model()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
