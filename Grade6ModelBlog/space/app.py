"""Grade 6 Math Assistant — HF Space demo.

Loads the LoRA adapter (anuranjany/grade6-math-assistant) on top of
Qwen2.5-Math-1.5B and serves it with Gradio. Runs on the free CPU tier:
weights are merged for faster inference and decoding is greedy, matching
how the model was trained/evaluated.
"""
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-Math-1.5B"
ADAPTER = "anuranjany/grade6-math-assistant"

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float32, low_cpu_mem_usage=True
)
model = PeftModel.from_pretrained(model, ADAPTER)
model = model.merge_and_unload()  # bake the adapter in: faster on CPU
model.eval()

PROMPT = "Below is a math problem. Solve it step-by-step.\n\n### Problem:\n{}\n\n### Reasoning:\n"


def solve(problem: str) -> str:
    problem = (problem or "").strip()
    if not problem:
        return "Please enter a math problem."
    inputs = tokenizer(PROMPT.format(problem), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=320,
            do_sample=False,  # greedy: no arithmetic drift
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # if the model rambles into inventing a new problem, cut it off
    return text.split("### Problem:")[0].strip()


EXAMPLES = [
    "A tank is 3/5 full of water. When 14 litres are removed, it becomes 1/4 full. What is the capacity of the tank?",
    "The ratio of marbles with Rohan and Soham is 4 : 7. If Soham gives 12 marbles to Rohan, they have an equal number. How many marbles do they have in total?",
    "Three bells ring at intervals of 6, 8 and 12 minutes. If they ring together now, after how many minutes will they next ring together?",
]

with gr.Blocks(theme=gr.themes.Soft(), title="Grade 6 Math Assistant") as demo:
    gr.Markdown(
        "# 🧮 Grade 6 Math Assistant\n"
        "A LoRA fine-tune of **Qwen2.5-Math-1.5B** that solves Grade 6 olympiad "
        "problems step-by-step. Trained on ~1,240 synthetic SOF-IMO-style problems "
        "with chain-of-thought solutions.\n\n"
        "⏳ *This demo runs on a free CPU — an answer can take a minute or two. "
        "Ask one question at a time (multi-part questions confuse it).*"
    )
    inp = gr.Textbox(lines=3, label="Math problem",
                     placeholder="e.g. Find the HCF of 36 and 48.")
    btn = gr.Button("Solve step-by-step", variant="primary")
    outp = gr.Textbox(lines=10, label="Reasoning and answer")
    btn.click(solve, inputs=inp, outputs=outp)
    gr.Examples(EXAMPLES, inputs=inp)
    gr.Markdown(
        "[Model card](https://huggingface.co/anuranjany/grade6-math-assistant) · "
        "[Training code](https://github.com/anuranjanyadav/maths-model)"
    )

demo.queue(max_size=16).launch()
