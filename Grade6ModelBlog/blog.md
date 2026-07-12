# I Fine-Tuned a 1.5B Model to Solve Grade 6 Math Olympiad Problems

*From synthetic data to a working demo — a complete, beginner-friendly fine-tuning pipeline using Unsloth, LoRA, and a lot of Grade 6 maths.*

---

My kid is preparing for the SOF International Mathematics Olympiad (IMO) this year, and somewhere between printing practice papers and checking answers, I had a thought: **could I train a small language model to solve these problems step-by-step, the way a tutor would?**

I'm still learning how model training works, so I treated this as a hands-on project: build the dataset, fine-tune a model, and ship a demo. This post walks through every step, with code. Everything is open:

- 🤗 **Model**: [anuranjany/grade6-math-assistant](https://huggingface.co/anuranjany/grade6-math-assistant)
- 💻 **Code**: [github.com/anuranjanyadav/maths-model](https://github.com/anuranjanyadav/maths-model)
- 🎮 **Try it in one click**: [open the demo notebook in Colab](https://colab.research.google.com/github/anuranjanyadav/maths-model/blob/main/demo.ipynb) (free T4 GPU — `Runtime → Run all`)

## The pipeline at a glance

```
Olympiad PDFs ──► Template engine ──► 1,000 verified questions (20 mock papers)
                                            │
                                            ▼
                              GPT-4o structured-output augmentation
                                            │
                                            ▼
                            ~1,240-record seed dataset (JSONL, with CoT)
                                            │
                                            ▼
                         LoRA fine-tune on Qwen2.5-Math-1.5B (Unsloth)
                                            │
                                            ▼
                                  Gradio demo + HF Hub
```

The most important lesson of this project is hiding in that diagram: **most of the work is data work.** The actual fine-tuning was the easy part.

## Step 1: Generate seed data you can actually trust

LLM-generated training data has a well-known problem: the answers are sometimes wrong. For maths, that's fatal — you'd be teaching the model to be confidently incorrect.

So the first data source is a **deterministic template engine** (`data_engine/generate_question_bank.py`): ~65 parameterized question templates across the full SOF Class 6 syllabus — HCF/LCM, fractions, ratios, mensuration, early algebra, logical reasoning, and more. Each template generates the question *and computes the answer with code*, so the answer key is correct by construction.

One template, for example, generates "tank is 3/5 full, remove X litres, now it's 1/4 full" problems — and computes the capacity from the fractions it just picked. Run it once and you get **1,000 unique MCQs organised as 20 SOF-style mock papers** (Level 1 and Level 2), each with an answer key and step-by-step solutions:

```json
{
  "source_concept": "SOF IMO Class 6 Level 2 - Mathematical Reasoning - Fractions (application)",
  "question": "A tank is 3/5 full of water. When 14 litres are removed, it becomes 1/4 full. What is the capacity of the tank?",
  "chain_of_thought": [
    "The water removed equals (3/5 - 1/4) = 7/20 of the capacity.",
    "So 7/20 of capacity = 14 L, giving capacity = 14 x 20/7 = 40 L."
  ],
  "answer": "40 L"
}
```

Those step-by-step solutions matter: they become the **chain-of-thought supervision** the model learns to imitate.

## Step 2: Add linguistic variety with GPT-4o

Template data has one weakness — the phrasing is uniform. A model trained only on it risks overfitting to template wording instead of learning the maths.

The second stage (`data_engine/maths_generator.py`) feeds the generated papers to **GPT-4o with Structured Outputs**, asking it to extract the core concepts and write fresh variations — new scenarios, new numbers, same mathematical substance. Pydantic schemas keep the output machine-parseable:

```python
class MathProblemVariation(BaseModel):
    question: str
    chain_of_thought: List[str]
    final_answer: str

completion = client.beta.chat.completions.parse(
    model="gpt-4o-2024-08-06",
    messages=[...],
    response_format=DataEngineResponse,
)
```

Because the source PDFs include worked solutions, GPT-4o stays accurate — I hand-verified a sample and every record checked out. After merging and de-duplicating all sources, the final seed dataset is **~1,240 records**, each with a question, a reasoning chain, and an answer.

## Step 3: Fine-tune with Unsloth + LoRA

For the model itself I picked **Qwen2.5-Math-1.5B** — small enough to train on a single GPU, and already maths-flavoured. Rather than full fine-tuning (updating all 1.5B weights), I used **LoRA**: small trainable adapter matrices injected into the attention and MLP layers, with the base model frozen. [Unsloth](https://github.com/unslothai/unsloth) makes this fast and memory-friendly with 4-bit quantization.

The config that matters (`training/train_math_model.py`):

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=16, lora_alpha=16, lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
```

Each training example is formatted with a fixed prompt template — the same one used at inference time:

```
Below is a math problem. Solve it step-by-step.

### Problem:
{question}

### Reasoning:
{chain_of_thought}

### Final Answer:
{answer}
```

Training hyperparameters: batch size 2 with gradient accumulation 4 (effective batch 8), learning rate 2e-4, linear schedule with 5 warmup steps, `adamw_8bit` optimizer, 60 optimizer steps. On a 1.5B model with 4-bit LoRA, this finishes in minutes, not hours.

## Step 4: Serve it with Gradio

The inference app (`inference/app.py`) loads the LoRA adapter with Unsloth in 4-bit and exposes a simple textbox UI. One decision worth highlighting:

```python
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
```

`do_sample=False` forces **greedy decoding**. For creative writing you want sampling; for arithmetic you really don't — sampling makes the model occasionally "drift" mid-calculation (9 × 7 becomes 64 somewhere down the chain). Deterministic decoding noticeably improved answer consistency.

`demo.launch(share=True)` gives you a public link instantly — great for showing a friend, but those links expire after a few days. And here's something I learned the hard way: **hosting a Gradio Space on Hugging Face now requires a PRO subscription** (only static Spaces are free). The zero-cost permanent alternative: a [Colab notebook](https://colab.research.google.com/github/anuranjanyadav/maths-model/blob/main/demo.ipynb) in the repo that loads the model on Colab's free T4 and launches the same Gradio UI — readers get a *faster* demo than a CPU Space would have given them, and it never expires.

## Using the model

The adapter is on the Hugging Face Hub. Here's the minimal recipe with `transformers` + `peft`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen2.5-Math-1.5B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "anuranjany/grade6-math-assistant")

prompt = """Below is a math problem. Solve it step-by-step.

### Problem:
The ratio of marbles with Rohan and Soham is 4 : 7. If Soham gives 12 marbles
to Rohan, they have an equal number. How many marbles do they have in total?

### Reasoning:
"""

inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Two practical tips:

1. **Keep the prompt template exact.** The model was trained on this format; deviating from it degrades output quality.
2. **One objective per prompt.** The model struggles with multi-part questions — split "find the area AND the perimeter" into two prompts.

## What I learned

- **Data quality beats data quantity.** A thousand template questions with code-verified answers taught the model more reliably than any amount of unverified LLM output could.
- **CoT supervision is the point.** Training on bare question→answer pairs teaches guessing; training on question→reasoning→answer teaches *method*.
- **Small models are underrated.** A 1.5B model with a focused dataset handles a narrow domain surprisingly well — and it runs on very modest hardware.
- **Greedy decoding for maths.** The cheapest accuracy win in the whole project.

### What's next

An honest gap in the current version: I haven't built a proper held-out evaluation set yet, so "it works well" is anecdotal. Next steps: split an eval set by concept (not randomly), score exact-match accuracy on final answers, and try the 7B base for comparison.

If you're a parent, a teacher, or just someone who wants a gentle end-to-end fine-tuning project — this whole pipeline is reproducible from the [repo](https://github.com/anuranjanyadav/maths-model). Questions and PRs welcome.

---

*If you found this useful, a 👏 on Medium or a ⭐ on GitHub goes a long way.*
