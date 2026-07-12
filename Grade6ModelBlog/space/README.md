---
title: Grade 6 Math Assistant
emoji: 🧮
colorFrom: indigo
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Step-by-step Grade 6 olympiad math solver
---

# Grade 6 Math Assistant

A LoRA fine-tune of [Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B)
that solves Grade 6 math olympiad problems step-by-step.

- **Adapter**: [anuranjany/grade6-math-assistant](https://huggingface.co/anuranjany/grade6-math-assistant)
- **Training data**: ~1,240 synthetic SOF-IMO-style problems with chain-of-thought
  solutions (template-generated with code-verified answers + GPT-4o variations)
- **Training**: Unsloth + LoRA (r=16), 60 steps — see the
  [GitHub repo](https://github.com/anuranjanyadav/maths-model)

Runs on the free CPU tier, so generation takes a minute or two. Ask one
question at a time — the model struggles with multi-part questions.
