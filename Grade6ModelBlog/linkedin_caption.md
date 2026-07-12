# LinkedIn caption (paste with the Medium link)

I fine-tuned a 1.5B-parameter model to solve Grade 6 Math Olympiad problems step-by-step — and wrote up the whole journey.

My kid is preparing for the SOF IMO, and I wanted to learn model training properly. So I built the entire pipeline from scratch:

📄 Generated 1,000 olympiad questions with a template engine — every answer computed by code, so the training data is correct by construction
🤖 Added linguistic variety with GPT-4o Structured Outputs (~1,240 records total, each with chain-of-thought reasoning)
🔥 Fine-tuned Qwen2.5-Math-1.5B with LoRA using Unsloth — 60 optimizer steps, minutes on a single GPU
🎮 Shipped a Gradio demo and published the adapter on Hugging Face

Biggest lessons: data quality beats data quantity, chain-of-thought supervision is what teaches *method* instead of guessing, and greedy decoding is the cheapest accuracy win for maths.

Full write-up with code 👇
[MEDIUM LINK]

Model: https://huggingface.co/anuranjany/grade6-math-assistant
Code: https://github.com/anuranjanyadav/maths-model
Try it (free Colab GPU): https://colab.research.google.com/github/anuranjanyadav/maths-model/blob/main/demo.ipynb

#MachineLearning #LLM #FineTuning #LoRA #HuggingFace #OpenSource #AIEducation #EdTech
