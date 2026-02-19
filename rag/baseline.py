from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class BaselineLLM:
    """
    LLM without retrieval (No RAG).
    Used for evaluation comparison.
    """

    def __init__(self, model_name="meta-llama/Meta-Llama-3-8B-Instruct"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )

    def generate(self, query: str) -> str:
        prompt = f"""
You are a legal assistant knowledgeable about Indian law.

Answer the following question clearly and concisely:

Question:
{query}

Answer:
"""

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,  # higher temp = more natural baseline
            do_sample=True
        )

        generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
