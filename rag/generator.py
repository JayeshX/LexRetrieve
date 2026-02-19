from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class IPCGenerator:
    """
    Generates grounded answers using retrieved IPC sections.
    """

    def __init__(self, model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )

    def generate(self, query: str, retrieved_docs: List[Dict]) -> str:
        context = self._build_context(retrieved_docs)
        prompt = self._build_prompt(query, context)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.2,
            do_sample=False
        )

        generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        # outputs = self.model.generate(
        #     **inputs,
        #     max_new_tokens=300,
        #     temperature=0.2,  # low temp = less hallucination
        #     do_sample=False
        # )
        
        # return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def _build_context(self, docs: List[Dict]) -> str:
        context_blocks = []
        for doc in docs:
            context_blocks.append(
                f"Section {doc['section_number']} - {doc['title']}:\n{doc['text']}\n"
            )
        return "\n".join(context_blocks)

    def _build_prompt(self, query: str, context: str) -> str:
        return f"""
You are a legal assistant.

Answer the user's question using ONLY the IPC sections provided below.
Do NOT invent laws.
If answer is not present in context, say:
"I cannot find this information in the IPC."

IPC Sections:
{context}

User Question:
{query}

Answer:
"""
