import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rag.baseline import BaselineLLM

model = BaselineLLM()

query = "how much an offender can be fine can be extended for?"

answer = model.generate(query)

print("\n=== BASELINE OUTPUT ===\n")
print(answer)
