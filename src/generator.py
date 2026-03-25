from openai import OpenAI
import os

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")  # use env variable
)

def generate_answer(context, query):
    prompt = f"""
Answer ONLY using the given context.
If the answer is not in the context, say "Not found in context".

Context:
{context}

Question:
{query}
"""

    completion = client.chat.completions.create(
        model="qwen/qwen2.5-7b-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,      # IMPORTANT for research consistency
        top_p=0.7,
        max_tokens=512,
        stream=False        # keep False for now (simpler)
    )

    return completion.choices[0].message.content