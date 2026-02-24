import os
import torch
import requests
from sentence_transformers import SentenceTransformer, util
from datasets import Dataset

# =====================================================
# 1️⃣ CONFIGURATION
# =====================================================

OPENROUTER_API_KEY = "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"

# OpenRouter works via OpenAI-compatible API
os.environ["OPENAI_API_KEY"] = OPENROUTER_API_KEY
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

MODEL_NAME = "meta-llama/llama-3-8b-instruct"

# =====================================================
# 2️⃣ RETRIEVAL SETUP
# =====================================================

retrieval_model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "The sky is blue due to Rayleigh scattering of sunlight in the atmosphere.",
    "Love is in the air.",
    "The quick brown fox jumps over the lazy dog.",
    "To be or not to be, that is the question.",
]

document_embeddings = retrieval_model.encode(documents, convert_to_tensor=True)

def retrieve_context(query, top_k=2):
    query_embedding = retrieval_model.encode(query, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(query_embedding, document_embeddings)[0]
    top_indices = torch.topk(scores, k=top_k).indices.tolist()
    return [documents[i] for i in top_indices]

# =====================================================
# 3️⃣ OPENROUTER GENERATION
# =====================================================

def call_openrouter(prompt):
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 200
        }
    )

    if response.status_code != 200:
        raise Exception(response.text)

    return response.json()["choices"][0]["message"]["content"]

# =====================================================
# 4️⃣ RAG PIPELINE
# =====================================================

def rag_pipeline(question):
    contexts = retrieve_context(question)
    context_text = " ".join(contexts)

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context_text}

Question:
{question}
"""

    answer = call_openrouter(prompt)
    return answer, contexts

# =====================================================
# 5️⃣ RUN QUERY
# =====================================================

question = "Why is the sky blue?"
generated_answer, retrieved_contexts = rag_pipeline(question)

print("\nGenerated Answer:\n", generated_answer)
print("\nRetrieved Contexts:\n", retrieved_contexts)

# =====================================================
# 6️⃣ PREPARE DATASET FOR RAGAS
# =====================================================

ground_truth = "The sky appears blue because shorter wavelengths scatter more due to Rayleigh scattering in the atmosphere."

dataset = Dataset.from_dict({
    "question": [question],
    "answer": [generated_answer],
    "contexts": [retrieved_contexts],
    "ground_truth": [ground_truth],
})

# =====================================================
# 7️⃣ RAGAS EVALUATION (RAGAS 0.4.x CORRECT)
# =====================================================

from ragas import evaluate
from ragas.metrics import (
    AnswerCorrectness,
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    AnswerRelevancy,
)

# ⭐ Correct judge for RAGAS 0.4.x
# from ragas.llms import LlamaCpp
from langchain_openai import ChatOpenAI

evaluation_llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

result = evaluate(
    dataset,
    metrics=[
        AnswerCorrectness(),
        Faithfulness(),
        ContextPrecision(),
        ContextRecall(),
        AnswerRelevancy(),
    ],
    llm=evaluation_llm,
)

print("\n========= RAGAS SCORES =========")
print(result)

# =====================================================
# 8️⃣ OPTIONAL: ANSWER SIMILARITY (MANUAL)
# =====================================================

embedder = SentenceTransformer("all-MiniLM-L6-v2")

gt_emb = embedder.encode(ground_truth, convert_to_tensor=True)
ans_emb = embedder.encode(generated_answer, convert_to_tensor=True)

similarity = util.cos_sim(gt_emb, ans_emb).item()

print("\nAnswer Similarity (Manual):", round(similarity, 4))
