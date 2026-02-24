import os
import torch
import requests
import pandas as pd
import mlflow
import dagshub

from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv

load_dotenv()

# =====================================================
# DAGSHUB + MLFLOW SETUP
# =====================================================

dagshub.init(
    repo_owner="bhawneetsingh59",
    repo_name="ML-FLOW-2",
    mlflow=True
)

mlflow.set_experiment("RAG Evaluation OpenRouter")

# =====================================================
# CONFIGURATION
# =====================================================

OPENROUTER_API_KEY = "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"

os.environ["OPENAI_API_KEY"] = OPENROUTER_API_KEY
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

MODEL_NAME = "meta-llama/llama-3-8b-instruct"
JUDGE_URI = f"openai:/{MODEL_NAME}"

# =====================================================
# RETRIEVAL SETUP
# =====================================================

retrieval_model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "The sky is blue due to Rayleigh scattering of sunlight in the atmosphere.",
    "Love is in the air.",
    "The quick brown fox jumps over the lazy dog.",
    "To be or not to be, that is the question.",
]

document_embeddings = retrieval_model.encode(
    documents,
    convert_to_tensor=True
)

def retrieve_context(query, top_k=2):
    query_embedding = retrieval_model.encode(query, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(query_embedding, document_embeddings)[0]
    top_indices = torch.topk(scores, k=top_k).indices.tolist()
    return [documents[i] for i in top_indices]

# =====================================================
# OPENROUTER GENERATION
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
                {"role": "system", "content": "You are helpful AI."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 200,
        },
    )

    return response.json()["choices"][0]["message"]["content"]

# =====================================================
# RAG PIPELINE
# =====================================================

def rag_pipeline(question):
    contexts = retrieve_context(question)
    context_text = " ".join(contexts)

    prompt = f"""
Answer using ONLY the context.

Context:
{context_text}

Question:
{question}
"""

    answer = call_openrouter(prompt)
    return answer, contexts

# =====================================================
# RUN + LOG + EVALUATE WITH MLFLOW
# =====================================================

question = "Why is the sky blue?"
ground_truth = (
    "The sky appears blue because shorter wavelengths scatter more "
    "due to Rayleigh scattering in the atmosphere."
)

with mlflow.start_run():

    # --- Run RAG ---
    generated_answer, contexts = rag_pipeline(question)

    print("Answer:", generated_answer)
    print("Contexts:", contexts)

    # Log inputs
    mlflow.log_param("question", question)
    mlflow.log_param("retrieved_contexts", contexts)

    # =====================================================
    # CREATE EVAL DATASET
    # =====================================================

    eval_data = pd.DataFrame(
        {
            "question": [question],
            "prediction": [generated_answer],
            "ground_truth": [ground_truth],
        }
    )

    # =====================================================
    # EVALUATE WITH MLFLOW
    # =====================================================

    results = mlflow.evaluate(
        data=eval_data,
        targets="ground_truth",
        predictions="prediction",
        model_type="question-answering",
        evaluator_config={
            "col_mapping": {
                "inputs": "question"
            }
        },
        extra_metrics=[
            mlflow.metrics.genai.answer_similarity(model=JUDGE_URI)
        ],
    )


    print("\n===== MLFLOW METRICS =====")
    print(results.metrics)

    results.tables["eval_results_table"].to_csv(
        "rag_eval_results.csv"
    )
