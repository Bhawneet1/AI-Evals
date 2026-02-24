import mlflow
import openai
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION: OPENROUTER ---
# Your key is already set, just ensure it's valid
import dagshub
dagshub.init(repo_owner='bhawneetsingh59', repo_name='ML-FLOW-2', mlflow=True)

OPENROUTER_API_KEY = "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" 
os.environ["OPENAI_API_KEY"] = OPENROUTER_API_KEY
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

# We use the same model for both generation and judging to keep it simple/free
MODEL_NAME = "meta-llama/llama-3-8b-instruct"
JUDGE_URI = f"openai:/{MODEL_NAME}" 
# ---------------------------------

# 1. Prepare Data
# Note: "Faithfulness" usually requires a 'context' column. 
# We add a dummy context here so the metric doesn't crash, 
# but in real life, this would be your retrieved documents (RAG).
eval_data = pd.DataFrame(
    {
        "question": [
            "What is MLflow?",
            "What is Spark?",
        ],
        "ground_truth": [
            "MLflow is an open-source platform for managing the end-to-end machine learning lifecycle.",
            "Apache Spark is an open-source engine for large-scale data processing.",
        ],
        "context": [
            "MLflow is a tool for managing the ML lifecycle, created by Databricks.",
            "Apache Spark is a unified analytics engine for large-scale data processing.",
        ]
    }
)

mlflow.set_experiment("LLM Evaluation OpenRouter Full")

with mlflow.start_run():
    system_prompt = "Answer the following question in two sentences"
    
    # 2. Log the Model
    logged_model_info = mlflow.openai.log_model(
        model=MODEL_NAME,
        task=openai.chat.completions,
        artifact_path="model",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "{question}"},
        ],
    )

    print(f"Model logged to: {logged_model_info.model_uri}")

    # 3. Define the Metrics
    # We pass the JUDGE_URI to every GenAI metric so they all use OpenRouter
    genai_metrics = [
        mlflow.metrics.genai.answer_similarity(model=JUDGE_URI),
        mlflow.metrics.genai.answer_correctness(model=JUDGE_URI),
        mlflow.metrics.genai.answer_relevance(model=JUDGE_URI),
        mlflow.metrics.genai.faithfulness(model=JUDGE_URI),
    ]

    # Standard metrics (don't need an LLM judge)
    standard_metrics = [
        mlflow.metrics.toxicity(),
        mlflow.metrics.flesch_kincaid_grade_level(),
        mlflow.metrics.latency()
    ]

    # 4. Evaluate
    results = mlflow.evaluate(
        logged_model_info.model_uri,
        eval_data,
        targets="ground_truth",
        model_type="question-answering",
        # Map inputs -> question, and context -> context
        evaluator_config={
            "col_mapping": {
                "inputs": "question",
                "context": "context" 
            }
        },
        extra_metrics=genai_metrics + standard_metrics
    )
    
    print("\n--- Evaluation Metrics ---")
    print(results.metrics)
    
    # Save detailed table
    results.tables["eval_results_table"].to_csv("eval_results_full.csv")
    print("\nSaved detailed results to 'eval_results_full.csv'")