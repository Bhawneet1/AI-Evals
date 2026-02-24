import mlflow
import openai
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
import dagshub
dagshub.init(repo_owner='bhawneetsingh59', repo_name='ML-FLOW-2', mlflow=True)

# --- CONFIGURATION: OPENROUTER ---
OPENROUTER_API_KEY = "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" # <--- REPLACE THIS
os.environ["OPENAI_API_KEY"] = OPENROUTER_API_KEY
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

MODEL_NAME = "meta-llama/llama-3-8b-instruct"
JUDGE_URI = f"openai:/{MODEL_NAME}" 
# ---------------------------------

eval_data = pd.DataFrame(
    {
        "question": [
            "What is MLflow?",
            "What is Spark?",
        ],
        "ground_truth": [
            "MLflow is an open-source platform for managing the end-to-end machine learning (ML) "
            "lifecycle. It was developed by Databricks, a company that specializes in big data and "
            "machine learning solutions. MLflow is designed to address the challenges that data "
            "scientists and machine learning engineers face when developing, training, and deploying "
            "machine learning models.",
            "Apache Spark is an open-source, distributed computing system designed for big data "
            "processing and analytics. It was developed in response to limitations of the Hadoop "
            "MapReduce computing model, offering improvements in speed and ease of use. Spark "
            "provides libraries for various tasks such as data ingestion, processing, and analysis "
            "through its components like Spark SQL for structured data, Spark Streaming for "
            "real-time data processing, and MLlib for machine learning tasks",
        ],
    }
)

mlflow.set_experiment("LLM Evaluation OpenRouter")

with mlflow.start_run():
    system_prompt = "Answer the following question in two sentences"
    
    # 1. Log the Model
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

    # 2. Evaluate
    results = mlflow.evaluate(
        logged_model_info.model_uri,
        eval_data,
        targets="ground_truth",
        model_type="question-answering",
        # --- THE FIX IS HERE ---
        evaluator_config={"col_mapping": {"inputs": "question"}}, 
        # -----------------------
        extra_metrics=[
            mlflow.metrics.genai.answer_similarity(model=JUDGE_URI)
        ]
    )
    
    print("Evaluation Metrics:")
    print(results.metrics)
    
    results.tables["eval_results_table"].to_csv("eval_results_openrouter.csv")
    print("Saved results to eval_results_openrouter.csv")