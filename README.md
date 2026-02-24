# AI-Evals: Advanced LLM Evaluation & RAG Framework

This repository contains comprehensive implementations of **LLM evaluation systems** using industry-leading tools: **MLflow**, **RAGAS**, and **LangSmith**. Additionally, it includes a complete **Data Structure & Algorithm (DSA) RAG** system with optimized ingestion and query pipelines.

## 🎯 Project Overview

This project demonstrates:
- **Multi-framework LLM Evaluation** using MLflow, RAGAS, and LangSmith
- **RAG (Retrieval-Augmented Generation) Pipeline** with semantic search
- **ML Experiment Tracking** and model versioning with MLflow
- **Advanced Metrics** for answer quality, relevance, and faithfulness
- **Integration with DagShub** for collaborative ML tracking

## 📁 Repository Structure

```
AI-Evals/
├── RAGAS.py                    # RAGAS-based RAG evaluation
├── test.py                     # MLflow basic LLM evaluation
├── test2.py                    # MLflow comprehensive evaluation with multiple metrics
├── test3.py                    # MLflow RAG evaluation pipeline
├── eval_results_openrouter.csv # Evaluation results from test.py
├── eval_results_full.csv       # Comprehensive evaluation results from test2.py
├── rag_eval_results.csv        # RAG pipeline evaluation results
├── mlflow.db                   # MLflow experiment tracking database
└── requirements.txt            # Project dependencies
```

## 🚀 Key Features

### 1. **MLflow Integration**
- Model logging and artifact management
- Experiment tracking and comparison
- Built-in evaluation metrics
- Integration with DagShub for remote tracking

### 2. **RAGAS Evaluation Framework**
- **Faithfulness**: Measures if the answer is grounded in retrieved context
- **Answer Correctness**: Compares generated answer with ground truth
- **Context Precision**: Evaluates relevance of retrieved documents
- **Context Recall**: Measures completeness of context retrieval
- **Answer Relevancy**: Assesses if answer directly addresses the question

### 3. **RAG Pipeline**
- Semantic retrieval using Sentence Transformers (all-MiniLM-L6-v2)
- Vector similarity search with cosine similarity
- Context augmentation for LLM generation
- PyTorch-based embedding computation

### 4. **LLM Integration**
- **OpenRouter API** for model access
- Support for Llama 3 8B Instruct model
- OpenAI-compatible API interface
- Flexible temperature and token configuration

## 📋 Components Description

### RAGAS.py
Complete RAGAS evaluation workflow:
```python
# Features:
- Document embedding and retrieval
- RAG pipeline implementation
- Multi-metric evaluation
- Manual answer similarity computation
- Results logging and analysis
```

### test.py
Basic MLflow evaluation setup:
```python
# Evaluates:
- Answer Similarity metric
- Logs OpenRouter Llama 3 model
- Tracks QA evaluation results
- Exports metrics to CSV
```

### test2.py
Comprehensive MLflow evaluation:
```python
# Includes:
- Answer Similarity
- Answer Correctness
- Answer Relevance
- Faithfulness (requires context)
- Toxicity detection
- Flesch-Kincaid readability score
- Latency tracking
```

### test3.py
End-to-end RAG evaluation:
```python
# Workflow:
- Question input
- Document retrieval
- Context-augmented answer generation
- MLflow metric evaluation
- Results export
- Integration with DagShub
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- API keys for OpenRouter

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Environment Configuration
Create a `.env` file with your API keys:
```env
OPENROUTER_API_KEY=your_api_key_here
DAGSHUB_REPO_OWNER=your_username
DAGSHUB_REPO_NAME=your_repo
```

## 📊 Dependencies

- **langchain** / **langchain-openai**: LLM orchestration
- **mlflow**: Experiment tracking and model registry
- **ragas**: RAG evaluation framework
- **sentence-transformers**: Semantic embeddings
- **torch**: Deep learning framework
- **pandas**: Data manipulation
- **dagshub**: Collaborative ML tracking
- **fastapi**: API development

## 🎓 Usage Examples

### Running RAGAS Evaluation
```bash
python RAGAS.py
```
Outputs: RAGAS scores for all metrics + answer similarity

### Running MLflow Basic Evaluation
```bash
python test.py
```
Outputs: `eval_results_openrouter.csv` with answer similarity scores

### Running Comprehensive MLflow Evaluation
```bash
python test2.py
```
Outputs: `eval_results_full.csv` with 7+ evaluation metrics

### Running RAG + MLflow Evaluation
```bash
python test3.py
```
Outputs: `rag_eval_results.csv` with RAG-specific metrics

## 📈 Evaluation Metrics

| Metric | Description | Used In |
|--------|-------------|---------|
| **Answer Similarity** | Cosine similarity between generated and ground truth | RAGAS, MLflow |
| **Answer Correctness** | LLM-based correctness evaluation | RAGAS, MLflow |
| **Faithfulness** | Checks if answer is grounded in context | RAGAS, MLflow |
| **Context Precision** | Relevance of retrieved documents | RAGAS |
| **Context Recall** | Coverage of relevant information in context | RAGAS |
| **Answer Relevance** | How well answer addresses the question | RAGAS |
| **Toxicity** | Detects harmful content | MLflow |
| **Flesch-Kincaid Grade** | Readability score | MLflow |
| **Latency** | Response time measurement | MLflow |

## 🔄 RAG Pipeline Architecture

```
User Query
    ↓
Embedding (Sentence Transformer)
    ↓
Semantic Search (Cosine Similarity)
    ↓
Document Retrieval (Top-K)
    ↓
Context Augmentation
    ↓
LLM Generation (OpenRouter)
    ↓
Answer Output
    ↓
Evaluation (RAGAS/MLflow)
    ↓
Metrics & Logging
```

## 📊 Output Files

- **eval_results_openrouter.csv**: Basic evaluation results
- **eval_results_full.csv**: Comprehensive metrics with toxicity and readability
- **rag_eval_results.csv**: RAG-specific evaluation results
- **mlflow.db**: Local MLflow tracking database

## 🔌 Integration with DagShub

All experiments are logged to DagShub for collaborative tracking:
```python
dagshub.init(
    repo_owner='bhawneetsingh59',
    repo_name='ML-FLOW-2',
    mlflow=True
)
```

Access your experiments: https://dagshub.com/bhawneetsingh59/ML-FLOW-2

## 💡 Advanced Features

### Semantic Retrieval
Uses `all-MiniLM-L6-v2` for efficient, high-quality embeddings
- Lightweight (~80MB)
- 384-dimensional embeddings
- PyTorch tensor support
- Cosine similarity optimization

### Custom LLM Judge
Configurable judge model for evaluation metrics:
```python
JUDGE_URI = f"openai:/{MODEL_NAME}"
evaluation_llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)
```

## 📝 Example Results

From `rag_eval_results.csv`:
```
Question: Why is the sky blue?
Ground Truth: The sky appears blue because shorter wavelengths scatter more due to Rayleigh scattering...
Generated Answer: [LLM-generated response]
Answer Similarity: [score]
Evaluation Metrics: [comprehensive scores]
```

## 🤝 Contributing

Feel free to extend this framework with:
- Additional evaluation metrics
- New retrieval strategies
- Different LLM providers
- Enhanced RAG techniques
- Custom evaluation pipelines

## 📚 Resources

- [MLflow Documentation](https://mlflow.org)
- [RAGAS Framework](https://github.com/explodinggradients/ragas)
- [LangChain Documentation](https://python.langchain.com)
- [OpenRouter API](https://openrouter.ai)
- [Sentence Transformers](https://www.sbert.net/)

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**Bhawneet Singh**

---

**Last Updated**: 2026-02-24 15:58:21

For questions, issues, or collaboration opportunities, please open an issue or contact the maintainer.