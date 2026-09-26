# GEN-AI Roadmap

A structured learning and portfolio roadmap for developing AI Engineer and Generative AI/LLM Engineer skills through concepts, projects, experiments, and deployment practice.

## Repository organization

```text
Learning/
├── Machine_Learning/Concepts and Projects
├── Neural_Networks/Concepts and Projects
├── GPU_Engineering/Concepts
└── NLP/Concepts

Data/
├── Raw/
└── ResumeShortlister/

Tools/AI_Assistants/
```

Keep lessons in the matching `Learning/<subject>/Concepts` directory, experiments in that subject's `Projects` directory, and datasets under `Data/`.

## Learning tracks

### Track A — AI Engineer

Covers Python and ML foundations, PyTorch, CNNs, NLP, computer vision, fine-tuning, MLOps, FastAPI inference services, and a multimodal document-intelligence capstone.

### Track B — GenAI and LLM Engineer

Covers transformers, tokenization, embeddings, RAG, prompt engineering, agents, LangChain, LlamaIndex, LangGraph, MCP, fine-tuning, quantization, evaluation, and production concerns.

## Shared foundations

- Python, OOP, file I/O, and virtual environments.
- Git and GitHub workflows.
- Linear algebra, probability, statistics, and SQL.
- Introductory scikit-learn workflows.
- Reproducible experiments and clear technical notes.

## GPU and lab practice

The roadmap documents NVIDIA DGX Spark as a lab environment for GPU validation, training and inference experiments, CPU/GPU comparisons, memory observations, and benchmark recording.

## Environment variables

Some examples read API credentials from environment variables. Set them locally rather than committing secrets:

```powershell
$env:NEWS_API_KEY = "your-news-api-key"
$env:DETECT_LANGUAGE_API_KEY = "your-detect-language-api-key"
```

## Portfolio expectations

Projects should explain the problem, data, model choice, architecture, trade-offs, evaluation results, setup, and deployment considerations. Keep each project focused on one problem and update its documentation as the implementation changes.

## Status

This repository is a learning roadmap and collection of study/project materials, not a single deployable application. Individual projects may have their own requirements and README files.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
