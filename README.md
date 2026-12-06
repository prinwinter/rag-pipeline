# RAG Pipeline

An interactive, one-screen picture of Retrieval-Augmented Generation. Real embeddings and an optional real LLM run in your browser.

![RAG Pipeline](screenshot.png)

## Run

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Press **1 Indexing**, then **2 Inference**. Click any picture to look inside it.

## Built with

- [Transformers.js](https://github.com/huggingface/transformers.js)
- [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) for embeddings
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct) as the LLM (optional, ≈790 MB)
- Corpus: Lilian Weng, [*LLM Powered Autonomous Agents*](https://lilianweng.github.io/posts/2023-06-23-agent/), fetched at run time
