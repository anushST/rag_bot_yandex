```
pip install langchain langchain-community langchain-text-splitters faiss-cpu sentence-transformers requests
```

```
ollama signin
ollama pull kimi-k2.5:cloud
```

```
python rag_repl.py --index-dir ../Task_3/vector_store --ollama-model kimi-k2.5:cloud --warmup
```


После запуска попробуй 3–5 вопросов из вашей «подменённой» вселенной, например:
- `What is a prism-saber and who uses it?`
- `Who is arin-kestarin.`
- `What happened during Directive 73?`

И 1–2 вопроса вне базы (чтобы получить «Я не знаю»), например:
- `What is the capital of France?`
- `How do I configure Kubernetes ingress?`