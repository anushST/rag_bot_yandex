```
pip install langchain langchain-community faiss-cpu sentence-transformers
python build_index.py --kb-dir ../Task_2/knowledge_base --out-dir vector_store
```

```
python query_index.py --index-dir vector_store --q 'What is a prism-saber and who uses it?' --k 5
python query_index.py --index-dir vector_store --q 'What was Directive 73 and what did it trigger?' --k 5
python query_index.py --index-dir vector_store --q 'Explain the slip-core used for travel.' --k 5
```