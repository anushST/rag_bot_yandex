import argparse
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def ollama_chat(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    num_predict: int = 420,
    top_p: float = 0.9,
    base_url: str = 'http://localhost:11434',
) -> str:
    url = f'{base_url.rstrip("/")}/api/chat'
    payload = {
        'model': model,
        'messages': messages,
        'think': False,
        'options': {
            'temperature': temperature,
            'num_predict': num_predict,
            'top_p': top_p,
        },
        'stream': False,
    }
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()
    msg = (data.get('message') or {}).get('content') or ''

    return msg.strip()


def load_vector_store(index_dir: Path, embed_model: str) -> FAISS:
    emb = HuggingFaceEmbeddings(
        model_name=embed_model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    return FAISS.load_local(str(index_dir), emb, allow_dangerous_deserialization=True)


def normalize_query(q: str) -> str:
    q = q.strip()
    q = re.sub(r'\s+', ' ', q)
    return q


def tokenize(s: str) -> List[str]:
    s = s.lower()
    s = re.sub(r'[^a-z0-9а-яё]+', ' ', s, flags=re.IGNORECASE)
    return [t for t in s.split() if len(t) >= 3]


def lexical_overlap(a: str, b: str) -> float:
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta))


def retrieve_context(
    vs: FAISS,
    query: str,
    k: int,
    max_dist: float,
    min_overlap: float,
) -> Tuple[List[Dict], bool]:
    results = vs.similarity_search_with_score(query, k=k)

    ctx: List[Dict] = []
    for i, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata or {}
        content = (doc.page_content or '').strip()
        ov = lexical_overlap(query, content[:900])

        ctx.append({
            'sid': f'S{i}',
            'score': float(score),
            'overlap': float(ov),
            'source': meta.get('source', ''),
            'title': meta.get('title', ''),
            'chunk_id': meta.get('chunk_id', ''),
            'text': content,
        })

    if not ctx:
        return [], True

    best = ctx[0]
    weak = (best['score'] > max_dist) or (best['overlap'] < min_overlap)
    return ctx, weak


def format_context_blocks(ctx: List[Dict], max_chars_per_chunk: int = 1200) -> str:
    blocks: List[str] = []
    for c in ctx:
        text = c['text']
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + '…'

        header = (
            f'[{c["sid"]}] source={c["source"]} '
            f'chunk_id={c["chunk_id"]} title={c["title"]} score={c["score"]:.4f}'
        )
        blocks.append(header + '\n' + text)

    return '\n\n'.join(blocks).strip()


def build_few_shot(vs: FAISS) -> str:
    """
    Few-shot примеры НЕ «из головы»: вопросы фиксированные, ответы будут
    строиться только из найденного CONTEXT при запуске (или "Я не знаю").
    """
    return (
        'Q: What is a prism-saber and what is it used for?\n'
        'A: (Answer strictly from CONTEXT, cite [S1]/[S2], or say "Я не знаю")\n\n'
        'Q: What was Directive 73 and what did it trigger?\n'
        'A: (Answer strictly from CONTEXT, cite [S1]/[S2], or say "Я не знаю")'
    )


def build_messages(query: str, context_text: str, few_shot_text: str) -> List[Dict[str, str]]:
    system = (
        'Ты RAG-бот для закрытой базы знаний.\n'
        'Правила:\n'
        '1) Отвечай ТОЛЬКО на основе CONTEXT. Никаких знаний вне CONTEXT.\n'
        '2) Если ответа в CONTEXT нет или он недостаточен — напиши ровно: "Я не знаю".\n'
        '3) Используй few-shot как шаблон поведения.\n'
        '4) Chain-of-Thought в безопасном формате: выведи "Шаги" (2–4 пункта),\n'
        '   но только как краткие, источнико-ориентированные выводы со ссылками [Sx].\n'
        '5) Итоговый формат ответа:\n'
        '   Шаги:\n'
        '   1. ... [Sx]\n'
        '   2. ... [Sy]\n'
        '   Ответ: ...\n'
        '   Источники: [Sx] ..., [Sy] ...\n'
    )

    user = (
        f'FEW-SHOT:\n{few_shot_text}\n\n'
        f'CONTEXT:\n{context_text}\n\n'
        f'Q: {query}\n'
        'A:'
    )

    return [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': user},
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Console RAG bot (FAISS + HF embeddings + Ollama Cloud model).')
    p.add_argument('--index-dir', default='vector_store', help='FAISS index directory (from Task 3)')
    p.add_argument('--embed-model', default='sentence-transformers/all-MiniLM-L6-v2', help='Embedding model')
    p.add_argument('--ollama-model', default='kimi-k2.5:cloud', help='Ollama model name')
    p.add_argument('--ollama-url', default='http://localhost:11434', help='Ollama base URL')
    p.add_argument('--k', type=int, default=5, help='Top-k chunks')
    p.add_argument('--max-dist', type=float, default=0.6, help='If best distance > this => "Я не знаю"')
    p.add_argument('--min-overlap', type=float, default=0.03, help='Min lexical overlap for best chunk')
    p.add_argument('--warmup', action='store_true', help='Call model once on start (useful for first-run latency)')
    return p.parse_args()


def main() -> None:
    args = parse_args()

    index_dir = Path(args.index_dir)
    if not index_dir.exists():
        print(f'Index dir not found: {index_dir.resolve()}', file=sys.stderr)
        sys.exit(1)

    print('Loading vector store...')
    vs = load_vector_store(index_dir=index_dir, embed_model=args.embed_model)

    if args.warmup:
        try:
            print('Warming up model...')
            _ = ollama_chat(
                model=args.ollama_model,
                messages=[{'role': 'user', 'content': 'Say OK.'}],
                temperature=0.0,
                num_predict=20,
                base_url=args.ollama_url,
            )
        except Exception as e:
            print(f'Warmup failed: {e}', file=sys.stderr)

    few_shot_text = build_few_shot(vs)

    print('\n=== RAG REPL ready ===')
    print('Type your question. Type /exit to quit.\n')

    while True:
        try:
            q = input('> ')
        except (EOFError, KeyboardInterrupt):
            print('\nBye.')
            break

        q = normalize_query(q)
        if not q:
            continue
        if q in {'/exit', '/quit'}:
            print('Bye.')
            break

        ctx, weak = retrieve_context(
            vs=vs,
            query=q,
            k=args.k,
            max_dist=args.max_dist,
            min_overlap=args.min_overlap,
        )

        if weak:
            print('\nЯ не знаю\n')
            continue

        context_text = format_context_blocks(ctx)
        messages = build_messages(query=q, context_text=context_text, few_shot_text=few_shot_text)

        try:
            t0 = time.time()
            answer = ollama_chat(
                model=args.ollama_model,
                messages=messages,
                temperature=0.2,
                num_predict=420,
                base_url=args.ollama_url,
            )
            _ = t0
        except requests.HTTPError as e:
            # Частый кейс для cloud: не залогинены
            print(f'\nLLM call failed: {e}\n')
            print('Если это cloud-модель, выполните: ollama signin\n')
            continue

        print('\n' + answer.strip() + '\n')


if __name__ == '__main__':
    main()
