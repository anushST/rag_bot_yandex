import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', default='logs/task7_logs.jsonl')
    return ap.parse_args()


def main():
    args = parse_args()
    p = Path(args.log)
    rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]

    total = len(rows)
    ok = sum(1 for r in rows if r.get('success'))
    fail = total - ok

    reasons = Counter()
    for r in rows:
        if r.get('success'):
            continue
        exp = r.get('expected')
        ans = (r.get('answer_preview') or '').strip()
        if exp == 'answer' and ans == 'Я не знаю':
            reasons['expected_answer_got_idk'] += 1
        elif exp == 'no_answer' and ans != 'Я не знаю':
            reasons['expected_idk_got_answer'] += 1
        else:
            reasons['format_or_short_answer'] += 1

    print(f'total={total} ok={ok} fail={fail}')
    print('fail_reasons:')
    for k, v in reasons.most_common():
        print(f'- {k}: {v}')

    weak = [
        r for r in rows
        if r.get('best_score') is not None and r.get('best_overlap') is not None
        and (r['best_score'] > 0.6 or r['best_overlap'] < 0.03)
    ]
    if weak:
        print('\nweak_retrieval_examples:')
        for r in weak[:5]:
            print(f'- {r["question"]} score={r["best_score"]} overlap={r["best_overlap"]}')


if __name__ == '__main__':
    main()
