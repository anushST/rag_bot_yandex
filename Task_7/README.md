# 1) Внести пробелы
```
python make_gaps.py --kb-dir ../Task_2/knowledge_base --purge
```

# 2) Пересобрать индекс
```
cd Task_3
python build_index.py --kb-dir ../Task_2/knowledge_base --out-dir ../Task_3/vector_store
```

# 3) Прогнать golden set + записать логи
```
python test_rag_bot.py --golden golden_questions.txt --log logs/task7_logs.jsonl --index-dir ../Task_3/vector_store
```

# 4) Быстро посмотреть аналитику
```
python analyze_task7_logs.py --log logs/task7_logs.jsonl
```
