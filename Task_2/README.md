Run to prepare data set.
```
python fandom_kb_builder.py \
  --api-base 'https://starwars.fandom.com/api.php' \
  --pages-file 'pages_starwars.txt' \
  --terms-map 'terms_map.json' \
  --out-dir 'knowledge_base'
```