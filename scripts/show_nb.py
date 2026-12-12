"""Печатает текстовые выходы ноутбука (для быстрой проверки)."""
import json
import sys

for i, c in enumerate(json.load(open(sys.argv[1]))['cells']):
    if c['cell_type'] != 'code':
        continue
    for o in c.get('outputs', []):
        if o.get('output_type') == 'error':
            print(f'[{i}] ERROR', o['ename'], o['evalue'])
        elif 'text' in o:
            print(f'[{i}]', ''.join(o['text'])[:3000])
        elif 'data' in o and 'text/plain' in o['data'] and 'image/png' not in o['data']:
            print(f'[{i}]', ''.join(o['data']['text/plain'])[:3000])
