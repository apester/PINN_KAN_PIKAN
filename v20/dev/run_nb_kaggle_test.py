import json, sys
nb = json.load(open(sys.argv[1])); deadline = sys.argv[2]
g = {}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    src = ''.join(c['source']).replace('QUICK_TEST = False', 'QUICK_TEST = True').replace('DEADLINE_H = 11.5', f'DEADLINE_H = {deadline}')
    print(f'===== cell {i}', flush=True)
    exec(compile(src, f'cell{i}', 'exec'), g)
