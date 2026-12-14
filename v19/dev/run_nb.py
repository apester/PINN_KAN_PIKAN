import json, sys
nb = json.load(open(sys.argv[1]))
g = {}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    src = ''.join(c['source']).replace('QUICK_TEST = False', 'QUICK_TEST = True')
    print(f'===== cell {i}', flush=True)
    exec(compile(src, f'cell{i}', 'exec'), g)
