"""Reproduce the verified text and DSpark plans without loading a GPU."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from inputs import check, digest, pack, header, shard

BATCHES = ((2, 4, 17, 43, 47, 48), (3, *range(5, 14)), (14, 15, 16, *range(18, 25)),
           tuple(range(25, 35)), tuple(range(35, 43)))
COUNTS = (1611, 7962, 7956, 7954, 6364)
DRAFT = (44, 45, 46)
def rad_size(key, default):
    # Accept another build of the legacy files. Every tensor is still checked.
    return int(os.environ.get(key, default)) if os.environ.get('WANGA_FUNC_5') == '1' else default


SIZES = (rad_size('REDGUM_MAIN_RAD_SIZE', 689200123608),
         rad_size('REDGUM_DRAFT_RAD_SIZE', 8505274368))
PLAN_HASHES = ('a19a2ff12c6ce68668115899ad16934978d5f4d119a39cb31d64776f92adf340',
               '7cb5cf14ee44f2aa6f79b53424e59be95cf9b88a01a92bf726f3e32fd33ffae7')


def layers(batch):
    return [i-3 for i in batch if 3 <= i <= 42]


def selected(rows, number):
    block = layers(BATCHES[number])
    return {k for k, r in rows.items() if (r['layer'] in block if k.startswith('blk.') else number == 0)}


def dependencies(rows, names, mapping):
    return {mapping[p['tensor']] for n in names for p in rows[n]['pieces'] + rows[n]['scales']
            if p and p['tensor'] in mapping}


def generate(tools, inputs):
    data = tools/'converter-src/data'
    m = inputs.meta
    # The upstream script expects text-only configuration in its input directory.
    with tempfile.TemporaryDirectory(dir=m) as tmp:
        for orig, dest in [('text.json','config.json'), ('tokenizer.json','tokenizer.json')]:
            (Path(tmp)/dest).symlink_to(m/orig)
        flat = Path(tmp)/'flat.safetensors'
        subprocess.run([sys.executable, data/'engram_tables.py', tmp, flat], check=True)
        raw = header(flat)
        meta = json.loads(raw[8:])
        for name, width in [('layer_multipliers',4), ('head_vocab_sizes',24), ('head_offsets',24)]:
            t = meta['engram.'+name]
            check(t['shape'] == [2*width], 'Unexpected Engram table')
            t['shape'] = [2,width]
        side = m/'engram.safetensors'
        side.write_bytes(pack(meta) + flat.read_bytes()[len(raw):])
        check(digest(side) == '0d5be0cd82d004bb218e910e6d2bec172af45330b116d9f178b9a42006c5d3cf',
              'Engram table differs from reference. Use Python 3.12 with NumPy 2.2.6.')
    rules = (data/'recipes/deepseek41-ud-iq1s.recipe').read_text().splitlines()
    trunk = ['# DeepSeek 1214 text. Preserve original MXFP4 routed weights.',
             'per_layer_token_embd.weight cast dtype=bf16']
    draft = []
    for line in rules:
        if not line.strip() or line.startswith(('#','per_layer_token_embd.')) or '_exps.' in line:
            continue
        check(not re.search(r'iq[123]|q[123]_', line), 'Unsupported low-bit rule')
        (draft if re.match(r'dspark|blk\.4[0-2]\.', line) else trunk).append(line)
    for name, lines, expected in [
        ('main',trunk,'27c9b0b00768b56bbf0c3d4dfaafb80e0f363a0d60ee5e4d86d2a9307593274e'),
        ('draft',trunk+draft,'432424d69c6980294ab3e4891edfa7a54562a57a5bed24f6ca21ad88f51d1cfa')]:
        recipe = m/(name+'.recipe')
        recipe.write_text('\n'.join(lines)+'\n')
        check(digest(recipe) == expected, f'{name} recipe mismatch')


class Planner:
    def __init__(self, tools, inputs):
        self.tools = tools
        self.inputs = inputs
        self.root = inputs.root
        self.binary = tools/'converter-build/bin'
        check((self.binary/'rad-convert').is_file(), 'Run tools/conversion/build.py first')
        os.environ.update(RADIANCE_HOME=str(self.binary.parent/'radiance_home'),
                          OMP_WAIT_POLICY='passive', OPENBLAS_NUM_THREADS='1', TMPDIR=str(self.root))
        os.environ.setdefault('OMP_NUM_THREADS','8')

    def command(self, folder, draft=False):
        return [self.binary/'rad-convert',folder,'--arch','deepseek41','--recipe',
                self.inputs.meta/('draft.recipe' if draft else 'main.recipe'),
                '--add',self.inputs.meta/'engram.safetensors','--tokenizer',folder/'tokenizer.json',
                '--chat-template',folder/'chat_template.jinja','--max-ctx','8192',
                '--max-spec','5' if draft else '0','--cpu']

    def plan(self, folder, draft):
        path = folder/'mapping.jsonl'
        subprocess.run(self.command(folder,draft) + ['--plan-only','--sources',path,
                       '-o',folder/'unused.rad'],check=True)
        check(digest(path) == PLAN_HASHES[int(draft)], f'Unexpected tensor mapping in {path}')
        with path.open() as f:
            return {r['name']:r for r in map(json.loads,f)}

    def prepare(self):
        self.inputs.prepare()
        generate(self.tools,self.inputs)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            stage = Path(tmp)
            self.inputs.stage(stage,{})
            self.rows = self.plan(stage, False)
            mapping = json.loads((self.inputs.meta/'model.safetensors.index.json').read_text())['weight_map']
            rest = self.plan(stage, True)
        check(len(self.rows) == 31847 and all(rest.pop(k) == v for k,v in self.rows.items()),
              'Draft changes main weights')
        self.draft = rest
        check(len(rest) == 854 and dependencies(rest, rest, mapping) == set(map(shard,DRAFT)),
              'Unexpected DSpark inputs')
        seen = set()
        for i,batch in enumerate(BATCHES):
            names = selected(self.rows,i)
            check(len(names) == COUNTS[i] and not seen.intersection(names), 'Unexpected layer grouping')
            check(dependencies(self.rows,names,mapping) == set(map(shard,batch)), 'Unexpected sources')
            seen.update(names)
        check(seen == self.rows.keys(), 'Incomplete main mapping')
        print('Matched all 31,847 main and 854 draft mappings, including all five batch boundaries',flush=True)
