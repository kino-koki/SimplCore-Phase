# -*- coding: utf-8 -*-
"""真 UTF-8 字节语料打包：1 字节 = 1 token (id=byte+1)，无 tokenizer / 无 OOV。

修正上一版的编码周期伪影：上一版把字节映射成 U+0100+c 再编码回 UTF-8，
每个原始字节变成固定 2 字节（高半恒 0xC4/0xC5），r=2 的层级池化正好对齐
这个周期 → 虚假的 0.1996 bpb。本脚本直接读写原始字节流，无二次编码。
"""
import json, random, sys
import numpy as np
from pathlib import Path
RUNS = Path('/data/workspace/runs')
LANGS = ['en','fr','hi','zh','ar','ja']

def sentences(lang):
    f = RUNS / f'{lang}.conllu'
    out = []
    with open(f, encoding='utf-8', errors='ignore') as fh:
        for l in fh:
            if l.startswith('# text = '):
                s = l[9:].strip().encode('utf-8')
                if 20 <= len(s) <= 400: out.append(s)
    return out

def main():
    out = RUNS / 'true_bytes'; out.mkdir(exist_ok=True)
    rng = random.Random(0)
    tr, te = [], []
    for l in LANGS:
        s = sentences(l); rng.shuffle(s)
        cut = int(len(s)*0.9)
        tr += s[:cut]; te += s[cut:]
        bytecount = sum(map(len, s[:cut]))
        print(l, 'sents', len(s), 'train bytes', bytecount,
              'bytes/char', round(bytecount/max(1,sum(len(x.decode('utf-8','ignore')) for x in s[:cut])), 3))
    rng.shuffle(tr); rng.shuffle(te)
    def write(sp, docs, seq=256):
        b = b'\n'.join(docs)
        a = np.frombuffer(b[: (len(b)//seq)*seq], dtype=np.uint8).astype('<u4') + 1
        w = a.reshape(-1, seq)
        (out/f'{sp}.bin').write_bytes(w.astype('<u4').tobytes())
        return {'n_tokens': int(w.size), 'windows': int(w.shape[0]),
                'files': [{'path': f'{sp}.bin', 'n_tokens': int(w.size), 'windows': int(w.shape[0])}]}
    meta = {'splits': {'train': write('train', tr), 'test': write('test', te)},
            'seq_len': 256, 'vocab_size': 256,
            'tokenizer': {'kind': 'byte256', 'eos_id': 0, 'vocab_file': 'vocab.json'}}
    json.dump(meta, open(out/'index.json','w'))
    json.dump({'kind':'byte256','size':256,'eos_id':0,'note':'id = raw utf-8 byte + 1'}, open(out/'vocab.json','w'))
    print('train windows', meta['splits']['train']['windows'], 'test', meta['splits']['test']['windows'])
main()
