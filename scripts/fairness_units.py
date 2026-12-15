# -*- coding: utf-8 -*-
"""多语言公平性静态对照：byte256（无tokenize）vs 学习式词表/子词切分。

指标（6 种文字系统，UD 树库）：
  OOV%        —— 不在词表里的单元占比
  tokens/char —— 每 Unicode 字符消耗的 token 数（"token 税"）
  CV          —— 各语言 tokens/char 的变异系数（跨语言公平性）
byte256 的 OOV 恒为 0 且没有学习过程；它的 token 税纯粹由 UTF-8 决定，
不存在"按训练语料频率偏向某些语言"的词表偏差。
"""
import collections, json, re, sys
import numpy as np
from pathlib import Path
RUNS = Path('/data/workspace/runs')
LANGS = ['en','fr','hi','zh','ar','ja']

def sents(l):
    out=[]
    with open(RUNS/f'{l}.conllu',encoding='utf-8',errors='ignore') as f:
        for line in f:
            if line.startswith('# text = '): out.append(line[9:].strip())
    return out[:1200]

def word_toks(s):
    return [t for t in re.findall(r'[A-Za-zÀ-ÿĀ-ॿ一-鿿぀-ヿا-يа-я]+|[0-9]+|[^\s\w]', s) if t.strip()]

def main():
    D={l:sents(l) for l in LANGS}
    # pooled 训练语料（各语言等量句数，避免单一语言主导）
    pool=[]
    for l in LANGS: pool+=D[l][:800]
    charc=collections.Counter(c for s in pool for c in s)
    wordc=collections.Counter(t for s in pool for t in word_toks(s))
    out={'protocol':'6 UD treebanks, 1200 sentences/lang, pooled train 800 sent/lang, 400 sent/lang held out',
         'arms':{}}
    def report(name, tokf, vocab):
        rec={}
        for l in LANGS:
            ss=D[l][800:]; toks=[x for s in ss for x in tokf(s)]
            oov=sum(1 for x in toks if x not in vocab)/max(len(toks),1)
            chars=sum(len(s) for s in ss)
            rec[l]={'oov_pct':round(100*oov,3),'tokens_per_char':round(len(toks)/max(chars,1),3)}
        v=[r['tokens_per_char'] for r in rec.values()]
        rec['_summary']={'oov_max':round(max(r['oov_pct'] for r in rec.values() if isinstance(r,dict)),3),
                         'oov_spread':round(max(r['oov_pct'] for r in rec.values())-min(r['oov_pct'] for r in rec.values()),3),
                         'tax_mean':round(float(np.mean(v)),3),
                         'tax_cv':round(float(np.std(v)/np.mean(v)),3)}
        return rec
    out['arms']['byte256_no_tokenize']=report('byte256',lambda s:list(s.encode('utf-8')),set(range(256)))
    for V in (256,1024,4096):
        cv=set(t for t,_ in charc.most_common(V))
        out['arms'][f'learned_char_v{V}']=report('char',lambda s:list(s),cv)
        wv=set(t for t,_ in wordc.most_common(V))
        out['arms'][f'learned_word_v{V}']=report('word',word_toks,wv)
    json.dump(out,open(RUNS/'fairness_units.json','w'),ensure_ascii=False,indent=2)
    for k,v in out['arms'].items():
        print(k,v['_summary'])
main()
