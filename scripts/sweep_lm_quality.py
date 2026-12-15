# -*- coding: utf-8 -*-
"""LM 质量杠杆扫描：在保留 SGC 主干与便宜性前提下，把开启相位谱通路的
val_loss 拉到追平/优于纯 SGC。

复用已 pack 的语料目录，逐组 override 跑同 seed / 同 token 预算的训练，
打印 val_loss / wall / params，并给出与基线臂的差值。
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'configs/ci/tiny.yaml'
PHASE = 'configs/ci/tiny_phase.yaml'


def parse_done(log):
    for line in log.read_text(encoding='utf-8').splitlines():
        if line.startswith('[train] DONE'):
            return json.loads(line.split(' ', 2)[2])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--seq-len', type=int, default=128)
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--out', required=True)
    ap.add_argument('--grid', required=True, help='JSON 文件: [[name, [overrides]], ...]')
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    grid = json.loads(Path(args.grid).read_text())
    env = dict(os.environ)
    tl = Path('/var/lib/yb-home/.local/lib/python3.12/site-packages/torch/lib')
    if tl.is_dir():
        env['LD_LIBRARY_PATH'] = str(tl) + os.pathsep + env.get('LD_LIBRARY_PATH', '')

    common = ['--data-dir', args.data, '--seq-len', str(args.seq_len),
              '--max-steps', str(args.steps), '--micro-batch', '4',
              '--eval-every', '25', '--eval-batches', '8', '--log-every', '50',
              '--dtype', 'fp32', '--lr', '3e-4', '--warmup', '20',
              '--seed', str(args.seed)]

    rows = []
    for item in grid:
        # 显式第三项可指定 config；缺省时只有名字恰为 "sgc" 用纯 SGC 夹具，
        # 其余用相位谱夹具。早期版本只按名字猜，导致 "sgc_m32" 这类臂
        # 实际跑成 sgc-phase 默认档（内容通路全开），造成误归因。
        name, ov = item[0], item[1]
        cfg = item[2] if len(item) > 2 else (BASE if name == 'sgc' else PHASE)
        log = out / f'{name}.log'
        cmd = [sys.executable, '-m', 'simplcore.core.train', '--config', cfg] + common
        if ov: cmd += ['--override'] + ov
        cmd += ['--out-dir', str(out / name)]
        with log.open('w', encoding='utf-8') as fh:
            r = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
        if r.returncode != 0:
            print(f'{name:<26} FAILED rc={r.returncode}  {log.read_text()[-800:]}', flush=True)
            continue
        d = parse_done(log)
        rows.append((name, d))
        print(f'{name:<26} val={d["best_val_loss"]:.4f}  wall={d["wall_s"]:6.1f}s  '
              f'params={d["params"]}  tokens={d["tokens"]}', flush=True)

    if rows:
        b = dict(rows).get('sgc')
        if b:
            print('\n=== 相对纯 SGC 基线 Δval（负 = 更好）===')
            for n, d in rows:
                print(f'  {n:<26} Δ={d["best_val_loss"]-b["best_val_loss"]:+.4f}')
    print('\n=== JSON ===')
    print(json.dumps({n: d for n, d in rows}, ensure_ascii=False))


if __name__ == '__main__':
    raise SystemExit(main())
