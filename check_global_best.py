#!/usr/bin/env python3
"""on_fit_start 경로 로직 시뮬레이션 — GlobalBest 미출력 원인 파악"""
import os, re, glob as glob_module

# trainer.log_dir 가능한 값들
candidates = [
    '/teamspace/lightning_storage/mini-genie/log/genie-tokenizer/version_18',
    '/teamspace/lightning_storage/mini-genie/log/genie-tokenizer/version_17',
    '/teamspace/lightning_storage/mini-genie/log/genie-tokenizer',
]

for log_dir in candidates:
    parent = os.path.dirname(os.path.dirname(log_dir))
    pattern = os.path.join(parent, 'version_*/checkpoints/best-*.ckpt')
    files = glob_module.glob(pattern)
    print(f'log_dir: {log_dir}')
    print(f'  dirname x2: {parent}')
    print(f'  pattern: {pattern}')
    print(f'  found: {len(files)} files')
    for f in files:
        print(f'    {f}')
    print()

# 직접 올바른 패턴도 시도
correct_pattern = '/teamspace/lightning_storage/mini-genie/log/genie-tokenizer/version_*/checkpoints/best-*.ckpt'
print(f'Direct correct pattern: {correct_pattern}')
files = glob_module.glob(correct_pattern)
print(f'  found: {len(files)} files')
val_loss_re = re.compile(r'val_loss=([0-9.]+)\.ckpt$')
for f in sorted(files):
    m = val_loss_re.search(os.path.basename(f))
    if m:
        print(f'  val_loss={float(m.group(1)):.4f}  {f}')
