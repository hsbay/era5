#!/usr/bin/env python3
"""Historical annual envelope merge, with explicit input and output paths."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'new', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    if a.out.resolve() in (a.base.resolve(), a.new.resolve()):
        p.error('Output must be separate from inputs')
    old, fine = pd.read_csv(a.base), pd.read_csv(a.new)
    label = 'envelope' if 'envelope' in fine else 'siting_label'
    keys = ['weo_region', label]
    for frame in (old, fine):
        if not set(keys).issubset(frame.columns) or frame[keys].isna().any().any():
            raise ValueError('Missing region/envelope keys')
        if frame.duplicated(keys).any():
            raise ValueError('Duplicate region/envelope keys within input')
    if set(old.columns) != set(fine.columns):
        raise ValueError('Input schemas differ')
    merged = (pd.concat([old, fine], ignore_index=True)
              .drop_duplicates(subset=keys, keep='last')
              .sort_values(keys).reset_index(drop=True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(a.out, index=False)
    print(f'{a.out}: old={len(old)}, fine={len(fine)}, merged={len(merged)}')

if __name__ == '__main__':
    main()
