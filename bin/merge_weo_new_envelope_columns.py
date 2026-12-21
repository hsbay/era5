#!/usr/bin/env python3
"""Merge new siting-envelope profile columns into an existing canonical hourly CSV."""
from pathlib import Path
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--new', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    base = pd.read_csv(args.base, parse_dates=['timestamp'])
    new = pd.read_csv(args.new, parse_dates=['timestamp'])
    if len(base) != len(new):
        raise RuntimeError(f'row count mismatch: base={len(base)} new={len(new)}')
    if base['timestamp'].duplicated().any() or new['timestamp'].duplicated().any():
        raise RuntimeError('duplicate timestamps found')
    if not base['timestamp'].equals(new['timestamp']):
        raise RuntimeError('timestamps/order do not match exactly')

    new_cols = [c for c in new.columns if c != 'timestamp']
    if not new_cols:
        raise RuntimeError('new file has no profile columns')

    # Replace same-named columns if rerunning a merge; otherwise append.
    keep = [c for c in base.columns if c not in new_cols]
    merged = pd.concat([base[keep].reset_index(drop=True), new[new_cols].reset_index(drop=True)], axis=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False, float_format='%.8f')
    print(f'MERGED {len(new_cols)} profile columns')
    print('WROTE:', args.out)


if __name__ == '__main__':
    main()
