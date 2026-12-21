#!/usr/bin/env python3
"""Keep only post id, parent id and time from the Weibo event files. Text and
user fields are dropped here and never stored.

    python weibo_extract.py <folder with the Weibo json files> data/weibo_timed/weibo_cascades.pkl
"""
import glob, json, os, pickle, sys
from multiprocessing import Pool


def one(f):
    d = json.load(open(f, encoding='utf-8'))
    eid = os.path.basename(f)[:-5]
    return eid, [(str(p['mid']), None if p['parent'] in (None, '') else str(p['parent']), int(p['t'])) for p in d]


if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    fs = sorted(glob.glob(os.path.join(src, '**', '*.json'), recursive=True))
    with Pool(2) as pool:
        res = dict(pool.imap_unordered(one, fs, chunksize=20))
    pickle.dump(res, open(out, 'wb'))
    print(len(res), 'events written to', out)
