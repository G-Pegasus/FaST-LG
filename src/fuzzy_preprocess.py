import os
import argparse
import shutil
from collections import defaultdict, Counter

def read_quadruples(dir_path, fname):
    triples = []
    with open(os.path.join(dir_path, fname), 'r') as f:
        for line in f:
            a = line.strip().split()
            triples.append((int(a[0]), int(a[1]), int(a[2]), int(a[3])))
    return triples

def get_times(all_q):
    return sorted(list({q[3] for q in all_q}))

def build_snapshots(all_q, times):
    by_t = defaultdict(list)
    for h,r,t,time in all_q:
        by_t[time].append((h,r,t,time))
    return [by_t.get(tm, []) for tm in times]

def compute_global_counts(all_q):
    cnt = Counter()
    for h,r,t,_ in all_q:
        cnt[(h,r,t)] += 1
    gmax = defaultdict(int)
    for (h,r,t), c in cnt.items():
        key = (h,r)
        if c > gmax[key]:
            gmax[key] = c
    return cnt, gmax

def window_counts(snapshots, idx, W):
    start = max(0, idx - W)
    end = idx
    cnt = Counter()
    for j in range(start, end+1):
        for h,r,t,_ in snapshots[j]:
            cnt[(h,r,t)] += 1
    lmax = defaultdict(int)
    for (h,r,t), c in cnt.items():
        key = (h,r)
        if c > lmax[key]:
            lmax[key] = c
    return cnt, lmax

def write_with_membership(src_dir, dst_dir, alpha=0.5, window=10):
    train = read_quadruples(src_dir, 'train.txt')
    valid = read_quadruples(src_dir, 'valid.txt')
    test = read_quadruples(src_dir, 'test.txt')
    all_q = train + valid + test
    times = get_times(all_q)
    snapshots = build_snapshots(all_q, times)
    gcnt, gmax = compute_global_counts(all_q)

    time_to_idx = {tm:i for i,tm in enumerate(times)}

    def compute_membership_for_split(split_q):
        mu_list = []
        for h,r,t,time in split_q:
            idx = time_to_idx[time]
            lcnt, lmax = window_counts(snapshots, idx, window)
            lc = lcnt.get((h,r,t), 0)
            lm = lmax.get((h,r), 0)
            gc = gcnt.get((h,r,t), 0)
            gm = gmax.get((h,r), 0)
            mul = (lc / lm) if lm > 0 else 0.0
            mug = (gc / gm) if gm > 0 else 0.0
            mu = alpha * mul + (1.0 - alpha) * mug
            mu_list.append(mu)
        return mu_list

    mu_train = compute_membership_for_split(train)
    mu_valid = compute_membership_for_split(valid)
    mu_test = compute_membership_for_split(test)

    os.makedirs(dst_dir, exist_ok=True)
    for fname in ['entity2id.txt','relation2id.txt','stat.txt']:
        src = os.path.join(src_dir, fname)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(dst_dir, fname))

    def save_split(split_q, mu, fname):
        out = os.path.join(dst_dir, fname)
        with open(out, 'w') as f:
            for i in range(len(split_q)):
                h,r,t,time = split_q[i]
                m = mu[i]
                f.write(f"{h}\t{r}\t{t}\t{time}\t{m:.6f}\n")

    save_split(train, mu_train, 'train.txt')
    save_split(valid, mu_valid, 'valid.txt')
    save_split(test, mu_test, 'test.txt')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['ICEWS18','ICEWS05-15','GDELT'])
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--window', type=int, default=10)
    args = parser.parse_args()
    base = os.path.join('..','data')
    for ds in args.datasets:
        src_dir = os.path.join(base, ds)
        dst_dir = os.path.join(base, ds + '-Fuzzy')
        write_with_membership(src_dir, dst_dir, alpha=args.alpha, window=args.window)

if __name__ == '__main__':
    main()