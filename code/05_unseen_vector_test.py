# Unseen-vector churn test: SIFT 50K, 40% churn, 10 seeds. Run as ONE Colab cell.
!pip -q install hnswlib h5py scipy scikit-learn pandas requests
import os, requests, h5py, hnswlib, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

N, CHURN, SIGMA, K, E, TAU, NQ = 50_000, 0.40, 0.1, 10, 50, 0.20, 300
SEEDS = list(range(42, 52))
OUT = "unseen_results.csv"
FN = "sift-128-euclidean.hdf5"
if not os.path.exists(FN) or os.path.getsize(FN) < 100_000_000:
    r = requests.get("https://ann-benchmarks.com/" + FN, timeout=600); r.raise_for_status()
    open(FN, "wb").write(r.content)
with h5py.File(FN, "r") as f:
    TRAIN = np.asarray(f["train"], dtype=np.float32)
    Q = np.asarray(f["test"][:NQ], dtype=np.float32)

def build(vecs, ids, seed, capacity):
    ix = hnswlib.Index(space="l2", dim=vecs.shape[1])
    ix.init_index(max_elements=capacity, M=16, ef_construction=200, random_seed=seed)
    ix.add_items(vecs, ids)
    return ix

def truth(vecs, ids):
    d = (Q**2).sum(1)[:, None] - 2 * Q @ vecs.T + (vecs**2).sum(1)[None, :]
    return ids[np.argsort(d, axis=1)[:, :K]]

def search(ix, ef):
    ix.set_ef(ef)
    return ix.knn_query(Q, k=K)

def recall(found, gt):
    return np.array([len(set(a) & set(b)) / K for a, b in zip(found, gt)])

def evaluate(ix, gt, seed, condition):
    R1, D1 = search(ix, E)
    R2, _ = search(ix, 2 * E)
    inst = np.array([1 - len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(R1, R2)])
    flag = inst >= TAU
    far = D1[:, 0] > np.median(D1[:, 0])
    found = {"uniform50": R1, "uniform75": search(ix, 75)[0], "uniform100": R2,
             "uniform150": search(ix, 150)[0],
             "selective150": np.where(flag[:, None], R2, R1),
             "distance100": np.where(far[:, None], R2, R1)}
    fail = recall(R1, gt) < 0.9
    auc = roc_auc_score(fail, inst) if 0 < fail.sum() < len(fail) else np.nan
    rows = []
    for policy, res in found.items():
        r = recall(res, gt)
        rows.append(dict(seed=seed, condition=condition, policy=policy, recall=r.mean(),
                         fail=100 * (r < 0.9).mean(), p1=np.percentile(r, 1),
                         auc=auc, flagged=100 * flag.mean()))
    return rows

done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
ndel = int(CHURN * N)
for seed in SEEDS:
    if len(done) and seed in set(done.seed):
        continue
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(TRAIN))
    base = TRAIN[order[:N]]
    unseen = TRAIN[order[N:N + ndel]]          # never in the starting index
    dele = rng.choice(N, ndel, replace=False)
    noisy = base[dele] + rng.normal(0, SIGMA, (ndel, base.shape[1])).astype(np.float32)
    keep = np.setdiff1d(np.arange(N), dele)
    new_ids = np.arange(N, N + ndel)
    live_ids = np.concatenate([keep, new_ids])

    rows = evaluate(build(base, np.arange(N), seed, N), truth(base, np.arange(N)), seed, "static_start")
    for name, ins in [("churn_noisy", noisy), ("churn_unseen", unseen)]:
        live = np.vstack([base[keep], ins])
        gt = truth(live, live_ids)
        ix = build(base, np.arange(N), seed, N + ndel)
        for i in dele:
            ix.mark_deleted(int(i))
        ix.add_items(ins, new_ids)              # deleted slots are NOT reused
        rows += evaluate(ix, gt, seed, name)
        if name == "churn_unseen":              # control: fresh index on the same live vectors
            rows += evaluate(build(live, live_ids, seed, N), gt, seed, "rebuilt_unseen")
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    done.to_csv(OUT, index=False)
    print("seed", seed, "done", flush=True)

pd.set_option("display.width", 200)
print(done.groupby(["condition", "policy"])[["recall", "fail", "p1", "auc", "flagged"]].mean().round(4))

base_pol = done[done.policy == "uniform50"].pivot(index="seed", columns="condition", values="fail")
def paired(x, label):
    x = np.asarray(x); h = stats.t.ppf(.975, len(x) - 1) * stats.sem(x)
    print(f"{label}: {x.mean():+.2f} points [{x.mean()-h:+.2f}, {x.mean()+h:+.2f}], p={stats.ttest_1samp(x, 0).pvalue:.3g}")

print("\nDifference in failure rate at ef=50")
paired(base_pol.churn_unseen - base_pol.rebuilt_unseen, "MAIN  unseen churn - rebuilt index")
paired(base_pol.churn_noisy - base_pol.static_start, "noisy churn - static start")

u = done[done.condition == "churn_unseen"].pivot(index="seed", columns="policy", values="fail")
for p in ["uniform75", "uniform100", "uniform150"]:
    paired(u.selective150 - u[p], f"unseen churn: selective - {p}")
