"""
Post-hoc diagnostic (added 18 Nov 2026, after the main study had run): why does the published
run raise 450 degraded alerts (recall 0.616) when the seeded study runs raise 386-403?

It executes the PUBLISHED training cell (Phase 4 of characterizing_proximal_fatigue.ipynb) verbatim,
plus the three cells that define its functions. The only change is the CSV path. No seeds are set and
TensorFlow's op determinism is left at its default (off), exactly as in the published run.
Which Python interpreter runs this script decides the environment being tested (see PLAN.md).

Usage, from the study folder (imu-uncertainty-loso):
    <python> diagnostics/recall_gap/run_original.py --arm <name> --reps 5   # runs, resumable
    <python> diagnostics/recall_gap/run_original.py --summarise             # tables + decision rule
Each repetition runs in its own fresh Python process, like a fresh notebook kernel.
"""
import argparse, hashlib, io, json, os, platform, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_NB = os.path.abspath(os.path.join(STUDY, "..", "..", "characterizing_proximal_fatigue.ipynb"))
DEFAULT_CSV = os.path.join(STUDY, "data", "Rehab_Data_Full_Rebuilt.csv")
OUT = os.path.join(HERE, "out")
PRED = os.path.join(HERE, "preds")          # per-repetition predictions: never published (*.npz is gitignored)

ORIGINAL_PATH_LITERAL = '"C:\\\\Users\\\\sarma\\\\Downloads\\\\Telegram Desktop\\\\Rehab_Data_Full_Rebuilt.csv"'
# (cell index, text the cell must contain) - guards against running the wrong cells
CELLS = [(2, "def segment_repetitions"), (3, "PHASE 2: TEMPORAL NORMALIZATION"),
         (4, "PHASE 3: DUAL-HEADED DEEP LEARNING ARCHITECTURE"), (6, "PHASE 4: PIPELINE EXECUTION")]

PUBLISHED = dict(alerts=450, true_alerts=244, false_alerts=206, recall=244 / 396, precision=244 / 450,
                 q_auc_mean=0.9060, q_acc_mean=0.8899, ex_acc_mean=0.8873, ex_f1_mean=0.8287)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def published_source(nb_path, csv_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    parts = []
    for idx, marker in CELLS:
        cell = nb["cells"][idx]
        src = "".join(cell["source"])
        assert cell["cell_type"] == "code" and marker in src, f"cell {idx} is not the expected one ({marker})"
        assert not any(l.strip().startswith(("%", "!")) for l in src.splitlines()), f"cell {idx} has magics"
        parts.append(src)
    n = parts[-1].count(ORIGINAL_PATH_LITERAL)
    assert n == 1, f"expected the published CSV path once in Phase 4, found {n}"
    parts[-1] = parts[-1].replace(ORIGINAL_PATH_LITERAL, repr(csv_path))
    return "\n\n".join(parts)


class Tee(io.TextIOBase):
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s); st.flush()
        return len(s)
    def flush(self):
        for st in self.streams: st.flush()


def versions():
    from importlib.metadata import version, PackageNotFoundError
    v = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor()}
    for p in ["tensorflow", "keras", "numpy", "scipy", "scikit-learn", "tslearn", "pandas", "numba", "llvmlite",
              "ml_dtypes", "h5py", "protobuf", "optree"]:
        try: v[p] = version(p)
        except PackageNotFoundError: v[p] = None
    return v


def run_one(arm, rep, nb_path, csv_path):
    import numpy as np
    os.makedirs(os.path.join(OUT, arm), exist_ok=True); os.makedirs(PRED, exist_ok=True)
    log_path = os.path.join(OUT, arm, f"rep{rep}_log.txt")
    log = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    t0 = time.time()
    for k in ["TF_DETERMINISTIC_OPS", "PYTHONHASHSEED", "TF_ENABLE_ONEDNN_OPTS"]:
        print(f"env {k} = {os.environ.get(k)}")
    src = published_source(nb_path, csv_path)
    ns = {"__name__": "__main__"}
    exec(compile(src, "published_phase1_to_4", "exec"), ns)

    import tensorflow as tf
    determinism = bool(tf.config.experimental.is_op_determinism_enabled())
    assert not determinism, "op determinism is on - the published run had it off"

    yt = np.asarray(ns["agg_y_true_qual"]).astype(int); yp = np.asarray(ns["agg_y_pred_qual"]).astype(int)
    assert len(yt) == 3001 and yt.sum() == 396, f"labels differ from the published run: n={len(yt)}, degraded={yt.sum()}"
    tp = int(((yt == 1) & (yp == 1)).sum()); fp = int(((yt == 0) & (yp == 1)).sum())
    res = dict(arm=arm, rep=rep, alerts=tp + fp, true_alerts=tp, false_alerts=fp,
               recall=tp / 396, precision=tp / (tp + fp) if tp + fp else float("nan"),
               q_auc_mean=float(np.mean(ns["tracker_q_auc"])), q_auc_folds=len(ns["tracker_q_auc"]),
               q_acc_mean=float(np.mean(ns["tracker_q_acc"])),
               ex_acc_mean=float(np.mean(ns["tracker_ex_acc"])), ex_f1_mean=float(np.mean(ns["tracker_ex_f1_macro"])),
               seeded=False, op_determinism=determinism, minutes=(time.time() - t0) / 60,
               finished=time.strftime("%Y-%m-%d %H:%M"), versions=versions(),
               notebook_sha256=sha256(nb_path), csv_sha256=sha256(csv_path))
    np.savez_compressed(os.path.join(PRED, f"{arm}_rep{rep}.npz"), y_true_qual=yt, y_pred_qual=yp,
                        y_true_tax=np.asarray(ns["agg_y_true_tax"]), y_pred_tax=np.asarray(ns["agg_y_pred_tax"]))
    json.dump(res, open(os.path.join(OUT, arm, f"rep{rep}.json"), "w"), indent=2)
    print(f"\nRESULT {arm} rep {rep}: alerts {res['alerts']} (true {tp}, false {fp}), recall {res['recall']:.4f}, "
          f"precision {res['precision']:.4f}, quality AUC {res['q_auc_mean']:.4f}, {res['minutes']:.1f} min")


def drive(arm, reps, nb_path, csv_path):
    print(f"arm '{arm}' with {sys.executable}")
    for rep in range(reps):
        if os.path.exists(os.path.join(OUT, arm, f"rep{rep}.json")):
            print(f"rep {rep}: already done, skipped"); continue
        print(f"rep {rep}: starting {time.strftime('%H:%M')}", flush=True)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--arm", arm, "--one", str(rep),
                            "--notebook", nb_path, "--csv", csv_path])
        if r.returncode != 0:
            sys.exit(f"rep {rep} failed (exit code {r.returncode}); see out/{arm}/rep{rep}_log.txt")


def summarise():
    import numpy as np, pandas as pd
    from scipy import stats
    rows = []
    for arm in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        for f in sorted(os.listdir(os.path.join(OUT, arm))):
            if f.endswith(".json"):
                rows.append(json.load(open(os.path.join(OUT, arm, f))))
    seeded = pd.read_csv(os.path.join(STUDY, "results", "summary", "step0_baseline.csv"))
    ref = pd.DataFrame(dict(arm="study_seeded", rep=seeded["seed"], alerts=seeded.true_alerts + seeded.false_alerts,
                            true_alerts=seeded.true_alerts, false_alerts=seeded.false_alerts,
                            recall=seeded.recall_degraded, precision=seeded.precision_degraded,
                            q_auc_mean=seeded.q_auc_mean, q_acc_mean=seeded.q_acc_mean,
                            ex_acc_mean=seeded.ex_acc_mean, ex_f1_mean=seeded.ex_f1_mean))
    df = pd.concat([ref, pd.DataFrame(rows)], ignore_index=True) if rows else ref
    cols = ["alerts", "true_alerts", "false_alerts", "recall", "precision", "q_auc_mean", "q_acc_mean"]
    lines = ["Recall-gap diagnostic (post hoc). Published run: " +
             ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in PUBLISHED.items()), ""]
    out = []
    for arm, g in df.groupby("arm", sort=False):
        n = len(g)
        rec = {"arm": arm, "runs": n}
        for c in cols:
            x = g[c].astype(float).to_numpy()
            rec[f"{c}_mean"], rec[f"{c}_min"], rec[f"{c}_max"] = x.mean(), x.min(), x.max()
            if n >= 3:
                h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) * np.sqrt(1 + 1 / n)
                rec[f"{c}_pi_lo"], rec[f"{c}_pi_hi"] = x.mean() - h, x.mean() + h
        if n >= 3:
            rec["reproduces_published"] = bool(rec["alerts_pi_lo"] <= PUBLISHED["alerts"] <= rec["alerts_pi_hi"] and
                                               rec["recall_pi_lo"] <= PUBLISHED["recall"] <= rec["recall_pi_hi"])
        out.append(rec)
        lines.append(f"[{arm}] runs {n}" + (f" | versions: python {g.iloc[0]['versions']['python']}, keras "
                     f"{g.iloc[0]['versions']['keras']}, tensorflow {g.iloc[0]['versions']['tensorflow']}"
                     if "versions" in g and isinstance(g.iloc[0].get("versions"), dict) else ""))
        for c in cols:
            pi = (f"  95% range for one more run [{rec[f'{c}_pi_lo']:.4f}, {rec[f'{c}_pi_hi']:.4f}]"
                  if f"{c}_pi_lo" in rec else "")
            lines.append(f"   {c:13s} mean {rec[f'{c}_mean']:.4f}  min {rec[f'{c}_min']:.4f}  max {rec[f'{c}_max']:.4f}{pi}")
        if "reproduces_published" in rec:
            lines.append(f"   -> published 450 alerts AND recall 0.616 inside this arm's 95% ranges: "
                         f"{'YES' if rec['reproduces_published'] else 'NO'}")
        lines.append("")
    pd.DataFrame(out).to_csv(os.path.join(HERE, "summary.csv"), index=False)
    text = "\n".join(lines)
    open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm"); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--one", type=int)
    ap.add_argument("--notebook", default=DEFAULT_NB); ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        summarise()
    elif a.one is not None:
        run_one(a.arm, a.one, os.path.abspath(a.notebook), os.path.abspath(a.csv))
    else:
        assert a.arm, "give --arm (e.g. current_env or original_env)"
        drive(a.arm, a.reps, os.path.abspath(a.notebook), os.path.abspath(a.csv))
