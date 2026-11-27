"""Core of the preliminary study: quantile intervals on the fatigue model's deviation score.

Everything here runs without TensorFlow. The notebook `uq_study.ipynb` supplies the two
Keras models and calls `run_study` and `analyse`.

Pipeline functions marked VERBATIM are copied unchanged from
imu_kinematic_fatigue_profiling.ipynb, so the seeded binary run reproduces the published
pipeline (Step 0).
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

FEATURE_COLUMNS = ['Roll', 'Pitch', 'Yaw', 'RotationX', 'RotationY', 'RotationZ',
                   'AccelerationX', 'AccelerationY', 'AccelerationZ']
QUAT_COLUMNS = ['QuaternionX', 'QuaternionY', 'QuaternionZ', 'QuaternionW']
GYRO_IDX = (3, 4, 5)
ACCEL_IDX = (6, 7, 8)
N_AUGMENTS_PER_REP = 2
THRESHOLD_Z = 1.5
TAUS = (0.05, 0.50, 0.95)
PUBLISHED = {'ex_acc': 0.8873, 'ex_f1': 0.8287, 'q_acc': 0.8899, 'q_auc': 0.9060,
             'precision_degraded': 0.542, 'recall_degraded': 0.616, 'n_degraded': 396, 'n_reps': 3001}


# =============================================================================
# 1. Published pipeline (VERBATIM)
# =============================================================================
def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


def get_segmentation_signal(df, feature_cols):
    accel_cols = [col for col in feature_cols if 'Acceleration' in col]
    if len(accel_cols) == 3:
        return np.linalg.norm(df[accel_cols].values, axis=1)
    variances = df[feature_cols].var()
    return df[variances.idxmax()].values


def segment_repetitions(df, feature_cols, fs=100, cutoff=0.8):
    raw_signal = get_segmentation_signal(df, feature_cols)
    smoothed_signal = butter_lowpass_filter(raw_signal, cutoff, fs)
    signal_std = np.std(smoothed_signal)
    dynamic_prominence = max(signal_std * 0.20, 0.05)
    peaks, _ = find_peaks(smoothed_signal, distance=fs, prominence=dynamic_prominence)
    valleys, _ = find_peaks(-smoothed_signal, distance=int(fs * 0.8))
    repetitions = []
    for peak in peaks:
        left = valleys[valleys < peak]
        right = valleys[valleys > peak]
        if len(left) > 0 and len(right) > 0:
            start_idx = left[-1]
            end_idx = right[0]
            if (end_idx - start_idx) > (fs * 0.5):
                rep_slice = df.iloc[start_idx:end_idx].copy()
                repetitions.append(rep_slice)
    return repetitions


def interpolate_series(series, target_length=150):
    return np.interp(np.linspace(0, len(series) - 1, target_length), np.arange(len(series)), series)


def add_derived_features(raw_rep, gyro_idx=GYRO_IDX, accel_idx=ACCEL_IDX, fs=100):
    accel = raw_rep[:, list(accel_idx)]
    gyro = raw_rep[:, list(gyro_idx)]
    accel_mag = np.linalg.norm(accel, axis=1, keepdims=True)
    gyro_mag = np.linalg.norm(gyro, axis=1, keepdims=True)
    jerk = np.gradient(accel_mag[:, 0]) * fs
    jerk = jerk.reshape(-1, 1)
    return np.concatenate([raw_rep, accel_mag, gyro_mag, jerk], axis=1)


def jitter(X, sigma=0.03):
    return X + np.random.normal(loc=0.0, scale=sigma, size=X.shape)


def magnitude_warp(X, sigma=0.15, knot=4):
    timesteps, channels = X.shape
    orig_steps = np.arange(timesteps)
    warp_steps = np.linspace(0, timesteps - 1, num=knot + 2)
    random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot + 2, channels))
    warper = np.array([CubicSpline(warp_steps, random_warps[:, dim])(orig_steps)
                       for dim in range(channels)]).T
    return X * warper


def time_warp(X, sigma=0.15, knot=4):
    timesteps, channels = X.shape
    orig_steps = np.arange(timesteps)
    warp_steps = np.linspace(0, timesteps - 1, num=knot + 2)
    random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot + 2,))
    warped_time = CubicSpline(warp_steps, warp_steps * random_warps)(orig_steps)
    warped_time = np.clip(warped_time, 0, timesteps - 1)
    warped = np.zeros_like(X)
    for dim in range(channels):
        warped[:, dim] = np.interp(orig_steps, warped_time, X[:, dim])
    return warped


def random_rotation_matrix(max_angle_deg=8.0):
    angle = np.deg2rad(np.random.uniform(-max_angle_deg, max_angle_deg))
    axis = np.random.normal(size=3)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def augment_raw_rep(raw_rep, gyro_idx=GYRO_IDX, accel_idx=ACCEL_IDX,
                    sigma_jitter=0.03, sigma_mag=0.15, sigma_time=0.15, max_rot_deg=8.0):
    aug = raw_rep.copy()
    R = random_rotation_matrix(max_rot_deg)
    aug[:, list(accel_idx)] = aug[:, list(accel_idx)] @ R.T
    aug[:, list(gyro_idx)] = aug[:, list(gyro_idx)] @ R.T
    aug = jitter(aug, sigma_jitter)
    aug = magnitude_warp(aug, sigma_mag)
    aug = time_warp(aug, sigma_time)
    return aug


def augment_training_fold_idx(X_raw, n_augments=N_AUGMENTS_PER_REP):
    """Same order and RNG calls as the published augment_training_fold (original, then clones,
    per repetition). Returns the augmented array and, for every row, the index of its source
    repetition, so any target (binary label, z-score, sample weight) is inherited the same way."""
    X_aug, src = [], []
    for i in range(len(X_raw)):
        X_aug.append(X_raw[i]); src.append(i)
        for _ in range(n_augments):
            X_aug.append(augment_raw_rep(X_raw[i])); src.append(i)
    return np.array(X_aug), np.array(src)


def balanced_sample_weights(y):
    """Published per-head class weighting, mapped by class value."""
    classes = np.unique(y)
    w = compute_class_weight(class_weight='balanced', classes=classes, y=y)
    sw = np.ones(len(y))
    for cls, weight in zip(classes, w):
        sw[y == cls] = weight
    return sw


# =============================================================================
# 2. Data
# =============================================================================
def load_repetitions(csv_path, fs=100):
    """Segment exactly as published; also keep each repetition's raw 100 Hz slice
    (quaternion, gyroscope, acceleration) for the sensor-slip test."""
    df = pd.read_csv(csv_path).dropna(subset=['Subject_ID', 'Exercise'])
    reps, ex_labels, subjects, slices = [], [], [], []
    for (subject, exercise), group in df.groupby(['Subject_ID', 'Exercise']):
        for rep in segment_repetitions(group, feature_cols=FEATURE_COLUMNS, fs=fs):
            reps.append(np.stack([interpolate_series(rep[c].values, 150) for c in FEATURE_COLUMNS], axis=-1))
            ex_labels.append(exercise)
            subjects.append(subject)
            slices.append({'quat': rep[QUAT_COLUMNS].values.astype(float),
                           'gyro': rep[['RotationX', 'RotationY', 'RotationZ']].values.astype(float),
                           'acc': rep[['AccelerationX', 'AccelerationY', 'AccelerationZ']].values.astype(float),
                           'rpy': rep[['Roll', 'Pitch', 'Yaw']].values.astype(float)})
    X_raw = np.array(reps)
    classes = np.array(sorted(set(ex_labels)))          # LabelEncoder order
    y_ex = np.searchsorted(classes, ex_labels)
    wrap = np.array([bool((np.abs(np.diff(s['rpy'][:, [0, 2]], axis=0)) > np.pi).any()) for s in slices])
    return {'X_raw': X_raw,
            'X_full': np.array([add_derived_features(r) for r in X_raw]),
            'y_ex': y_ex, 'classes': classes, 'subjects': np.array(subjects),
            'slices': slices, 'wrap': wrap}


def loso_folds(data):
    logo = LeaveOneGroupOut()
    return list(logo.split(data['X_raw'], data['y_ex'], groups=data['subjects']))


# =============================================================================
# 3. Deviation score and pseudo-labels (published rule; z-score is the regression target)
# =============================================================================
def fold_labels(X_raw, y_ex, train_idx, test_idx, dba_fn, dtw_fn):
    """Per exercise: barycentre on training repetitions, DTW distance, published threshold
    mean + 1.5 * np.std. Also returns z = (d - mean) / std for every repetition (training and
    held-out), and checks that z > 1.5 reproduces the published labels exactly."""
    n = len(X_raw)
    yq = np.zeros(n, int); z = np.full(n, np.nan)
    in_train = np.zeros(n, bool); in_train[train_idx] = True
    mismatches = 0
    for c in np.unique(y_ex[train_idx]):
        tr = np.where(in_train & (y_ex == c))[0]
        te = np.where(~in_train & (y_ex == c))[0]
        centroid = dba_fn(X_raw[tr])
        d_tr = np.array([dtw_fn(X_raw[i], centroid) for i in tr])
        mu, sd = np.mean(d_tr), np.std(d_tr)
        thr = mu + 1.5 * sd
        yq[tr] = np.where(d_tr > thr, 1, 0)
        z[tr] = (d_tr - mu) / sd
        if len(te):
            d_te = np.array([dtw_fn(X_raw[i], centroid) for i in te])
            yq[te] = np.where(d_te > thr, 1, 0)
            z[te] = (d_te - mu) / sd
    mismatches = int(((z > THRESHOLD_Z).astype(int) != yq)[~np.isnan(z)].sum())
    return {'yq': yq, 'z': z, 'label_rule_mismatches': mismatches}


def all_fold_labels(data, folds, cache_dir, dba_fn, dtw_fn, fold_ids=None, log=print):
    os.makedirs(cache_dir, exist_ok=True)
    out = [None] * len(folds)
    for f, (tr, te) in enumerate(folds):
        if fold_ids is not None and f not in fold_ids:
            continue
        path = os.path.join(cache_dir, f'labels_fold{f:02d}.npz')
        if os.path.exists(path):
            lab = dict(np.load(path))
        else:
            t0 = time.time()
            lab = fold_labels(data['X_raw'], data['y_ex'], tr, te, dba_fn, dtw_fn)
            np.savez_compressed(path, **lab)
            log(f'  labels fold {f + 1:2d}/{len(folds)} ({data["subjects"][te][0]}): {time.time() - t0:.0f}s')
        if int(lab['label_rule_mismatches']) != 0:
            raise AssertionError(f'fold {f}: z > 1.5 disagrees with the published label rule on '
                                 f'{int(lab["label_rule_mismatches"])} repetitions')
        out[f] = lab
    return out


def label_summary(data, folds, labels):
    avail = [f for f in range(len(folds)) if labels[f] is not None]
    held_out = np.concatenate([labels[f]['yq'][folds[f][1]] for f in avail])
    in_sample = [labels[f]['yq'][folds[f][0]].mean() for f in avail]
    return {'n_reps': int(len(data['X_raw'])), 'folds_labelled': len(avail),
            'held_out_degraded': int(held_out.sum()),
            'held_out_degraded_rate': float(held_out.mean()),
            'in_sample_degraded_rate_mean': float(np.mean(in_sample)),
            'in_sample_degraded_rate_min': float(np.min(in_sample)),
            'in_sample_degraded_rate_max': float(np.max(in_sample)),
            'reps_with_angle_wrap': int(data['wrap'].sum())}


# =============================================================================
# 4. Sensor slip (exact, through the quaternion)
# =============================================================================
def slip_slice(sl, axis, theta_rad):
    """The watch rotated by theta about its own `axis` ('z' = twist on the wrist face,
    'x' = turn about the forearm). New orientation R' = R * R_axis(theta); body-frame vectors
    are re-expressed in the rotated frame; angles are recomputed with Apple's convention
    (yaw about z, pitch about x, roll about y), wrapped to (-pi, pi] as the watch would report."""
    S = Rotation.from_euler(axis, theta_rad)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')          # gimbal-lock warnings near pitch = +-90 deg
        e = (Rotation.from_quat(sl['quat']) * S).as_euler('ZXY')
    rpy = np.column_stack([e[:, 2], e[:, 1], e[:, 0]])
    gyro = S.inv().apply(sl['gyro'])
    acc = S.inv().apply(sl['acc'])
    return np.column_stack([rpy, gyro, acc])


def slipped_inputs(data, test_idx, axis, thetas_rad):
    """Raw 150 x 12 inputs (unscaled) for held-out repetitions after a slip."""
    out = []
    for i, th in zip(test_idx, thetas_rad):
        raw = slip_slice(data['slices'][i], axis, th)
        rep = np.stack([interpolate_series(raw[:, k], 150) for k in range(9)], axis=-1)
        out.append(add_derived_features(rep))
    return np.array(out)


def slip_conditions(cfg):
    conds = []
    for axis in cfg['slip_axes']:
        conds.append((f'{axis}_random', axis, None))
        for deg in cfg['slip_sweep_deg']:
            conds.append((f'{axis}_{deg:g}', axis, float(deg)))
    return conds


def slip_thetas(n, fold, deg, cfg):
    """Fixed per fold and independent of the training seed, so every seed sees the same slips."""
    if deg is not None:
        return np.full(n, np.deg2rad(deg))
    rng = np.random.default_rng(cfg['slip_rng_seed'] + fold)
    lo, hi = cfg['slip_random_range_deg']
    return np.deg2rad(rng.uniform(lo, hi, n))


# =============================================================================
# 5. Training loop (model code injected from the notebook)
# =============================================================================
def run_study(data, folds, labels, cfg, fit_fn, set_seed_fn, log=print):
    """For every seed and fold: published split -> augment -> derived features -> scale, then
    train the binary (published) and quantile models on identical data and identical starting
    weights, and save their predictions. Finished runs are skipped, so the loop can be resumed."""
    pred_dir = os.path.join(cfg['results_dir'], 'preds')
    os.makedirs(pred_dir, exist_ok=True)
    conds = slip_conditions(cfg)
    n_classes = len(data['classes'])
    fold_ids = cfg.get('folds_to_run') or list(range(len(folds)))
    t_start = time.time(); n_done = 0
    n_missing = sum(not os.path.exists(os.path.join(pred_dir, f'seed{s}_fold{f:02d}_{m}.npz'))
                    for s in cfg['seeds'] for f in fold_ids for m in cfg['models'])
    log(f'{n_missing} model runs to do ({len(cfg["seeds"])} seeds x {len(fold_ids)} folds x {len(cfg["models"])} models, finished runs skipped)')
    for seed in cfg['seeds']:
        for f in fold_ids:
            tr, te = folds[f]
            todo = [m for m in cfg['models']
                    if not os.path.exists(os.path.join(pred_dir, f'seed{seed}_fold{f:02d}_{m}.npz'))]
            if not todo:
                continue
            t_fold = time.time()
            run_seed = 1000 * seed + f
            lab = labels[f]
            y_ex_train = data['y_ex'][tr]
            y_q_train, z_train = lab['yq'][tr], lab['z'][tr]
            sw_taxonomy = balanced_sample_weights(y_ex_train)
            sw_quality = balanced_sample_weights(y_q_train)
            # identical partition and order to the published train_test_split(..., random_state=42)
            it, iv = train_test_split(np.arange(len(tr)), test_size=0.2, random_state=42)
            set_seed_fn(run_seed)
            X_t_raw_aug, src = augment_training_fold_idx(data['X_raw'][tr][it])
            X_t_full_aug = np.array([add_derived_features(r) for r in X_t_raw_aug])
            X_v_full = np.array([add_derived_features(r) for r in data['X_raw'][tr][iv]])
            X_te_full = data['X_full'][te]
            scaler = StandardScaler()
            nf = X_t_full_aug.shape[-1]
            sc = lambda A: scaler.transform(A.reshape(-1, nf)).reshape(A.shape)
            X_t = scaler.fit_transform(X_t_full_aug.reshape(-1, nf)).reshape(X_t_full_aug.shape)
            X_v, X_te = sc(X_v_full), sc(X_te_full)
            slip_X = {}
            for name, axis, deg in conds:
                th = slip_thetas(len(te), f, deg, cfg)
                slip_X[name] = (sc(slipped_inputs(data, te, axis, th)), np.rad2deg(th))
            train = {'X': X_t, 'y_ex': y_ex_train[it][src], 'sw_ex': sw_taxonomy[it][src],
                     'y_q': y_q_train[it][src], 'z': z_train[it][src], 'sw_q': sw_quality[it][src]}
            val = {'X': X_v, 'y_ex': y_ex_train[iv], 'sw_ex': sw_taxonomy[iv],
                   'y_q': y_q_train[iv], 'z': z_train[iv], 'sw_q': sw_quality[iv]}
            for kind in todo:
                t0 = time.time()
                model, epochs = fit_fn(kind, train, val, n_classes, run_seed)   # same seed -> same start
                ex_v, q_v = model.predict(X_v, verbose=0)
                ex_te, q_te = model.predict(X_te, verbose=0)
                out = {'idx_val': tr[iv], 'idx_test': te,
                       'ex_val': np.argmax(ex_v, 1), 'ex_test': np.argmax(ex_te, 1),
                       'q_val': np.asarray(q_v), 'q_test': np.asarray(q_te), 'epochs': epochs,
                       'train_seconds': time.time() - t0, 'slip_names': np.array([c[0] for c in conds])}
                for name, (Xs, th_deg) in slip_X.items():
                    ex_s, q_s = model.predict(Xs, verbose=0)
                    out[f'slip_q__{name}'] = np.asarray(q_s)
                    out[f'slip_theta__{name}'] = th_deg
                np.savez_compressed(os.path.join(pred_dir, f'seed{seed}_fold{f:02d}_{kind}.npz'), **out)
                n_done += 1
                log(f'  seed {seed} fold {f + 1:2d} ({data["subjects"][te][0]}) {kind:8s}: '
                    f'{epochs} epochs, {time.time() - t0:.0f}s')
            if n_done:
                per_run = (time.time() - t_start) / n_done
                log(f'  -> about {per_run / 60:.1f} min per model run; about '
                    f'{per_run * (n_missing - n_done) / 3600:.1f} h left for the remaining {n_missing - n_done} runs')
    log(f'finished: {n_done} new model runs in {(time.time() - t_start) / 60:.1f} min')


# =============================================================================
# 6. Metrics
# =============================================================================
def interval_stats(q, z):
    lo, mid, hi = q[:, 0], q[:, 1], q[:, 2]
    e = z[:, None] - q
    taus = np.array(TAUS)
    pinball = np.maximum(taus * e, (taus - 1) * e).mean(0)
    return {'n': int(len(z)), 'coverage': float(np.mean((z >= lo) & (z <= hi))),
            'miss_below': float(np.mean(z < lo)), 'miss_above': float(np.mean(z > hi)),
            'width': float(np.mean(hi - lo)), 'pinball_05': float(pinball[0]),
            'pinball_50': float(pinball[1]), 'pinball_95': float(pinball[2]),
            'share_degraded': float(np.mean(z > THRESHOLD_Z))}


def decision_rule(q, yq):
    alert = q[:, 0] > THRESHOLD_Z
    normal = q[:, 2] < THRESHOLD_Z
    abstain = ~alert & ~normal
    tp = int((alert & (yq == 1)).sum()); fp = int((alert & (yq == 0)).sum()); pos = int(yq.sum())
    return {'alerts': int(alert.sum()), 'true_alerts': tp, 'false_alerts': fp,
            'precision': tp / (tp + fp) if tp + fp else float('nan'),
            'recall': tp / pos if pos else float('nan'),
            'abstain_rate': float(abstain.mean()),
            'degraded_alerted': tp, 'degraded_abstained': int((abstain & (yq == 1)).sum()),
            'degraded_silent_miss': int((normal & (yq == 1)).sum()), 'degraded_total': pos}


def precision_at_recall(y, score, target):
    """Precision of `score` thresholded at the first point where recall reaches `target`."""
    if not np.isfinite(target) or target <= 0 or y.sum() == 0:
        return float('nan'), float('nan')
    order = np.argsort(-score, kind='mergesort')
    tp = np.cumsum(y[order])
    rec = tp / y.sum(); prec = tp / np.arange(1, len(y) + 1)
    i = int(np.argmax(rec >= target - 1e-12))
    return float(prec[i]), float(rec[i])


def safe_auc(y, s):
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float('nan')


def safe_wilcoxon(a, b):
    try:
        d = np.asarray(a) - np.asarray(b)
        if np.allclose(d, 0):
            return float('nan')
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return float('nan')


# =============================================================================
# 7. Analysis -> aggregate tables only (safe to publish)
# =============================================================================
def _load_preds(cfg, seed, f, kind):
    p = os.path.join(cfg['results_dir'], 'preds', f'seed{seed}_fold{f:02d}_{kind}.npz')
    return dict(np.load(p, allow_pickle=False)) if os.path.exists(p) else None


def analyse(data, folds, labels, cfg, log=print):
    out_dir = os.path.join(cfg['results_dir'], 'summary')
    os.makedirs(out_dir, exist_ok=True)
    subjects = data['subjects']; y_ex = data['y_ex']
    summary = {'labels': label_summary(data, folds, labels), 'published': PUBLISHED,
               'config': {k: v for k, v in cfg.items() if k not in ('results_dir',)}}
    step0_rows, cov_rows, overall_rows, rule_rows, slip_rows = [], [], [], [], []
    ens = {}
    fold_ids = cfg.get('folds_to_run') or list(range(len(folds)))
    for seed in cfg['seeds']:
        B = {f: _load_preds(cfg, seed, f, 'binary') for f in fold_ids}
        Q = {f: _load_preds(cfg, seed, f, 'quantile') for f in fold_ids}
        fb = [f for f in fold_ids if B[f] is not None]; fq = [f for f in fold_ids if Q[f] is not None]
        # ---- Step 0: published metrics, computed exactly as the published notebook ----
        if fb:
            acc, f1, qacc, auc, yt_all, yp_all, p_all = [], [], [], [], [], [], []
            for f in fb:
                te = B[f]['idx_test']; yq = labels[f]['yq'][te]; p = B[f]['q_test'].ravel()
                acc.append(accuracy_score(y_ex[te], B[f]['ex_test']))
                f1.append(f1_score(y_ex[te], B[f]['ex_test'], average='macro', zero_division=0))
                qacc.append(accuracy_score(yq, np.round(p).astype(int)))
                a = safe_auc(yq, p)
                if not np.isnan(a): auc.append(a)
                yt_all.append(yq); yp_all.append(np.round(p).astype(int)); p_all.append(p)
            yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
            tp = int(((yp == 1) & (yt == 1)).sum()); fp = int(((yp == 1) & (yt == 0)).sum())
            step0_rows.append({'seed': seed, 'folds': len(fb),
                               'ex_acc_mean': np.mean(acc), 'ex_acc_sd': np.std(acc),
                               'ex_f1_mean': np.mean(f1), 'ex_f1_sd': np.std(f1),
                               'q_acc_mean': np.mean(qacc), 'q_acc_sd': np.std(qacc),
                               'q_auc_mean': np.mean(auc) if auc else np.nan,
                               'q_auc_sd': np.std(auc) if auc else np.nan, 'q_auc_folds': len(auc),
                               'precision_degraded': tp / (tp + fp) if tp + fp else np.nan,
                               'recall_degraded': tp / yt.sum() if yt.sum() else np.nan,
                               'true_alerts': tp, 'false_alerts': fp})
        if not fq:
            continue
        # ---- coverage: seen people (validation split) vs the held-out person ----
        val_z, val_q, te_z, te_q, te_yq, te_f, te_p, te_folds_auc = [], [], [], [], [], [], [], []
        for f in fq:
            P = Q[f]; te = P['idx_test']; z = labels[f]['z']
            s_val = interval_stats(P['q_val'], z[P['idx_val']])
            s_te = interval_stats(P['q_test'], z[te])
            cov_rows.append({'seed': seed, 'subject': subjects[te][0], 'n_reps': len(te),
                             'coverage_seen_people': s_val['coverage'], **s_te,
                             'ex_acc_quantile_model': accuracy_score(y_ex[te], P['ex_test'])})
            val_z.append(z[P['idx_val']]); val_q.append(P['q_val'])
            te_z.append(z[te]); te_q.append(P['q_test']); te_yq.append(labels[f]['yq'][te])
            te_f.append(np.full(len(te), f))
            te_p.append(B[f]['q_test'].ravel() if B.get(f) is not None else np.full(len(te), np.nan))
            yqf = labels[f]['yq'][te]
            te_folds_auc.append((safe_auc(yqf, P['q_test'][:, 1]), safe_auc(yqf, P['q_test'][:, 0]),
                                 safe_auc(yqf, te_p[-1]) if B.get(f) is not None else np.nan))
        val_z, val_q = np.concatenate(val_z), np.concatenate(val_q)
        te_z, te_q, te_yq, te_p = map(np.concatenate, (te_z, te_q, te_yq, te_p))
        per_subj = pd.DataFrame([r for r in cov_rows if r['seed'] == seed])
        s_val_all = interval_stats(val_q, val_z); s_te_all = interval_stats(te_q, te_z)
        overall_rows.append({'seed': seed, 'folds': len(fq),
                             'coverage_seen_people_pooled': s_val_all['coverage'],
                             'coverage_new_people_subject_mean': per_subj['coverage'].mean(),
                             'coverage_new_people_subject_min': per_subj['coverage'].min(),
                             'coverage_new_people_subject_max': per_subj['coverage'].max(),
                             'coverage_new_people_pooled': s_te_all['coverage'],
                             'miss_below_new': s_te_all['miss_below'], 'miss_above_new': s_te_all['miss_above'],
                             'width_seen': s_val_all['width'], 'width_new': s_te_all['width'],
                             'pinball_mean_seen': np.mean([s_val_all[k] for k in ('pinball_05', 'pinball_50', 'pinball_95')]),
                             'pinball_mean_new': np.mean([s_te_all[k] for k in ('pinball_05', 'pinball_50', 'pinball_95')]),
                             'share_degraded_seen': s_val_all['share_degraded'],
                             'share_degraded_new': s_te_all['share_degraded'],
                             'ex_acc_quantile_model_mean': per_subj['ex_acc_quantile_model'].mean()})
        # ---- decision rule and fair comparisons (pooled over held-out repetitions) ----
        rule = decision_rule(te_q, te_yq)
        prec_bin, rec_bin = precision_at_recall(te_yq, te_p, rule['recall']) if np.isfinite(te_p).all() else (np.nan, np.nan)
        prec_med, rec_med = precision_at_recall(te_yq, te_q[:, 1], rule['recall'])
        aucs = np.array(te_folds_auc, dtype=float)
        rule_rows.append({'seed': seed, **rule,
                          'binary_precision_at_same_recall': prec_bin, 'binary_recall_reached': rec_bin,
                          'median_precision_at_same_recall': prec_med, 'median_recall_reached': rec_med,
                          'auc_median_fold_mean': np.nanmean(aucs[:, 0]), 'auc_lower_fold_mean': np.nanmean(aucs[:, 1]),
                          'auc_binary_fold_mean': np.nanmean(aucs[:, 2]) if np.isfinite(aucs[:, 2]).any() else np.nan,
                          'auc_median_pooled': safe_auc(te_yq, te_q[:, 1]), 'auc_lower_pooled': safe_auc(te_yq, te_q[:, 0]),
                          'auc_binary_pooled': safe_auc(te_yq, te_p) if np.isfinite(te_p).all() else np.nan})
        # ---- sensor slip: coverage of the CLEAN score, width, shift of the median ----
        for name in [str(n) for n in Q[fq[0]]['slip_names']]:
            cov_c, cov_s, wr, shift, qs_all, yq_all = [], [], [], [], [], []
            alerts_bin = 0; false_bin = 0
            for f in fq:
                P = Q[f]; te = P['idx_test']; z = labels[f]['z'][te]; yq = labels[f]['yq'][te]
                qs = P[f'slip_q__{name}']
                cov_c.append(np.mean((z >= P['q_test'][:, 0]) & (z <= P['q_test'][:, 2])))
                cov_s.append(np.mean((z >= qs[:, 0]) & (z <= qs[:, 2])))
                wr.append(np.mean(qs[:, 2] - qs[:, 0]) / np.mean(P['q_test'][:, 2] - P['q_test'][:, 0]))
                shift.append(np.mean(qs[:, 1] - P['q_test'][:, 1]))
                qs_all.append(qs); yq_all.append(yq)
                if B.get(f) is not None:
                    pb = np.round(B[f][f'slip_q__{name}'].ravel()).astype(int)
                    alerts_bin += int(pb.sum()); false_bin += int(((pb == 1) & (yq == 0)).sum())
            r = decision_rule(np.concatenate(qs_all), np.concatenate(yq_all))
            slip_rows.append({'seed': seed, 'condition': name,
                              'coverage_clean_subject_mean': np.mean(cov_c),
                              'coverage_slip_subject_mean': np.mean(cov_s),
                              'width_ratio_subject_mean': np.mean(wr),
                              'median_shift_mean': np.mean(shift),
                              'p_coverage_change_wilcoxon': safe_wilcoxon(cov_c, cov_s),
                              'p_width_ratio_vs_1_wilcoxon': safe_wilcoxon(wr, np.ones(len(wr))),
                              'rule_alerts': r['alerts'], 'rule_precision': r['precision'],
                              'binary_alerts': alerts_bin, 'binary_false_alerts': false_bin})
        ens[seed] = Q
    # ---- seed ensemble: spread of the median across seeds ----
    ens_rows = []
    if len(ens) >= 2:
        common = [f for f in fold_ids if all(ens[s][f] is not None for s in ens)]
        spread = {'seen': [], 'new': []}; slip_spread = {}
        for f in common:
            Ps = [ens[s][f] for s in ens]
            spread['seen'].append(np.std([P['q_val'][:, 1] for P in Ps], axis=0).mean())
            spread['new'].append(np.std([P['q_test'][:, 1] for P in Ps], axis=0).mean())
            for name in [str(n) for n in Ps[0]['slip_names']]:
                slip_spread.setdefault(name, []).append(
                    np.std([P[f'slip_q__{name}'][:, 1] for P in Ps], axis=0).mean() / spread['new'][-1])
        ens_rows.append({'members': len(ens), 'folds': len(common),
                         'spread_seen_mean': np.mean(spread['seen']), 'spread_new_mean': np.mean(spread['new']),
                         'ratio_new_vs_seen': np.mean(spread['new']) / np.mean(spread['seen']),
                         'p_new_vs_seen_wilcoxon': safe_wilcoxon(spread['new'], spread['seen']),
                         **{f'ratio_slip_vs_clean__{k}': np.mean(v) for k, v in slip_spread.items()}})
    tables = {'step0_baseline': step0_rows, 'coverage_by_subject': cov_rows, 'coverage_overall': overall_rows,
              'decision_rule': rule_rows, 'slip': slip_rows, 'ensemble': ens_rows}
    for name, rows in tables.items():
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{name}.csv'), index=False, float_format='%.4f')
    # ---- seed-level summary of the headline numbers ----
    def rng(rows, key):
        v = [r[key] for r in rows if np.isfinite(r[key])]
        return {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'max': float(np.max(v)), 'seeds': len(v)} if v else None
    if step0_rows:
        s0 = {k: rng(step0_rows, k) for k in ('ex_acc_mean', 'ex_f1_mean', 'q_acc_mean', 'q_auc_mean',
                                               'precision_degraded', 'recall_degraded')}
        pub = {'ex_acc_mean': 'ex_acc', 'ex_f1_mean': 'ex_f1', 'q_acc_mean': 'q_acc', 'q_auc_mean': 'q_auc',
               'precision_degraded': 'precision_degraded', 'recall_degraded': 'recall_degraded'}
        for k, v in s0.items():
            if v:
                v['published'] = PUBLISHED[pub[k]]
                v['published_inside_seed_range'] = bool(v['min'] - 5e-4 <= PUBLISHED[pub[k]] <= v['max'] + 5e-4)
        summary['step0'] = s0
    if overall_rows:
        summary['coverage'] = {k: rng(overall_rows, k) for k in overall_rows[0] if k not in ('seed', 'folds')}
        summary['decision_rule'] = {k: rng(rule_rows, k) for k in rule_rows[0] if k != 'seed'}
        summary['slip'] = {}
        for name in sorted({r['condition'] for r in slip_rows}):
            rows = [r for r in slip_rows if r['condition'] == name]
            summary['slip'][name] = {k: rng(rows, k) for k in rows[0] if k not in ('seed', 'condition')}
    if ens_rows:
        summary['ensemble'] = ens_rows[0]
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.bool_): return bool(o)
        return o
    with open(os.path.join(out_dir, 'summary.json'), 'w') as fh:
        json.dump(clean(summary), fh, indent=2)
    log(f'summary tables written to {out_dir}')
    return summary, {k: pd.DataFrame(v) for k, v in tables.items()}


# =============================================================================
# 8. Figures (static PNG, aggregate data only)
# =============================================================================
INK, INK_2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
SERIES = ['#2a78d6', '#eb6834']   # validated categorical slots 1-2 (light surface)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_figures(tables, out_dir, nominal=0.90):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    cov = tables.get('coverage_by_subject')
    if cov is not None and len(cov):
        g = cov.groupby('subject')[['coverage_seen_people', 'coverage']].mean().sort_values('coverage')
        fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE); _style(ax)
        x = np.arange(len(g))
        ax.axhline(nominal, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(0.995, nominal + 0.01, 'nominal 90%', color=INK_2, fontsize=9, ha='right', va='bottom',
                transform=ax.get_yaxis_transform())
        ax.set_xlim(-0.6, len(g) - 0.4)
        ax.plot(x, g['coverage_seen_people'], 'o', ms=7, color=SERIES[0], mec=SURFACE, mew=1.5,
                label='Seen people (validation split, same fold)')
        ax.plot(x, g['coverage'], 'o', ms=7, color=SERIES[1], mec=SURFACE, mew=1.5,
                label='The held-out person')
        ax.set_xticks(x); ax.set_xticklabels([s.replace('Subject_', 'S') for s in g.index], color=INK_2)
        ax.set_ylim(0, 1.02); ax.set_ylabel('Share of repetitions inside the 90% range', color=INK_2, fontsize=9)
        ax.set_title('Coverage of the 90% range, per held-out person', color=INK, fontsize=11, loc='left')
        ax.legend(frameon=False, fontsize=9, loc='lower right', labelcolor=INK_2)
        fig.tight_layout(); p = os.path.join(out_dir, 'coverage_by_person.png'); fig.savefig(p, dpi=200); plt.close(fig)
        paths.append(p)
    slip = tables.get('slip')
    if slip is not None and len(slip):
        s = slip[~slip['condition'].str.endswith('_random')].copy()
        s['axis'] = s['condition'].str.split('_').str[0]
        s['deg'] = s['condition'].str.split('_').str[1].astype(float)
        m = s.groupby(['axis', 'deg'])[['coverage_slip_subject_mean', 'width_ratio_subject_mean']].mean().reset_index()
        names = {'z': 'Twist on the wrist face (z, as CCNCPS)', 'x': 'Turn about the forearm (x)'}
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
        for ax, col, ylab, ref in ((axes[0], 'coverage_slip_subject_mean', 'Coverage of the clean score', nominal),
                                   (axes[1], 'width_ratio_subject_mean', 'Range width, slipped / clean', 1.0)):
            _style(ax)
            ax.axhline(ref, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
            for k, axis in enumerate(['z', 'x']):
                d = m[m['axis'] == axis].sort_values('deg')
                if not len(d): continue
                ax.plot(d['deg'], d[col], '-o', lw=2, ms=6, color=SERIES[k], mec=SURFACE, mew=1.5, label=names[axis])
            ax.set_xlabel('Simulated slip angle (degrees)', color=INK_2, fontsize=9)
            ax.set_ylabel(ylab, color=INK_2, fontsize=9)
        axes[0].set_ylim(0, 1.02)
        axes[0].set_title('Does the range still contain the true score?', color=INK, fontsize=11, loc='left')
        axes[1].set_title('Does the range widen?', color=INK, fontsize=11, loc='left')
        axes[0].legend(frameon=False, fontsize=9, loc='lower left', labelcolor=INK_2)
        fig.tight_layout(); p = os.path.join(out_dir, 'slip_sweep.png'); fig.savefig(p, dpi=200); plt.close(fig)
        paths.append(p)
    return paths
