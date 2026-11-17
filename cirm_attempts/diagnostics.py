"""Bounded, source-only best-checkpoint diagnostics for Issue #3.

GPU extraction is called by the runner inside its resource ledger. This module
never selects a checkpoint, starts GPU work on import, or accesses target data.
Probe fits run on CPU, once per predeclared representation/condition/recipe.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F


REPRESENTATIONS = ("c", "u", "hc_summary", "e_0", "e_1", "e_2", "e_3", "e_4",
                   "e_concat", "z", "g", "expert_logit_0", "expert_logit_1", "expert_logit_2",
                   "expert_logit_3", "expert_logit_4", "final_logit")
MLP_VARIANTS = {"cirm_mask_uncond_v1", "cirm_dual_cond_v1"}


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _ordered(items, purpose):
    return sorted(items, key=lambda r: hashlib.sha256(f"2021|{purpose}|{r['sample_id']}".encode()).hexdigest())


def select_probe_records(records, cap=128):
    """Stable per-cell sample selection independent of method and input order."""
    if cap != 128:
        raise ValueError("Issue #3 fixes the per-cell probe maximum at 128")
    if len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("Duplicate source sample ID")
    cells = {}
    for r in records:
        cells.setdefault((str(r["domain"]), int(r["class_id"])), []).append(r)
    selected, roles = [], {}
    for cell in sorted(cells):
        group = _ordered(cells[cell], "select")[:cap]
        tune_n = max(1, math.floor(len(group) * 0.25)) if len(group) >= 2 else 0
        tune = {r["sample_id"] for r in _ordered(group, "tune")[:tune_n]}
        selected.extend(group)
        roles.update({r["sample_id"]: "probe_tune" if r["sample_id"] in tune else "probe_fit" for r in group})
    return selected, roles


def _identity(identity):
    required = ("run_id", "variant_id", "checkpoint_role", "checkpoint_sha256", "execution_code_ref")
    if any(not identity.get(k) for k in required) or identity.get("checkpoint_role") != "best":
        raise ValueError("Diagnostics require explicit source-selected best checkpoint identity")
    if len(identity["checkpoint_sha256"]) != 64:
        raise ValueError("Expected full best checkpoint SHA-256")
    return {k: identity[k] for k in required}


def write_cache(path, arrays, metadata, guard=None):
    """Save only fixed-size representations; no raw text or token matrices."""
    path = Path(path)
    allowed = set(REPRESENTATIONS) | {"expert_logits", "sample_id", "y", "d", "domain", "length", "role"}
    if set(arrays) != allowed:
        raise ValueError(f"Unexpected/missing cache fields: {set(arrays) ^ allowed}")
    if metadata["split"] not in {"source_train", "source_val"}:
        raise ValueError("Target data forbidden in diagnostics cache")
    n = len(arrays["sample_id"])
    if n == 0 or len(set(arrays["sample_id"].tolist())) != n:
        raise ValueError("Empty cache or duplicated sample IDs")
    for key, value in arrays.items():
        if len(value) != n:
            raise ValueError(f"Cache row mismatch for {key}")
        if key in (*REPRESENTATIONS, "expert_logits") and (value.ndim != 2 or not np.isfinite(value).all()):
            raise ValueError(f"Invalid representation {key}")
    contract = dict(metadata, sample_ids_sha256=json_digest(arrays["sample_id"].tolist()), n=n)
    meta_path = path.with_suffix(".json")
    if path.exists() or meta_path.exists():
        if path.exists() and meta_path.exists():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old["contract"] == contract and old["sha256"] == digest_file(path):
                return old
        raise RuntimeError("Refusing to overwrite a diagnostics cache with different identity")
    # np.savez_compressed can expand incompressible data slightly. Reserve a
    # conservative ZIP/NPY bound *before* creating the temporary artifact.
    reserve_bytes = math.ceil(sum(value.nbytes for value in arrays.values()) * 1.01) + 1024 * 1024
    if guard:
        guard(extra=reserve_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)
    if guard:
        guard()
    os.replace(temporary, path)
    summary = {"contract": contract, "sha256": digest_file(path), "bytes": path.stat().st_size}
    write_json(meta_path, summary)
    return summary


@torch.no_grad()
def extract_source_cache(model, data, path, split, identity, selected_ids=None, roles=None,
                         batch_size=32, token_budget=4096, guard=None):
    """Extract frozen eval representations from the runner's explicit Split.

    The caller already loaded and verified best weights and wraps this function
    in the attempt's GPU-time ledger. guard checks cumulative time and storage.
    """
    from .adapter import forward_documents

    identity = _identity(identity)
    if split not in {"source_train", "source_val"}:
        raise ValueError("Only source splits are accepted")
    mapping = data.mapping
    if any(r["domain"] not in mapping for r in data.records):
        raise ValueError("Non-source domain in diagnostics data")
    all_ids = [r["sample_id"] for r in data.records]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate source IDs")
    wanted = set(selected_ids) if selected_ids is not None else set(all_ids)
    if not wanted or not wanted.issubset(set(all_ids)):
        raise ValueError("Probe selection is empty or not from source_train")
    indices = [i for i, sid in enumerate(all_ids) if sid in wanted]
    device = next(model.head.parameters()).device.type
    metadata = {"split": split, "identity": identity, "domain_mapping": mapping,
                "precision": "BF16 CUDA encoder / FP32 downstream, eval" if device == "cuda"
                else "CPU encoder / FP32 downstream, eval",
                "cache_dtype": "float32", "device": device}
    path = Path(path)
    if path.exists() and path.with_suffix(".json").exists():
        old = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        desired_ids = [all_ids[i] for i in indices]
        contract = dict(metadata, n=len(indices), sample_ids_sha256=json_digest(desired_ids))
        if old["contract"] == contract and old["sha256"] == digest_file(path):
            return old
        raise RuntimeError("Existing source cache identity mismatch")
    was_training = model.training
    model.eval()
    columns = {k: [] for k in (*REPRESENTATIONS, "expert_logits")}
    try:
        for pos in range(0, len(indices), batch_size):
            if guard:
                guard()
            ix = indices[pos:pos + batch_size]
            docs = model.encoder([data.ids[i] for i in ix])
            out = forward_documents(model.head, docs, token_budget=token_budget, return_aux=True)
            aux = out.aux
            tensors = {k: aux[k] for k in ("c", "u", "hc_summary", "g", "z")}
            tensors.update({f"e_{k}": aux["e"][:, k] for k in range(5)})
            tensors["e_concat"] = aux["e"].flatten(1)
            tensors["expert_logits"] = model.head.classifier(aux["e"]).squeeze(-1)
            tensors.update({f"expert_logit_{k}": tensors["expert_logits"][:, k:k + 1] for k in range(5)})
            tensors["final_logit"] = out.logits.reshape(-1, 1)
            for name, value in tensors.items():
                columns[name].append(value.detach().float().cpu().numpy())
        arrays = {k: np.concatenate(v, axis=0) for k, v in columns.items()}
        rr = [data.records[i] for i in indices]
        arrays.update(sample_id=np.array([r["sample_id"] for r in rr]),
                      y=np.array([r["class_id"] for r in rr], dtype=np.int64),
                      d=np.array([mapping[r["domain"]] for r in rr], dtype=np.int64),
                      domain=np.array([r["domain"] for r in rr]),
                      length=np.array([len(data.ids[i]) + model.encoder.special for i in indices], dtype=np.int64),
                      role=np.array([(roles or {}).get(r["sample_id"], split) for r in rr]))
        return write_cache(path, arrays, metadata, guard)
    finally:
        model.train(was_training)


def load_cache(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["sha256"] != digest_file(path):
        raise ValueError("Cache digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}, meta


def task_metrics(y, logits, d):
    y, logits, d = np.asarray(y), np.asarray(logits).reshape(-1), np.asarray(d)
    if not len(y):
        return {"status": "unavailable", "reason": "empty split", "n": 0}
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite task logits")
    pred = (logits >= 0).astype(int)
    per = {str(k): float(f1_score(y[d == k], pred[d == k], labels=[0, 1], average="macro", zero_division=0))
           for k in sorted(set(d.tolist()))}
    real, fake = y == 0, y == 1
    return {"status": "ok", "n": len(y), "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
            "domain_macro_f1": float(np.mean(list(per.values()))), "per_domain_macro_f1": per,
            "auroc": float(roc_auc_score(y, logits)) if len(set(y.tolist())) == 2 else None,
            "accuracy": float(accuracy_score(y, pred)),
            "real_false_positive_rate": float(pred[real].mean()) if real.any() else None,
            "fake_recall": float(pred[fake].mean()) if fake.any() else None,
            "predicted_fake_ratio": float(pred.mean()),
            "bce": float(np.mean(np.logaddexp(0, logits) - y * logits))}


def _counts(cache, mask, domains):
    return {str(d): {str(y): int(((cache["d"] == d) & (cache["y"] == y) & mask).sum())
                    for y in (0, 1)} for d in domains}


def _domain_metrics(truth, predictions, domains):
    recalls = {str(d): float((predictions[truth == d] == d).mean()) for d in domains}
    return {"balanced_accuracy": float(np.mean(list(recalls.values()))), "domain_recall": recalls,
            "effective_domains": len(domains), "chance_reference": 1.0 / len(domains)}


def _mlp_fit(xfit, yfit, xtune, ytune, xval, classes, recipe):
    # Isolate probe initialization/shuffling from CIRM and other fits.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(recipe["seed"])
        net = torch.nn.Sequential(torch.nn.Linear(xfit.shape[1], recipe["hidden"]), torch.nn.ReLU(),
                                  torch.nn.Linear(recipe["hidden"], classes))
        opt = torch.optim.AdamW(net.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
        xf, yf = torch.tensor(xfit, dtype=torch.float32), torch.tensor(yfit, dtype=torch.long)
        xt, yt = torch.tensor(xtune, dtype=torch.float32), torch.tensor(ytune, dtype=torch.long)
        generator = torch.Generator().manual_seed(recipe["seed"])
        best, state, stale, history, best_epoch = float("inf"), None, 0, [], None
        for epoch in range(1, recipe["max_epochs"] + 1):
            net.train()
            order = torch.randperm(len(yf), generator=generator)
            for ix in order.split(recipe["batch_size"]):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(xf[ix]), yf[ix])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite probe loss")
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                value = F.cross_entropy(net(xt), yt).item()
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite probe tune loss")
            history.append(value)
            if value < best:
                best, stale, best_epoch = value, 0, epoch
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                stale += 1
            if stale >= recipe["patience"]:
                break
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            pred = net(torch.tensor(xval, dtype=torch.float32)).argmax(-1).numpy()
        return pred, {"epochs": len(history), "best_epoch": best_epoch, "best_tune_ce": best,
                      "tune_ce_history": history}


def fit_probe_once(train, val, representation, condition, kind, protocol, cache_identity, state_dir,
                   expected_domains=None):
    """Persist a claim before fitting; interrupted fits are never silently repeated."""
    contract = {"cache_identity": cache_identity, "protocol_sha256": json_digest(protocol),
                "representation": representation, "condition": condition, "kind": kind,
                "expected_domains": sorted(expected_domains) if expected_domains is not None else None}
    key = json_digest(contract)
    state_path = Path(state_dir) / f"{key}.json"
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding="utf-8"))
        if old.get("contract") != contract:
            raise ValueError("Probe state contract mismatch")
        if old.get("status") == "complete":
            return old["result"]
        return {**contract, "status": "unavailable", "reason": "previous fit claimed/interrupted; automatic refit forbidden"}
    domains = sorted(expected_domains if expected_domains is not None
                     else set(train["d"].tolist()) | set(val["d"].tolist()))
    ct = np.ones(len(train["y"]), dtype=bool) if condition == "all" else train["y"] == int(condition[-1])
    cv = np.ones(len(val["y"]), dtype=bool) if condition == "all" else val["y"] == int(condition[-1])
    fit, tune = ct & (train["role"] == "probe_fit"), ct & (train["role"] == "probe_tune")
    counts = {"probe_fit": _counts(train, fit, domains), "probe_tune": _counts(train, tune, domains),
              "source_val": _counts(val, cv, domains)}
    result = {"representation": representation, "condition": condition, "kind": kind,
              "counts": counts, "n_fit": int(fit.sum()), "n_tune": int(tune.sum()), "n_val": int(cv.sum()),
              "expected_domains": len(domains), "effective_domains": len(set(val["d"][cv].tolist())),
              "chance_reference": 1 / len(domains) if domains else None}
    required = [("fit", train["d"][fit]), ("validation", val["d"][cv])]
    if kind == "mlp":
        required.append(("tune", train["d"][tune]))
    missing = {part: [int(d) for d in domains if d not in set(values.tolist())] for part, values in required}
    if len(domains) < 2 or any(missing.values()):
        result.update(status="unavailable", reason="missing domain group or fewer than two source domains", missing=missing)
        write_json(state_path, {"contract": contract, "status": "complete", "result": result})
        return result
    state_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation ensures even concurrent callers cannot duplicate a fit.
    with state_path.open("x", encoding="utf-8") as f:
        json.dump({"contract": contract, "status": "claimed", "started_unix": time.time()}, f)
    start = time.perf_counter()
    try:
        xf = train[representation][fit].astype(np.float64)
        mean, scale = xf.mean(0), xf.std(0)
        scale[scale < 1e-12] = 1
        xf = (xf - mean) / scale
        xt = (train[representation][tune].astype(np.float64) - mean) / scale
        xv = (val[representation][cv].astype(np.float64) - mean) / scale
        if kind == "linear":
            recipe = protocol["linear"]
            clf = LogisticRegression(**{k: recipe[k] for k in ("C", "solver", "max_iter", "tol", "class_weight", "random_state")})
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
                warnings.simplefilter("always")
                clf.fit(xf, train["d"][fit])
            pred = clf.predict(xv)
            detail = {"iterations": clf.n_iter_.tolist(), "warnings": [str(w.message) for w in caught]}
        elif kind == "mlp":
            remap = {int(d): i for i, d in enumerate(domains)}
            pred, detail = _mlp_fit(xf, np.array([remap[int(d)] for d in train["d"][fit]]), xt,
                                    np.array([remap[int(d)] for d in train["d"][tune]]), xv,
                                    len(domains), protocol["mlp"])
            pred = np.asarray(domains)[pred]
        else:
            raise ValueError("Undeclared probe family")
        result.update(status="ok", **_domain_metrics(val["d"][cv], pred, domains), **detail,
                      standardization_fit_ids_sha256=json_digest(train["sample_id"][fit].tolist()),
                      seconds=time.perf_counter() - start)
    except Exception as error:
        result.update(status="unavailable", reason=f"{type(error).__name__}: {error}", seconds=time.perf_counter() - start)
    write_json(state_path, {"contract": contract, "status": "complete", "result": result})
    return result


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def expert_diagnostics(cache):
    y, d = cache["y"], cache["d"]
    actual, experts, gates = cache["final_logit"].ravel(), cache["expert_logits"], cache["g"]
    if experts.shape != gates.shape or experts.shape[1] != 5:
        raise ValueError("Expected five experts and five gates")
    if not np.allclose(gates.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid gate weights")
    if not np.allclose((experts * gates).sum(1), actual, atol=5e-5, rtol=5e-5):
        raise ValueError("Expert logits do not reproduce shared linear-head mixture")
    variants = {"actual": actual, "equal_weight": experts.mean(1),
                "top_1": experts[np.arange(len(y)), gates.argmax(1)]}
    variants.update({f"single_{k}": experts[:, k] for k in range(5)})
    for k in range(5):
        remaining = gates.copy()
        remaining[:, k] = 0
        denom = remaining.sum(1)
        if np.any(denom <= 1e-12):
            variants[f"remove_{k}"] = None
        else:
            variants[f"remove_{k}"] = (experts * remaining).sum(1) / denom
    bce = np.logaddexp(0, experts) - y[:, None] * experts
    variants["oracle_min_bce_uses_true_y"] = experts[np.arange(len(y)), bce.argmin(1)]
    rows = []
    actual_errors = (actual >= 0) != y
    for name, values in variants.items():
        if values is None:
            rows.append({"intervention": name, "status": "unavailable", "reason": "zero residual gate mass"})
            continue
        error = (values >= 0) != y
        union = (error | actual_errors).sum()
        corr = float(np.corrcoef(actual, values)[0, 1]) if np.std(actual) > 1e-12 and np.std(values) > 1e-12 else None
        rows.append({"intervention": name, **task_metrics(y, values, d),
                     "mean_abs_logit_distance": float(np.abs(values - actual).mean()),
                     "max_abs_logit_distance": float(np.abs(values - actual).max()),
                     "prediction_disagreement": float(((values >= 0) != (actual >= 0)).mean()),
                     "error_overlap_fraction": float((error & actual_errors).mean()),
                     "error_jaccard": float((error & actual_errors).sum() / union) if union else None,
                     "logit_correlation": corr, "uses_true_y_to_route": name.startswith("oracle")})
    pairs = []
    for i in range(5):
        for j in range(i + 1, 5):
            a, b = experts[:, i], experts[:, j]
            ei, ej = (a >= 0) != y, (b >= 0) != y
            union = (ei | ej).sum()
            pairs.append({"expert_i": i, "expert_j": j,
                          "logit_correlation": float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else None,
                          "mean_abs_logit_distance": float(np.abs(a - b).mean()),
                          "error_overlap_fraction": float((ei & ej).mean()),
                          "error_jaccard": float((ei & ej).sum() / union) if union else None})
    routing = {"mean_gate": gates.mean(0).tolist(), "top1_fraction": [(gates.argmax(1) == k).mean().item() for k in range(5)],
               "mean_entropy": float(-(gates * np.log(np.maximum(gates, 1e-12))).sum(1).mean()),
               "interpretation": "Routing use and oracle complementarity do not establish semantic specialization."}
    return rows, pairs, routing


def run_cached_diagnostics(train_path, val_path, output_dir, protocol_path, threads=2):
    """CPU-only stage: cache identities lock the exact best, samples and protocol."""
    torch.set_num_threads(threads)
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    if protocol["protocol_id"] != "issue-3-source-probes-v1" or tuple(protocol["representations"]) != REPRESENTATIONS:
        raise ValueError("Unexpected probe protocol")
    train, tm = load_cache(train_path)
    val, vm = load_cache(val_path)
    if tm["contract"]["split"] != "source_train" or vm["contract"]["split"] != "source_val":
        raise ValueError("Wrong source cache split")
    if tm["contract"]["identity"] != vm["contract"]["identity"]:
        raise ValueError("Source caches belong to different checkpoints")
    if tm["contract"]["domain_mapping"] != vm["contract"]["domain_mapping"]:
        raise ValueError("Source domain mappings differ")
    if set(train["sample_id"]) & set(val["sample_id"]):
        raise ValueError("Probe fit and validation overlap")
    identity = _identity(tm["contract"]["identity"])
    output_dir = Path(output_dir)
    cache_identity = {"train_sha256": tm["sha256"], "val_sha256": vm["sha256"], "best": identity}
    locked = {"protocol_sha256": digest_file(protocol_path), "cache_identity": cache_identity,
              "expected_domains": sorted(tm["contract"]["domain_mapping"].values())}
    lock_path = output_dir / "diagnostics_lock.json"
    if lock_path.exists():
        if json.loads(lock_path.read_text(encoding="utf-8")) != locked:
            raise ValueError("Diagnostic protocol or cache changed after lock; automatic refitting forbidden")
    else:
        write_json(lock_path, locked)
    rows = []
    for kind in ("linear", "mlp"):
        if kind == "mlp" and identity["variant_id"] not in MLP_VARIANTS:
            continue
        representations = REPRESENTATIONS if kind == "linear" else ("c", "e_concat", "z")
        for representation in representations:
            for condition in protocol["conditions"]:
                result = fit_probe_once(train, val, representation, condition, kind, protocol,
                                        cache_identity, output_dir / "probe_fit_records",
                                        expected_domains=list(tm["contract"]["domain_mapping"].values()))
                rows.append({"run_id": identity["run_id"], "variant_id": identity["variant_id"], **result})
    write_csv(output_dir / "probe_results.csv", rows)
    write_json(output_dir / "probe_results.json", {"identity": identity, "protocol_sha256": json_digest(protocol),
                                                   "cache_identity": cache_identity, "results": rows})
    experts, pairs, routing = expert_diagnostics(val)
    write_csv(output_dir / "expert_diagnostics.csv", [{"run_id": identity["run_id"], **r} for r in experts])
    write_csv(output_dir / "expert_pairs.csv", [{"run_id": identity["run_id"], **r} for r in pairs])
    write_json(output_dir / "routing_diagnostics.json", routing)
    source = task_metrics(val["y"], val["final_logit"], val["d"])
    write_json(output_dir / "source_metrics.json", {"identity": identity, "metrics": source})
    return {"identity": identity, "source_metrics": source, "probe_rows": len(rows),
            "probe_ok": sum(r["status"] == "ok" for r in rows),
            "probe_unavailable": sum(r["status"] != "ok" for r in rows)}


def extract_diagnostic_caches(model, train, val, output_dir, identity, guard=None, token_budget=4096):
    selected, roles = select_probe_records(train.records)
    output_dir = Path(output_dir)
    selected_ids = [r["sample_id"] for r in selected]
    write_json(output_dir / "probe_selection.json", {"selected_ids": selected_ids, "roles": roles,
               "selection_sha256": json_digest({"ids": selected_ids, "roles": roles}),
               "source_val_ids_sha256": json_digest([r["sample_id"] for r in val.records])})
    paths = [output_dir / "cache" / "source_train.npz", output_dir / "cache" / "source_val.npz"]
    extract_source_cache(model, train, paths[0], "source_train", identity, selected_ids, roles,
                         token_budget=token_budget, guard=guard)
    extract_source_cache(model, val, paths[1], "source_val", identity,
                         token_budget=token_budget, guard=guard)
    return paths


def run_source_diagnostics(model, train, val, output_dir, identity, protocol_path, guard=None):
    paths = extract_diagnostic_caches(model, train, val, output_dir, identity, guard=guard)
    return run_cached_diagnostics(*paths, output_dir, protocol_path)
