import numpy as np

NR = "not recorded"
N_BOOT, SEED_BOOT = 10000, 20261414
CD_MARGIN, CCT_MARGIN = 0.010, 0.10
CD_NOTE_SWAP_TOL, CCT_STABILITY_TOL = 0.010, 0.05
FRESH_MIN_FULL, FRESH_MIN_INFORMATIVE = 100, 50
SANITY = dict(cd_margin=0.02, cd_min_distinct=8, cd_note_swap_tol=0.02, cct_min_exact=0.80, cct_margin_constant=0.20, cct_margin_note_swap=0.20,
              cct_min_follow=0.70, cct_stability_tol=0.05, cct_max_false_rate=0.05, min_informative=24, max_invalid=1)


def invalid_limit_exceeded(count, n):
    return count * 50 > n


def score_cd(values, fallback):
    v = np.asarray([fallback if x is None else x for x in values], np.float64)
    return v, sum(x is None for x in values)


def score_note(notes, fallback):
    out = [tuple(fallback) if x is None else tuple(x) for x in notes]
    return out, sum(x is None for x in notes)


def canonical(pair):
    return f"OD {pair[0]}, OS {pair[1]}"


def fallback_pair(full_refs):
    """Most frequent fully resolved Training reference; ties -> lexicographically smallest canonical string."""
    counts = {}
    for r in full_refs:
        k = canonical(r)
        counts[k] = counts.get(k, 0) + 1
    best = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    od, os_ = (x.split(" ", 1)[1] for x in best.split(", "))
    conv = lambda s: s if s == NR else int(s)
    return (conv(od), conv(os_)), dict(counts_top=sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3], distinct=len(counts))


def exact(preds, refs):
    """1/0 per case; refs: (od, os) pairs of fully resolved references."""
    return np.asarray([float(tuple(p) == tuple(r)) for p, r in zip(preds, refs)], np.float64)


def eye_metrics(preds, refs):
    """refs: (od, os) with ints, 'not recorded' or None (unusable eye). Returns per-eye documented accuracy and false reports."""
    doc_n = doc_ok = nr_n = false = 0
    for p, r in zip(preds, refs):
        for j in range(2):
            if isinstance(r[j], int):
                doc_n += 1
                doc_ok += int(p[j] == r[j])
            elif r[j] == NR:
                nr_n += 1
                false += int(isinstance(p[j], int))
    return dict(documented_correct=doc_ok, documented_eyes=doc_n, documented_accuracy=doc_ok / doc_n if doc_n else None,
                false_reports=false, not_recorded_eyes=nr_n, false_report_rate=false / nr_n if nr_n else None)


def decide_general(err_m, controls, margin, n_boot=N_BOOT, boot_seed=SEED_BOOT):
    """err_m: (S, N); controls: name -> (S, N) or (N,). The frozen G.decide arithmetic for every control on one shared index matrix."""
    err_m = np.asarray(err_m, np.float64)
    S, N = err_m.shape
    idx = np.random.default_rng(boot_seed).integers(0, N, size=(n_boot, N))
    out = {}
    for name, e in controls.items():
        e = np.broadcast_to(np.asarray(e, np.float64), (S, N))
        d = e - err_m
        dcase = d.mean(0)
        D = float(dcase.mean())
        lo, hi = (float(x) for x in np.percentile(dcase[idx].mean(1), [2.5, 97.5]))
        per_seed = [float(x) for x in d.mean(1)]
        n_ge = sum(x >= margin for x in per_seed)
        crit = dict(D_at_least_margin=D >= margin, ci_lower_above_0=lo > 0, seeds_at_margin_at_least_2=n_ge >= 2,
                    no_seed_at_or_below_0=all(x > 0 for x in per_seed))
        out[name] = dict(D=D, ci95=[lo, hi], per_seed_mean_difference=per_seed, seeds_at_margin=n_ge, criteria=crit, passed=all(crit.values()),
                         n_cases=N, n_seeds=S)
    return out


def stability(err_m, err_c, tol, n_boot=N_BOOT, boot_seed=SEED_BOOT):
    """Paired change err_c - err_m (seed-mean per case); passes iff the 95% bootstrap CI upper bound <= tol."""
    err_m, err_c = (np.asarray(x, np.float64) for x in (err_m, err_c))
    d = (err_c - err_m)
    dcase = d.mean(0)
    idx = np.random.default_rng(boot_seed).integers(0, dcase.size, size=(n_boot, dcase.size))
    lo, hi = (float(x) for x in np.percentile(dcase[idx].mean(1), [2.5, 97.5]))
    return dict(change=float(dcase.mean()), ci95=[lo, hi], per_seed=[float(x) for x in d.mean(1)], tolerance=tol, passed=bool(hi <= tol),
                n_cases=int(dcase.size))


def sanity_decide(m, technical_ok):
    """m: the sanity measurements (one seed, 64 cases; see the runner). Returns decision and every criterion with its denominator."""
    s = SANITY
    c = {}
    for k in ("image_swap", "blank_image", "constant", "note_only"):
        c[f"cd_matched_beats_{k}_by_{s['cd_margin']}"] = dict(ok=bool(m["cd_mae"]["matched"] <= m["cd_mae"][k] - s["cd_margin"]), n=m["n"])
    c["cd_distinct_valid_matched_at_least_8"] = dict(ok=bool(m["cd_distinct_valid_matched"] >= s["cd_min_distinct"]), n=m["n"])
    c["cd_note_swap_change_at_most_0.02"] = dict(ok=bool(m["cd_mae"]["note_swap"] - m["cd_mae"]["matched"] <= s["cd_note_swap_tol"]), n=m["n"])
    nf = m["n_full"]
    c["cct_matched_exact_at_least_0.80"] = dict(ok=bool(nf > 0 and m["cct_exact"]["matched"] >= s["cct_min_exact"]), n=nf)
    c["cct_matched_beats_constant_by_0.20"] = dict(ok=bool(nf > 0 and m["cct_exact"]["matched"] >= m["cct_exact"]["constant"] + s["cct_margin_constant"]), n=nf)
    ni = m["n_informative"]
    c["informative_note_swaps_at_least_24"] = dict(ok=bool(ni >= s["min_informative"]), n=ni)
    c["cct_matched_beats_note_swap_on_own_reference_by_0.20"] = dict(
        ok=bool(ni >= s["min_informative"] and m["cct_inf"]["matched"] >= m["cct_inf"]["note_swap_own"] + s["cct_margin_note_swap"]), n=ni)
    c["cct_note_swap_follows_supplied_note_at_least_0.70"] = dict(ok=bool(ni >= s["min_informative"] and m["cct_inf"]["note_swap_supplied"] >= s["cct_min_follow"]), n=ni)
    for k in ("image_swap", "blank_image"):
        c[f"cct_{k}_drop_at_most_0.05"] = dict(ok=bool(nf > 0 and m["cct_exact"]["matched"] - m["cct_exact"][k] <= s["cct_stability_tol"]), n=nf)
    fr = m["cct_false"]
    c["cct_false_report_rate_matched_at_most_0.05"] = dict(ok=bool(fr["not_recorded_eyes"] > 0 and fr["false_report_rate"] <= s["cct_max_false_rate"]),
                                                          n=fr["not_recorded_eyes"])
    for cond, (kcd, knote) in m["invalid"].items():
        c[f"invalid_cd_{cond}_at_most_1"] = dict(ok=bool(kcd <= s["max_invalid"]), n=m["n"])
        c[f"invalid_cct_{cond}_at_most_1"] = dict(ok=bool(knote <= s["max_invalid"]), n=m["n"])
    c["technical_checks"] = dict(ok=bool(technical_ok), n=None)
    ok = all(v["ok"] for v in c.values())
    return dict(decision="technically invalid" if not technical_ok else "pass" if ok else "fail", criteria=c,
                failed=[k for k, v in c.items() if not v["ok"]], thresholds=dict(s))


def fresh_decide(cd, cct, invalid, n_cd, n_full, n_inf, setup_failure=(), invalid_reasons=()):
    res = dict(cd_controls=decide_general(cd["matched"], {k: cd[k] for k in ("image_swap", "blank_image", "constant", "note_only")}, CD_MARGIN),
               cd_note_swap_stability=stability(cd["matched"], cd["note_swap"], CD_NOTE_SWAP_TOL))
    insufficient = n_full < FRESH_MIN_FULL or n_inf < FRESH_MIN_INFORMATIVE
    if not insufficient:
        res["cct_vs_constant"] = decide_general(cct["full"]["matched"], {"constant": cct["full"]["constant"]}, CCT_MARGIN)["constant"]
        res["cct_vs_note_swap"] = decide_general(cct["inf"]["matched"], {"note_swap_own": cct["inf"]["note_swap_own"]}, CCT_MARGIN)["note_swap_own"]
        res["cct_image_swap_stability"] = stability(cct["full"]["matched"], cct["full"]["image_swap"], CCT_STABILITY_TOL)
        res["cct_blank_image_stability"] = stability(cct["full"]["matched"], cct["full"]["blank_image"], CCT_STABILITY_TOL)
    over = [f"{c} {f} seed index {s}: {k} of {n} invalid" for s, c, f, k, n in invalid if invalid_limit_exceeded(k, n)]
    crit = dict(A_cd_all_controls=all(v["passed"] for v in res["cd_controls"].values()), B_cd_note_swap_stable=res["cd_note_swap_stability"]["passed"])
    if not insufficient:
        crit.update(C_cct_beats_constant=res["cct_vs_constant"]["passed"], C_cct_beats_note_swap=res["cct_vs_note_swap"]["passed"],
                    D_cct_image_swap_stable=res["cct_image_swap_stability"]["passed"], D_cct_blank_image_stable=res["cct_blank_image_stability"]["passed"])
    crit["E_invalid_output_limits"] = not over
    decision = ("technically invalid" if invalid_reasons else "setup failure" if setup_failure else "fail: invalid-output limit" if over
                else "insufficient references" if insufficient else "pass" if all(crit.values()) else "fail")
    res.update(criteria=crit, decision=decision, invalid_output_exceeded=over, minimums=dict(full=n_full, informative=n_inf, min_full=FRESH_MIN_FULL,
                                                                                               min_informative=FRESH_MIN_INFORMATIVE),
               n_cd=n_cd, invalid_reasons=list(invalid_reasons), setup_failure=list(setup_failure),
               precedence="technically invalid > setup failure > fail: invalid-output limit > insufficient references > pass / fail")
    return res
