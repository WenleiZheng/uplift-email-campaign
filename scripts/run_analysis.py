"""Run the whole analysis: A/B test, variance reduction, uplift models, figures.

    python scripts/run_analysis.py            # full run
    python scripts/run_analysis.py --quick    # fewer repeated splits and bootstrap draws
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from uplift import abtest, data, metrics, models, plots

ROOT = Path(__file__).resolve().parents[1]
ARM_LABELS = {"mens": "Men's e-mail", "womens": "Women's e-mail"}
RULE = "Rule: bought that category last year"
FLAGS = {"mens": "bought men's items last year", "womens": "bought women's items last year", "newbie": "new customer in the last year"}
SEED = 42
COSTS = [0.01, 0.02, 0.03, 0.04, 0.06]


def ab_analysis(df: pd.DataFrame, n_boot: int) -> dict:
    out: dict = {}

    counts = df["segment"].value_counts()
    chi2, p = abtest.srm_test(counts.to_numpy())
    out["srm"] = {"counts": {k: int(v) for k, v in counts.items()}, "chi2": chi2, "p_value": p}

    features = data.make_features(df)
    control = df["segment"] == data.CONTROL
    balance = {}
    for arm, label in data.ARMS.items():
        treated = df["segment"] == label
        smd = {c: abtest.standardized_mean_difference(features.loc[treated, c], features.loc[control, c]) for c in features}
        balance[arm] = {"max_abs_smd": max(abs(v) for v in smd.values()), "smd": smd}
    out["balance"] = balance

    rows = []
    for arm, label in data.ARMS.items():
        for outcome in data.OUTCOMES:
            y_t, y_c = df.loc[df["segment"] == label, outcome], df.loc[control, outcome]
            eff = abtest.diff_in_means(y_t, y_c)
            row = {
                "arm": arm,
                "arm_label": ARM_LABELS[arm],
                "outcome": outcome,
                "control_mean": float(y_c.mean()),
                "treated_mean": float(y_t.mean()),
                **eff.to_dict(),
                "relative_lift": float(eff.estimate / y_c.mean()),
                "mde_80": abtest.minimum_detectable_effect(float(y_c.std(ddof=1)), len(y_t), len(y_c)),
            }
            if outcome == "spend":
                row["bootstrap_ci"] = abtest.bootstrap_diff(y_t, y_c, n_boot=n_boot, seed=SEED)
            rows.append(row)
    for row, adj in zip(rows, abtest.holm([r["p_value"] for r in rows])):
        row["p_holm"] = float(adj)
    out["effects"] = rows

    # head-to-head: men's vs women's e-mail
    out["mens_vs_womens"] = {
        outcome: abtest.diff_in_means(
            df.loc[df["segment"] == data.ARMS["mens"], outcome], df.loc[df["segment"] == data.ARMS["womens"], outcome]
        ).to_dict()
        for outcome in data.OUTCOMES
    }

    # variance reduction with pre-experiment covariates
    reduction = []
    for arm in data.ARMS:
        sub, t = data.arm_vs_control(df, arm)
        X = data.make_features(sub, drop_first=True).to_numpy()
        for outcome in data.OUTCOMES:
            y = sub[outcome].to_numpy(float)
            raw = abtest.diff_in_means(y[t == 1], y[t == 0])
            y_cuped, theta = abtest.cuped_adjust(y, sub["history"].to_numpy())
            cuped = abtest.diff_in_means(y_cuped[t == 1], y_cuped[t == 0])
            lin = abtest.regression_adjusted(y, t, X)
            reduction.append(
                {
                    "arm": arm,
                    "outcome": outcome,
                    "corr_with_history": float(np.corrcoef(y, sub["history"])[0, 1]),
                    "raw_estimate": raw.estimate,
                    "raw_se": raw.se,
                    "cuped_estimate": cuped.estimate,
                    "cuped_se": cuped.se,
                    "cuped_variance_reduction": 1 - (cuped.se / raw.se) ** 2,
                    "lin_estimate": lin.estimate,
                    "lin_se": lin.se,
                    "lin_variance_reduction": 1 - (lin.se / raw.se) ** 2,
                }
            )
    out["variance_reduction"] = reduction

    # simple subgroups: effect on visits by purchase history
    segments = []
    for arm in data.ARMS:
        sub, t = data.arm_vs_control(df, arm)
        y = sub["visit"].to_numpy(float)
        for flag, label in FLAGS.items():
            f = sub[flag].to_numpy() == 1
            yes = abtest.diff_in_means(y[f & (t == 1)], y[f & (t == 0)])
            no = abtest.diff_in_means(y[~f & (t == 1)], y[~f & (t == 0)])
            gap_se = float(np.hypot(yes.se, no.se))
            gap = abtest._effect(yes.estimate - no.estimate, gap_se)
            segments.append(
                {"arm": arm, "flag": flag, "label": label, "share_yes": float(f.mean()), "yes": yes.to_dict(), "no": no.to_dict(), "gap": gap.to_dict()}
            )
    for row, adj in zip(segments, abtest.holm([s["gap"]["p_value"] for s in segments])):
        row["gap_p_holm"] = float(adj)
    out["segments"] = segments
    return out


def split(X, t, y, seed: int):
    strata = t * 2 + y
    return train_test_split(X, t, y, test_size=0.3, random_state=seed, stratify=strata)


def uplift_analysis(df: pd.DataFrame, n_boot: int, n_splits: int) -> tuple[dict, dict, dict]:
    out, curves, bins = {}, {}, {}
    for arm in data.ARMS:
        sub, t = data.arm_vs_control(df, arm)
        X = data.make_features(sub).to_numpy()
        y = sub["visit"].to_numpy()

        # headline: one fixed 70/30 split
        Xtr, Xte, ttr, tte, ytr, yte = split(X, t, y, SEED)
        rule_col = data.NUMERIC.index(arm)  # 0/1 flag: bought men's / women's items last year
        scores = {name: m.fit(Xtr, ttr, ytr).predict(Xte) for name, m in models.default_learners(SEED).items()}
        scores[RULE] = Xte[:, rule_col]
        boot = metrics.bootstrap_qini(yte, tte, scores, n_boot=n_boot, seed=SEED)
        ate = float(yte[tte == 1].mean() - yte[tte == 0].mean())

        # robustness: repeat the split and the fit with other seeds
        repeated = {name: [] for name in scores}
        for s in range(n_splits):
            a_tr, a_te, b_tr, b_te, c_tr, c_te = split(X, t, y, 1000 + s)
            for name, m in models.default_learners(1000 + s).items():
                repeated[name].append(metrics.qini_coefficient(c_te, b_te, m.fit(a_tr, b_tr, c_tr).predict(a_te)))
            repeated[RULE].append(metrics.qini_coefficient(c_te, b_te, a_te[:, rule_col]))

        # targeting economics: e-mail cost expressed as a share of the value of one extra visit
        targeting = {}
        for cost in COSTS:
            row = {"send_all": metrics.net_gain(yte, tte, np.ones(len(yte), bool), cost)}
            for name, s in scores.items():
                # models: send when predicted uplift exceeds the cost; the rule is a 0/1 flag
                sel = s > 0.5 if name == RULE else s > cost
                row[name] = {"share_sent": float(sel.mean()), "net": metrics.net_gain(yte, tte, sel, cost),
                             "net_ci": [float(v) for v in metrics.bootstrap_net_gain(yte, tte, sel, cost, n_boot=min(n_boot, 500), seed=SEED)]}
            targeting[str(cost)] = row

        table = {}
        for name, s in scores.items():
            rep = np.array(repeated[name])
            table[name] = {
                "qini": metrics.qini_coefficient(yte, tte, s),
                "qini_ci": [float(v) for v in boot[name].quantile([0.025, 0.975])],
                "share_top_30": metrics.share_of_effect_at(yte, tte, s, 0.3),
                "share_top_50": metrics.share_of_effect_at(yte, tte, s, 0.5),
                "repeated_mean": float(rep.mean()),
                "repeated_sd": float(rep.std(ddof=1)),
                "repeated_share_positive": float((rep > 0).mean()),
                "score_sd": float(np.std(s)),
            }
        best = max((k for k in table if k != RULE), key=lambda k: table[k]["repeated_mean"])
        out[arm] = {
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "test_ate": ate,
            "random_area": ate / 2,
            "models": table,
            "targeting": targeting,
            "model_shown_in_bins": best,
            "bins": metrics.uplift_by_bin(yte, tte, scores[best], n_bins=5).to_dict(orient="records"),
        }
        curves[ARM_LABELS[arm]] = {name: metrics.qini_curve(yte, tte, s) for name, s in scores.items()}
        bins[ARM_LABELS[arm]] = {"model": best, "ate": ate, "table": metrics.uplift_by_bin(yte, tte, scores[best], n_bins=5)}
    return out, curves, bins


def write_tables(results: dict, path: Path) -> None:
    lines = ["## Average effects (each e-mail vs no e-mail)", ""]
    lines += ["| Arm | Outcome | Control | Treated | Difference (95% CI) | Relative | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for r in results["ab"]["effects"]:
        if r["outcome"] == "spend":
            fmt = lambda v: f"${v:.2f}"
            diff = f"+${r['estimate']:.2f} (${r['ci_low']:.2f} to ${r['ci_high']:.2f})"
        else:
            fmt = lambda v: f"{100 * v:.2f}%"
            diff = f"{100 * r['estimate']:+.2f} pp ({100 * r['ci_low']:.2f} to {100 * r['ci_high']:.2f})"
        p = "<0.001" if r["p_holm"] < 0.001 else f"{r['p_holm']:.3f}"
        lines.append(
            f"| {r['arm_label']} | {r['outcome']} | {fmt(r['control_mean'])} | {fmt(r['treated_mean'])} | {diff} | {100 * r['relative_lift']:+.0f}% | {p} |"
        )

    lines += ["", "## Variance reduction from pre-experiment covariates", ""]
    lines += ["| Arm | Outcome | corr(outcome, history) | SE raw | SE CUPED (history) | Variance cut | SE regression-adjusted (all covariates) | Variance cut |", "|---|---|---|---|---|---|---|---|"]
    for r in results["ab"]["variance_reduction"]:
        lines.append(
            f"| {ARM_LABELS[r['arm']]} | {r['outcome']} | {r['corr_with_history']:.3f} | {r['raw_se']:.5f} | {r['cuped_se']:.5f} | "
            f"{100 * r['cuped_variance_reduction']:.1f}% | {r['lin_se']:.5f} | {100 * r['lin_variance_reduction']:.1f}% |"
        )

    lines += ["", "## Effect on visits by purchase history", ""]
    lines += ["| Arm | Subgroup | Share of customers | Effect if yes (95% CI) | Effect if no (95% CI) | Gap, yes - no | p (Holm) |", "|---|---|---|---|---|---|---|"]
    pp = lambda e: f"{100 * e['estimate']:+.2f} pp ({100 * e['ci_low']:.2f} to {100 * e['ci_high']:.2f})"
    for s in results["ab"]["segments"]:
        p = "<0.001" if s["gap_p_holm"] < 0.001 else f"{s['gap_p_holm']:.3f}"
        lines.append(f"| {ARM_LABELS[s['arm']]} | {s['label']} | {100 * s['share_yes']:.0f}% | {pp(s['yes'])} | {pp(s['no'])} | {100 * s['gap']['estimate']:+.2f} pp | {p} |")

    for arm, res in results["uplift"].items():
        lines += ["", f"## Uplift models, {ARM_LABELS[arm]} vs no e-mail, outcome = visit", ""]
        lines.append(
            f"Hold-out: {res['n_test']:,} customers; average effect on the hold-out {100 * res['test_ate']:.2f} pp. Qini is in percentage points (x100)."
        )
        lines += ["", "| Model | Qini, fixed split (95% bootstrap CI) | Share of effect in top 30% | in top 50% | Qini over repeated splits, mean ± sd | Splits with Qini > 0 |", "|---|---|---|---|---|---|"]
        for name, m in res["models"].items():
            lines.append(
                f"| {name} | {100 * m['qini']:.3f} ({100 * m['qini_ci'][0]:.3f} to {100 * m['qini_ci'][1]:.3f}) | {100 * m['share_top_30']:.0f}% | "
                f"{100 * m['share_top_50']:.0f}% | {100 * m['repeated_mean']:.3f} ± {100 * m['repeated_sd']:.3f} | {100 * m['repeated_share_positive']:.0f}% |"
            )
        lines.append("| Random targeting | 0 | 30% | 50% | 0 | |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    n_boot, n_splits = (200, 3) if args.quick else (2000, 20)

    df = data.load(data.download(ROOT / "data" / "hillstrom.csv"))
    ab = ab_analysis(df, n_boot)
    uplift, curves, bins = uplift_analysis(df, n_boot, n_splits)
    results = {"settings": {"seed": SEED, "n_boot": n_boot, "n_splits": n_splits}, "ab": ab, "uplift": uplift}

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(results, indent=2, default=float))
    write_tables(results, ROOT / "results" / "tables.md")
    plots.effects(ab["effects"], ROOT / "figures" / "effects.png")
    plots.qini(curves, ROOT / "figures" / "qini.png")
    plots.uplift_bins(bins, ROOT / "figures" / "uplift_bins.png")
    print((ROOT / "results" / "tables.md").read_text())


if __name__ == "__main__":
    main()
