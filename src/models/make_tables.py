"""Turn the csv results into markdown tables (mean ± std) for the report."""
import pandas as pd

from src.config import TABLES_DIR

METRICS = ["accuracy", "precision", "recall", "f1"]


def fmt(row):
    return {m: f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_std']:.3f}" for m in METRICS}


def md_table(rows, first_cols):
    cols = first_cols + [m.capitalize() if m != "f1" else "Macro F1" for m in METRICS]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for first, row in rows:
        vals = list(first) + list(fmt(row).values())
        lines.append("| " + " | ".join(str(v) for v in vals) + " |")
    return "\n".join(lines)


def main():
    parts = []

    ab = pd.read_csv(TABLES_DIR / "bow_ablation.csv")
    rows = []
    for _, r in ab.iterrows():
        has_p = not pd.isna(r.get("p_vs_baseline"))
        delta = f"{r.delta_f1:+.3f}" if has_p else ""
        p = f"{r.p_vs_baseline:.3f}" if has_p else ""
        kept = "" if pd.isna(r.get("kept")) else ("yes" if r.kept else "no")
        rows.append(((r.step, delta, p, kept, f"{r.C_mode:g}"), r))
    parts.append("### Assignment 1 – add-one preprocessing ablation (K = 200)\n\n"
                 + md_table(rows, ["Step", "ΔF1", "p vs baseline", "Kept", "C (mode)"]))

    sw = pd.read_csv(TABLES_DIR / "bow_vocab_sweep.csv")
    for pipe in ["baseline", "final"]:
        rows = [((int(r.k), f"{r.C_mode:g}"), r) for _, r in sw[sw.pipeline == pipe].iterrows()]
        parts.append(f"### Assignment 1 – vocabulary size, {pipe} pipeline\n\n"
                     + md_table(rows, ["K", "C (mode)"]))

    main_res = TABLES_DIR / "cnn_main_results.csv"
    if main_res.exists():
        cnn = pd.read_csv(main_res)
        rows = [((r.model, r.variant, int(r.dim), f"{r.C_mode:g}"), r) for _, r in cnn.iterrows()]
        parts.append("### Assignment 2 – pre-trained CNN embeddings\n\n"
                     + md_table(rows, ["Model", "Preprocessing", "Dim", "C (mode)"]))

        allv = pd.read_csv(TABLES_DIR / "cnn_all_variants.csv")
        piv = allv.pivot(index="model", columns="variant", values="f1_mean").round(3)
        parts.append("### Assignment 2 – macro F1 per preprocessing variant\n\n" + piv.to_markdown())

    text = "\n\n".join(parts) + "\n"
    (TABLES_DIR / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
