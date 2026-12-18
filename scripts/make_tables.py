"""Generate LaTeX table fragments from ``results.json`` without retyping numbers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGES = ("Baboon", "Peppers", "Lena")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=Path("results/results.json"))
    parser.add_argument("--output-dir", default=Path("results/tables"))
    args = parser.parse_args()

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    def write(name: str, text: str) -> None:
        (output / name).write_text(text, encoding="utf-8")
        print("wrote", name)

    # Adjacent-pixel correlation.
    text = r"""\begin{table}[htbp]
\centering
\caption{Adjacent-pixel correlation coefficients ($10^4$ randomly selected pairs per direction, per channel).}
\label{tab:corr}
\small
\begin{tabular}{llccc|ccc}
\toprule
 & & \multicolumn{3}{c|}{Plaintext} & \multicolumn{3}{c}{Ciphertext} \\
Image & Dir. & R & G & B & R & G & B \\
\midrule
"""
    for image in IMAGES:
        record = results["images"][image]
        for label, key in zip(("H", "V", "D"), ("h", "v", "d")):
            name = image if label == "H" else ""
            text += (
                f"{name} & {label} & "
                + " & ".join(f"{v:.4f}" for v in record["corr_plain"][key])
                + " & "
                + " & ".join(f"{v:.4f}" for v in record["corr_cipher"][key])
                + " \\\\\n"
            )
        if image != IMAGES[-1]:
            text += "\\midrule\n"
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    write("tab_corr.tex", text)

    # Information entropy.
    text = r"""\begin{table}[htbp]
\centering
\caption{Information entropy of the three colour channels (ideal value 8).}
\label{tab:entropy}
\small
\begin{tabular}{lccc|ccc}
\toprule
 & \multicolumn{3}{c|}{Plaintext} & \multicolumn{3}{c}{Ciphertext} \\
Image & R & G & B & R & G & B \\
\midrule
"""
    for image in IMAGES:
        record = results["images"][image]
        text += (
            f"{image} & "
            + " & ".join(f"{v:.4f}" for v in record["entropy"]["plain"])
            + " & "
            + " & ".join(f"{v:.4f}" for v in record["entropy"]["cipher"])
            + " \\\\\n"
        )
    mean_plain = sum(
        results["images"][image]["entropy"]["plain"][c] for image in IMAGES for c in range(3)
    ) / 9
    mean_cipher = sum(
        results["images"][image]["entropy"]["cipher"][c] for image in IMAGES for c in range(3)
    ) / 9
    text += (
        "\\midrule\n"
        f"Mean & \\multicolumn{{3}}{{c|}}{{{mean_plain:.4f}}} & "
        f"\\multicolumn{{3}}{{c}}{{{mean_cipher:.4f}}} \\\\\n"
    )
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    write("tab_entropy.tex", text)

    # NPCR and UACI.
    text = r"""\begin{table}[htbp]
\centering
\caption{Differential attack (one plaintext bit flipped) versus key sensitivity (one key bit flipped). Ideal values: NPCR $=99.6094\%$, UACI $=33.4635\%$.}
\label{tab:npcr}
\small
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Plaintext bit flip} & \multicolumn{2}{c}{Key bit flip} \\
Image & NPCR (\%) & UACI (\%) & NPCR (\%) & UACI (\%) \\
\midrule
"""
    for image in IMAGES:
        record = results["images"][image]
        text += (
            f"{image} & {record['differential']['npcr']:.4f} & "
            f"{record['differential']['uaci']:.4f} & "
            f"{record['key_sensitivity']['npcr']:.4f} & "
            f"{record['key_sensitivity']['uaci']:.4f} \\\\\n"
        )

    def mean(field: str, metric: str) -> float:
        return sum(results["images"][image][field][metric] for image in IMAGES) / 3

    text += (
        "\\midrule\n"
        f"Mean & {mean('differential', 'npcr'):.4f} & {mean('differential', 'uaci'):.4f} & "
        f"{mean('key_sensitivity', 'npcr'):.4f} & {mean('key_sensitivity', 'uaci'):.4f} \\\\\n"
    )
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    write("tab_npcr.tex", text)

    # Statistical randomness.
    text = r"""\begin{table}[htbp]
\centering
\caption{Statistical randomness of the ciphertext. $\chi^2$ uniformity test of the histogram (255 d.o.f.; 5\% critical value $293.25$), and four NIST SP~800-22 tests on the complete ciphertext bit stream ($8\times512^2\times3$ bits). Entries below the double rule are acceptance $p$-values; $p>0.01$ passes.}
\label{tab:stats}
\small
\begin{tabular}{lccccccc}
\toprule
Image & $\chi^2_R$ & $\chi^2_G$ & $\chi^2_B$ & Frequency & Runs & Block freq. & ApEn \\
\midrule
"""
    all_pass = True
    for image in IMAGES:
        record = results["images"][image]
        chi_square = [stat for stat, _ in record["chi2"]]
        tests = record["nist"]
        all_pass &= all(stat < 293.25 for stat in chi_square)
        all_pass &= all(value > 0.01 for value in tests.values())
        text += (
            f"{image} & "
            + " & ".join(f"{value:.2f}" for value in chi_square)
            + " & "
            + f"{tests['frequency']:.4f} & {tests['runs']:.4f} & "
            f"{tests['block_frequency']:.4f} & {tests['approx_entropy']:.4f} \\\\\n"
        )
    verdict = "all satisfied" if all_pass else "not all satisfied"
    text += (
        "\\midrule\n"
        "Pass criterion & \\multicolumn{7}{c}{$\\chi^2<293.25$; all NIST $p>0.01$ \\quad "
        f"({verdict})}} \\\\\n"
    )
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    write("tab_stats.tex", text)

    # PSNR / SSIM and robustness.
    text = r"""\begin{table}[htbp]
\centering
\caption{Visual quality and robustness. Left block: plaintext versus ciphertext. Right blocks: PSNR (dB) of the recovered plaintext after the ciphertext is corrupted (Gaussian variance as a fraction of $255^2$; salt-and-pepper density).}
\label{tab:psnr}
\small
\begin{tabular}{lc|ccc|ccc}
\toprule
 & Plain vs.\ cipher & \multicolumn{3}{c|}{Gaussian} & \multicolumn{3}{c}{Salt \& pepper} \\
Image & PSNR / SSIM & 0.005 & 0.010 & 0.020 & 0.05 & 0.10 & 0.20 \\
\midrule
"""
    for image in IMAGES:
        record = results["images"][image]
        noise = record["noise_psnr"]
        text += (
            f"{image} & {record['psnr_plain_cipher']:.2f} / "
            f"{record['ssim_plain_cipher']:.4f} & "
            f"{noise['gauss_0.005']:.2f} & {noise['gauss_0.01']:.2f} & "
            f"{noise['gauss_0.02']:.2f} & {noise['sp_0.05']:.2f} & "
            f"{noise['sp_0.1']:.2f} & {noise['sp_0.2']:.2f} \\\\\n"
        )
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    write("tab_psnr.tex", text)

    # Ablation.
    text = r"""\begin{table}[htbp]
\centering
\caption{Ablation study, means over the three test images. A pure permutation cannot change the pixel multiset: position scrambling alone is insufficient.}
\label{tab:ablation}
\small
\begin{tabular}{lcccc}
\toprule
Variant & Entropy & NPCR (\%) & UACI (\%) & mean $|r|$ \\
\midrule
"""
    for key in ("Permutation only (QRW)", "DNA + keystream only", "Full scheme"):
        rows = results["ablation"][key]
        entropy = sum(row["entropy"] for row in rows) / len(rows)
        npcr = sum(row["npcr"] for row in rows) / len(rows)
        uaci = sum(row["uaci"] for row in rows) / len(rows)
        corr = sum(row["corr"] for row in rows) / len(rows)
        text += f"{key} & {entropy:.4f} & {npcr:.2f} & {uaci:.2f} & {corr:.4f} \\\\\n"
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    write("tab_ablation.tex", text)

    # Cost.
    runtime = results["runtime"]
    config = results["config"]
    steps = [results["images"][image]["schedule"]["steps"] for image in IMAGES]
    text = (
        r"""\begin{table}[htbp]
\centering
\caption{Measured cost of the classical reference implementation for $512\times512$ RGB images (best of five runs; Python """
        + str(config["python"])
        + ", NumPy "
        + str(config["numpy"])
        + r""").}
\label{tab:runtime}
\small
\begin{tabular}{lc}
\toprule
Item & Value \\
\midrule
"""
    )
    text += "Block size $2^w\\times2^w$ & $4\\times4$ \\\\\n"
    text += "Number of blocks $N_b$ & 16384 \\\\\n"
    text += f"QRW lattice sites / walk length $T$ & 16384 / {min(steps)}--{max(steps)} \\\\\n"
    text += f"Encryption time & {runtime['enc_mean'] * 1000:.1f} ms \\\\\n"
    text += f"Decryption time & {runtime['dec_mean'] * 1000:.1f} ms \\\\\n"
    text += f"Throughput & {runtime['throughput_MBps']:.2f} MB/s \\\\\n"
    text += "\\midrule\n"
    text += "Data qubits (24 colour + 18 position) & 42 \\\\\n"
    text += "Ancilla qubits (DNA codec, $4\\times4$ block) & 18 \\\\\n"
    text += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    write("tab_runtime.tex", text)

    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
