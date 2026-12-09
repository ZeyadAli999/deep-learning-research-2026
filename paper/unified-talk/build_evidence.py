from pathlib import Path
import csv
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper/results/task07"
OUT = Path(__file__).with_name("evidence.tex")
def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
def write():
    macro = {(r["policy"],r["metric"]): float(r["mean"]) for r in read("policy-macro.csv")}
    eff = {r["effect"]: r for r in read("paired-effects.csv")}
    cond = {(r["condition"],r["policy"],r["metric"]): float(r["mean"]) for r in read("condition-summary.csv")}
    out = {"CleanCost": macro["clean_cutoff","passes"], "NoiseCost": macro["noise_cutoff","passes"]}
    for p, label in [("fixed_three","Fixed"),("entropy_rank","Rank"),("random_expected","Random")]:
        for name,key in [("Acc","accuracy"),("Help","helpful_flip_rate"),("Harm","harmful_flip_rate")]:
            out[label+name] = 100*macro[p,key]
    for name,key in [("Drift","budget_drift_reduction"),("Rank","accuracy_gain_pp")]:
        for col, label in [("mean","Mean"),("sample_sd","SD"),("ci95_low","Lo"),("ci95_high","Hi"),
                           ("adjusted_ci97_5_low","AdjLo"),("adjusted_ci97_5_high","AdjHi")]:
            out[name+label] = float(eff[key][col])
    for condition,name in [("defocus_blur-2","Defocus"),("pixelate-2","Pixel")]:
        for p,label in [("clean_cutoff","Clean"),("noise_cutoff","Noise")]:
            out[name+label] = cond[condition,p,"absolute_deviation"]
    assert out["FixedAcc"] > out["RankAcc"] > out["RandomAcc"]
    assert out["DriftAdjLo"] > 0 and out["RankAdjLo"] > 0
    assert out["DefocusNoise"] > out["DefocusClean"] and out["PixelNoise"] > out["PixelClean"]
    text = "% Generated from the accepted V1 aggregate CSVs.\n"
    for k,v in out.items():
        precision = 4 if k.endswith(("Mean","SD","Lo","Hi")) else 3
        text += f"\\newcommand{{\\{k}}}{{{v:.{precision}f}}}\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
if __name__ == "__main__":
    write()
