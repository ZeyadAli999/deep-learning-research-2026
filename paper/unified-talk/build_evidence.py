from pathlib import Path
import csv
import hashlib
import json
import subprocess
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper/results/task07"
OUT = Path(__file__).with_name("evidence.tex")
V2_RELEASE = "2c05159d33b3ab3e145774f029dff78375c5b394"
V2_PATH = "docs/v2/evidence/task15/results"


def v2_evidence():
    digests = {
        "primary.json": "578b3d38717f8115d4c695da11623b0988bd1d90f624941d5ae3aaaa67f49c07",
        "secondary.json": "95a4e738a22c6f83c9ed4e134868ba325b2aa1e38da0a8ea8790f1c4d4d4266d",
    }
    data = {}
    for name, expected in digests.items():
        blob = subprocess.check_output(
            ["git", "show", f"{V2_RELEASE}:{V2_PATH}/{name}"], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"Frozen V2 aggregate hash mismatch: {name}")
        data[name] = json.loads(blob)
    result = {}
    for prefix, model in (("Res", "resnet20"), ("Mob", "mobilenetv2-05")):
        effect = data["primary.json"]["effects"][model]
        assert not effect["positive"] and effect["adjusted_ci97_5"][1] < 0
        values = dict(Mean=effect["mean_pp"], Sd=effect["sample_sd_pp"])
        for name, value in zip(("SeedA", "SeedB", "SeedC"), effect["seed_pp"], strict=True):
            values[name] = value
        for name, field in (("Ord", "ci95"), ("Adj", "adjusted_ci97_5")):
            values[name+"Lo"], values[name+"Hi"] = effect[field]
        for scope, suffix in (("source", "Source"), ("v1_types", "Familiar")):
            values[suffix] = data["secondary.json"][model][scope]["benefit_minus_comparator_pp"]["3_entropy"]["mean"]
        result.update({f"VTwo{prefix}{name}": value for name, value in values.items()})
    return result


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
    text += f"% V2 aggregate source: {V2_RELEASE}.\n"
    for name, value in v2_evidence().items():
        text += f"\\newcommand{{\\{name}}}{{{value:.6f}}}\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
if __name__ == "__main__":
    write()
