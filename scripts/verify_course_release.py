"""Verify the course release from committed aggregate evidence and build outputs."""
import csv
import hashlib
import io
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = "65a9cbd48322aab3edf0a50d41a2d05ddf8028cd"
V2 = "2c05159d33b3ab3e145774f029dff78375c5b394"
MANIFEST = "0ada5c2d14ad0813ea61f92aa0d7788be605ffe0"
PINS = (V1, V2, MANIFEST, "a5bb8ddfc76f84eea412dd50adc832fe48660c06",
        "ba14dc4bc26c9e29ce9709210b6ffa81dd58366e", "05c69bce09409babbf4f106131330a06fbecc1b8")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    for pin in PINS:
        git("merge-base", "--is-ancestor", pin, "HEAD")
    path = "docs/v2/evidence/task15/reviewed-aggregate-manifest.json"
    raw = git("show", f"{MANIFEST}:{path}")
    check(sha(raw) == "948be7d4de9ea9858fe29f0a3eace05d0249eef9437063cfae3b7848eef6af15",
          "Manifest digest changed")
    manifest = json.loads(raw)
    folder = manifest["source_path"]
    data = {}
    for name, digest in manifest["release_files"].items():
        payload = git("show", f"HEAD:{folder}/{name}")
        check(sha(payload) == digest, f"Release file changed: {name}")
        data[name] = payload
    check(len(data) == 15 and manifest["source_commit"] == V2, "Wrong release scope")
    for pin, frozen in ((V1, "paper/results/task07"), (V2, "src/aie332")):
        git("diff", "--exit-code", pin, "HEAD", "--", frozen)

    source = list(csv.DictReader(io.StringIO(data["condition-policies.csv"].decode())))
    def key(row):
        return (row["architecture"], int(row["seed"]), row["corruption"], int(row["severity"]),
                int(row["budget"]), row["policy"])
    cells = {key(row): row for row in source}
    check(len(source) == len(cells) == 9900 and len({k[:4] for k in cells}) == 450, "Wrong scored census")
    browser = json.loads((ROOT / "dashboard/dist/research.json").read_bytes())
    ui = browser["v2"]
    check(ui["manifestSha"] == sha(raw) and ui["verifiedShards"] == 450
          and browser["runtime"] is None and browser["gpuMinutes"] == 67.2
          and browser["v2ActualForwards"] == 16_200_000, "Wrong dashboard provenance or compute")
    scoped = {(r["model"], r["seed"], r["corruption"], r["severity"], r["passes"], r["policy"]): r
              for r in ui["cells"]}
    check(set(scoped) == set(cells), "Dashboard census mismatch")
    for k, r in cells.items():
        base = cells[(*k[:4], 1, "fixed")]
        check(int(r["correct_q4"]) - int(base["correct_q4"]) ==
              int(r["helpful_q4"]) - int(r["harmful_q4"]), f"Flip identity: {k}")
        check(int(r["logical_passes"]) == 7200*k[4] and r["budget_deviation"] == "0", f"Pass count: {k}")
        for a, b in (("accuracy", "accuracy_pct"), ("helpful", "helpful_pct"), ("harmful", "harmful_pct")):
            check(scoped[k][a] == float(r[b]), f"Dashboard {a}: {k}")

    paper = (ROOT / "paper/unified/main.tex").read_text(encoding="utf-8")
    slides = (ROOT / "paper/unified-talk/evidence.tex").read_text(encoding="utf-8")
    for arch, entry in json.loads(data["primary.json"])["effects"].items():
        effects = []
        for seed in (17, 41, 83):
            differences = [(int(r["correct_q4"]) - int(cells[(*k[:5], "entropy")]["correct_q4"]))/288
                           for k, r in cells.items()
                           if k[:2] == (arch, seed) and k[4:] == (3, "benefit") and r["stratum"] == "new"]
            check(len(differences) == 45, "Primary stratum changed")
            effects.append(statistics.mean(differences))
        check(all(math.isclose(a, b, abs_tol=1e-11) for a, b in zip(effects, entry["seed_pp"], strict=True)),
              f"Primary seeds: {arch}")
        for value in (*entry["seed_pp"], entry["mean_pp"], entry["sample_sd_pp"],
                      *entry["ci95"], *entry["adjusted_ci97_5"]):
            display = f"{value:.6f}"
            check(display in paper and display in slides, f"Inconsistent paper or deck value: {display}")
        row = next(r for r in ui["effects"] if r["model"] == arch)
        check(row["adjusted"] == entry["adjusted_ci97_5"] and row["ci"] == entry["ci95"]
              and row["estimate"] == entry["mean_pp"], f"Dashboard primary intervals: {arch}")

    for file in (ROOT / "README.md", *(ROOT / "docs/release").glob("*.md")):
        for target in re.findall(r"\]\(([^)\n]+)\)", file.read_text(encoding="utf-8")):
            if "://" not in target and not target.startswith("#"):
                check((file.parent / target.split("#")[0]).exists(), f"Broken link in {file.name}: {target}")
    for path in git("ls-tree", "-r", "--name-only", "HEAD").decode().splitlines():
        check(not re.search(r"(^|/)(\.env|kaggle\.json|access_token)$|\.(npz|npy|ckpt|pth|pt|eml|pem|key)$",
                            path, re.I), f"Private file type: {path}")
    for artifact in (ROOT / "dashboard/dist").rglob("*"):
        if artifact.is_file():
            check(artifact.suffix in {".json", ".html", ".js", ".css", ".woff2", ".svg"},
                  f"Unexpected browser asset: {artifact.name}")
            if artifact.suffix in {".json", ".html", ".js", ".css", ".svg"}:
                check(not re.search(rb"-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----|Bearer [A-Za-z0-9._-]{20,}|oauth_token=|token_secret=",
                                    artifact.read_bytes()), f"Credential-like asset: {artifact.name}")
    print("Six reachable pins, 15 exact blobs, 9,900 rows, six seed effects, PDF source values, links and privacy checks passed.")


if __name__ == "__main__":
    main()
