"""Read-only inspection of the compiled projection deck and rehearsal plan."""
from pathlib import Path
import hashlib
import re
import sys

import fitz

base = Path(__file__).resolve().parent
pdf = Path(sys.argv[1]) if len(sys.argv) == 2 else base / "build/talk.pdf"
assert pdf.is_file(), pdf

with fitz.open(pdf) as deck:
    assert len(deck) == 18
    pages = [page.get_text() for page in deck]
    for page in deck:
        assert abs(page.rect.width / page.rect.height - 16 / 9) < 0.001
        assert not page.get_images(), f"Unexpected raster image on slide {page.number+1}"
        for x0, y0, x1, y1, *_ in page.get_text("blocks"):
            assert -0.1 <= x0 < x1 <= page.rect.width + 0.1
            assert -0.1 <= y0 < y1 <= page.rect.height + 0.1
    for slide in (2, 3, 5, 6, 8, 10, 11):
        assert len(deck[slide-1].get_drawings()) > 0, slide

for token in ("4.165", "2.220", "0.3844", "0.2952", "0.4847", "0.403", "1.374", "0.834", "0.908"):
    assert token in pages[4], token
for token in ("72.264%", "72.059%", "71.420%", "0.6389", "0.5503", "0.7292", "2.920%", "1.639%"):
    assert token in pages[5], token
assert "ResNet-20" in pages[10] and "MobileNetV2-0.5" in pages[10]
assert not any(re.search(r"\bpending\b", page, re.I) for page in pages)
for token in ("0.1542", "0.1048", "97.5%"):
    assert token in pages[10], token
for token in ("0.8702", "0.5499", "0.6352", "0.3468", "1.95", "1.79"):
    assert token in pages[11], token
for token in ("0.154218", "0.104835", "0.202572", "0.073456", "0.115591", "0.007099"):
    assert token in pages[17], token
assert all("Backup " in slide for slide in pages[12:])

notes = (base / "PRESENTER_NOTES.md").read_text(encoding="utf-8")
slots = re.findall(r"^\| (\d+) \| (\d+):(\d+)–(\d+):(\d+) \| (.*?) \|", notes, re.M)
assert len(slots) == 12
end = 0
speakers = {}
for expected, (slide, fm, fs, tm, ts, name) in enumerate(slots, 1):
    start, stop = int(fm)*60+int(fs), int(tm)*60+int(ts)
    assert int(slide) == expected and start == end and stop > start
    end = stop
    speakers[name] = speakers.get(name, 0) + stop-start
assert end == 720 and sorted(speakers.values()) == [240, 240, 240]
assert [slot[-1] for slot in slots] == ["Khaled"] * 4 + ["Zeyad"] * 4 + ["Rewan"] * 4
assert "awaits steward scoring" not in notes
for slide, name in enumerate([slot[-1] for slot in slots], 1):
    assert f"**{slide} — {name}," in notes
questions = (base / "DEFENSE_QUESTION_BANK.md").read_text(encoding="utf-8")
assert re.findall(r"^(\d+)\. \*\*", questions, re.M) == list(map(str, range(1, 53)))
print("18 widescreen slides, in-bounds text, vector plots, V1 labels and reviewed V2 figures verified.")
print("720-second plan, 240 seconds per speaker and 52 consecutive defense questions verified.")
print("Projection PDF SHA-256", hashlib.sha256(pdf.read_bytes()).hexdigest())
