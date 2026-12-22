"""Copy a finished training run into the site, and write its numbers everywhere they appear.

  python si/train/publish.py OUT_DIR

Every published number comes from OUT_DIR/metrics.json, so the pages, both READMEs and the model cannot disagree."""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
shutil.copy(out / "sentinel-v1.json", ROOT / "si/model/sentinel-v1.json")
shutil.copy(out / "metrics.json", ROOT / "si/model/metrics.json")
m = json.loads((out / "metrics.json").read_text())
L, Q, S, C = m["loops"], m["quality_gate"], m["segmentation"], m["change"]
one, five, best = C["single"], C["burst5"], C["best"]


def p(v):
    return f"{100 * v:.0f}%"


def ci(v):
    return f"{100 * v[0]:.0f} to {100 * v[1]:.0f}%"


short = f"""| Tested on {m['test_frames']} simulated scans and {best['visits_total']} pairs of visits it never saw | Result |
| --- | --- |
| Loops found | {p(L['recall'])} |
| Width error, median | {p(L['width_median_abs_rel_err'])} |
| True widths inside the 95% error bar | {p(L['width_ci95_coverage'])} |
| Scan Check agrees with the truth | {p(Q['accuracy'])} |
| Changed loops caught (width changed by 23% or more) | {p(best['sensitivity'])} |
| Unchanged loops left alone | {p(best['specificity'])} |"""

full = f"""| Measure | Result |
| --- | --- |
| Capillary pixels, Dice | {S['capillary_dice']:.2f} (precision {S['capillary_precision']:.2f}, recall {S['capillary_recall']:.2f}) |
| Glare pixels, Dice | {S['glare_dice']:.2f} |
| Loops found, recall / precision | {p(L['recall'])} / {p(L['precision'])} ({L['n_true']} true loops, on scans that pass the check) |
| Width, median error against exact truth | {100 * L['width_median_abs_rel_err']:.1f}% ({L['n_widths']} loops; median bias {100 * L['width_bias']:+.1f}%) |
| 95% error bars that contain the truth | {p(L['width_ci95_coverage'])} |
| Scan Check agrees with truth | {100 * Q['accuracy']:.1f}% (sends back {p(Q['retake_when_unusable'])} of unusable scans, passes {p(Q['pass_when_usable'])} of usable ones) |
| Re-aligning a re-seated finger | median {best['registration_median_err_px']:.2f} working px, {p(best['registration_within_3px'])} within 3 px |

Change detection, on the same {best['visits_total']} unseen pairs of visits. Loops were widened by 1.3 to 1.7x or narrowed to 0.6 to 0.77x:

| Captures per visit | Changed loops caught | Unchanged loops left alone | Pairs passing the check | Loops (changed / unchanged) |
| --- | --- | --- | --- | --- |
""" + "\n".join(f"| {name} | {p(c['sensitivity'])} ({ci(c['sensitivity_ci95'])}) | {p(c['specificity'])} ({ci(c['specificity_ci95'])}) | {c['visits_passing_check']} | {c['changed_loops']} / {c['unchanged_loops']} |"
                for name, c in (("One", one), ("**Sharpest one of five (used on the page)**", best), ("First three, combined", C["burst3"]), ("Five, combined", five))) + "\n\nRanges are 95% intervals from resampling whole visits. Combining captures did not help: the four rows agree within their intervals. The noise that hides a change comes from the visit (oil, light, finger position), not from the camera."


def fill(path, tag, text):
    f = ROOT / path
    s, n = re.subn(rf"(<!-- {tag} -->\n).*?(\n<!-- /{tag} -->)", lambda k: k[1] + text + k[2], f.read_text(), flags=re.S)
    assert n == 1, f"{path} needs one <!-- {tag} --> block"
    f.write_text(s)


fill("README.md", "sentinel-results", short)
fill("si/README.md", "sentinel-results", full)
f = ROOT / "index.html"
s = f.read_text()
for label, v in (("Loops found, simulated", p(L["recall"])), ("Width error, simulated", p(L["width_median_abs_rel_err"])), ("Error bars that hold", p(L["width_ci95_coverage"]))):
    s, n = re.subn(rf"\['{label}', '[^']*'\]", f"['{label}', '{v}']", s)
    assert n == 1, label
f.write_text(s)
print(short, "\n\n", full)
