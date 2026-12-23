"""Copy a finished training run into the site, and write its numbers everywhere they appear.

  python si/train/publish.py OUT_DIR         # a training run: model, metrics and every number from them
  python si/train/publish.py --trial FILE    # gate-trial.json from gate_trial.py: the head-to-head numbers

Every published number comes from OUT_DIR/metrics.json, so the pages, both READMEs and the model cannot disagree."""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fill(path, tag, text):
    f = ROOT / path
    s, n = re.subn(rf"(<!-- {tag} -->\n).*?(\n<!-- /{tag} -->)", lambda k: k[1] + text + k[2], f.read_text(), flags=re.S)
    assert n == 1, f"{path} needs one <!-- {tag} --> block"
    f.write_text(s)


def trial(src):
    d = json.loads(Path(src).read_text())
    (ROOT / "si/model/gate-trial.json").write_text(json.dumps(d, indent=2) + "\n")
    names = dict(first="Measure the first try", october="Keep the sharpest (Captrail in October)", tuned="Keep the sharpest, with the best cut-off we could find", sentinel="**Sentinel**")
    parts = dict(refuse_only="Sentinel, first try it accepts", rank_only="Sentinel, clearest try, never refuses")
    pc = lambda v: f"{100 * v:.0f}%"

    def rows(P, names=names):
        return "\n".join(f"| {n} | {pc(P[k]['wrong_share'])} ({pc(P[k]['wrong_share_ci95'][0])[:-1]} to {pc(P[k]['wrong_share_ci95'][1])}) | {P[k]['correct_per_finger']:.1f} | {pc(P[k]['refused'])} |" for k, n in names.items())
    head = "| Which scan gets measured | Reported widths that are wrong | Correct widths per finger | Fingers refused |\n| --- | --- | --- | --- |\n"
    L, T, C = d["same_light"]["policies"], d["per_try"], d["constant_answer"]
    fill("README.md", "trial-results", head + rows(d["policies"]) + f"\n\nWith one steady light and no glare, the gap is smaller: {pc(L['october']['wrong_share'])} wrong against {pc(L['sentinel']['wrong_share'])} with Sentinel, on {d['same_light']['fingers']} other fingers.\n\nIn the main run, most of the gain comes from judging blur better, not from refusing: always taking Sentinel's clearest try, with no refusals, also gives {pc(d['policies']['rank_only']['wrong_share'])}.")
    fill("si/README.md", "trial-results", f"{d['fingers']} simulated fingers, {d['tries']} tries each:\n\n" + head + rows(d["policies"], {**names, **parts})
         + f"\n\nSame light, no glare, {d['same_light']['fingers']} other fingers (added after seeing the result above):\n\n" + head + rows(d["same_light"]["policies"], {**names, **parts})
         + "\n\nThe cut-off was tuned on fingers with changing light and carried over, so it is not the best one for steady light."
         + "\n\nWrong share, October minus Sentinel, on the same fingers: " + " and ".join(f"{100 * g['wrong_share']:.0f} points ({100 * g['ci95'][0]:.0f} to {100 * g['ci95'][1]:.0f}) {w}" for g, w in ((d["october_minus_sentinel"], "in the main run"), (d["same_light"]["october_minus_sentinel"], "in steady light"))) + "."
         + f"\n\nRanges are 95% intervals from resampling whole fingers. The worst glare in any try covered {pc(d['max_glare_frac'])} of the frame, under the 15% limit, so no try was refused for glare."
         + f"\n\n**Where the gain comes from.** The last two rows split Sentinel in two and were added after a review of the result. Most of the gain is from ranking tries by estimated blur. Refusing matters most when there is only one scan: {pc(T['refused']['wrong_share'])} of widths on the {T['refused']['tries']} tries it refuses are wrong, against {pc(T['passed']['wrong_share'])} on the {T['passed']['tries']} it passes."
         + f"\n\n**Would a guess do as well?** Simulated loops vary little in width. Always answering {C['width_um']} µm would be within 25% for {pc(C['constant_within_25pct'])} of the {C['loops']} loops matched on the scans Sentinel picks, with a median error of {pc(C['constant_median_err'])}. Its measured widths are within 25% for {pc(C['sentinel_within_25pct'])}, with a median error of {pc(C['sentinel_median_err'])}."
         + f"\n\n**The live Best of 8** also shows \"Too blurry to zoom, retake\" at scores of 300 or less. Every simulated try scored {d['max_sharpness']:.0f} or less, good ones included, so that note could not tell them apart, and the app still lets you measure. That is why the old check never refuses here.")
    f = ROOT / "index.html"
    s = f.read_text()
    for tag, v in (("october", d["policies"]["october"]), ("sentinel", d["policies"]["sentinel"]),
                   ("october_same", d["same_light"]["policies"]["october"]), ("sentinel_same", d["same_light"]["policies"]["sentinel"])):
        s, n = re.subn(rf'(<b data-trial="{tag}">)[^<]*', lambda k: k[1] + pc(v["wrong_share"]), s)
        assert n == 1, tag
    f.write_text(s)


if sys.argv[1] == "--trial":
    trial(sys.argv[2])
    sys.exit()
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


fill("README.md", "sentinel-results", short)
fill("si/README.md", "sentinel-results", full)
f = ROOT / "index.html"
s = f.read_text()
for label, v in (("Loops found, simulated", p(L["recall"])), ("Width error, simulated", p(L["width_median_abs_rel_err"])), ("Error bars that hold", p(L["width_ci95_coverage"]))):
    s, n = re.subn(rf"\['{label}', '[^']*'\]", f"['{label}', '{v}']", s)
    assert n == 1, label
f.write_text(s)
print(short, "\n\n", full)
