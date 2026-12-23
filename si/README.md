# Captrail Sentinel

On-device AI for the Captrail microscope. Built in December 2026 for the Presidential SI Challenge. It runs on Captrail (the microscope, app and core simulator), which the team built in October 2026 for the Congressional App Challenge.

**The one problem it solves:** a bad scan still gives a number, and the number does not tell you it is wrong. Sentinel picks the clearest scan, refuses scans it cannot measure, says how to fix them, and gives a width with an error bar only when the scan supports one. Everything runs in the browser. No image leaves the device.

1. **Check.** Estimates focus blur and finds LED glare. Returns GOOD, USABLE or RETAKE, with a plain reason and a fix.
2. **Measure.** Labels every pixel as skin, capillary or glare. Each loop gets a number, a width in µm with a 95% error bar, a height and a tortuosity score.

There is also an early experiment, the **Change Tracker**. It takes up to five captures per visit and uses the sharpest. It aligns two visits by phase correlation, matches loops one to one and re-measures each loop at the same points in both. A small network gives the chance that the loop really changed, and a linear model estimates by how much. It misses close to half of real changes, so it is not part of the main claim.

Live page: https://captrail-app.vercel.app/sentinel.html

## How it was trained

There is no exact answer key for real capillary images, so Sentinel learns from physics. The team's simulator (`sims/capsim`) draws loops with known geometry and passes them through the microscope's optics: depth-varying blur, LED glare, oil bubbles, specks, sensor noise and JPEG. Every pixel and every width has exact truth. **No real finger images were used.**

| Stage | Model | Input | Output |
| --- | --- | --- | --- |
| Pixel network | MLP 19 → 32 → 24 → 3 | 19 filters per pixel: flat-field brightness, Hessian ridges at 4 scales, DoG, edges, redness, glare cues | skin / capillary / glare |
| Focus network | MLP 8 → 16 → 1 | 8 image statistics | blur sigma (drives RETAKE) |
| Width calibration | Linear, 4 terms | FWHM of the full-resolution profile across each limb, plus blur | lumen width with error bar |
| Change network | Logistic, 10 features | Paired measurements of one loop at the same points in two visits | chance of a real change |
| Change size | Linear, same 10 features | same | estimated change in width |

Training: 360 frames, 60 for choosing thresholds, and 160 pairs of visits with five captures each. Test, never used in training: 120 frames and 100 pairs of visits.

Within a simulated visit, the captures share skin, texture, lighting, contrast and oil. They differ in focus, a few pixels of movement, sensor noise and JPEG. So combining captures can only remove capture noise, never the differences between visits, which is also the limit on a real finger.

**Loop size matters.** Version 1.0 was trained on frames drawn at 0.65 to 1.25 µm per pixel, where loops are large. Tested at 2.5 µm per pixel it missed about half of them. The loops our rig records are about 8 px wide and 99 px apart (`sims/datasets/captrail-v3`), so version 1.1 trains from 0.75 to 2.2. `train/scale_sweep.py` repeats that test.

## Does it keep wrong numbers out? Head to head with the old check

Before Sentinel, the Microscope page scored sharpness (variance of the Laplacian, `sharpness()` in `capture-core.js`) and kept the highest score. `train/gate_trial.py` compares four ways of choosing which of five tries to measure. All four use Sentinel's own measuring code, so only the choice differs. A width is wrong if it is more than 25% off, or not matched to a loop of its own (an extra piece of a loop, or a mark in the skin). The protocol, with every change made after it was written, is at the top of the script.

<!-- trial-results -->
150 simulated fingers, 5 tries each:

| Which scan gets measured | Reported widths that are wrong | Correct widths per finger | Fingers refused |
| --- | --- | --- | --- |
| Measure the first try | 47% (40 to 53%) | 2.6 | 0% |
| Keep the sharpest (Captrail in October) | 45% (39 to 52%) | 3.0 | 0% |
| Keep the sharpest, with the best cut-off we could find | 43% (36 to 49%) | 2.6 | 19% |
| **Sentinel** | 16% (12 to 19%) | 4.1 | 7% |
| Sentinel, first try it accepts | 26% (21 to 31%) | 3.6 | 7% |
| Sentinel, clearest try, never refuses | 16% (13 to 20%) | 4.4 | 0% |

Same light, no glare, 60 other fingers (added after seeing the result above):

| Which scan gets measured | Reported widths that are wrong | Correct widths per finger | Fingers refused |
| --- | --- | --- | --- |
| Measure the first try | 47% (38 to 57%) | 2.9 | 0% |
| Keep the sharpest (Captrail in October) | 32% (24 to 41%) | 3.7 | 0% |
| Keep the sharpest, with the best cut-off we could find | 41% (26 to 57%) | 1.3 | 60% |
| **Sentinel** | 21% (16 to 27%) | 4.3 | 8% |
| Sentinel, first try it accepts | 33% (25 to 41%) | 3.7 | 8% |
| Sentinel, clearest try, never refuses | 25% (19 to 31%) | 4.5 | 0% |

The cut-off was tuned on fingers with changing light and carried over, so it is not the best one for steady light.

Wrong share, October minus Sentinel, on the same fingers: 30 points (24 to 36) in the main run and 11 points (4 to 17) in steady light.

Ranges are 95% intervals from resampling whole fingers. The worst glare in any try covered 13% of the frame, under the 15% limit, so no try was refused for glare.

**Where the gain comes from.** The last two rows split Sentinel in two and were added after a review of the result. Most of the gain is from ranking tries by estimated blur. Refusing matters most when there is only one scan: 72% of widths on the 349 tries it refuses are wrong, against 31% on the 401 it passes.

**Would a guess do as well?** Simulated loops vary little in width. Always answering 8.8 µm would be within 25% for 87% of the 660 loops matched on the scans Sentinel picks, with a median error of 15%. Its measured widths are within 25% for 94%, with a median error of 12%.

**The live Best of 8** also shows "Too blurry to zoom, retake" at scores of 300 or less. Every simulated try scored 51 or less, good ones included, so that note could not tell them apart, and the app still lets you measure. That is why the old check never refuses here.
<!-- /trial-results -->

Read these with care. The simulator is the one Sentinel was trained on (with other random fingers), so the test favors Sentinel. It is a test of focus and says nothing about heavy glare. The live "Best of 8" also merges its frames after ranking them, which this test does not copy. None of it is evidence about real fingers.

The three tries on the page were picked by hand to show the problem. They are not part of this test.

## Results on the held-out simulated test set

Every number is written here by `train/publish.py` from `model/metrics.json`, computed by the same JavaScript the page runs.

<!-- sentinel-results -->
| Measure | Result |
| --- | --- |
| Capillary pixels, Dice | 0.61 (precision 0.66, recall 0.56) |
| Glare pixels, Dice | 0.94 |
| Loops found, recall / precision | 87% / 74% (325 true loops, on scans that pass the check) |
| Width, median error against exact truth | 13.6% (254 loops; median bias -5.3%) |
| 95% error bars that contain the truth | 98% |
| Scan Check agrees with truth | 90.0% (sends back 90% of unusable scans, passes 90% of usable ones) |
| Re-aligning a re-seated finger | median 0.23 working px, 99% within 3 px |

Change detection, on the same 100 unseen pairs of visits. Loops were widened by 1.3 to 1.7x or narrowed to 0.6 to 0.77x:

| Captures per visit | Changed loops caught | Unchanged loops left alone | Pairs passing the check | Loops (changed / unchanged) |
| --- | --- | --- | --- | --- |
| One | 58% (49 to 68%) | 93% (90 to 97%) | 69 | 91 / 244 |
| **Sharpest one of five (used on the page)** | 56% (47 to 66%) | 95% (91 to 97%) | 75 | 108 / 267 |
| First three, combined | 55% (46 to 65%) | 94% (90 to 97%) | 72 | 102 / 251 |
| Five, combined | 50% (42 to 60%) | 95% (91 to 97%) | 72 | 105 / 260 |

Ranges are 95% intervals from resampling whole visits. Combining captures did not help: the four rows agree within their intervals. The noise that hides a change comes from the visit (oil, light, finger position), not from the camera.
<!-- /sentinel-results -->

How it holds up as loops get smaller (`train/scale_sweep.py`, 20 in-focus simulated scans per row):

| Simulated scale, µm per pixel | Loops found | Real loops among those reported | Width error, median |
| --- | --- | --- | --- |
| 0.9 | 99% | 91% | 15% |
| 1.25 | 100% | 94% | 13% |
| 1.75 | 96% | 93% | 9% |
| 2.5 | 81% | 96% | 8% |
| 3.745 | 27% | 97% | 40% |

The loops our rig records are about as large in pixels as the 1.75 row. If yours look much smaller, zoom in.

**What these numbers do not show:** accuracy on real fingers. Every number above is from simulated scans. A quick look at version 1.0 on the team's real frames showed it found the main loops, but also marked some skin texture as capillary and missed soft real glare. Nobody has checked the accuracy of version 1.1 on real frames yet. The next step is a study on expert-labeled real images. Sentinel does not diagnose any disease.

## Try it on your own real scans

`si/real-scan-check.html` is one file that works by double-clicking, with no internet. Choose a folder of scans whose consent forms allow software testing. It counts how many Sentinel accepts and refuses, using the same code and limits as the page. It skips copies the Captrail app has processed (names ending in `_enhanced`, `_annotated`, `_warm`, `_sharp`, `_capillary` or `_gray`) and exact duplicates. You mark pictures that are not a finger before the run, and the summary counts everything left out. A second run on the same open page is labeled as one. The page cannot tell if you reload it or remove files first, so quote your first full run.

It shows no widths, because nobody has measured the true widths. The result is how often Sentinel accepts real scans, not whether it is right. The summary has counts only. The separate file list has your file names in it, so keep it private and out of git.

## Files

| Path | What |
| --- | --- |
| `sentinel-core.js` | The whole AI pipeline in plain JavaScript (browser and Node) |
| `sentinel-worker.js` | Runs the pipeline off the main thread |
| `sentinel-ui.js`, `sentinel.css`, `../sentinel.html` | The page |
| `model/sentinel-v1.json` | All trained weights and thresholds (~35 KB) |
| `model/metrics.json` | Test-set results |
| `model/gate-trial.json` | Head-to-head results against the October check |
| `../sw.js` | Saves the page and model so it works offline after one visit |
| `demo/` | Simulated demo scans, the drawn capillaries (`demo-truth.png`) and `truth.json`, the answers they were made with |
| `real-scan-check.html` | Offline check of a folder of real scans, built by `node si/pilot/build.mjs` from `pilot/` |
| `train/` | Simulator wrapper, data generator, Python mirror of the features, training and evaluation |

## Reproduce

```bash
pip install -r sims/requirements.txt
python si/train/gen.py DATA                   # 540 scans with pixel-level truth
python si/train/gen_bursts.py BURSTS --train 160 --test 100   # 260 pairs of visits, five captures each
python si/train/train.py pixel  DATA   OUT
python si/train/train.py heads  DATA   OUT
python si/train/train.py change BURSTS OUT
python si/train/train.py eval   DATA   OUT    # writes OUT/sentinel-v1.json and OUT/metrics.json
python si/train/publish.py OUT                # copies them in and updates every published number
python si/train/gate_trial.py TRIAL           # Sentinel against October's check, about 12 minutes on 4 cores
python si/train/publish.py --trial TRIAL/gate-trial.json
python si/train/make_demos.py si/demo
python si/train/scale_sweep.py SWEEP          # how it holds up as loops get smaller
python si/train/make_parity_fixture.py        # JS vs Python feature check for npm test
npm test
```

`tests/sentinel-core.test.mjs` checks that the JavaScript features match the Python training code. It also checks that the demo scans give the right verdicts and that the demo pair's widened loops are flagged.

## Credits

Simulator: `sims/capsim` by the Captrail team. Sentinel's code, training scripts and documentation were written with help from Claude (Anthropic).
