# Captrail Sentinel

On-device AI for the Captrail microscope. Built in December 2026 for the Presidential SI Challenge, on top of the Captrail app.

Sentinel does three jobs, all in the browser. No image leaves the device.

1. **Scan Check.** Estimates focus blur and finds LED glare. Returns GOOD, USABLE or RETAKE, with a plain reason and a fix.
2. **Loop Map.** Labels every pixel as skin, capillary or glare. Each loop gets a number, a width in µm with a 95% error bar, a height and a tortuosity score.
3. **Change Tracker.** Aligns two visits by phase correlation and matches loops one to one. It re-measures each loop at the same points in both visits, and a change network gives each loop a probability that it really changed.

Live page: https://captrail-app.vercel.app/sentinel.html

## How it was trained

There is no exact answer key for real capillary images, so Sentinel learns from physics. The team's simulator (`sims/capsim`) draws loops with known geometry and passes them through the microscope's optics: depth-varying blur, LED glare, oil bubbles, specks, sensor noise and JPEG. Every pixel and every width has exact truth. **No real finger images were used.**

| Stage | Model | Input | Output |
| --- | --- | --- | --- |
| Pixel network | MLP 19 → 32 → 24 → 3 | 19 filters per pixel: flat-field brightness, Hessian ridges at 4 scales, DoG, edges, redness, glare cues | skin / capillary / glare |
| Focus network | MLP 8 → 16 → 1 | 8 image statistics | blur sigma (drives RETAKE) |
| Width calibration | Linear, 4 terms | FWHM of the full-resolution profile across each limb, plus blur | lumen width with error bar |
| Change network | Logistic, 10 features | Paired measurements of one loop at the same points in two visits | probability of real change |

Training data: 360 frames for training, 60 for choosing thresholds and 100 visit pairs. Test data, never used in training: 120 frames and 60 visit pairs.

## Results on the held-out simulated test set

These numbers come from `model/metrics.json`. They were computed by the same JavaScript the page runs (`si/train/pipeline.mjs`, `si/train/pairs.mjs`).

| Measure | Result |
| --- | --- |
| Capillary pixels, Dice | 0.70 (precision 0.75, recall 0.65) |
| Glare pixels, Dice | 0.95 |
| Loops found, recall / precision | 91% / 76% (340 true loops, on scans that pass the check) |
| Width, median error vs exact truth | 9.9% (282 loops) |
| 95% error bars that contain the truth | 96% |
| Scan check agrees with truth | 92.5% (catches 92% of unmeasurable scans; rejects all blank frames) |
| Re-aligning a re-seated finger | median 0.53 px error, 92% within 3 px |
| Change network, loops widened or narrowed by 23 to 70% | 56% flagged; 87% of unchanged loops left alone |

**What these numbers do not show:** accuracy on real fingers. Every number above is from simulated scans. A quick local check on the team's real frames shows Sentinel finds the main loops, but it also marks some skin texture as capillary, and it misses soft real glare. The next step is a study on expert-labeled real images. Sentinel does not diagnose any disease.

## Files

| Path | What |
| --- | --- |
| `sentinel-core.js` | The whole AI pipeline in plain JavaScript (browser and Node) |
| `sentinel-worker.js` | Runs the pipeline off the main thread |
| `sentinel-ui.js`, `sentinel.css`, `../sentinel.html` | The page |
| `model/sentinel-v1.json` | All trained weights and thresholds (~35 KB) |
| `model/metrics.json` | Test-set results |
| `demo/` | Simulated demo scans and `truth.json`, the answers they were made with |
| `train/` | Simulator wrapper, data generator, Python mirror of the features, training and evaluation |

## Reproduce

```bash
pip install -r sims/requirements.txt
python si/train/gen.py DATA --train 360 --val 60 --test 120 --pairs 60 --train-pairs 100
python si/train/train.py pixel DATA OUT
python si/train/train.py heads DATA OUT
python si/train/train.py eval  DATA OUT       # writes OUT/sentinel-v1.json and OUT/metrics.json
python si/train/make_demos.py si/demo
python si/train/make_parity_fixture.py        # JS vs Python feature check for npm test
npm test
```

`tests/sentinel-core.test.mjs` checks that the JavaScript features match the Python training code. It also checks that the demo scans give the right verdicts and that the demo pair's widened loops are flagged.

## Credits

Simulator: `sims/capsim` by the Captrail team. Sentinel's code, training scripts and documentation were written with help from Claude (Anthropic).
