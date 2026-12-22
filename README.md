<p align="center">
  <a href="https://captrail-app.vercel.app"><img src="images/brand/captrail-logo.svg" alt="Captrail" width="420"></a>
</p>

<p align="center"><b>A $32 nailfold microscope that images the tiny blood vessels at the base of your fingernail,<br>measures them in micrometers, and flags unusual loops for a doctor to review.</b></p>

<p align="center">
  <a href="https://captrail-app.vercel.app"><img src="https://img.shields.io/badge/live%20site-captrail--app.vercel.app-B5171F?style=for-the-badge" alt="Live site"></a>
  <a href="https://captrail-app.vercel.app/sentinel.html"><img src="https://img.shields.io/badge/try%20it-Sentinel%20AI-17110F?style=for-the-badge" alt="Sentinel AI"></a>
  <a href="https://captrail-app.vercel.app/scan.html"><img src="https://img.shields.io/badge/try%20it-microscope%20app-17110F?style=for-the-badge" alt="Microscope app"></a>
  <a href="https://captrail-app.vercel.app/build.html"><img src="https://img.shields.io/badge/build%20it-guide-D2454F?style=for-the-badge" alt="Build guide"></a>
</p>

> Research prototype for screening and referral. Not a diagnostic tool, and it does not replace a doctor.

<p align="center"><a href="https://captrail-app.vercel.app"><img src="docs/screenshots/landing.jpg" alt="The Captrail landing page" width="900"></a></p>

## Sentinel: our Presidential SI Challenge entry

<p align="center"><a href="https://captrail-app.vercel.app/sentinel.html"><img src="docs/screenshots/sentinel.jpg" alt="The Sentinel page: three simulated tries at one finger. The old sharpness check keeps the glare scan. Sentinel refuses two and measures the third" width="900"></a></p>

**The problem: a bad capillary scan does not look like an error, it looks like an answer.** A blurry photo still gives a width, and the width does not tell you it is wrong. [Sentinel](https://captrail-app.vercel.app/sentinel.html) is on-device AI that picks the clearest scan, refuses a scan it cannot measure, says how to fix it while the finger is still in the cradle, and puts a 95% error bar on every width it does report.

**What it adds.** Before Sentinel, Captrail scored sharpness and kept the highest score. Both checks saw the same 150 simulated fingers, five tries each. A width is wrong if it is more than 25% off, or not matched to a loop of its own (an extra piece of a loop, or a mark in the skin):

<!-- trial-results -->
| Which scan gets measured | Reported widths that are wrong | Correct widths per finger | Fingers refused |
| --- | --- | --- | --- |
| Measure the first try | 47% (40 to 53%) | 2.6 | 0% |
| Keep the sharpest (Captrail in October) | 45% (39 to 52%) | 3.0 | 0% |
| Keep the sharpest, with the best cut-off we could find | 43% (36 to 49%) | 2.6 | 19% |
| **Sentinel** | 16% (12 to 19%) | 4.1 | 7% |

With one steady light and no glare, the gap is smaller: 32% wrong against 21% with Sentinel, on 60 other fingers.

In the main run, most of the gain comes from judging blur better, not from refusing: always taking Sentinel's clearest try, with no refusals, also gives 16%.
<!-- /trial-results -->

Every part of Sentinel, tested on its own:

<!-- sentinel-results -->
| Tested on 120 simulated scans and 100 pairs of visits it never saw | Result |
| --- | --- |
| Loops found | 87% |
| Width error, median | 14% |
| True widths inside the 95% error bar | 98% |
| Scan Check agrees with the truth | 90% |
| Changed loops caught (width changed by 23% or more) | 56% |
| Unchanged loops left alone | 95% |
<!-- /sentinel-results -->

The last two rows are the Change Tracker, an early experiment that still misses many changes.

**These are simulated scans with exact answers, not real fingers.** The simulator is also the one Sentinel learned from, which favors it. Accuracy on real fingers is not established yet. Sentinel does not diagnose anything. Methods, limits and how to reproduce every number: [`si/README.md`](si/README.md).

**What is new and what came before.** Captrail, the microscope rig, its web app and the core physics simulator were built in October 2026 for the Congressional App Challenge. Sentinel (`sentinel.html`, `sw.js` and everything in `si/`) was built in December 2026 for the Presidential SI Challenge. The git history shows the dates.

## How the microscope works

1. **Rest a finger** in the 3D-printed cradle. It clicks onto pegs on the base board, so the finger lands in the same spot every time.
2. **Add one drop of mineral oil** to the nailfold to cut glare.
3. **Open the [Microscope page](https://captrail-app.vercel.app/scan.html).** The USB microscope shows up as a camera in the browser. Best of 8 takes eight frames, lines them up to the sharpest and merges them.
4. **Calibrate once** with the card at nail zoom. Every measurement is then in micrometers.
5. **Measure and flag.** Click across a loop for its width, run the trained loop-shape model, or ask for an AI review. A clinician makes every call.

| Real hardware, real capillaries | The Microscope page |
| --- | --- |
| <img src="docs/screenshots/in-action.jpg" alt="Clips of the Captrail rig and the Microscope page" width="440"> | <img src="docs/screenshots/microscope.jpg" alt="The Captrail Microscope page" width="440"> |

## The loop-shape model on the Microscope page

Our trained model outlines capillaries and labels their shape. Version 5 adds negative regularization, which penalizes it for marking vessels where there are none.

| False vessel area on 12 test control images (lower is better) | |
| --- | --- |
| Previous V4 model | 12.75% |
| **New V5 model** | **2.62%** |

<p align="center"><img src="images/media/model-v4-v5.jpg" alt="Original image, previous weak-label model, V5 matched control and V5 negative-regularized model" width="640"></p>

These are the team's own tests. No expert accuracy has been established yet, and every label is a suggestion for a person to review.

## At a glance

| | |
| --- | --- |
| Build cost | **$32** (USB microscope, two 3D-printed parts, mineral oil, swabs) |
| Scale at nail zoom | **1.875 µm per pixel** (640 × 480 frame ≈ 1.2 × 0.9 mm) |
| Calibration | Coordinate cross on the calibration card: 0.1 mm per small tick, 1 mm per long line |
| Software | Runs in the browser. Nothing to install |
| AI | Trained loop-shape model (private backend) plus an optional Claude review (`claude-sonnet-5-5`) |
| Who decides | A clinician. Every result is a flag, never a diagnosis |

## What is in this repo

| Path | What it is |
| --- | --- |
| `index.html` | Landing page: real clips, why it matters, how it works, Microscope page walkthrough, AI results, build, results, team, open source |
| `build.html` | Parts list and step-by-step assembly guide |
| `scan.html` | Microscope app: live view, Best of 8, µm calibration, click-to-measure, AI analysis, voice commands |
| `site.css` / `site.js` | Shared styles, header and footer (add header pages in the `PAGES` list in `site.js`) |
| `sentinel.html`, `si/` | **Sentinel**: scan check, widths with error bars, experimental change tracker, model, training code |
| `sw.js` | Lets the Sentinel page work offline after one visit |
| `research/` | Research workspace, calibration and comparison tools on the Microscope page |
| `api/` | Vercel functions: `analyze.js` (Claude review), `voice.js` (voice commands), `ml-bridge.js` (private trained model) |
| `captrail_print_files/` | Finger cradle and base board, `.stl` and `.gcode` |
| `sims/` | Microscope physics simulations, calibration code and tests |
| `tests/` | Automated tests for the model bridge, the research workspace and Sentinel |
| `images/brand/` | Logo, mark, favicon source and social preview image |
| `images/media/` | Clips of the real setup and screen recordings used on the landing page |
| `404.html` | Branded not-found page |

## Calibration

Image the calibration card at the **same zoom and height you use on the nail**, click two marks a known distance apart on the Microscope page, and enter the distance in µm.

```
µm per pixel = known distance in µm / distance in pixels
```

Our setup reads **1.875 µm per pixel** at nail zoom. Recalibrate whenever zoom, height or focus changes.

## Environment variables

Set these in Vercel → Project → Settings → Environment Variables, then redeploy. For local testing, copy `.env.example` to `.env.local` (ignored by git).

| Name | Used by | Needed for |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | `api/analyze.js`, `api/voice.js` | AI review and voice answers |
| `CAPTRAIL_ML_BACKEND_URL` | `api/ml-bridge.js` | Trained model (optional, https only) |

## Run locally

```bash
npm install
npx vercel dev      # serves the site and the api/ functions, reads .env.local
```

For the static pages only, `npx serve .` works. The microscope page needs `localhost` or `https://` for camera access.

## Test

```bash
npm run check                       # syntax
npm test                            # 62 unit tests, including Sentinel on its demo scans
cd sims && python -m pytest -q      # simulator tests, about 6 minutes
```

## Deploy

```bash
npx vercel deploy --prod
```

## Team

Four students from four Georgia high schools:
Sujay Godala (Denmark High School) · Smyan Reddy (Lambert High School) · Aryan Senthilkumar (Northview High School) · Ansh Mishra (Alliance Academy for Innovation)

## Credits

Finger rest design adapted from [Attune (dlx-designlab)](https://github.com/dlx-designlab/Attune). Built with NumPy, SciPy, OpenCV, scikit-learn, pandas, PyTorch, FastAPI and the Anthropic SDK.
