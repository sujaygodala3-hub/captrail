"""Writes tests/fixtures/sentinel-parity.json: per-feature sums from the Python features on a fixed pattern.
The JS test builds the same pattern and must get the same sums."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as FT

W, H = 180, 120
y, x = np.mgrid[:H, :W].astype(np.float64)
v = (np.sin(x / 7) + np.cos(y / 5)) * 40
ring = np.where(np.abs(np.hypot(x - 90, y - 60) - 25) < 3, -60.0, 0.0)
q = lambda a: np.clip(np.round(a), 0, 255).astype(np.uint8)       # Uint8ClampedArray: round half to even, clamp
img = np.stack([q(180 + v + ring), q(120 + v + ring * 1.5), q(90 + v / 2 + ring)], -1)
X, _ = FT.features(FT.prepare(img))
out = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "sentinel-parity.json"
out.write_text(json.dumps(dict(W=W, H=H, sums=X.reshape(-1, X.shape[-1]).astype(np.float64).sum(0).tolist())))
print(out)
