"""docs/demo.html: a self-contained teaching demo of the six-feature model."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results/summary.json").read_text())["demo"]
t = d["test"]
html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Coursework demo: six-feature logistic regression</title>
<style>
body{font-family:Arial,sans-serif;max-width:720px;margin:0 auto;padding:16px;color:#111}
.warn{background:#111;color:#fff;padding:12px;border-left:8px solid #887149}
label{display:block;margin-top:14px}input{width:100%;accent-color:#887149}
#out{font-size:40px;font-weight:bold;color:#887149;margin:16px 0}
</style></head><body>
<p class="warn"><b>Student coursework demo. Not a medical tool.</b> It must not be used to diagnose or reassure anyone.</p>
<h1>How six cell measurements move a model's output</h1>
<p>Logistic regression on the Wisconsin Diagnostic research dataset. On 114 held-out cases: accuracy __ACC__,
__FN__ malignant cases missed, __FP__ false alarms. Sliders can form combinations that never occur in real data, because these measurements are strongly correlated.</p>
<div id="sliders"></div>
<p>Model output for "malignant":</p><div id="out"></div>
<script>
const M = __MODEL__;
const box = document.getElementById("sliders");
M.features.forEach((name, i) => {
  const label = document.createElement("label");
  const span = document.createElement("span");
  const input = document.createElement("input");
  input.type = "range"; input.min = M.min[i]; input.max = M.max[i]; input.step = (M.max[i] - M.min[i]) / 500; input.value = M.median[i];
  input.oninput = update;
  label.append(span, input); box.append(label);
});
function probability(x) {
  let s = M.intercept;
  x.forEach((v, i) => s += M.coef[i] * (v - M.mean[i]) / M.scale[i]);
  return 1 / (1 + Math.exp(-s));
}
function update() {
  const inputs = [...box.querySelectorAll("input")];
  const x = inputs.map(e => Number(e.value));
  inputs.forEach((e, i) => e.previousSibling.textContent = M.features[i] + ": " + x[i].toPrecision(4));
  document.getElementById("out").textContent = (100 * probability(x)).toFixed(1) + "%";
}
update();
</script></body></html>
"""
model = {k: v for k, v in d.items() if k != "test"}
for key, value in [("__ACC__", f"{t['accuracy']:.3f}"), ("__FN__", str(t["false_neg"])), ("__FP__", str(t["false_pos"])),
                   ("__MODEL__", json.dumps(model))]:
    html = html.replace(key, value)
(ROOT / "docs/demo.html").write_text(html)
