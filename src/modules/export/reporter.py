"""Report builder.

Writes the classroom-level report (summary, time series, change points,
insights, privacy audit summary) to JSON / CSV / a self-contained HTML page.
Per-person identities are stripped before writing — only classroom-level
distributions are persisted.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.config import Config
from modules.privacy.guard import PrivacyGuard

logger = logging.getLogger(__name__)


class ReportBuilder:
    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = Path(output_dir or Config.OUTPUT_DATA_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.guard = PrivacyGuard()

    # ------------------------------------------------------------------
    def save_json(self, report: dict, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        safe = self._strip_identities(report)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(safe, f, indent=2, default=str)
        logger.info("JSON report saved: %s", path)
        return path

    def save_csv(self, report: dict, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        series = report.get("series", [])
        if not series:
            logger.warning("No series to export; CSV empty.")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "timestamp", "n_people", "engaged_pct", "neutral_pct",
                "distracted_pct", "mean_engagement", "dominant_state",
            ])
            w.writeheader()
            for s in series:
                row = {k: s.get(k) for k in w.fieldnames}
                w.writerow(row)
        logger.info("CSV report saved: %s", path)
        return path

    def save_html(self, report: dict, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        from jinja2 import Template
        template = Template(HTML_TEMPLATE)
        safe = self._strip_identities(report)
        html = template.render(
            report=safe,
            generated_at=datetime.utcnow().isoformat() + "Z",
            series_json=json.dumps(safe.get("series", [])),
            change_points_json=json.dumps(safe.get("change_points", [])),
        )
        path.write_text(html, encoding="utf-8")
        logger.info("HTML report saved: %s", path)
        return path

    # ------------------------------------------------------------------
    def _strip_identities(self, report: dict) -> dict:
        # Defensive: never persist per-person track ids anywhere in the report.
        report = dict(report)
        report.pop("states", None)
        return report


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Classroom Focus Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;color:#222;background:#fafafa}
  h1{margin-top:0} .cards{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}
  .card{background:#fff;border:1px solid #eee;border-radius:8px;padding:14px 18px;min-width:140px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
  .card .v{font-size:22px;font-weight:600} .card .l{color:#666;font-size:12px;text-transform:uppercase;letter-spacing:.05em}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  canvas{background:#fff;border:1px solid #eee;border-radius:8px;padding:8px}
  ul{line-height:1.6} .muted{color:#666;font-size:12px}
</style></head><body>
<h1>Classroom Focus Report</h1>
<div class="muted">Generated {{ generated_at }}</div>
<div class="cards">
  <div class="card"><div class="v">{{ report.summary.duration_sec }}s</div><div class="l">Duration</div></div>
  <div class="card"><div class="v">{{ report.summary.avg_engagement }}</div><div class="l">Avg Engagement</div></div>
  <div class="card"><div class="v">{{ report.summary.peak_engagement }}</div><div class="l">Peak</div></div>
  <div class="card"><div class="v">{{ report.summary.lowest_engagement }}</div><div class="l">Lowest</div></div>
  <div class="card"><div class="v">{{ report.summary.longest_attentive_stretch_sec }}s</div><div class="l">Longest Attentive Run</div></div>
</div>
<div class="grid">
  <div><canvas id="eng"></canvas></div>
  <div><canvas id="dist"></canvas></div>
</div>
<h3>Learning Environment Insights</h3><ul>
{% for ins in report.insights %}<li>{{ ins }}</li>{% endfor %}
{% if not report.insights %}<li class="muted">No notable shifts detected.</li>{% endif %}
</ul>
<h3>Change Points</h3><ul>
{% for cp in report.change_points %}
  <li>{{ cp.timestamp }}s — {{ cp.direction }} of {{ cp.delta }}</li>
{% else %}<li class="muted">None.</li>{% endfor %}
</ul>
<h3>Privacy</h3><pre>{{ report.privacy }}</pre>
<script>
const series = {{ series_json }};
const cps = {{ change_points_json }};
const labels = series.map(s => Math.round(s.timestamp) + 's');
new Chart(document.getElementById('eng'),{
  type:'line',
  data:{labels,datasets:[
    {label:'Mean engagement',data:series.map(s=>s.mean_engagement),borderColor:'#2b6cb0',tension:.3},
    {label:'Engaged %',data:series.map(s=>s.engaged_pct/100),borderColor:'#38a169',borderDash:[4,4]},
    {label:'Distracted %',data:series.map(s=>s.distracted_pct/100),borderColor:'#e53e3e',borderDash:[4,4]},
  ]},
  options:{scales:{y:{min:0,max:1}},plugins:{title:{display:true,text:'Engagement over time'}}}
});
new Chart(document.getElementById('dist'),{
  type:'bar',
  data:{labels:['Engaged','Neutral','Distracted'],
    datasets:[{label:'Avg %',data:[
      {{ report.summary.state_distribution.engaged }},
      {{ report.summary.state_distribution.neutral }},
      {{ report.summary.state_distribution.distracted }}
    ],backgroundColor:['#38a169','#ecc94b','#e53e3e']}]},
  options:{plugins:{title:{display:true,text:'Average state distribution (%)'}}}
});
</script>
</body></html>
"""
