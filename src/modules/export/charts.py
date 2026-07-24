"""Static chart rendering with matplotlib (optional; headless-safe)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def plot_engagement_chart(report: dict, out_path: Path) -> Optional[Path]:
    """Render a PNG of the engagement time series + change points."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        logger.warning("matplotlib unavailable (%s); skipping chart", e)
        return None

    series = report.get("series", [])
    cps = report.get("change_points", [])
    if not series:
        return None

    ts = [s["timestamp"] for s in series]
    eng = [s["mean_engagement"] for s in series]
    engaged = [s["engaged_pct"] / 100.0 for s in series]
    distracted = [s["distracted_pct"] / 100.0 for s in series]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(ts, eng, label="Mean engagement", color="#2b6cb0", linewidth=2)
    ax.plot(ts, engaged, label="Engaged %", color="#38a169", linestyle="--", alpha=0.7)
    ax.plot(ts, distracted, label="Distracted %", color="#e53e3e", linestyle="--", alpha=0.7)

    for cp in cps:
        ax.axvline(cp["timestamp"], color="#d69e2e", alpha=0.5)
        ax.annotate(
            cp["direction"], xy=(cp["timestamp"], 0.05),
            rotation=90, fontsize=8, color="#b7791f",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Engagement (0–1)")
    ax.set_title("Classroom engagement over time")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Chart saved: %s", out_path)
    return out_path
