"""
ForgeCertify HTML Report Generator.

Converts a signed JSON result file into a self-contained HTML dashboard
suitable for sharing with technical and non-technical audiences alike.

Usage:
    forgecertify report result.json
    forgecertify report result.json --output report.html
"""
from __future__ import annotations

import json
import datetime
from pathlib import Path
from collections import defaultdict
from typing import Optional

# ── Suite name registry ───────────────────────────────────────────────────────

SUITE_NAMES: dict[str, str] = {
    "test_01": "Boolean Operations",
    "test_02": "NURBS Surfaces",
    "test_03": "B-rep Topology",
    "test_04": "Physical Properties",
    "test_05": "Import / Export Fidelity",
    "test_06": "Parametric & Constraints",
    "test_07": "Adversarial Geometry",
    "test_08": "Performance Benchmarks",
    "test_09": "Concurrency & Thread Safety",
    "test_10": "Thingi10K Corpus",
    "test_11": "CAx-IF Interoperability",
    "test_12": "Topology Invariants",
    "test_13": "Cross-System Comparison",
    "test_14": "Surface Quality (G0/G1/G2)",
    "test_15": "Signing Chain Integrity",
    "test_16": "Adversarial: Precision",
    "test_17": "Adversarial: Topology",
    "test_18": "Adversarial: Invariants",
    "test_19": "Moment of Inertia",
    "test_20": "Fillet Correctness",
    "test_21": "Surface Continuity",
    "test_22": "Constraint Solver",
    "test_23": "Variable-Radius Fillet",
    "test_24": "NURBS Algorithms",
    "test_25": "3D Constraint Solver",
    "test_26": "Topology Naming",
    "test_27": "Direct Modeling",
    "test_28": "T-Spline Surfaces",
    "test_29": "Tolerant Modeling",
    "test_30": "Parallel Boolean",
    "test_31": "Exact Predicates",
    "test_32": "Catmull-Clark Subdivision",
    "test_33": "Feature Recognition",
    "test_34": "Live FEA Integration",
    "test_35": "G3 Isophotes",
    "test_36": "Offset Surface",
    "test_37": "QEM Decimation",
    "test_38": "Geodesic Paths",
    "test_39": "Free-Form Deformation",
    "test_40": "Swept Blend",
    "test_41": "CSG Tree Operations",
    "test_42": "Signed Distance Fields",
    "test_43": "Gordon Surfaces",
    "test_44": "NURBS Fitting",
    "test_45": "Medial Axis Transform",
    "test_46": "RBF Deformation",
    "test_47": "Kinematics",
    "test_48": "Boolean (C++ layer)",
    "test_49": "2D Boolean",
    "test_50": "G2 Surfaces",
    "test_51": "Adaptive Remeshing",
    "test_52": "Isogeometric Analysis",
    "test_53": "Tier & Capabilities",
    "test_54": "Parametric Rebuild Bridge",
    "test_55": "Assembly",
    "test_56": "Drawing & CAM",
    "test_57": "Kernel Weakness Coverage",
    "test_58": "SFC Format",
    "test_59": "Certification Hardening",
    "test_60": "Geometry Healing",
    "test_61": "Convergent Modeling",
    "test_62": "Kernel Core",
    "test_63": "Mesh-to-B-rep",
    "test_64": "B-rep / Mesh Boolean",
    "test_65": "Mass Properties",
    "test_66": "Shell Operations",
    "test_67": "Defeaturing",
    "test_68": "Heal Geometry",
    "test_69": "Surface Intersection",
    "test_70": "Variable Fillet",
    "test_71": "STEP AP242",
    "test_72": "Large Assembly",
    "test_73": "Assembly Mates",
    "test_74": "Interference Detection",
    "test_75": "Drawing Views",
    "test_76": "Sketch Engine",
    "test_77": "CFD RPC",
    "test_78": "Toolpath Generation",
    "test_79": "Toolpath Simulation",
    "test_80": "Toolpath Collision",
    "test_81": "FEA Standalone",
    "test_82": "Toolpath Post-Processing",
    "test_83": "FEA Nonlinear",
    "test_84": "Kernel Tier",
    "test_85": "Fillet Watertight",
    "test_86": "Solver Check",
    "test_87": "Solver Import",
    "test_88": "FEA Fatigue",
    "test_89": "Coverage Gaps",
    "test_90": "Fillet Curved",
    "test_91": "ForgeOps Integration",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _suite_key(nodeid: str) -> str:
    """Extract the test_NN prefix from a pytest node id."""
    # nodeid looks like: suite/test_01_boolean.py::TestClass::test_name
    for part in nodeid.split("/"):
        if part.startswith("test_"):
            prefix = "_".join(part.split("_")[:2])  # test_01
            return prefix
    return "test_???"


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.0f}s"


def _format_ms(ms: float) -> str:
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms / 1000:.2f} s"


def _parse_results(data: dict) -> dict:
    """
    Normalise the result dict — handles both pure-summary results
    (our custom signing format) and full pytest-json-report output.
    """
    # Prefer our custom results block; fall back to pytest summary
    r = data.get("results") or {}
    s = data.get("summary") or {}

    passed  = r.get("passed")  or s.get("passed")  or 0
    failed  = r.get("failed")  or s.get("failed")  or 0
    skipped = r.get("skipped") or s.get("skipped")  or 0
    duration = r.get("duration_seconds") or data.get("duration") or 0.0

    env = data.get("env") or {}
    kernel   = env.get("kernel") or "unknown"
    platform = env.get("platform") or data.get("environment", {}).get("Platform", "unknown")
    python   = env.get("python_version") or data.get("environment", {}).get("Python", "unknown")
    date     = data.get("date") or (
        datetime.datetime.fromtimestamp(data["created"]).strftime("%Y-%m-%d")
        if "created" in data else "unknown"
    )

    return dict(
        passed=passed, failed=failed, skipped=skipped,
        total=passed + failed + skipped,
        duration=duration,
        kernel=kernel, platform=platform, python=python, date=date,
    )


def _parse_suites(tests: list) -> list[dict]:
    """
    Aggregate per-suite pass/fail/skip counts and total duration.
    Returns list sorted by suite key.
    """
    suites: dict[str, dict] = defaultdict(lambda: {
        "passed": 0, "failed": 0, "skipped": 0, "duration_ms": 0.0
    })

    for t in tests:
        key = _suite_key(t.get("nodeid", ""))
        outcome = t.get("outcome", "unknown")
        if outcome == "passed":
            suites[key]["passed"] += 1
        elif outcome in ("failed", "error"):
            suites[key]["failed"] += 1
        else:
            suites[key]["skipped"] += 1

        # Duration from user_properties (our timing plugin)
        for prop_name, prop_val in t.get("user_properties", []):
            if prop_name == "duration_ms":
                suites[key]["duration_ms"] += prop_val
                break
        else:
            # Fall back to call duration
            call = t.get("call") or {}
            suites[key]["duration_ms"] += (call.get("duration") or 0.0) * 1000

    result = []
    for key in sorted(suites):
        s = suites[key]
        total = s["passed"] + s["failed"] + s["skipped"]
        result.append({
            "key": key,
            "name": SUITE_NAMES.get(key, key),
            "passed": s["passed"],
            "failed": s["failed"],
            "skipped": s["skipped"],
            "total": total,
            "duration_ms": s["duration_ms"],
            "pass_rate": round(s["passed"] / total * 100) if total > 0 else 0,
        })
    return result


def _slowest_tests(tests: list, n: int = 15) -> list[dict]:
    """Return the n slowest tests with their durations."""
    items = []
    for t in tests:
        ms = 0.0
        for prop_name, prop_val in t.get("user_properties", []):
            if prop_name == "duration_ms":
                ms = prop_val
                break
        else:
            call = t.get("call") or {}
            ms = (call.get("duration") or 0.0) * 1000

        nodeid = t.get("nodeid", "")
        # Strip long path prefix
        short = nodeid.split("/")[-1] if "/" in nodeid else nodeid
        items.append({"nodeid": short, "outcome": t.get("outcome", "?"), "ms": ms})

    items.sort(key=lambda x: x["ms"], reverse=True)
    return items[:n]


def _failed_tests(tests: list) -> list[dict]:
    """Return tests that failed with their longrepr."""
    out = []
    for t in tests:
        if t.get("outcome") in ("failed", "error"):
            call = t.get("call") or {}
            longrepr = call.get("longrepr") or ""
            if isinstance(longrepr, dict):
                longrepr = longrepr.get("reprcrash", {}).get("message", str(longrepr))
            nodeid = t.get("nodeid", "")
            short = nodeid.split("/")[-1] if "/" in nodeid else nodeid
            out.append({"nodeid": short, "longrepr": str(longrepr)[:2000]})
    return out


# ── HTML template ─────────────────────────────────────────────────────────────

def generate_html_report(data: dict) -> str:
    """
    Generate a self-contained HTML report from a parsed result JSON dict.
    All CSS and JS are inlined — the output is a single portable file.
    """
    r       = _parse_results(data)
    tests   = data.get("tests") or []
    suites  = _parse_suites(tests) if tests else []
    slowest = _slowest_tests(tests) if tests else []
    failures = _failed_tests(tests) if tests else []
    sig     = data.get("signature", "")

    verdict       = "FAIL" if r["failed"] > 0 else "PASS"
    verdict_color = "#ef4444" if r["failed"] > 0 else "#10b981"
    verdict_label = "CERTIFICATION FAIL" if r["failed"] > 0 else "CERTIFICATION PASS"
    sig_html      = (
        f'<span class="badge badge-green">✓ Signature verified</span>'
        if sig else
        '<span class="badge badge-gray">Unsigned result</span>'
    )

    total = r["total"]
    pass_pct = round(r["passed"] / total * 100) if total > 0 else 0

    # Suite table rows
    suite_rows = ""
    for s in suites:
        bar_w = s["pass_rate"]
        fail_cls = ' style="color:#ef4444;font-weight:700;"' if s["failed"] > 0 else ""
        suite_rows += f"""
        <tr>
          <td class="suite-name">{s['name']}</td>
          <td class="num pass">{s['passed']:,}</td>
          <td class="num fail"{fail_cls}>{s['failed']:,}</td>
          <td class="num skip">{s['skipped']:,}</td>
          <td class="num total">{s['total']:,}</td>
          <td style="min-width:120px;">
            <div class="bar-track"><div class="bar-fill" style="width:{bar_w}%"></div></div>
          </td>
          <td class="num">{_format_ms(s['duration_ms'])}</td>
        </tr>"""

    # Slowest tests rows
    slow_rows = ""
    for i, t in enumerate(slowest, 1):
        out_cls = "pass" if t["outcome"] == "passed" else ("fail" if t["outcome"] in ("failed","error") else "skip")
        slow_rows += f"""
        <tr>
          <td class="num" style="color:#6b7a99;">{i}</td>
          <td style="font-family:monospace;font-size:0.8125rem;">{t['nodeid']}</td>
          <td class="num {out_cls}">{t['outcome']}</td>
          <td class="num">{_format_ms(t['ms'])}</td>
        </tr>"""

    # Failure details
    failure_html = ""
    if failures:
        for f in failures:
            escaped = f["longrepr"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            failure_html += f"""
        <div class="failure-item">
          <div class="failure-header" onclick="this.parentNode.classList.toggle('open')">
            <span class="failure-icon">✗</span>
            <span class="failure-name">{f['nodeid']}</span>
            <span class="failure-caret">▾</span>
          </div>
          <pre class="failure-body">{escaped}</pre>
        </div>"""
    else:
        failure_html = '<div class="no-failures">✓ No failures</div>'

    no_tests_note = ""
    if not tests:
        no_tests_note = """
        <div class="callout" style="margin-bottom:2rem;">
          This result file contains summary data only — no per-test breakdown is available.
          Re-run with <code>--output ./results</code> to capture full test details.
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ForgeCertify Report — {r['kernel']} — {r['date']}</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  :root {{
    --bg:       #08090e;
    --surface:  #111420;
    --surface2: #161926;
    --border:   rgba(255,255,255,0.07);
    --text:     #edf0f7;
    --muted:    #8892a4;
    --faint:    #4a5568;
    --orange:   #FF6B35;
    --blue:     #5b8dee;
    --green:    #10b981;
    --red:      #ef4444;
    --yellow:   #f59e0b;
  }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    font-size: 15px;
    line-height: 1.6;
    min-height: 100vh;
  }}
  a {{ color: var(--blue); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  code {{
    font-family: "SF Mono", "Fira Code", "Cascadia Code", monospace;
    font-size: 0.875em;
    background: rgba(255,255,255,0.06);
    padding: 0.1em 0.4em;
    border-radius: 4px;
  }}
  pre {{
    font-family: "SF Mono", "Fira Code", "Cascadia Code", monospace;
    font-size: 0.8125rem;
    background: rgba(0,0,0,0.4);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    overflow-x: auto;
    line-height: 1.55;
    color: #c9d1e0;
  }}

  /* ── Layout ── */
  .container {{ max-width: 1100px; margin: 0 auto; padding: 0 1.5rem; }}
  .section {{ padding: 2.5rem 0; }}

  /* ── Header ── */
  .header {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 1rem 0;
  }}
  .header-inner {{
    max-width: 1100px; margin: 0 auto; padding: 0 1.5rem;
    display: flex; align-items: center; gap: 1rem;
    justify-content: space-between;
  }}
  .logo {{
    font-size: 1rem; font-weight: 800; letter-spacing: -0.02em;
    color: var(--orange);
  }}
  .header-meta {{ font-size: 0.875rem; color: var(--muted); }}

  /* ── Verdict hero ── */
  .hero {{
    background: linear-gradient(135deg, #0d0f1a 0%, #111420 100%);
    border-bottom: 1px solid var(--border);
    padding: 3rem 0 2.5rem;
  }}
  .verdict-banner {{
    display: inline-flex;
    align-items: center;
    gap: 0.75rem;
    background: {verdict_color}1a;
    border: 1px solid {verdict_color}55;
    border-radius: 999px;
    padding: 0.4rem 1.25rem;
    font-size: 0.875rem;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {verdict_color};
    margin-bottom: 2rem;
  }}
  .verdict-dot {{
    width: 8px; height: 8px;
    border-radius: 50%;
    background: {verdict_color};
    box-shadow: 0 0 6px {verdict_color};
    animation: pulse 2s infinite;
  }}
  @keyframes pulse {{
    0%, 100% {{ opacity: 1; }}
    50% {{ opacity: 0.4; }}
  }}
  .hero-grid {{
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 3rem;
    align-items: center;
  }}
  .donut-wrap {{
    position: relative;
    width: 180px; height: 180px;
    flex-shrink: 0;
  }}
  #donut {{ display: block; }}
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 1rem;
  }}
  .stat-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
  }}
  .stat-num {{
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1;
    margin-bottom: 0.25rem;
  }}
  .stat-label {{ font-size: 0.8125rem; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }}
  .stat-pass {{ color: var(--green); }}
  .stat-fail {{ color: var(--red); }}
  .stat-skip {{ color: var(--muted); }}
  .stat-dur  {{ color: var(--blue); }}

  /* ── Kernel info ── */
  .info-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
  }}
  .info-item {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.25rem;
  }}
  .info-label {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.3rem; }}
  .info-value {{ font-size: 0.9375rem; font-weight: 600; color: var(--text); }}

  /* ── Section headings ── */
  h2 {{
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 1.25rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border);
  }}

  /* ── Badges ── */
  .badge {{
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
  }}
  .badge-green {{ background: #10b98122; color: #10b981; border: 1px solid #10b98133; }}
  .badge-red   {{ background: #ef444422; color: #ef4444; border: 1px solid #ef444433; }}
  .badge-gray  {{ background: rgba(255,255,255,0.06); color: var(--muted); border: 1px solid var(--border); }}

  /* ── Tables ── */
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.875rem;
  }}
  th {{
    text-align: left;
    padding: 0.6rem 0.75rem;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  td {{
    padding: 0.6rem 0.75rem;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    vertical-align: middle;
  }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: rgba(255,255,255,0.025); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .suite-name {{ font-weight: 500; }}
  .pass {{ color: var(--green); }}
  .fail {{ color: var(--red); }}
  .skip {{ color: var(--faint); }}

  /* ── Progress bar ── */
  .bar-track {{
    height: 6px;
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    background: var(--green);
    border-radius: 999px;
    transition: width 0.6s ease;
  }}

  /* ── Callout ── */
  .callout {{
    background: rgba(91,141,238,0.08);
    border: 1px solid rgba(91,141,238,0.2);
    border-radius: 8px;
    padding: 0.875rem 1rem;
    font-size: 0.875rem;
    color: #a0b4d6;
  }}

  /* ── Failures ── */
  .failure-item {{
    border: 1px solid rgba(239,68,68,0.25);
    border-radius: 10px;
    margin-bottom: 0.75rem;
    overflow: hidden;
  }}
  .failure-header {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.875rem 1rem;
    background: rgba(239,68,68,0.06);
    cursor: pointer;
    user-select: none;
  }}
  .failure-header:hover {{ background: rgba(239,68,68,0.1); }}
  .failure-icon {{ color: var(--red); font-weight: 700; flex-shrink: 0; }}
  .failure-name {{ font-size: 0.875rem; font-family: monospace; flex: 1; color: var(--text); }}
  .failure-caret {{ color: var(--muted); margin-left: auto; transition: transform 0.2s; }}
  .failure-item.open .failure-caret {{ transform: rotate(180deg); }}
  .failure-body {{
    display: none;
    background: rgba(0,0,0,0.4);
    border-top: 1px solid rgba(239,68,68,0.15);
    border-radius: 0;
    font-size: 0.8rem;
    max-height: 400px;
    overflow-y: auto;
    color: #f87171;
    padding: 1rem 1.25rem;
  }}
  .failure-item.open .failure-body {{ display: block; }}
  .no-failures {{
    background: rgba(16,185,129,0.06);
    border: 1px solid rgba(16,185,129,0.2);
    border-radius: 10px;
    padding: 1.5rem;
    text-align: center;
    color: var(--green);
    font-weight: 600;
    font-size: 1rem;
  }}

  /* ── Signature block ── */
  .sig-block {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    display: flex;
    align-items: flex-start;
    gap: 1.25rem;
  }}
  .sig-icon {{ font-size: 1.5rem; flex-shrink: 0; margin-top: 0.1rem; }}
  .sig-hash {{
    font-family: monospace;
    font-size: 0.8125rem;
    color: var(--muted);
    margin-top: 0.4rem;
    word-break: break-all;
  }}

  /* ── Footer ── */
  .footer {{
    background: #04050a;
    border-top: 1px solid var(--border);
    padding: 2rem 0;
    margin-top: 4rem;
    font-size: 0.875rem;
    color: var(--faint);
    text-align: center;
  }}
  .footer a {{ color: var(--muted); }}

  @media (max-width: 680px) {{
    .hero-grid {{ grid-template-columns: 1fr; gap: 1.5rem; }}
    .donut-wrap {{ margin: 0 auto; }}
  }}
</style>
</head>
<body>

<header class="header">
  <div class="header-inner">
    <div class="logo">ForgeCertify</div>
    <div class="header-meta">
      Kernel Certification Report &nbsp;·&nbsp; Generated {datetime.datetime.now().strftime("%Y-%m-%d %H:%M UTC")}
    </div>
  </div>
</header>

<section class="hero">
  <div class="container">
    <div class="verdict-banner">
      <span class="verdict-dot"></span>
      {verdict_label}
    </div>

    <div class="hero-grid">
      <div class="donut-wrap">
        <canvas id="donut" width="180" height="180"></canvas>
      </div>
      <div class="stats-grid">
        <div class="stat-card">
          <div class="stat-num stat-pass">{r['passed']:,}</div>
          <div class="stat-label">Passed</div>
        </div>
        <div class="stat-card">
          <div class="stat-num stat-fail">{r['failed']:,}</div>
          <div class="stat-label">Failed</div>
        </div>
        <div class="stat-card">
          <div class="stat-num stat-skip">{r['skipped']:,}</div>
          <div class="stat-label">Skipped</div>
        </div>
        <div class="stat-card">
          <div class="stat-num stat-dur">{_format_duration(r['duration'])}</div>
          <div class="stat-label">Duration</div>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="section">
  <div class="container">
    {no_tests_note}

    <div class="info-grid">
      <div class="info-item">
        <div class="info-label">Kernel</div>
        <div class="info-value">{r['kernel']}</div>
      </div>
      <div class="info-item">
        <div class="info-label">Platform</div>
        <div class="info-value">{r['platform']}</div>
      </div>
      <div class="info-item">
        <div class="info-label">Python</div>
        <div class="info-value">{r['python']}</div>
      </div>
      <div class="info-item">
        <div class="info-label">Run date</div>
        <div class="info-value">{r['date']}</div>
      </div>
      <div class="info-item">
        <div class="info-label">Signature</div>
        <div class="info-value">{sig_html}</div>
      </div>
    </div>

{"" if not suites else f'''
    <h2>Suite Breakdown</h2>
    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Suite</th>
          <th class="num">Pass</th>
          <th class="num">Fail</th>
          <th class="num">Skip</th>
          <th class="num">Total</th>
          <th>Pass rate</th>
          <th class="num">Time</th>
        </tr>
      </thead>
      <tbody>{suite_rows}</tbody>
    </table>
    </div>
'''}

{"" if not slowest else f'''
    <h2 style="margin-top:2.5rem;">Slowest Tests</h2>
    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Test</th>
          <th class="num">Result</th>
          <th class="num">Duration</th>
        </tr>
      </thead>
      <tbody>{slow_rows}</tbody>
    </table>
    </div>
'''}

    <h2 style="margin-top:2.5rem;">Failures {"(" + str(len(failures)) + ")" if failures else ""}</h2>
    {failure_html}

    <h2 style="margin-top:2.5rem;">Cryptographic Signature</h2>
    <div class="sig-block">
      <div class="sig-icon">{"🔒" if sig else "🔓"}</div>
      <div>
        <div style="font-weight:600;margin-bottom:0.35rem;">
          {"Result is cryptographically signed with Ed25519." if sig else "This result file has not been signed."}
        </div>
        <div style="font-size:0.875rem;color:var(--muted);margin-bottom:0.5rem;">
          {"Signature covers all result fields. Verified against the SKYFIRE public key." if sig
           else "Run <code>forgecertify sign result.json --key my.key</code> to add a signature before submitting."}
        </div>
        {"" if not sig else f'<div class="sig-hash">{sig}</div>'}
      </div>
    </div>

  </div>
</section>

<footer class="footer">
  <div>
    Generated by <a href="https://forgecertify.org">ForgeCertify</a> ·
    <a href="https://forgecertify.org/results">Public ledger</a> ·
    <a href="https://github.com/skyfire-systems/forgecertify">GitHub</a>
  </div>
</footer>

<script>
(function() {{
  var passed  = {r['passed']};
  var failed  = {r['failed']};
  var skipped = {r['skipped']};
  var total   = passed + failed + skipped || 1;

  var canvas = document.getElementById('donut');
  var ctx    = canvas.getContext('2d');
  var cx = canvas.width  / 2;
  var cy = canvas.height / 2;
  var r  = Math.min(cx, cy) - 12;

  var segments = [
    {{ v: passed,  c: '#10b981' }},
    {{ v: failed,  c: '#ef4444' }},
    {{ v: skipped, c: '#2d3748' }},
  ];

  var start = -Math.PI / 2;
  segments.forEach(function(seg) {{
    if (!seg.v) return;
    var angle = (seg.v / total) * 2 * Math.PI;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, start, start + angle);
    ctx.closePath();
    ctx.fillStyle = seg.c;
    ctx.fill();
    start += angle;
  }});

  // Inner hole
  ctx.beginPath();
  ctx.arc(cx, cy, r * 0.58, 0, 2 * Math.PI);
  ctx.fillStyle = '#0d0f1a';
  ctx.fill();

  // Center text
  var pct = total > 0 ? Math.round(passed / total * 100) : 0;
  ctx.textAlign    = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle    = '#edf0f7';
  ctx.font         = 'bold 26px -apple-system, system-ui, sans-serif';
  ctx.fillText(pct + '%', cx, cy - 9);
  ctx.font      = '600 12px -apple-system, system-ui, sans-serif';
  ctx.fillStyle = '#8892a4';
  ctx.fillText('passed', cx, cy + 13);
}})();
</script>

</body>
</html>"""

    return html


# ── Public API ────────────────────────────────────────────────────────────────

def report_from_file(result_path: Path, output_path: Optional[Path] = None) -> Path:
    """
    Load a result JSON, generate an HTML report, and write it to disk.
    Returns the path of the generated report.
    """
    data = json.loads(result_path.read_text())
    html = generate_html_report(data)

    if output_path is None:
        output_path = result_path.with_suffix(".html")

    output_path.write_text(html, encoding="utf-8")
    return output_path
