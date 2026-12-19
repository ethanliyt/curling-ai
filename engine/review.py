"""Post-game review: re-analyse every human decision in a game log and write an HTML report.

  .venv/bin/python -m engine.review data/games/game_XXXX.jsonl [--think 12]

For each of your shots: your exact call (from the game's controls at delivery) is evaluated
alongside the engine's candidates with a deeper search; the win probability you gave up is
graded the way the in-game coach grades it (coach.grade: Excellent call / Good call / Inaccuracy /
Mistake / Blunder, scaled up in lopsided games), and the execution is split out using the game's
attempted-vs-thrown record.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from . import coach
from . import constants as C
from .search import Searcher, Situation, lookahead_stones
from .server import controls_to_call, infer_intent


def load(path: Path, counts: dict | None = None):
    """The position each stone was thrown in, its delivery and its result, by (end, shot), under the
    live engine's rule (server.Engine.note_state): the LATEST state seen for a stone before it is
    delivered wins (never one taken while stones move), and a retake (a `state` flagged `retake`,
    or a drill set up on that stone) drops what was kept for the stone and for the later stones of
    its end. So a retaken stone counts as thrown the last time, in the position it was last thrown
    in, and a stone thrown after an Undo or a no-tick restore is graded on the stones as they then
    lay. A result is kept only for the stone's last delivery (one left from an earlier throw of it
    is dropped when it is delivered again). `counts`, if given, receives (end, shot) ->
    [deliveries, results] over the whole log, to spot retakes."""
    msgs = [json.loads(l)["msg"] for l in path.read_text().splitlines() if l.strip()]
    pre, deliv, results, ai_teams = {}, {}, {}, set()
    counts = counts if counts is not None else {}
    for m in msgs:
        t = m.get("type")
        st = m.get("state") or {}
        if t in ("state", "turn", "ui") and st.get("started"):
            ai_teams |= set(st.get("ai_teams", []))
            end, shot = st.get("end"), st.get("shot")
            if t == "state" and (m.get("retake") or m.get("reason") == "drill_ready") and shot is not None:
                for kept in (pre, deliv, results):
                    for k in [k for k in kept if k[0] == end and k[1] >= shot]:
                        del kept[k]
            if isinstance(shot, int) and 0 <= shot <= 15 and not st.get("rocks_moving") and (end, shot) not in deliv:
                pre[(end, shot)] = st
        elif t == "delivered":
            deliv[(m["end"], m["shot"])] = m
            results.pop((m["end"], m["shot"]), None)     # (older logs: a retake's result was not always reported)
            counts.setdefault((m["end"], m["shot"]), [0, 0])[0] += 1
        elif t == "shot_result":
            results[(m["end"], m["shot"])] = m
            counts.setdefault((m["end"], m["shot"]), [0, 0])[1] += 1
    return pre, deliv, results, ai_teams


def review(path: Path, think: float = 10.0, out: Path | None = None) -> Path:
    counts: dict = {}
    pre, deliv, results, ai_teams = load(path, counts)
    keys = sorted(k for k, d in deliv.items() if d.get("by") == "human" and k in pre)
    searcher = Searcher()
    rows = []
    try:
        for key in keys:
            st, dv = pre[key], deliv[key]
            sit = Situation.from_state(st)
            mine = infer_intent(searcher.path_table(sit), sit, controls_to_call(dv["call"]))
            ranked = searcher.choose(sit, budget_s=think, top=3, extra_calls=[mine])
            me = next((s for s in ranked if s.call == mine), None)
            others = sorted((s for s in ranked if s.call != mine), key=lambda s: -s.wp)
            if me is None or not others:
                continue
            best = others[0] if others[0].wp > me.wp else me
            loss = max(0.0, best.wp - me.wp)
            g, color = coach.grade(best.wp, me.wp)       # the in-game coach's grade for the same call
            res = results.get(key, {})          # the last delivery's result, if it was reported (load)
            nd = counts.get(key, [1, 1])[0]
            att, thr = res.get("attempted", {}), res.get("thrown", {})
            ex = f"retaken {nd - 1}×. " if nd > 1 else ""
            if att and thr:
                abx = C.tee_broom(att)      # the broom as thrown: on the tee line, like the thrown one
                ex += (f"{abs(thr['broom_x'] - abx) * 12:.0f} in {'right' if thr['broom_x'] > abx else 'left'}, "
                       f"{abs(thr['distance'] - att['distance']):.1f} ft {'heavy' if thr['distance'] > att['distance'] else 'light'}")
            rows.append({"end": key[0] + 1, "shot": key[1] + 1, "wp_mine": me.wp, "wp_best": best.wp, "loss": loss,
                         "grade": g, "color": color, "mine": f"{mine.kind}: {C.WEIGHT_NAMES[mine.weight]}, {mine.handle}, broom {mine.broom_x:+.2f}",
                         "best": best.call.name + f" ({best.call.handle}, {C.WEIGHT_NAMES[best.call.weight]})",
                         "make_mine": me.make, "exec": ex, "score": tuple(st["totals"]), "hammer": st["hammer"] == sit.team})
            print(f"end {key[0] + 1} shot {key[1] + 1}: {g:14s} -{loss:.1%}  you: {mine.kind}  best: {best.call.name}", flush=True)
    finally:
        searcher.close()
    out = out or path.with_suffix(".review.html")
    out.write_text(render(path.name, rows))
    return out


def render(name: str, rows: list[dict]) -> str:
    n = len(rows)
    total_loss = sum(r["loss"] for r in rows)
    counts = {g: sum(1 for r in rows if r["grade"] == g) for _, g, _ in coach.GRADES}
    steps = ", ".join(f"{g} ≤{100 * lim:.0f}%" for lim, g, _ in coach.GRADES[:-1]) + f", {coach.GRADES[-1][1]} above that"
    w, h, pad = 760, 220, 34
    pts = []
    for i, r in enumerate(rows):
        x = pad + (w - 2 * pad) * (i / max(1, n - 1))
        y = h - pad - (h - 2 * pad) * r["wp_mine"]
        pts.append((x, y, r))
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{r["color"]}"><title>End {r["end"]} shot {r["shot"]}: '
                   f'{r["grade"]} (-{r["loss"]:.0%})</title></circle>' for x, y, r in pts)
    trs = "".join(
        f'<tr><td>{r["end"]}</td><td>{r["shot"]}</td><td>{r["score"][0]}–{r["score"][1]}{" (H)" if r["hammer"] else ""}</td>'
        f'<td><span class="g" style="background:{r["color"]}">{r["grade"]}</span></td><td>{r["loss"]:.1%}</td>'
        f'<td>{html.escape(r["mine"])}<div class="sub">makes {r["make_mine"]:.0%} · win {r["wp_mine"]:.0%}</div></td>'
        f'<td>{html.escape(r["best"])}<div class="sub">win {r["wp_best"]:.0%}</div></td><td>{html.escape(r["exec"])}</td></tr>'
        for r in rows)
    chips = " ".join(f'<span class="g" style="background:{c}">{g}: {counts[g]}</span>' for _, g, c in coach.GRADES)
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Game Review</title><style>
:root{{--bg:#0d1117;--fg:#e6edf3;--mut:#8b949e;--card:#161b22;--line:#30363d}}
@media (prefers-color-scheme: light){{:root{{--bg:#f6f8fa;--fg:#1f2328;--mut:#59636e;--card:#fff;--line:#d0d7de}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:24px 16px}}
main{{max-width:980px;margin:auto}} h1{{font-size:22px;margin:0 0 4px}} .mut{{color:var(--mut)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:16px 0;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border-bottom:1px solid var(--line);padding:7px 6px;text-align:left;vertical-align:top}}
.g{{display:inline-block;padding:1px 8px;border-radius:10px;color:#0d1117;font-weight:600;font-size:12px}}
.sub{{color:var(--mut);font-size:12px}} svg{{width:100%;height:auto}}
</style></head><body><main>
<h1>Game review</h1><div class="mut">{html.escape(name)} · {n} of your decisions · total win probability given up: {total_loss:.0%}</div>
<div class="card">{chips}</div>
<div class="card"><div class="mut">Your win probability after each of your calls (dot colour = grade)</div>
<svg viewBox="0 0 {w} {h}" role="img" aria-label="win probability by shot">
<line x1="{pad}" y1="{h / 2}" x2="{w - pad}" y2="{h / 2}" stroke="var(--line)" stroke-dasharray="4 4"/>
<text x="4" y="{pad + 4}" fill="var(--mut)" font-size="11">100%</text><text x="4" y="{h / 2 + 4}" fill="var(--mut)" font-size="11">50%</text>
<text x="4" y="{h - pad + 4}" fill="var(--mut)" font-size="11">0%</text>
<polyline points="{poly}" fill="none" stroke="var(--mut)" stroke-width="1.5"/>{dots}</svg></div>
<div class="card"><table><tr><th>End</th><th>Shot</th><th>Score</th><th>Grade</th><th>Win % lost</th><th>Your call</th><th>Engine's best</th><th>Your execution</th></tr>{trs}</table></div>
<div class="mut">Grades are the in-game coach's: {steps}, of win probability below the best call for your team's
skill, scaled up in lopsided games the way the L panel does (the loss is divided by √(4p(1−p)) at the best call's win
chance p, so giving up 1.5% from 96% counts like 3.8%). Value models; on {lookahead_stones()} the other team's best reply
is searched too. A retaken stone (Undo) is graded on the call you threw last, in the position you threw it in.</div>
</main></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--think", type=float, default=10.0)
    args = ap.parse_args(argv)
    out = review(args.log, args.think)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
