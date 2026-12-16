#!/usr/bin/env python3
"""Fast, read-only Trajectory Web Viewer for ROSWorld runs.

Optimizations for remote / SSH-tunneled browsing:
- GZip compression + lightweight JSON (raw inputs/outputs loaded on demand).
- Cached static task.json instructions + no api_trace directory scans in run lists.
- JPEG thumbnail downscaling (?w=720) for step cards; full-res on lightbox click.
- Client-side chunked step rendering (20 steps per batch) so initial view opens fast.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from starlette.middleware.gzip import GZipMiddleware
import uvicorn

RUNS_ROOT = Path(os.environ.get("ROSWORLD_RUNS_ROOT", str(Path(__file__).resolve().parents[1] / "runs"))).resolve()

app = FastAPI(title="ROSWorld Trajectory Viewer")
app.add_middleware(GZipMiddleware, minimum_size=500)

_TASK_META_CACHE: dict[str, dict[str, str]] = {}


def _safe_rel_path(base: Path, *parts: str) -> Path:
    target = (base.joinpath(*parts)).resolve()
    if target != base and base not in target.parents:
        raise HTTPException(status_code=403, detail="Invalid path")
    return target


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _get_task_meta(ev: Path, fallback_domain: str = "-") -> dict[str, str]:
    key = str(ev)
    cached = _TASK_META_CACHE.get(key)
    if cached is not None:
        return cached
    tjson = _load_json(ev / "task.json")
    if isinstance(tjson, dict):
        meta = {
            "instruction": str(tjson.get("instruction") or ""),
            "domain": str(tjson.get("domain") or fallback_domain),
        }
        if meta["instruction"]:
            _TASK_META_CACHE[key] = meta
        return meta
    return {"instruction": "", "domain": fallback_domain}


def _resolve_eval_dir(run_id: str, trial_dir: str) -> Path:
    run_dir = _safe_rel_path(RUNS_ROOT, run_id)
    legacy = _safe_rel_path(run_dir, "trials", trial_dir, "evaluation")
    if legacy.is_dir():
        return legacy
    state = _load_json(run_dir / "state.json")
    if isinstance(state, dict):
        for row in state.get("runs") or []:
            rel = str(row.get("directory") or "")
            if rel and (rel == trial_dir or rel.replace("/", "__") == trial_dir):
                ev = _safe_rel_path(run_dir, *Path(rel).parts)
                if ev.is_dir():
                    return ev
    if "__" in trial_dir:
        parts = trial_dir.split("__", 1)
        ev = _safe_rel_path(run_dir, parts[0], parts[1])
        if ev.is_dir():
            return ev
    raise HTTPException(404, "Trial not found")


def _summarize_run(run_dir: Path) -> dict[str, Any] | None:
    trials_dir = run_dir / "trials"
    cohorts_dir = run_dir / "cohorts"
    state_file = run_dir / "state.json"
    if not trials_dir.is_dir() and not cohorts_dir.is_dir() and not state_file.is_file():
        return None

    campaign = _load_json(run_dir / "campaign.json") or {}
    manifest = _load_json(run_dir / "manifest.json") or {}
    counts = {"total": 0, "finished": 0, "active": 0, "pending": 0, "passed": 0}
    scores: list[float] = []

    if state_file.is_file() and not trials_dir.is_dir() and not cohorts_dir.is_dir():
        state = _load_json(state_file) or {}
        run_rows = state.get("runs") or []
        counts["total"] = len(run_rows)
        models: dict[str, str] = {}
        for row in run_rows:
            if not isinstance(row, dict):
                continue
            mid = str(row.get("model") or "")
            if mid:
                models[mid] = mid
            st = str(row.get("status") or "pending")
            ev = run_dir / str(row.get("directory") or "")
            rep = _load_json(ev / "report.json") if ev.is_dir() else None
            if st == "finished" or (isinstance(rep, dict) and rep.get("status") == "finished"):
                counts["finished"] += 1
                sc = rep.get("score_after") if isinstance(rep, dict) else None
                if isinstance(sc, (int, float)):
                    scores.append(float(sc))
                    if float(sc) >= 0.9:
                        counts["passed"] += 1
            elif st == "running":
                counts["active"] += 1
            else:
                counts["pending"] += 1
        mean_score = round(sum(scores) / len(scores), 4) if scores else None
        bench = manifest.get("benchmark") if isinstance(manifest, dict) else {}
        return {
            "run_id": run_dir.name,
            "mtime": run_dir.stat().st_mtime,
            "host": "local",
            "embodiment": (bench or {}).get("embodiment_profile"),
            "models": models or None,
            "counts": counts,
            "mean_score": mean_score,
        }

    if cohorts_dir.is_dir():
        for coh_dir in sorted(cohorts_dir.iterdir()):
            mon = coh_dir / "monitoring"
            if not mon.is_dir():
                continue
            for st_file in sorted(mon.glob("scheduler_*_status.json")):
                data = _load_json(st_file)
                if not isinstance(data, dict):
                    continue
                tasks = data.get("tasks") or []
                items = tasks.values() if isinstance(tasks, dict) else tasks
                for t in items:
                    if not isinstance(t, dict):
                        continue
                    counts["total"] += 1
                    st = t.get("state") or "unknown"
                    if st in ("finished", "active", "pending"):
                        counts[st] += 1
                    sc = t.get("score")
                    if st == "finished" and isinstance(sc, (int, float)):
                        scores.append(float(sc))
                        if float(sc) >= 0.9:
                            counts["passed"] += 1

    if counts["total"] == 0 and trials_dir.is_dir():
        t_list = [p for p in trials_dir.iterdir() if p.is_dir()]
        counts["total"] = len(t_list)
        for td in t_list:
            rep = _load_json(td / "evaluation" / "report.json")
            if isinstance(rep, dict):
                st = rep.get("status")
                if st == "finished":
                    counts["finished"] += 1
                    sc = rep.get("score_after")
                    if isinstance(sc, (int, float)):
                        scores.append(float(sc))
                        if float(sc) >= 0.9:
                            counts["passed"] += 1
                else:
                    counts["active"] += 1

    mean_score = round(sum(scores) / len(scores), 4) if scores else None
    return {
        "run_id": run_dir.name,
        "mtime": run_dir.stat().st_mtime,
        "host": campaign.get("host"),
        "embodiment": campaign.get("embodiment"),
        "models": campaign.get("models"),
        "counts": counts,
        "mean_score": mean_score,
    }


def _collect_run_tasks(run_dir: Path) -> list[dict[str, Any]]:
    by_tid: dict[str, dict[str, Any]] = {}
    cohorts_dir = run_dir / "cohorts"
    if cohorts_dir.is_dir():
        for coh_dir in sorted(cohorts_dir.iterdir()):
            mon = coh_dir / "monitoring"
            if not mon.is_dir():
                continue
            for st_file in sorted(mon.glob("scheduler_*_status.json")):
                data = _load_json(st_file)
                if not isinstance(data, dict):
                    continue
                tasks = data.get("tasks") or []
                items = tasks.values() if isinstance(tasks, dict) else tasks
                for t in items:
                    if not isinstance(t, dict) or not t.get("task_id"):
                        continue
                    tid = str(t["task_id"])
                    by_tid[tid] = {
                        "task_id": tid,
                        "cohort": coh_dir.name,
                        "domain": t.get("domain") or "-",
                        "state": t.get("state") or "pending",
                        "model_steps": t.get("model_steps"),
                        "failures": t.get("failures"),
                        "score": t.get("score"),
                        "reason": t.get("reason"),
                        "progress_status": t.get("progress_status"),
                    }

    trials_dir = run_dir / "trials"
    results: list[dict[str, Any]] = []
    seen_tids: set[str] = set()

    state_file = run_dir / "state.json"
    if state_file.is_file() and not trials_dir.is_dir() and not cohorts_dir.is_dir():
        state = _load_json(state_file) or {}
        for row in state.get("runs") or []:
            if not isinstance(row, dict):
                continue
            rel = str(row.get("directory") or "")
            ev = run_dir / rel if rel else None
            rep = _load_json(ev / "report.json") if ev and ev.is_dir() else None
            tmeta = _get_task_meta(ev, str(row.get("domain") or "-")) if ev and ev.is_dir() else {"instruction": "", "domain": str(row.get("domain") or "-")}
            st = str(row.get("status") or "pending")
            if st == "running":
                st = "active"
            results.append({
                "task_id": str(row.get("task_id") or ""),
                "cohort": str(row.get("model") or "-"),
                "domain": str(row.get("domain") or tmeta["domain"] or "-"),
                "state": (rep.get("status") if isinstance(rep, dict) and rep.get("status") else st),
                "model_steps": rep.get("model_steps") if isinstance(rep, dict) else None,
                "failures": None,
                "score": rep.get("score_after") if isinstance(rep, dict) else None,
                "reason": rep.get("termination_reason") if isinstance(rep, dict) else None,
                "progress_status": st,
                "trial_dir": rel.replace("/", "__") if rel else "",
                "instruction": tmeta["instruction"],
            })
        state_rank = {"active": 0, "finished": 1, "pending": 2}
        results.sort(key=lambda x: (state_rank.get(str(x.get("state")), 9), str(x.get("cohort", "")), str(x.get("domain", "")), str(x.get("task_id", ""))))
        return results

    if trials_dir.is_dir():
        for td in sorted(trials_dir.iterdir()):
            if not td.is_dir():
                continue
            trial_name = td.name
            tid = trial_name.split("_", 1)[1] if "_" in trial_name else trial_name
            seen_tids.add(tid)
            row = dict(by_tid.get(tid, {"task_id": tid, "cohort": "-", "domain": "-"}))
            row["trial_dir"] = trial_name

            ev = td / "evaluation"
            tmeta = _get_task_meta(ev, str(row.get("domain") or "-"))
            row["instruction"] = tmeta["instruction"]
            if row.get("domain") in (None, "", "-"):
                row["domain"] = tmeta["domain"]

            if not row.get("state") or row.get("state") == "unknown":
                rep = _load_json(ev / "report.json")
                if isinstance(rep, dict):
                    row["state"] = rep.get("status") or "unknown"
                    row["score"] = rep.get("score_after") if rep.get("score_after") is not None else row.get("score")
                    row["model_steps"] = rep.get("model_steps")
                    row["reason"] = rep.get("termination_reason")
            results.append(row)

    for tid, row in by_tid.items():
        if tid not in seen_tids:
            r = dict(row)
            r.setdefault("trial_dir", "")
            r.setdefault("instruction", "")
            results.append(r)

    state_rank = {"active": 0, "finished": 1, "pending": 2}
    results.sort(key=lambda x: (state_rank.get(str(x.get("state")), 9), str(x.get("cohort", "")), str(x.get("domain", "")), str(x.get("task_id", ""))))
    return results


def _split_think_and_json(raw_text: str) -> tuple[str, str]:
    if not raw_text:
        return "", ""
    m = re.search(r"</think>", raw_text, flags=re.IGNORECASE)
    if m:
        think_part = raw_text[:m.start()]
        think_part = re.sub(r"^\s*<think>\s*", "", think_part, flags=re.IGNORECASE).strip()
        rest_part = raw_text[m.end():].strip()
        return think_part, rest_part
    return "", raw_text.strip()


def _summarize_actions(actions: Any) -> list[str]:
    if not isinstance(actions, list):
        return []
    out: list[str] = []
    i = 0
    while i < len(actions):
        act = actions[i]
        if not isinstance(act, dict):
            out.append(str(act))
            i += 1
            continue
        skill = act.get("skill") or "unknown"
        if skill == "robot_step":
            j = i
            total_sec = 0.0
            arms = set()
            has_hand = False
            while j < len(actions) and isinstance(actions[j], dict) and actions[j].get("skill") == "robot_step":
                a = actions[j]
                total_sec += float(a.get("seconds") or 0.0)
                if a.get("arm"):
                    arms.add(str(a["arm"]))
                if a.get("hand_targets") or a.get("left_hand_targets") or a.get("right_hand_targets"):
                    has_hand = True
                j += 1
            cnt = j - i
            arm_str = f" [{','.join(sorted(arms))}]" if arms else ""
            hand_str = "+hand" if has_hand else ""
            out.append(f"{cnt}× robot_step{arm_str}{hand_str} ({total_sec:.2f}s)")
            i = j
        elif skill == "wait":
            out.append(f"wait ({act.get('seconds', '?')}s)")
            i += 1
        elif skill == "done":
            out.append("done (结束回合)")
            i += 1
        else:
            out.append(skill)
            i += 1
    return out


def _image_label(part_idx: Any, msg_idx: Any, fallback_idx: int) -> str:
    if part_idx == 2:
        return "Image 1: Eye"
    if part_idx == 4:
        return "Image 2: Top"
    return f"msg{msg_idx}_part{part_idx}" if msg_idx is not None else f"Image {fallback_idx}"


def _parse_call_step_fast(run_id: str, trial_dir: str, call_dir: Path, step_idx: int) -> dict[str, Any]:
    meta = _load_json(call_dir / "metadata.json") or {}
    resp = _load_json(call_dir / "response.json")

    current_images: list[dict[str, str]] = []
    history_images: list[dict[str, str]] = []

    imgs = meta.get("images") or []
    if isinstance(imgs, list) and imgs:
        max_mi = max((im.get("message_index", -1) for im in imgs if isinstance(im, dict)), default=-1)
        for idx, im in enumerate(imgs, start=1):
            if not isinstance(im, dict):
                continue
            fn = im.get("file")
            if not fn:
                continue
            mi = im.get("message_index")
            pi = im.get("part_index")
            base_url = f"/api/run/{run_id}/trial/{trial_dir}/call/{call_dir.name}/file/{fn}"
            item = {
                "label": _image_label(pi, mi, idx),
                "thumb_url": base_url + "?w=720",
                "full_url": base_url,
            }
            if mi == max_mi:
                current_images.append(item)
            else:
                history_images.append(item)

    status_code = meta.get("status_code")
    elapsed_s = meta.get("elapsed_seconds")
    usage = None
    finish_reason = None
    think_text = ""
    reason_text = ""
    action_badges: list[str] = []
    parse_error = ""

    if isinstance(resp, dict) and isinstance(resp.get("choices"), list) and resp["choices"]:
        ch = resp["choices"][0]
        finish_reason = ch.get("finish_reason")
        usage = resp.get("usage")
        msg_out = ch.get("message") or {}
        raw_content = msg_out.get("content") or ""
        ext_reasoning = msg_out.get("reasoning") or msg_out.get("reasoning_content") or ""
        think_inner, rest_json = _split_think_and_json(raw_content)
        think_text = ext_reasoning.strip() if ext_reasoning and not think_inner else think_inner
        candidate = rest_json or raw_content
        candidate_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate.strip(), flags=re.IGNORECASE)
        try:
            parsed = json.loads(candidate_clean)
            if isinstance(parsed, dict):
                reason_text = str(parsed.get("reason") or "").strip()
                action_badges = _summarize_actions(parsed.get("actions"))
        except Exception as e:
            parse_error = f"JSON parse note: {e}"
            if not reason_text and candidate_clean:
                reason_text = candidate_clean[:600]
    else:
        body_path = call_dir / "response.body"
        if body_path.is_file():
            parse_error = f"Non-chat response (status={status_code}): " + body_path.read_text(encoding="utf-8", errors="replace")[:300]

    return {
        "step": step_idx,
        "call_dir": call_dir.name,
        "started_at": meta.get("started_at"),
        "status_code": status_code,
        "elapsed_seconds": round(float(elapsed_s), 2) if isinstance(elapsed_s, (int, float)) else None,
        "usage": usage,
        "finish_reason": finish_reason,
        "current_images": current_images,
        "history_images": history_images,
        "reason": reason_text,
        "think": think_text,
        "action_badges": action_badges,
        "parse_error": parse_error,
    }


@app.get("/api/runs")
def api_runs():
    if not RUNS_ROOT.is_dir():
        return {"runs": []}
    items = []
    for p in RUNS_ROOT.iterdir():
        if p.is_dir():
            s = _summarize_run(p)
            if s is not None:
                items.append(s)
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {"runs": items}


@app.get("/api/run/{run_id}")
def api_run_detail(run_id: str):
    run_dir = _safe_rel_path(RUNS_ROOT, run_id)
    if not run_dir.is_dir():
        raise HTTPException(404, "Run not found")
    summary = _summarize_run(run_dir)
    tasks = _collect_run_tasks(run_dir)
    return {"summary": summary, "tasks": tasks}


@app.get("/api/run/{run_id}/trial/{trial_dir}")
def api_trial_detail(run_id: str, trial_dir: str):
    ev = _resolve_eval_dir(run_id, trial_dir)
    rep = _load_json(ev / "report.json") or {}
    tmeta = _get_task_meta(ev, str(rep.get("domain") or ""))

    key_images = []
    for candidates, label in (
        (("vm_initial.jpg", "vm_initial.png"), "Initial Desktop (vm_initial)"),
        (("vm_final.jpg", "vm_final.png"), "Final Desktop (vm_final)"),
        (("simulation/final_eye.jpg", "simulation/final_eye.png"), "Final Eye View"),
        (("simulation/final_top.jpg", "simulation/final_top.png"), "Final Top View"),
    ):
        for rel in candidates:
            if (ev / rel).is_file():
                u = f"/api/run/{run_id}/trial/{trial_dir}/evalfile/{rel}"
                key_images.append({"label": label, "thumb_url": u + "?w=720", "full_url": u})
                break

    steps: list[dict[str, Any]] = []
    at_dir = ev / "api_trace"
    if at_dir.is_dir():
        call_dirs = sorted(
            [p for p in at_dir.iterdir() if p.is_dir() and p.name.startswith("call_")],
            key=lambda p: (p.name.split("_", 2)[-1], p.name),
        )
        for idx, cd in enumerate(call_dirs, start=1):
            steps.append(_parse_call_step_fast(run_id, trial_dir, cd, idx))

    return {
        "run_id": run_id,
        "trial_dir": trial_dir,
        "instruction": tmeta["instruction"],
        "domain": rep.get("domain") or tmeta["domain"],
        "task_id": rep.get("task_id") or trial_dir,
        "model": rep.get("model") or "",
        "status": rep.get("status") or "unknown",
        "score_before": rep.get("score_before"),
        "score_after": rep.get("score_after"),
        "termination_reason": rep.get("termination_reason"),
        "task_failure_reason": rep.get("task_failure_reason"),
        "model_steps": rep.get("model_steps"),
        "input_integrity": rep.get("input_integrity"),
        "key_images": key_images,
        "steps": steps,
    }


@app.get("/api/run/{run_id}/trial/{trial_dir}/raw_meta")
def api_trial_raw_meta(run_id: str, trial_dir: str):
    ev = _resolve_eval_dir(run_id, trial_dir)
    rep = _load_json(ev / "report.json") or {}
    if isinstance(rep.get("model_trace"), str):
        rep["model_trace"] = rep["model_trace"][:500]
    return {
        "report": rep,
        "evaluations": _load_json(ev / "evaluations.json") or [],
        "task": _load_json(ev / "task.json") or {},
    }


@app.get("/api/run/{run_id}/trial/{trial_dir}/call/{call_name}/raw")
def api_call_raw(run_id: str, trial_dir: str, call_name: str):
    ev = _resolve_eval_dir(run_id, trial_dir)
    cd = _safe_rel_path(ev, "api_trace", call_name)
    if not cd.is_dir():
        raise HTTPException(404, "Call not found")
    tpl = _load_json(cd / "request.body.template") or {}
    resp = _load_json(cd / "response.json")
    raw_output = ""
    if isinstance(resp, dict) and isinstance(resp.get("choices"), list) and resp["choices"]:
        raw_output = (resp["choices"][0].get("message") or {}).get("content") or ""
    elif (cd / "response.body").is_file():
        raw_output = (cd / "response.body").read_text(encoding="utf-8", errors="replace")[:8000]

    inputs = []
    msgs = tpl.get("messages") if isinstance(tpl, dict) else None
    if isinstance(msgs, list):
        for idx, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            role = m.get("role", "unknown")
            c = m.get("content")
            if isinstance(c, list):
                txt = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            else:
                txt = str(c)
            inputs.append(f"=== msg[{idx}] ({role}) ===\n{txt}")

    return {
        "raw_output": raw_output,
        "raw_input": "\n\n".join(inputs),
    }


def _serve_image(fp: Path, w: int) -> Response:
    if not fp.is_file():
        raise HTTPException(404, "File not found")
    if w <= 0 or fp.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        return FileResponse(fp, headers={"Cache-Control": "public, max-age=3600"})
    try:
        with Image.open(fp) as im:
            im = im.convert("RGB")
            if im.width > w:
                h = max(1, int(im.height * (w / im.width)))
                im = im.resize((w, h), Image.Resampling.BILINEAR)
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=72, optimize=False)
            return Response(
                content=buf.getvalue(),
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=3600"},
            )
    except Exception:
        return FileResponse(fp, headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/run/{run_id}/trial/{trial_dir}/call/{call_name}/file/{filename}")
def api_call_file(run_id: str, trial_dir: str, call_name: str, filename: str, w: int = Query(default=0, ge=0, le=4096)):
    ev = _resolve_eval_dir(run_id, trial_dir)
    fp = _safe_rel_path(ev, "api_trace", call_name, filename)
    return _serve_image(fp, w)


@app.get("/api/run/{run_id}/trial/{trial_dir}/evalfile/{filepath:path}")
def api_eval_file(run_id: str, trial_dir: str, filepath: str, w: int = Query(default=0, ge=0, le=4096)):
    ev = _resolve_eval_dir(run_id, trial_dir)
    fp = _safe_rel_path(ev, filepath)
    return _serve_image(fp, w)


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ROSWorld 轨迹审计台</title>
<style>
  :root {
    --bg: #f4f6f9;
    --card: #ffffff;
    --border: #dfe4ec;
    --text: #1b2430;
    --muted: #617083;
    --accent: #1d5fd6;
    --accent-soft: #eef4ff;
    --ok: #12805c;
    --ok-bg: #e7f6ef;
    --warn: #b45309;
    --warn-bg: #fef3c7;
    --err: #b91c1c;
    --err-bg: #fee2e2;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }
  header { position: sticky; top: 0; z-index: 20; background: #111827; color: #fff; padding: 10px 18px; display: flex; align-items: center; gap: 14px; flex-wrap: wrap; border-bottom: 1px solid #263042; }
  header .title { font-weight: 700; font-size: 15px; white-space: nowrap; }
  header select, header button { font: inherit; border-radius: 6px; border: 1px solid #374151; background: #1f2937; color: #f9fafb; padding: 5px 10px; }
  header button { cursor: pointer; background: #2563eb; border-color: #2563eb; }
  .layout { display: grid; grid-template-columns: 360px 1fr; min-height: calc(100vh - 50px); }
  .sidebar { background: var(--card); border-right: 1px solid var(--border); overflow-y: auto; max-height: calc(100vh - 50px); position: sticky; top: 50px; }
  .sidebar-top { padding: 12px; border-bottom: 1px solid var(--border); background: #fafbfd; position: sticky; top: 0; z-index: 5; }
  .run-stats { font-size: 12px; color: var(--muted); margin-bottom: 8px; display: flex; gap: 6px; flex-wrap: wrap; }
  .filters { display: flex; gap: 6px; flex-wrap: wrap; }
  .filters input, .filters select { font: inherit; font-size: 12px; padding: 5px 8px; border: 1px solid var(--border); border-radius: 6px; background: #fff; }
  .filters input { flex: 1; min-width: 140px; }
  .task-item { padding: 10px 12px; border-bottom: 1px solid #eef1f6; cursor: pointer; transition: background 0.1s; }
  .task-item:hover { background: #f5f8ff; }
  .task-item.active { background: var(--accent-soft); border-left: 3px solid var(--accent); padding-left: 9px; }
  .task-row1 { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 12px; margin-bottom: 3px; }
  .task-inst { font-size: 12.5px; color: var(--text); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
  .badge { display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #e5e7eb; color: #374151; }
  .badge.ok { background: var(--ok-bg); color: var(--ok); }
  .badge.warn { background: var(--warn-bg); color: var(--warn); }
  .badge.err { background: var(--err-bg); color: var(--err); }
  .badge.blue { background: var(--accent-soft); color: var(--accent); }
  .main { padding: 18px 22px 60px; max-width: 1280px; width: 100%; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }
  .instruction-box { font-size: 16px; font-weight: 600; margin: 6px 0 10px; line-height: 1.5; }
  .meta-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; font-size: 12.5px; color: var(--muted); }
  .key-imgs { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 12px; }
  .img-box { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #0f172a; }
  .img-box .cap { font-size: 11.5px; padding: 4px 8px; background: #f8fafc; color: var(--muted); border-bottom: 1px solid var(--border); font-weight: 600; }
  .img-box img { display: block; width: 100%; height: auto; cursor: zoom-in; }
  .toolbar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
  .toolbar button { font: inherit; font-size: 12.5px; padding: 5px 11px; border-radius: 6px; border: 1px solid var(--border); background: #fff; cursor: pointer; }
  .toolbar button:hover { background: #f3f4f6; }
  .toolbar button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  .step-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 14px; overflow: hidden; }
  .step-head { background: #f8fafc; padding: 9px 14px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .step-body { padding: 14px; }
  .step-imgs { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-bottom: 12px; }
  .reason-box { background: #f0f6ff; border-left: 4px solid var(--accent); padding: 10px 12px; border-radius: 6px; margin-bottom: 10px; }
  .reason-label { font-size: 11.5px; font-weight: 700; color: var(--accent); margin-bottom: 3px; text-transform: uppercase; letter-spacing: 0.03em; }
  .reason-text { font-size: 14px; color: #111827; white-space: pre-wrap; }
  .think-box { background: #fafafa; border: 1px solid #e5e7eb; border-radius: 6px; padding: 9px 12px; margin-bottom: 10px; }
  .think-text { font-size: 13px; color: #334155; white-space: pre-wrap; max-height: 260px; overflow-y: auto; }
  .alert-box { background: var(--warn-bg); color: var(--warn); border-radius: 6px; padding: 7px 10px; font-size: 12.5px; margin-bottom: 10px; }
  .actions-row { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
  details.fold { border: 1px dashed #d1d5db; border-radius: 6px; margin-top: 8px; background: #fbfcfe; }
  details.fold > summary { cursor: pointer; padding: 6px 10px; font-size: 12px; color: var(--muted); user-select: none; }
  details.fold > summary:hover { color: var(--text); }
  details.fold pre { margin: 0; padding: 10px; border-top: 1px solid #e5e7eb; font-size: 11.5px; white-space: pre-wrap; word-break: break-word; max-height: 420px; overflow-y: auto; background: #fff; }
  .lightbox { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.86); z-index: 100; align-items: center; justify-content: center; padding: 24px; cursor: zoom-out; }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 96vw; max-height: 94vh; border-radius: 6px; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } .sidebar { max-height: 45vh; position: static; } }
</style>
</head>
<body>
<header>
  <div class="title">ROSWorld 轨迹审计台</div>
  <select id="runSelect" style="min-width:290px"></select>
  <button id="refreshBtn">刷新</button>
  <span id="headerNote" style="font-size:12px;color:#9ca3af"></span>
</header>
<div class="layout">
  <aside class="sidebar">
    <div class="sidebar-top">
      <div class="run-stats" id="runStats">加载中...</div>
      <div class="filters">
        <input id="searchInput" placeholder="搜任务描述 / ID / domain" />
        <select id="stateFilter">
          <option value="all">全部状态</option>
          <option value="active">运行中</option>
          <option value="finished">已完成</option>
          <option value="passed">得分 >= 0.9</option>
          <option value="failed">未通过 (0分)</option>
        </select>
      </div>
    </div>
    <div id="taskList"></div>
  </aside>
  <main class="main" id="mainPane">
    <div class="card" style="color:var(--muted)">请在左侧选择一个任务查看完整图文轨迹。</div>
  </main>
</div>
<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightboxImg" src="" />
</div>

<script>
const PAGE_SIZE = 20;
let currentRun = null;
let allTasks = [];
let currentTrial = null;
let currentTrialData = null;
let renderedCount = 0;
let showThinkDefault = true;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function openLightbox(url) {
  document.getElementById('lightboxImg').src = url;
  document.getElementById('lightbox').classList.add('open');
}

async function loadRuns(preserveSelection=true) {
  const res = await fetch('/api/runs');
  const data = await res.json();
  const sel = document.getElementById('runSelect');
  const prev = preserveSelection ? (sel.value || new URLSearchParams(location.search).get('run')) : null;
  sel.innerHTML = '';
  for (const r of data.runs) {
    const c = r.counts || {};
    const opt = document.createElement('option');
    opt.value = r.run_id;
    opt.textContent = `${r.run_id}  [完${c.finished||0}/跑${c.active||0}/待${c.pending||0} | 过${c.passed||0}]`;
    sel.appendChild(opt);
  }
  if (prev && data.runs.some(r => r.run_id === prev)) sel.value = prev;
  if (sel.value) await loadRun(sel.value);
}

async function loadRun(runId) {
  currentRun = runId;
  document.getElementById('taskList').innerHTML = '<div style="padding:14px;color:var(--muted)">正在加载任务列表...</div>';
  const res = await fetch(`/api/run/${encodeURIComponent(runId)}`);
  const data = await res.json();
  allTasks = data.tasks || [];
  const s = data.summary || {};
  const c = s.counts || {};
  document.getElementById('runStats').innerHTML = `
    <span class="badge blue">总 ${c.total||0}</span>
    <span class="badge ok">完成 ${c.finished||0}</span>
    <span class="badge warn">运行中 ${c.active||0}</span>
    <span class="badge">等待 ${c.pending||0}</span>
    <span class="badge ${c.passed>0?'ok':''}">通过 ${c.passed||0}</span>
    ${s.mean_score !== null && s.mean_score !== undefined ? `<span class="badge">均分 ${s.mean_score}</span>` : ''}
  `;
  renderTaskList();
  const urlTrial = new URLSearchParams(location.search).get('trial');
  if (urlTrial && allTasks.some(t => t.trial_dir === urlTrial)) {
    await loadTrial(urlTrial);
  } else if (currentTrial && allTasks.some(t => t.trial_dir === currentTrial)) {
    await loadTrial(currentTrial);
  }
}

function renderTaskList() {
  const q = document.getElementById('searchInput').value.trim().toLowerCase();
  const sf = document.getElementById('stateFilter').value;
  const listEl = document.getElementById('taskList');
  const filtered = allTasks.filter(t => {
    if (sf === 'active' && t.state !== 'active') return false;
    if (sf === 'finished' && t.state !== 'finished') return false;
    if (sf === 'passed' && !(t.state === 'finished' && Number(t.score) >= 0.9)) return false;
    if (sf === 'failed' && !(t.state === 'finished' && Number(t.score || 0) < 0.9)) return false;
    if (q) {
      const hay = `${t.task_id} ${t.domain} ${t.instruction} ${t.cohort}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  listEl.innerHTML = filtered.map(t => {
    const activeCls = t.trial_dir && t.trial_dir === currentTrial ? 'active' : '';
    let stBadge = `<span class="badge">${esc(t.state)}</span>`;
    if (t.state === 'active') stBadge = `<span class="badge warn">运行中 · ${t.model_steps ?? 0}步</span>`;
    else if (t.state === 'finished') {
      const sc = t.score ?? 0;
      stBadge = Number(sc) >= 0.9 ? `<span class="badge ok">通过 ${sc}</span>` : `<span class="badge err">0分 · ${esc(t.reason||'done')}</span>`;
    }
    return `
      <div class="task-item ${activeCls}" onclick="${t.trial_dir ? `loadTrial('${esc(t.trial_dir)}')` : ''}">
        <div class="task-row1">
          <span><strong>${esc(t.domain||'-')}</strong> · <code style="font-size:11px">${esc((t.task_id||'').slice(0,8))}</code></span>
          ${stBadge}
        </div>
        <div class="task-inst">${esc(t.instruction || '(尚未生成任务描述)')}</div>
      </div>
    `;
  }).join('') || '<div style="padding:14px;color:var(--muted)">无匹配任务</div>';
}

function renderStepCard(s) {
  const imgsHtml = (s.current_images || []).map(im => `
    <div class="img-box">
      <div class="cap">${esc(im.label)}</div>
      <img src="${esc(im.thumb_url)}" loading="lazy" onclick="openLightbox('${esc(im.full_url)}')" />
    </div>
  `).join('');

  const histImgsHtml = (s.history_images || []).map(im => `
    <div class="img-box">
      <div class="cap">${esc(im.label)}</div>
      <img src="${esc(im.thumb_url)}" loading="lazy" onclick="openLightbox('${esc(im.full_url)}')" />
    </div>
  `).join('');

  const badgesHtml = (s.action_badges || []).map(b => `<span class="badge blue">${esc(b)}</span>`).join('');
  const stCls = s.status_code === 200 ? 'ok' : 'err';
  const tokStr = s.usage ? `in=${s.usage.prompt_tokens||'?'} out=${s.usage.completion_tokens||'?'}` : '';

  return `
    <div class="step-card" id="step-${s.step}">
      <div class="step-head">
        <div>
          <strong>Step ${s.step}</strong>
          <span class="badge ${stCls}">HTTP ${s.status_code ?? '?'}</span>
          ${s.elapsed_seconds != null ? `<span class="badge">${s.elapsed_seconds}s</span>` : ''}
          ${s.finish_reason ? `<span class="badge">${esc(s.finish_reason)}</span>` : ''}
          ${tokStr ? `<span style="font-size:11.5px;color:var(--muted)">${esc(tokStr)}</span>` : ''}
        </div>
        <div style="font-size:11.5px;color:var(--muted)">${esc(s.started_at || '')}</div>
      </div>
      <div class="step-body">
        ${imgsHtml ? `<div class="step-imgs">${imgsHtml}</div>` : ''}
        ${s.reason ? `
          <div class="reason-box">
            <div class="reason-label">模型输出原因 (reason)</div>
            <div class="reason-text">${esc(s.reason)}</div>
          </div>
        ` : ''}
        ${s.parse_error ? `<div class="alert-box">${esc(s.parse_error)}</div>` : ''}
        ${badgesHtml ? `<div class="actions-row">${badgesHtml}</div>` : ''}
        ${s.think ? `
          <details class="think-block" ${showThinkDefault ? 'open' : ''} style="margin-bottom:8px">
            <summary style="cursor:pointer;font-size:12px;font-weight:600;color:#475569;margin-bottom:4px">模型思考过程 (&lt;think&gt;, ${s.think.length} 字)</summary>
            <div class="think-box"><div class="think-text">${esc(s.think)}</div></div>
          </details>
        ` : ''}
        ${histImgsHtml ? `
          <details class="fold">
            <summary>折叠：历史滑窗输入图片 (${s.history_images.length} 张)</summary>
            <div style="padding:10px;display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px">${histImgsHtml}</div>
          </details>
        ` : ''}
        <details class="fold" ontoggle="if(this.open) loadStepRaw(this, '${esc(s.call_dir)}')">
          <summary>折叠：原始输入上下文与模型输出 JSON（点击按需加载）</summary>
          <pre>加载中...</pre>
        </details>
      </div>
    </div>
  `;
}

async function loadStepRaw(detailsEl, callDir) {
  if (detailsEl.dataset.loaded) return;
  const pre = detailsEl.querySelector('pre');
  try {
    const res = await fetch(`/api/run/${encodeURIComponent(currentRun)}/trial/${encodeURIComponent(currentTrial)}/call/${encodeURIComponent(callDir)}/raw`);
    const d = await res.json();
    pre.textContent = `--- 模型原始输出 ---\n${d.raw_output || ''}\n\n--- 原始输入上下文 ---\n${d.raw_input || ''}`;
    detailsEl.dataset.loaded = '1';
  } catch (e) {
    pre.textContent = '加载失败: ' + e;
  }
}

async function loadRawMeta(detailsEl) {
  if (detailsEl.dataset.loaded) return;
  const pre = detailsEl.querySelector('pre');
  try {
    const res = await fetch(`/api/run/${encodeURIComponent(currentRun)}/trial/${encodeURIComponent(currentTrial)}/raw_meta`);
    const d = await res.json();
    pre.textContent = JSON.stringify(d, null, 2);
    detailsEl.dataset.loaded = '1';
  } catch (e) {
    pre.textContent = '加载失败: ' + e;
  }
}

function appendSteps(count) {
  if (!currentTrialData) return;
  const steps = currentTrialData.steps || [];
  const next = steps.slice(renderedCount, renderedCount + count);
  document.getElementById('stepsContainer').insertAdjacentHTML('beforeend', next.map(renderStepCard).join(''));
  renderedCount += next.length;
  updateMoreBtn();
}

function updateMoreBtn() {
  const wrap = document.getElementById('moreStepsWrap');
  if (!wrap || !currentTrialData) return;
  const rem = (currentTrialData.steps || []).length - renderedCount;
  wrap.innerHTML = rem > 0 ? `
    <div class="toolbar">
      <button class="primary" onclick="appendSteps(${PAGE_SIZE})">继续加载下 ${Math.min(PAGE_SIZE, rem)} 步（剩余 ${rem} 步）</button>
      <button onclick="appendSteps(${rem})">全部加载剩余 ${rem} 步</button>
    </div>
  ` : '';
}

async function loadTrial(trialDir) {
  currentTrial = trialDir;
  renderedCount = 0;
  renderTaskList();
  history.replaceState(null, '', `?run=${encodeURIComponent(currentRun)}&trial=${encodeURIComponent(trialDir)}`);
  const pane = document.getElementById('mainPane');
  pane.innerHTML = '<div class="card">正在加载任务轨迹...</div>';
  const res = await fetch(`/api/run/${encodeURIComponent(currentRun)}/trial/${encodeURIComponent(trialDir)}`);
  const d = await res.json();
  currentTrialData = d;

  const scAfter = d.score_after;
  const scCls = Number(scAfter) >= 0.9 ? 'ok' : (d.status === 'finished' ? 'err' : 'warn');
  const ii = d.input_integrity || {};
  const keyImgsHtml = (d.key_images || []).map(im => `
    <div class="img-box">
      <div class="cap">${esc(im.label)}</div>
      <img src="${esc(im.thumb_url)}" loading="lazy" onclick="openLightbox('${esc(im.full_url)}')" />
    </div>
  `).join('');

  pane.innerHTML = `
    <div class="card">
      <div class="meta-row">
        <span class="badge blue">${esc(d.domain || '-')}</span>
        <span class="badge ${scCls}">${d.status === 'finished' ? `结束 · score=${scAfter ?? 0}` : '运行中'}</span>
        ${d.termination_reason ? `<span class="badge">${esc(d.termination_reason)}</span>` : ''}
        ${d.task_failure_reason ? `<span class="badge err">${esc(d.task_failure_reason)}</span>` : ''}
        <span class="badge">步数: ${(d.steps||[]).length}${d.model_steps != null ? ` (model_steps=${d.model_steps})` : ''}</span>
        ${d.input_integrity ? `<span class="badge">KB=${ii.keyboard_down_edges||0} / MS=${ii.mouse_button_down_edges||0} / 审计=${(ii.violations||[]).length}</span>` : ''}
      </div>
      <div class="instruction-box">${esc(d.instruction || d.trial_dir)}</div>
      <div class="meta-row">
        <span>Task ID: <code>${esc(d.task_id)}</code></span>
        <span>Model: <code>${esc(d.model || '-')}</code></span>
      </div>
      ${keyImgsHtml ? `<div class="key-imgs">${keyImgsHtml}</div>` : ''}
      <details class="fold" style="margin-top:12px" ontoggle="if(this.open) loadRawMeta(this)">
        <summary>折叠：任务报告与评测原始 JSON（report.json / evaluations.json / task.json）</summary>
        <pre>加载中...</pre>
      </details>
    </div>
    <div class="toolbar">
      <button onclick="toggleAllThinks()">显示/折叠所有 &lt;think&gt;</button>
      <button onclick="loadTrial('${esc(trialDir)}')">刷新当前轨迹</button>
      <span style="font-size:12px;color:var(--muted)">图片默认使用缩略图加速加载，点击任意图片可看原图。</span>
    </div>
    <div id="stepsContainer"></div>
    <div id="moreStepsWrap"></div>
  `;

  if ((d.steps || []).length === 0) {
    document.getElementById('stepsContainer').innerHTML = '<div class="card" style="color:var(--muted)">该任务暂无 api_trace 步骤记录（可能还在初始化 VM/Sim）。</div>';
  } else {
    appendSteps(PAGE_SIZE);
  }
}

function toggleAllThinks() {
  showThinkDefault = !showThinkDefault;
  document.querySelectorAll('details.think-block').forEach(el => { el.open = showThinkDefault; });
}

document.getElementById('runSelect').addEventListener('change', e => loadRun(e.target.value));
document.getElementById('refreshBtn').addEventListener('click', () => loadRuns(true));
document.getElementById('searchInput').addEventListener('input', renderTaskList);
document.getElementById('stateFilter').addEventListener('change', renderTaskList);

loadRuns(true).catch(err => {
  document.getElementById('runStats').textContent = '加载失败: ' + err;
  document.getElementById('mainPane').innerHTML = '<div class="card" style="color:var(--err)">加载失败: ' + esc(err) + '</div>';
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
