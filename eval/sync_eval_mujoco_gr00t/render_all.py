"""Render every saved batch episode with a thread pool and isolated EGL workers.

Run with the inference environment that produced the saved MuJoCo models.
Completed videos are validated and reused, so the command can be resumed.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
import csv
from datetime import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

from eval.sync_eval_mujoco import gs_bindings
from eval.sync_eval_mujoco.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, LEFT_VIDEO_COMMENT, VIDEO_CRF, VIDEO_FPS
from eval.sync_eval_mujoco.task_ids import task_sort_key


ROOT = Path(__file__).resolve().parents[2]
NAMES = ("first_person.mp4", "third_person.mp4", "side_by_side.mp4", "side_by_side.webm")
REPLAY = """
import sys
import cv2
cv2.setNumThreads(1)
from eval.sync_eval_mujoco.render import replay
replay(sys.argv[1], distance=3.2, elevation=-25, web_compatible=True, webm_preview=True)
"""


def now():
    return datetime.now().astimezone().isoformat()


def atomic_text(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def validate(episode, seconds):
    verified = []
    gs = gs_bindings.replay_spec(episode)
    comment = gs_bindings.video_comment(gs[1]) if gs else LEFT_VIDEO_COMMENT
    for name in NAMES:
        path = episode / name
        if not path.is_file() or path.stat().st_size < 1000:
            raise ValueError(f"Missing/empty video: {path}")
        probe = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,r_frame_rate,pix_fmt,nb_frames:format=duration:format_tags=comment",
            "-of", "json", str(path)], capture_output=True, text=True, check=True, timeout=30)
        metadata = json.loads(probe.stdout)
        stream = metadata["streams"][0]
        duration = float(metadata["format"]["duration"])
        if name == "first_person.mp4" and metadata["format"].get("tags", {}).get("comment") != comment:
            raise ValueError(f"Missing calibrated left-eye render metadata: {path}")
        expected_width = 2 * IMAGE_WIDTH if name.startswith("side_by_side") else IMAGE_WIDTH
        codec = "vp8" if name.endswith("webm") else "h264"
        numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
        if (stream["width"] != expected_width or stream["height"] != IMAGE_HEIGHT
                or stream["codec_name"] != codec or stream["pix_fmt"] != "yuv420p"
                or abs(numerator / denominator - VIDEO_FPS) > .001
                or not seconds - .02 <= duration <= seconds + .13):
            raise ValueError(f"Unexpected video metadata: {path}: {metadata}; simulation={seconds}s")
        verified.append(dict(name=name, bytes=path.stat().st_size, duration=duration,
                             width=stream["width"], height=stream["height"], codec=codec, fps=VIDEO_FPS))
    return verified


def catalogue(output, rows, progress):
    rows = sorted(rows, key=lambda r: (task_sort_key(r["task"]), r["scene"]))
    write_json(output / "index.json", rows)
    columns = ["task", "scene", "status", "score", "max_score", "language", "sim_seconds", "mp4", "webm", "first_person", "third_person"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(output / "index.csv", "\ufeff" + buffer.getvalue())
    # Embedded data makes this catalogue usable directly over file:// as well as HTTP.
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GR00T + SONIC 1.1 评测视频</title>
<style>body{font:16px system-ui;margin:24px auto;max-width:1400px;padding:0 20px;color:#222;background:#f7f8fa}
input,select,button{font:inherit;padding:7px;margin:4px}table{border-collapse:collapse;width:100%;background:white}
td,th{text-align:left;border-bottom:1px solid #ddd;padding:9px}td:nth-child(5){max-width:550px}
video{width:100%;background:#111;max-height:70vh}a{color:#1760a5}#player{position:sticky;top:0;background:#f7f8fa;padding:8px 0}
.success{color:#167444}.fail{color:#b03d36}small{color:#555}button{cursor:pointer}</style>
<h1>GR00T + SONIC 1.1 评测视频</h1><p>CHECKED 场已生成 / PLANNED 场。FRAME_RATE fps，左右分别为第一、第三视角。来自正式评测保存的轨迹。</p>
<div id="player" hidden><div id="title"></div><video id="video" controls preload="metadata"></video><button id="close">收起播放器</button></div>
<div><input id="query" placeholder="搜索任务或指令"><select id="task"><option value="">全部任务</option></select>
<select id="status"><option value="">全部结果</option><option value="success">成功</option><option value="fail">失败</option></select>
<span id="count"></span></div><table><thead><tr><th>任务</th><th>场次</th><th>结果</th><th>步骤得分</th><th>任务指令</th><th>时长</th><th>视频</th></tr></thead><tbody id="body"></tbody></table>
<script id="data" type="application/json">PAYLOAD</script><script>
const rows=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
for(const t of [...new Set(rows.map(r=>r.task))]){const o=document.createElement('option');o.value=o.text=t;$('task').append(o)}
function draw(){let q=$('query').value.toLowerCase(),t=$('task').value,s=$('status').value;
let selected=rows.filter(r=>(!t||r.task===t)&&(!s||r.status===s)&&(!q||(r.task+' '+r.language).toLowerCase().includes(q)));
$('count').textContent=selected.length+' 场';$('body').innerHTML=selected.map(r=>`<tr><td>${esc(r.task)}</td><td>${esc(r.scene)}</td>
<td class="${r.status}">${r.status==='success'?'成功':'失败'}</td><td>${r.score==null?'—':esc(r.score+'/'+r.max_score)}</td><td>${esc(r.language)}</td><td>${r.sim_seconds.toFixed(2)} s</td>
<td><button data-play="${esc(r.mp4)}" data-title="${esc(r.task+' '+r.scene+' '+r.status)}">播放</button>
<a href="${esc(r.mp4)}">MP4</a> · <a href="${esc(r.webm)}">WebM</a><br>
<small><a href="${esc(r.first_person)}">第一视角</a> · <a href="${esc(r.third_person)}">第三视角</a></small></td></tr>`).join('')}
for(const id of ['query','task','status']) $(id).addEventListener('input',draw);
$('body').addEventListener('click',e=>{const b=e.target.closest('[data-play]');if(!b)return;$('player').hidden=false;$('title').textContent=b.dataset.title;
const r=rows.find(x=>x.mp4===b.dataset.play),v=$('video');v.innerHTML=`<source src="${esc(r.mp4)}" type="video/mp4"><source src="${esc(r.webm)}" type="video/webm">`;v.load();v.play().catch(()=>{});});
$('close').onclick=()=>{$('video').pause();$('player').hidden=true};draw();</script></html>'''
    page = page.replace("CHECKED", str(len(rows))).replace("PLANNED", str(progress["planned"]))
    page = page.replace("FRAME_RATE", str(VIDEO_FPS)).replace("PAYLOAD", payload)
    atomic_text(output / "index.html", page)


class Batch:
    def __init__(self, args):
        self.args, self.run = args, args.run.resolve()
        self.output = self.run / "videos"
        self.output.mkdir(exist_ok=True)
        self.lock_file = (self.output / ".render.lock").open("a")
        fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.started, self.start_time = now(), time.monotonic()
        self.lock = threading.Lock()
        self.rows, self.errors, self.active = [], [], {}
        self.pending = queue.Queue()
        self.total = 0
        signature = json.loads((self.run / "signature.json").read_text())
        for task in signature["tasks"]:
            for scene in task["scenes"]:
                result_file = self.run / task["task"] / Path(scene).parent.name / "result.json"
                self.pending.put(result_file)
                self.total += 1
        self.source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [Path(__file__), ROOT / "eval/sync_eval_mujoco/render.py", ROOT / "eval/sync_eval_mujoco/dataset.py"]}
        write_json(self.output / "render_config.json", dict(
            started_at=self.started, run=str(self.run), gpus=args.gpus,
            workers_per_gpu=args.workers_per_gpu, workers=len(args.gpus)*args.workers_per_gpu,
            fps=VIDEO_FPS, view_size=[IMAGE_WIDTH, IMAGE_HEIGHT], combined_size=[2 * IMAGE_WIDTH, IMAGE_HEIGHT], crf=VIDEO_CRF,
            mujoco_version="3.2.0", source_sha256=self.source_hashes,
            source="saved integration states; no policy inference or simulation stepping"))

    def render(self, result_file, gpu):
        raw = result_file.read_bytes()
        result = json.loads(raw)
        episode = (self.run / result["attempt_directory"]).resolve()
        if not episode.is_relative_to(self.run):
            raise ValueError(f"Episode outside run directory: {episode}")
        task, scene, status = result["task"], result["scene_id"], result["status"]
        folder = self.output / task
        folder.mkdir(parents=True, exist_ok=True)
        log_path = folder / f"{scene}.log"
        try:
            verified = validate(episode, result["sim_seconds"])
            reused = True
        except (ValueError, KeyError, IndexError, OSError, subprocess.SubprocessError):
            env = dict(os.environ, PYTHONPATH=str(ROOT), MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                       MUJOCO_EGL_DEVICE_ID=str(gpu), LOCOMAN_RENDER_GPU=str(gpu), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                       __EGL_VENDOR_LIBRARY_FILENAMES=str(ROOT / "eval/sync_eval_mujoco/egl_nvidia.json"))
            with log_path.open("a") as log:
                for attempt in range(2):
                    log.write(f"\n{now()} GPU {gpu}, render attempt {attempt+1}\n")
                    log.flush()
                    process = subprocess.Popen([sys.executable, "-c", REPLAY, str(episode)],
                                               env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    try:
                        code = process.wait(timeout=self.args.episode_timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        code = -9
                    if code == 0:
                        verified = validate(episode, result["sim_seconds"])
                        break
                else:
                    raise RuntimeError(f"Rendering failed (exit {code}); see {log_path}")
            reused = False
        links = {}
        for name, field in zip(NAMES, ["first_person", "third_person", "mp4", "webm"]):
            suffix = Path(name).suffix
            label = "" if field in {"mp4", "webm"} else "_" + field
            link = folder / f"{scene}_{status}{label}{suffix}"
            relative_target = os.path.relpath(episode / name, folder)
            if link.is_symlink():
                if os.readlink(link) != relative_target:
                    link.unlink()
                    link.symlink_to(relative_target)
            elif not link.exists():
                link.symlink_to(relative_target)
            else:
                raise ValueError(f"Cannot replace existing non-symlink: {link}")
            links[field] = str(link.relative_to(self.output))
        row = dict(task=task, scene=scene, status=status, language=result["language"],
                   score=result.get("criteria", {}).get("score"),
                   max_score=result.get("criteria", {}).get("max_score"),
                   sim_seconds=result["sim_seconds"], episode=str(episode.relative_to(self.run)),
                   gpu=gpu, reused=reused, result_sha256=hashlib.sha256(raw).hexdigest(),
                   verified_at=now(), files=verified, **links)
        write_json(folder / f"{scene}.json", row)
        return row

    def worker(self, worker_id):
        gpu = self.args.gpus[worker_id % len(self.args.gpus)]
        while True:
            try:
                result_file = self.pending.get_nowait()
            except queue.Empty:
                return
            key = str(result_file.parent.relative_to(self.run))
            with self.lock:
                self.active[worker_id] = dict(episode=key, gpu=gpu, started_at=now())
            try:
                row = self.render(result_file, gpu)
                with self.lock:
                    self.rows.append(row)
            except Exception as error:
                with self.lock:
                    self.errors.append(dict(episode=key, gpu=gpu, error=repr(error), time=now()))
                print(f"ERROR {key}: {error}", flush=True)
            finally:
                with self.lock:
                    self.active.pop(worker_id, None)
                self.pending.task_done()

    def snapshot(self, finished=False, include_catalogue=False):
        with self.lock:
            rows, errors, active = list(self.rows), list(self.errors), dict(self.active)
        elapsed = time.monotonic() - self.start_time
        done = len(rows) + len(errors)
        progress = dict(started_at=self.started, updated_at=now(), finished=finished,
                        batch_complete=len(rows) == self.total, planned=self.total, completed=len(rows),
                        reused=sum(r["reused"] for r in rows), errors=len(errors), active=active,
                        pending=self.pending.qsize(), elapsed_seconds=elapsed,
                        estimated_remaining_seconds=(self.total-done)*elapsed/done if done else None,
                        verified_files=sum(len(r["files"]) for r in rows),
                        total_video_bytes=sum(f["bytes"] for r in rows for f in r["files"]),
                        outcomes=dict(Counter(r["status"] for r in rows)),
                        per_gpu=dict(Counter(r["gpu"] for r in rows)))
        write_json(self.output / "progress.json", progress)
        write_json(self.output / "errors.json", errors)
        if include_catalogue or finished:
            catalogue(self.output, rows, progress)
        print(f"{now()} ready={len(rows)}/{self.total}, errors={len(errors)}, "
              f"active={len(active)}, elapsed={elapsed/60:.1f} min", flush=True)
        return progress

    def run_all(self):
        workers = len(self.args.gpus) * self.args.workers_per_gpu
        write_json(self.output / "process.json", dict(pid=os.getpid(), started_at=self.started))
        self.snapshot(include_catalogue=True)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="video") as pool:
            futures = [pool.submit(self.worker, i) for i in range(workers)]
            ticks = 0
            pending = set(futures)
            while pending:
                _, pending = wait(pending, timeout=15)
                ticks += 1
                self.snapshot(include_catalogue=ticks % 4 == 0)
            for future in futures:
                future.result()
        final = self.snapshot(finished=True)
        return 0 if final["batch_complete"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--workers-per-gpu", type=int, default=1 if gs_bindings.enabled() else 4)
    parser.add_argument("--episode-timeout", type=float, default=2400 if gs_bindings.enabled() else 600)
    args = parser.parse_args()
    if args.workers_per_gpu < 1 or args.episode_timeout <= 0 or min(args.gpus) < 0:
        parser.error("GPU IDs must be nonnegative, workers and timeout must be positive")
    return Batch(args).run_all()


if __name__ == "__main__":
    raise SystemExit(main())
