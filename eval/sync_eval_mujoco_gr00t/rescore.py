"""Score saved integration states with the current criteria, without policy runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from eval.sync_eval_mujoco.task_ids import resolve_task, task_sort_key

import mujoco
import numpy as np

from .paths import PACKAGE, ROOT
from .relaxed_goals import CRITERIA_VERSION
from .render_all import catalogue, write_json
from .scoring import checker_for, progress_summary
from .task_goals import LONG_HORIZON_REVISION, PLACEMENT_REVISION


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rescore_episode(source, result_file, position_tolerance=None):
    original = json.loads(result_file.read_text())
    assert original['valid_trial'] and original['status'] in {'success', 'fail'}
    directory = (source / original['attempt_directory']).resolve()
    assert directory.is_relative_to(source)
    model_file, trajectory_file = directory/'model.mjb', directory/'trajectory.npz'
    model = mujoco.MjModel.from_binary_path(str(model_file))
    data = mujoco.MjData(model)
    tolerances = {} if position_tolerance is None else {"position_tolerance": position_tolerance}
    checker = checker_for(original['task'])(model, hold_seconds=0., **tolerances)
    persistent = bool(getattr(checker, "persistent_success", False))
    with np.load(trajectory_file, allow_pickle=False) as trajectory:
        assert str(trajectory['mujoco_version']) == mujoco.__version__
        spec = int(trajectory['state_spec'])
        states, times = trajectory['integration_state'], trajectory['eval_time']
        control_dt = float(trajectory['control_dt'])
    status, reason, checked = 'fail', 'timeout', 0
    criteria = None
    # Use the original trial's deadline, including the final control tick.
    deadline = original.get('timeout_seconds') if persistent else None
    eligible = times >= -1e-8
    if deadline is not None:
        eligible &= times <= deadline + 1e-7
    for index in np.flatnonzero(eligible):
        elapsed = round(float(times[index]) / control_dt) * control_dt
        mujoco.mj_setState(model, data, states[index], spec)
        mujoco.mj_forward(model, data)
        criteria = checker.evaluate(data, elapsed)
        checked += 1
        if elapsed <= 0:
            continue  # Same observation boundary as the live loop; no policy tick yet.
        if criteria.get('failure'):
            reason = criteria['reason']
            break
        elif criteria['success'] and not persistent:
            status, reason = 'success', criteria['reason']
            break
    assert criteria is not None
    # Old checkers could abort on the first lift. Missing policy actions
    # cannot be reconstructed by rescoring the last available frame.
    incomplete = persistent and (elapsed + 1e-7 < deadline if deadline is not None
                                 else original.get('reason') == 'left_target_after_success')
    if incomplete:
        status, reason = 'incomplete', 'missing_placement_deadline'
    elif persistent and not criteria.get('failure') and criteria['success']:
        status, reason = 'success', criteria['reason']
    return dict(task=original['task'], scene=original['scene_id'], language=original['language'],
                original_status=original['status'], status=status, valid_trial=not incomplete, reason=reason,
                score=None if incomplete else criteria['normalized_score'],
                initial_goal_satisfied=criteria['initial_goal_satisfied'],
                sim_seconds=elapsed, original_sim_seconds=original['sim_seconds'], criteria={} if incomplete else criteria,
                source_result=str(result_file), source_result_sha256=digest(result_file),
                source_model_sha256=digest(model_file), source_trajectory_sha256=digest(trajectory_file),
                source_episode=str(directory), checked_states=checked)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    source = args.run.resolve()
    signature = json.loads((source/'signature.json').read_text())
    available = {t['task'] for t in signature['tasks']}
    try:
        selected = {resolve_task(t, available) for t in args.tasks} if args.tasks else available
    except ValueError as error:
        parser.error(str(error))
    files = [source/t['task']/Path(scene).parent.name/'result.json'
             for t in signature['tasks'] if t['task'] in selected for scene in t['scenes']]
    output = args.output or source/f'rescoring_{CRITERIA_VERSION}_{datetime.now():%Y%m%d_%H%M%S}'
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = set(map(Path, signature['source_sha256']))
    sources.add(ROOT / "eval/sync_eval_mujoco/progress.py")
    sources |= {PACKAGE/name for name in ('rescore.py', 'relaxed_goals.py', 'task_goals.py',
                                          'scoring.py', 'render_all.py', 'asset_regions.py')}
    source_hashes = {str(p): digest(p) for p in sorted(sources)}
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(rescore_episode, source, path, signature.get("position_tolerance")) for path in files]
        for future in as_completed(pending):
            row = future.result()
            rows.append(row)
            folder = output/row['task']/row['scene']
            folder.mkdir(parents=True)
            write_json(folder/'result.json', row)
            print(f"{len(rows)}/{len(files)} {row['task']}/{row['scene']} "
                  f"{row['original_status']} -> {row['status']} score={row['criteria'].get('score')}", flush=True)
            write_json(output/'progress.json', dict(completed=len(rows), planned=len(files),
                                                    finished=False, criteria_version=CRITERIA_VERSION))
    rows.sort(key=lambda r: (task_sort_key(r['task']), r['scene']))
    for path, expected in source_hashes.items():
        assert digest(path) == expected, f'Scoring source changed during replay: {path}'
    summaries = []
    for task in sorted(selected, key=task_sort_key):
        task_rows = [r for r in rows if r['task'] == task]
        records = [r for r in task_rows if r['valid_trial']]
        successes = sum(r['status'] == 'success' for r in records)
        progress = progress_summary(records)
        progress["mean_step_count"] = progress["mean_score"]
        progress["mean_score"] = progress["mean_completion"]
        summaries.append(dict(task=task, trials=len(records), successes=successes,
                              failures=len(records)-successes, incomplete=len(task_rows)-len(records),
                              success_rate=successes/len(records) if records else None,
                              original_successes=sum(r['original_status'] == 'success' for r in records),
                              **progress))
    report = dict(method='offline rescoring of saved integration states; no policy inference or physics stepping',
                  new_policy_trials=False, criteria_version=CRITERIA_VERSION, long_horizon_scoring=LONG_HORIZON_REVISION,
                  placement_scoring=PLACEMENT_REVISION, source_run=str(source), checkpoint=signature['checkpoint'],
                  checked_at=datetime.now().astimezone().isoformat(), mujoco_version=mujoco.__version__,
                  source_sha256=source_hashes, source_signature_sha256=digest(source/'signature.json'),
                  hold_seconds=0., position_tolerance=signature.get("position_tolerance"),
                  previous_successes_lost=[f"{r['task']}/{r['scene']}" for r in rows
                                          if r['original_status']=='success' and r['status']=='fail'],
                  task_summaries=summaries, episodes=rows)
    write_json(output/'rescoring.json', report)
    with (output/'task_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (output/'episode_scores.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['任务', '场景', '原结果', '新结果', '步骤得分', '满分', '判定时刻秒', '原轨迹时长秒'])
        for row in rows:
            writer.writerow([row['task'], row['scene'], row['original_status'], row['status'],
                             row['criteria'].get('score'), row['criteria'].get('max_score'),
                             row['sim_seconds'], row['original_sim_seconds']])
    videos = output/'videos'
    videos.mkdir()
    video_rows = []
    for row in rows:
        if not row['valid_trial']:
            continue
        directory = Path(row['source_episode'])
        links = {field: os.path.relpath(directory/name, videos) for field, name in
                 [('mp4', 'side_by_side.mp4'), ('webm', 'side_by_side.webm'),
                  ('first_person', 'first_person.mp4'), ('third_person', 'third_person.mp4')]
                 if (directory/name).is_file()}
        if len(links) != 4:
            continue
        video_rows.append(dict(task=row['task'], scene=row['scene'], status=row['status'],
                               language=row['language'], score=row['criteria'].get('score'),
                               max_score=row['criteria'].get('max_score'),
                               sim_seconds=row['original_sim_seconds'], rescored_seconds=row['sim_seconds'], **links))
    catalogue(videos, video_rows, dict(planned=len(rows)))
    page = (videos/'index.html').read_text()
    page = page.replace('<h1>GR00T + SONIC 1.1 评测视频</h1>',
                        '<h1>已保存轨迹的重评分</h1><p>结果使用新判定，视频复用原轨迹，'
                        '表中时长为原视频时长。未重新运行策略，重评分判定时刻见 episode_scores.csv。</p>')
    (videos/'index.html').write_text(page)
    write_json(output/'progress.json', dict(completed=len(rows), planned=len(files), finished=True,
                                            video_episodes=len(video_rows), criteria_version=CRITERIA_VERSION))
    print(json.dumps(dict(output=str(output), tasks=summaries,
                          previous_successes_lost=report['previous_successes_lost']), ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
