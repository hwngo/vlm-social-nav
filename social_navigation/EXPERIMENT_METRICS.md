# Real-robot experiment recorder

Run one recorder and one navigation pipeline at a time. The recorder reads data;
ending measurement or pressing Ctrl+C does not stop or cancel robot motion.

## Run

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select social_navigation
source install/setup.bash
```

Start the robot, camera, perception and selected VLM/navigation pipeline. Then
run ONE recorder before sending the RViz goal:

```bash
ros2 run social_navigation experiment_metrics.py --pipeline rl --scenario walking
ros2 run social_navigation experiment_metrics.py --pipeline dwb --scenario walking
```

Change `--scenario` to `waiting` or `talking` as appropriate. Labels accept
letters, digits, underscores and hyphens. Files go to a unique UTC session
folder in `~/social_experiments` (`--output-dir` overrides this root).
Wait for `READY` and check `rosbag.log` says `Recording...` before sending goals.

## Basic trial workflow

1. Send an RViz goal: measurement starts automatically.
2. Controller reports arrival: save `outcome=reached`, `interrupted=False`,
   `success=True`. Sending another goal starts the next trial.
3. Measurement interrupted by outside circumstances: press Ctrl+C while the
   trial is active. Save its partial data with `outcome=recorder_stopped`,
   `interrupted=True`. Restart the recorder for a new session.
4. Ctrl+C after arrival leaves the already completed result intact.

There are no manual event commands or collision/intervention flags. Success
means the controller reported arrival; it does not certify collision-free or
socially appropriate behavior. Observe those separately if required.

A new goal before the previous trial ends saves the old trial as
`outcome=superseded`, `interrupted=True`. Timeouts and DWB terminal failures
remain evaluated failures (`interrupted=False`, `success=False`).

For postprocessing, keep all raw rows and filter using `interrupted=False`.
`totals.json` separates total, interrupted and evaluated trials; its success
rate is successes / evaluated trials. If there are no evaluated trials, the
rate is null. The recorder cannot infer why you interrupted a run. Only exclude
runs interrupted for measurement/external problems, not algorithm failures.
Missing human-distance data must be assessed separately using coverage/sample
counts; `interrupted=False` does not guarantee all sensors worked correctly.

Ctrl+C finalizes rosbag. SIGKILL, power loss or a fatal process crash cannot
reliably save an interrupted row. Check files/bag integrity for such sessions.

## Completion and timing

Arrival uses existing completion logs on `/rosout`:

- RL: `social_rl_agent: goal reached`.
- DWB: `vlm_dwa_replanner: Nav2 task completed.`.

Keep these controller node names/logs unchanged. DWB terminal errors save
`controller_failure`. Missing completion is caught by `--timeout 120` (seconds,
finite, > 0). Duration runs from goal receipt to completion-log receipt using
a monotonic clock. Arrival tolerances remain those of each controller; use
comparable tolerances in the experiment protocol.

For repeated RL trials, ensure the agent accepts the goal: its existing logic
does not restart a completed task for identical goal coordinates. Restart the
agent or use its normal new-goal procedure before another trial.

## Human distance

Distance is planar person-center to robot base-frame origin, in metres, not
body-surface clearance. Both pipelines use `/people/tracks` and
`/people_observations`. Only IDs present in both at the same camera timestamp
count. TF is evaluated at that timestamp. Coasted tracks, predictions and
last-known positions after camera loss are not measured.

`--max-age 0.5` (seconds, finite, > 0) rejects old frames and limits coverage
hold. TF is retried until the frame expires. Missing/invalid observations do
not count as safe distance. With no valid sample, minimum distance is blank
and the terminal reports `N/A`.

Coverage is time-weighted: a valid matched frame counts until the next frame
or freshness limit, whichever comes first. Empty detections end coverage;
a stopped stream cannot extend it indefinitely. Report the observed minimum
with its coverage; it is not a full-route minimum when the person is unseen.

Optional name overrides: `--base-frame base_footprint`,
`--people-topic /people/tracks`, `--observations-topic /people_observations`,
and `--goal-topic ...`.

## Files and display

- `summary.csv`: one row per trial, `outcome`, `interrupted`, success, elapsed
  time, successful time-to-goal, minimum observed distance and coverage.
- `totals.json`: total/interrupted/evaluated trials, successes and success rate.
- `samples.csv`: camera timestamps, frame ages, detection/match counts,
  nearest person ID, observed distance and validity status.
- `events.csv`: automatic trial starts/ends and recorder errors.
- `metadata.json`: arguments and measurement definitions.
- `rosbag/`, `rosbag.log`: recorded goals, TF, map/plan, people, observations,
  odometry, scan, velocity topics, VLM output, RL field, rosout and results.

Terminal shows trial start/end, elapsed time, distance, coverage, interruption
flag and success count over evaluated trials. Results are also published as
JSON strings on `/experiment_metrics/result`.

Rosbag is enabled by default and requires `ros2 bag` with sqlite3. `--no-bag`
selects CSV only. `--record-rgb` adds `/camera/color/image_raw` (overridable with
`--rgb-topic`); it increases disk usage. Bag failures are reported while CSV
recording continues.

Record a whole-scene video externally and label it by session/trial ID.
After the session, fill `no_between_violation_manual` in `summary.csv` with
`true`, `false` or `unknown`, using predefined waiting/talking criteria.
It starts as `unknown` and does not affect automatic success statistics.
