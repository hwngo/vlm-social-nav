# Imported VLM dataset and walking RL run

Imported on 2026-12-19 from the three unpacked Downloads directories. The
active ROS packages retain their existing code, including the Kalman changes.
The downloaded source is preserved as a reference snapshot; it has not been
merged over the active packages.

## Local layout

Paths below are relative to the workspace root:

| Content | Path |
| --- | --- |
| VLM dataset | `artifacts/datasets/vlm_rl_dataset/` |
| Additional simulation VLM dataset | `artifacts/datasets/vlm_social_sim/` |
| Walking RL model, configuration and logs | `artifacts/rl/vlm_rl_walking/` |
| Complete downloaded source snapshot | `artifacts/sources/vlm_rl-main/` |
| VLM adapter configuration and tokenizer | `artifacts/sources/vlm_rl-main/Saved_Model_1/` |
| YOLO detection checkpoint | `artifacts/sources/vlm_rl-main/yolov8n.pt` |
| Import counts, tree hashes and source differences | `artifacts/import_manifest.json` |

`artifacts/` is ignored by Git. `artifacts/COLCON_IGNORE` prevents colcon from
discovering duplicate ROS packages inside the source snapshot. All regular
files were checked against their sources with SHA-256 after copying. Symbolic
links were preserved without following them.

The reference snapshot includes a pre-existing broken link:
`recordings/image_test_dataset/images -> /home/hung/image_test`. This is not
part of the imported VLM training dataset. Its missing target was not copied
or reconstructed.

## Dataset verification

- 2,329 JPEG images across `1waiting`, `1walking`, `2talking`, `2waiting`.
- `train.json`: 452 sequence examples; 1,608 unique referenced images.
- `val.json`: 89 sequence examples; 356 unique referenced images.
- Every referenced image exists. No exact image path is shared across the two
  splits; this check does not establish independence of source videos.
- Sequence paths are relative to the dataset directory; retain the directory
  structure when loading the JSON files.
- Assistant labels use a JSON list of `[color, state]` pairs, including
  `walking`. Counts are per person label, not per example: training has
  waiting/talking/walking = 298/270/119; validation has 58/58/19.

## Additional simulation dataset

Added from `Downloads/vlm_social_sim` on 2026-12-19, with 1,475 files
(279,447,635 bytes). All copied files passed SHA-256 comparison.

| Subdirectory | Examples | PNG frames | Assistant label format |
| --- | --- | --- | --- |
| `image/` | 268 | 1,072 | JSON objects containing `color` and `state` |
| `data_waiting2/` | 100 | 400 | One word: `left` or `right` |

Each example references four images relative to its own subdirectory. All
1,472 referenced images exist. `image/dataset.json` contains 111 walking,
104 waiting and 106 talking person labels. `data_waiting2/dataset.json`
contains 50 left and 50 right examples for passing behind a person facing an
object. These are two different prediction tasks; keep them separate from
the earlier `[color, state]` training split. No train/validation split was
provided for this additional dataset, and no format conversion was applied.
The import manifest records its counts and tree hash. This is training data,
not VLM weights or an RL checkpoint.

## RL checkpoint and compatibility

Keep `final_model.zip` beside its original `env_config.yaml` in
`artifacts/rl/vlm_rl_walking/`. The run also contains 20 intermediate
checkpoints, `monitor.csv` and TensorBoard events.

The final model metadata records Recurrent PPO, 151,552 timesteps and
Stable-Baselines3 2.9.0. Its feature extractor reference is
`social_rl.policy.SocialGridExtractor`. The archived policy, observation and
constraint-field Python files match the active versions at import time.
This is a static compatibility check, not a successful model load.

The saved environment uses `none`/`walking` scenarios and Gazebo ground-truth
people. Its observation uses a 32-by-32 grid, one present-time social slice
(`prediction_times: [0.0]`), and a 0.2-second control period. A model trained
with these inputs still needs evaluation using real camera tracks and VLM
labels. Do not change observation dimensions to match a different profile.

To select this run in the existing `social_rl/launch/rl_agent.launch.py`, use
the following launch argument value after sourcing the correct ROS workspace:

```bash
# Run from the workspace root; these assignments do not start a robot node.
walking_model="$PWD/artifacts/rl/vlm_rl_walking/final_model.zip"
walking_env="$PWD/artifacts/rl/vlm_rl_walking/env_config.yaml"
```

Pass `model_path:="$walking_model"` to that launch. Leaving `env_config` empty
selects the adjacent original configuration, or pass
`env_config:="$walking_env"` explicitly. No launch defaults or robot commands
were changed or executed during import.

## VLM model availability

`Saved_Model_1` contains a LoRA adapter configuration for
`unsloth/Qwen2-VL-2B-Instruct-bnb-4bit`, rank 16, plus tokenizer/processor files.
It does **not** contain `adapter_model.safetensors` or `adapter_model.bin`.
It also does not contain complete base-model weights. This directory alone
cannot run the fine-tuned VLM.

The active VLM node already exposes `vlm_adapter_path` and `vlm_base_model`.
Point these at complete local model directories only after obtaining the
missing weights. Importing the dataset does not train or enable the VLM.

## Remaining runtime checks

At import time the host Python environment had PyTorch, but did not expose
`stable_baselines3`, `sb3_contrib`, `transformers` or `peft`. Dependencies and
versions were not changed. Check the intended runtime environment separately.
The downloaded source differs from active code in 17 compared files; the
manifest lists them. In particular, VLM, camera configuration, RL deployment
and training differences need review before adopting individual changes.

No model deserialization, training, camera/ROS runtime, simulation or robot
motion test was performed as part of this data import.
