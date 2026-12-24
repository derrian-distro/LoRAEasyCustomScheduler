# LoRAEasyCustomScheduler

Easy-to-use annealing warm restart learning rate schedulers for PyTorch, including cosine and REX variants.

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/derrian-distro/LoRAEasyCustomScheduler.git
```

Or with uv:

```bash
uv add git+https://github.com/derrian-distro/LoRAEasyCustomScheduler.git
```

Or clone and install locally:

```bash
git clone https://github.com/derrian-distro/LoRAEasyCustomScheduler.git
cd LoRAEasyCustomScheduler
pip install .
```

## Using the LoRA_Easy_Training_Scripts UI

In the accompanying UI, open the Optimizer & Scheduler section, enable
**User-defined Learning Rate Scheduler** (the checkbox that activates
`UserDefinedLearningRateSchedulerInput`), and type one of the following into that field:

| Scheduler | Value for `lr_scheduler_type` |
|---|---|
| CosineAnnealingWarmRestarts | `easy_custom_schedulers.CosineAnnealingWarmRestarts` |
| RexAnnealingWarmRestarts | `easy_custom_schedulers.RexAnnealingWarmRestarts` |

Then add the scheduler settings as **Scheduler Arguments** (`--lr_scheduler_args`), which the
UI exposes as an argument/key-value list and passes through to the scheduler constructor:

```
gamma=0.5
cycle_multiplier=2
first_cycle_max_steps=1000
min_lr=1e-6
warmup_steps=100
num_steps=10000
```

(`num_steps` may be omitted entirely: it is auto-detected from `args.max_train_steps` when
running under sd-scripts — see the sd-scripts section below. `first_cycle_max_steps` may also be
omitted, in which case it defaults to the full `num_steps`: a single annealing cycle spanning
the entire run with no restarts. Replace the `first_cycle_max_steps=1000` line with
`num_repeats=2` to have the cycle length computed for you from the resolved total — this works
with both a manual `num_steps` and sd-scripts auto-detection, so
`num_repeats=2` alone (plus `gamma`, etc.) is a complete configuration.)

The full dotted paths are:

- `easy_custom_schedulers.CosineAnnealingWarmRestarts`
- `easy_custom_schedulers.RexAnnealingWarmRestarts`

These resolve the same way sd-scripts resolves `--lr_scheduler_type` (`get_scheduler_fix`
splits on the last `.` and does `importlib.import_module` on the rest), so the values above
are exactly what goes into the `lr_scheduler_type` field — or, when writing a config file by
hand, into the `lr_scheduler_type` key of the toml config the UI generates. The package must
be installed in the environment that runs the training backend (e.g.
`pip install .` into the sd-scripts venv, or added to `PYTHONPATH`).

Note: the UI's **Learning Rate Scheduler dropdown** (cosine, linear, etc.) stays disabled
while user-defined mode is checked, and `--lr_warmup_steps` / `--lr_scheduler_num_cycles` /
`--lr_scheduler_power` are ignored in this mode — warmup is configured with the
`warmup_steps` scheduler argument instead.

## Schedulers

### CosineAnnealingWarmRestarts

Cosine annealing scheduler with warm restarts and exponential decay of peak learning rate across cycles.

```python
import torch
import torch.optim as optim
from easy_custom_schedulers import CosineAnnealingWarmRestarts

model = ...  # your model
optimizer = optim.Adam(model.parameters(), lr=1e-3)

scheduler = CosineAnnealingWarmRestarts(
    optimizer=optimizer,
    gamma=0.5,                  # peak LR decay factor per cycle
    cycle_multiplier=2,         # each cycle grows 2x longer
    first_cycle_max_steps=1000, # steps in the first cycle (default: num_steps, i.e. no restarts)
    # num_repeats=4,            # alternative: auto-size first_cycle_max_steps from num_steps
    min_lr=1e-6,
    warmup_steps=100,
    num_steps=10_000,           # total number of training steps (or use total_steps= alias)
)

for step in range(10_000):
    loss = train_step()
    loss.backward()
    optimizer.step()        # the scheduler advances on every optimizer.step() call
    optimizer.zero_grad()
    # scheduler.step()  # optional no-op; never required (sd-scripts style step counting)
```

### sd-scripts style step counting

These schedulers are designed to work with [sd-scripts](https://github.com/kohya-ss/sd-scripts),
where the training loop calls `optimizer.step()` (via accelerate) but never calls
`scheduler.step()`. The scheduler wraps `optimizer.step()` internally and:

- advances its step counter from the number of `optimizer.step()` calls,
- writes the new LR into `param_groups[*]["lr"]` immediately before each weight update,
- stores the step count inside the optimizer state dict, so saving/loading the optimizer
  saves/loads the schedule position as well.

`num_steps` (aliased as `total_steps`) is normally required: it is validated against the
optimizer state on resume, and the LR is clamped to `min_lr` once that many steps have been
taken. When neither is passed, the scheduler attempts to auto-detect the total from the
enclosing sd-scripts run (`args.max_train_steps` on the call stack) and raises a clear error
if no sd-scripts run is detected — so the only reason to omit it outside sd-scripts is to
let the detection do the work.

If `first_cycle_max_steps` is not given, it defaults to `num_steps` — a single cosine (or REX)
annealing cycle spanning the whole run, which is the usual "just decay over training" setup.
Warm restarts only happen when you explicitly pass a smaller `first_cycle_max_steps` (optionally
with `cycle_multiplier` to grow later cycles and `gamma` to decay their peak LR). Note the
`warmup_steps < first_cycle_max_steps` check still applies, so a warmup longer than the run
length will raise.

Instead of a raw `first_cycle_max_steps`, you can pass **`num_repeats`**: the number of cycles
you want the schedule to span, and the first cycle length is computed from the resolved total
so that `num_repeats` cycles cover `num_steps`:

- `num_steps=10000, num_repeats=4, cycle_multiplier=1` → cycles of `ceil(10000 / 4) = 2500` steps
- with `cycle_multiplier=1.5`, the first cycle is sized via the geometric series so that the
  growing cycles together span `num_steps` (last cycle may run past the end; it is clamped to
  `min_lr` at `num_steps` as usual)

`num_repeats` is computed on the resolved `num_steps` *after* sd-scripts auto-detection, so it
works identically whether the total was passed manually or picked up from
`args.max_train_steps`. `num_repeats=1` is equivalent to omitting it. Passing both
`first_cycle_max_steps` and `num_repeats` raises `ValueError` (they are mutually exclusive).

### Getting the total step count from sd-scripts at runtime

In sd-scripts, `args.max_train_steps` is already final when the scheduler is constructed:
the `--max_train_epochs` override is applied beforehand, and resume restores it from the
state dict. Two supported ways to use it:

1. Pass it explicitly in `--lr_scheduler_args`:

   ```bash
   --lr_scheduler library/my_scheduler --lr_scheduler_args num_steps=10000 ...
   ```

2. Auto-discover it from the enclosing sd-scripts run (no config change needed). In your
   custom `--lr_scheduler` class, replace the explicit `num_steps`/`total_steps` with
   `resolve_num_steps_from_sd_scripts`:

   ```python
   from easy_custom_schedulers import resolve_num_steps_from_sd_scripts

   class MyScheduler(SdScriptsStepCountScheduler):
       def __init__(self, optimizer, gamma, num_steps=None, total_steps=None, **kwargs):
           num_steps = resolve_num_steps_from_sd_scripts(num_steps, total_steps)
           super().__init__(optimizer, gamma, num_steps=num_steps, **kwargs)
   ```

   `get_total_steps_from_sd_scripts()` walks the call stack for the training script's
   `args.max_train_steps` and returns `None` if no sd-scripts run is detected, which lets
   the same scheduler also work outside sd-scripts when `num_steps` is passed explicitly.

### RexAnnealingWarmRestarts

REX (rational/exponential) annealing scheduler with warm restarts.

```python
from easy_custom_schedulers import RexAnnealingWarmRestarts

scheduler = RexAnnealingWarmRestarts(
    optimizer=optimizer,
    gamma=0.5,
    cycle_multiplier=2,
    first_cycle_max_steps=1000,  # default: num_steps (no restarts)
    min_lr=1e-6,
    warmup_steps=100,
    num_steps=10_000,
    d=0.9,  # decay shape parameter (stored in the param groups, restored on resume)
)
```

## Resuming Training

All scheduler state is stored in the optimizer (schedule position in `param_groups`, step count in the optimizer state dict), so resuming works by restoring the optimizer state and constructing the scheduler again with the same `num_steps`:

```python
checkpoint = torch.load("checkpoint.pt")
optimizer.load_state_dict(checkpoint["optimizer"])
scheduler = CosineAnnealingWarmRestarts(optimizer, gamma=0.5, ...)  # state restored from param_groups
```