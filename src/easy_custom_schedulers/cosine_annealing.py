import math

from .base import SdScriptsStepCountScheduler


# optimizer, gamma, cycle_multiplier, num_steps/total_steps, and min_lr are constant so they should be
# passed in no matter what; the rest are either used if last_epoch = -1 and are not already in the param
# groups or not used if otherwise.
# The step count comes from the number of optimizer.step() calls (see base.py), so the training loop
# never needs to call scheduler.step().
class CosineAnnealingWarmRestarts(SdScriptsStepCountScheduler):
    def _compute_lr(self, group) -> float:
        lr = self._warmup_or_min_lr(group)
        if lr is not None:
            return lr
        lr_range = group["current_max_lr"] - group["min_lr"]
        return (
            lr_range * (1 + math.cos(math.pi * self._progress(group))) / 2.0
            + group["min_lr"]
        )
