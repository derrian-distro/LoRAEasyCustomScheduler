"""Shared machinery for the sd-scripts style step-count schedulers.

Instead of keeping track of its own step count (via a patched counter or explicit
``scheduler.step()`` calls that sd-scripts does not make), the scheduler counts
``optimizer.step()`` calls itself:

- If neither ``num_steps`` nor ``total_steps`` is passed, the total is auto-detected from the
  enclosing sd-scripts run (``args.max_train_steps`` on the call stack).

- The scheduler wraps ``optimizer.step`` (the wrapper restores itself when this scheduler is
  garbage collected) and advances its step counter before every weight update.
- The LR is computed and written into ``group["lr"]`` immediately before every weight update,
  so the training loop never needs to call ``scheduler.step()``. Calling it is a harmless no-op.
- The step count lives in ``optimizer.state[STATE_KEY]``, i.e. inside the optimizer state dict,
  so it is saved/restored together with the optimizer itself.

Note: ``torch.optim.lr_scheduler.LRScheduler.__init__`` calls ``initialise()`` (and thus
``get_lr()``) once during construction, so the LR is also computed once at construction time;
that value is overwritten before the first actual ``optimizer.step()``.
"""

import math
import weakref
from functools import wraps

from torch.optim.lr_scheduler import LRScheduler
from torch.optim.optimizer import Optimizer

# key in optimizer.state holding the scheduler's step counter dict
STATE_KEY = "_easy_custom_scheduler_step"
# key inside that dict holding the counter value
COUNTER_KEY = "step"
# marker used to avoid re-wrapping optimizer.step for this scheduler instance
WRAPPER_ATTR = "_easy_custom_sched_wrapper"


def resolve_first_cycle_max_steps(
    first_cycle_max_steps: int | None,
    num_repeats: int | None,
    num_steps: int,
    cycle_multiplier: float,
) -> int:
    """Resolve the first cycle length from explicit input, a repeat count, or num_steps.

    Priority:

    1. ``first_cycle_max_steps`` given explicitly: used as-is.
    2. ``num_repeats`` given: the first cycle is sized so that ``num_repeats`` cycles
       (with the given ``cycle_multiplier`` growth) cover at least ``num_steps`` steps.
       With ``cycle_multiplier == 1`` this is ``ceil(num_steps / num_repeats)``; with
       ``cycle_multiplier > 1`` it is the geometric-series solution
       ``ceil(num_steps * (m - 1) / (m**n - 1))``.
    3. Neither: a single cycle spanning the whole run (``num_steps``).

    The computation runs on the resolved ``num_steps``, so it works the same whether the total
    was passed manually or auto-detected from the enclosing sd-scripts run.
    """
    print("num steps within scheduler:", num_steps)
    if first_cycle_max_steps is not None and num_repeats is not None:
        raise ValueError(
            "first_cycle_max_steps and num_repeats are mutually exclusive: pass one or the other"
        )
    if num_repeats is not None:
        num_repeats = int(num_repeats)
        if num_repeats < 1:
            raise ValueError(
                f"num_repeats must be a positive integer, got {num_repeats}"
            )
        if num_repeats == 1:
            return num_steps
        if cycle_multiplier == 1:
            return math.ceil(num_steps / num_repeats)
        if cycle_multiplier <= 1:
            raise ValueError(
                f"num_repeats with cycle_multiplier < 1 is not supported "
                f"(cycles would shrink); got cycle_multiplier={cycle_multiplier}"
            )
        # total length of n cycles with growth m starting at f:
        # f * (m + m^2 + ... + m^n) = f * m * (m^n - 1) / (m - 1) >= num_steps
        first = math.ceil(
            num_steps * (cycle_multiplier - 1) / (cycle_multiplier**num_repeats - 1)
        )
        return max(first, 1)
    if first_cycle_max_steps is None:
        return num_steps
    return int(first_cycle_max_steps)


def resolve_warmup_steps(
    warmup_steps: int,
    warmup_ratio: float | None,
    first_cycle_max_steps: int,
) -> int:
    """Resolve the warmup length from an explicit step count or a ratio.

    If ``warmup_ratio`` is given it overrides ``warmup_steps``: the warmup is
    ``floor(warmup_ratio * first_cycle_max_steps)``, so it is always strictly
    smaller than the first cycle for ``0 <= warmup_ratio < 1`` (flooring, rather
    than rounding, preserves that invariant). Otherwise ``warmup_steps`` is
    used as-is.

    The ratio is compared against the *resolved* ``first_cycle_max_steps``, so
    it works the same whether the cycle length came from an explicit value, a
    ``num_repeats`` computation, or a default spanning ``num_steps``.
    """
    if warmup_ratio is None:
        return warmup_steps
    ratio = float(warmup_ratio)
    if not 0 <= ratio < 1:
        raise ValueError(
            f"warmup_ratio must be in [0, 1), got {warmup_ratio} "
            f"(warmup_steps would be >= first_cycle_max_steps={first_cycle_max_steps})"
        )
    return math.floor(ratio * first_cycle_max_steps)


def resolve_num_steps(num_steps, total_steps, allow_sd_scripts_detection=True) -> int:
    """Resolve the total number of training steps.

    Supports passing either ``num_steps`` or ``total_steps`` (aliases). If both are given they
    must be consistent.

    If neither is given, attempts to auto-detect the total from the enclosing sd-scripts run
    (``args.max_train_steps`` found on the call stack; see ``sd_scripts.py``). If no sd-scripts
    run is detected and ``allow_sd_scripts_detection`` is set, raises ValueError.
    """
    if num_steps is None and total_steps is None:
        if allow_sd_scripts_detection:
            # _skip_frames=3: this function, get_total_steps_from_sd_scripts' frame, and its
            # caller (resolve_num_steps_from_sd_scripts when called through there, so the
            # detection starts at the user/sd-scripts frame either way). This frame's locals are
            # skipped as well, which matters because the base __init__ calls resolve_num_steps
            # with a local named num_steps.
            from .sd_scripts import get_total_steps_from_sd_scripts

            detected = get_total_steps_from_sd_scripts(_skip_frames=3)
            if detected is not None:
                return detected
        raise ValueError(
            "one of num_steps or total_steps must be specified, and no enclosing "
            "sd-scripts run with a resolved args.max_train_steps was found on the call stack"
        )
    if num_steps is None:
        num_steps = total_steps
    elif total_steps is not None and int(total_steps) != int(num_steps):
        raise ValueError(
            f"num_steps ({num_steps}) and total_steps ({total_steps}) must be the same value"
        )
    num_steps = int(num_steps)
    if num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps}")
    return num_steps


class SdScriptsStepCountScheduler(LRScheduler):
    """Base class for schedulers that use the sd-scripts (optimizer-step) step count.

    Subclasses must implement ``_compute_lr(group) -> float`` and may override
    ``_setup_extra_group`` / ``_validate_extra_group`` for extra per-group state.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        gamma: float,
        cycle_multiplier: float = 1,
        first_cycle_max_steps: int | None = None,
        num_repeats: int | None = None,
        min_lr: float = 1e-6,
        warmup_steps: int = 0,
        warmup_ratio: float | None = None,
        num_steps: int | None = None,
        total_steps: int | None = None,
        last_epoch: int = -1,
    ) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError(f"{type(optimizer).__name__} is not an Optimizer")
        self.optimizer = optimizer
        self.cycle_multiplier = cycle_multiplier
        self.gamma = gamma  # debating calling this decay_rate or something
        self.num_steps = resolve_num_steps(num_steps, total_steps)
        # default: a single cycle spanning the whole run (no restarts unless explicitly requested
        # by passing a smaller first_cycle_max_steps or a num_repeats)
        first_cycle_max_steps = resolve_first_cycle_max_steps(
            first_cycle_max_steps, num_repeats, self.num_steps, cycle_multiplier
        )
        if first_cycle_max_steps <= 0:
            raise ValueError(
                f"first_cycle_max_steps must be a positive integer, got {first_cycle_max_steps}"
            )
        # warmup_ratio overrides warmup_steps, relative to the resolved first cycle
        warmup_steps = resolve_warmup_steps(
            warmup_steps, warmup_ratio, first_cycle_max_steps
        )
        self.last_epoch = last_epoch
        print("num_steps: ", self.num_steps)
        print("first_cycle_max_steps: ", first_cycle_max_steps)
        print("warmup_steps: ", warmup_steps)

        # new run
        if last_epoch == -1:
            if warmup_steps >= first_cycle_max_steps:
                raise ValueError(
                    f"[-] warmup_steps must be smaller than first_cycle_max_steps. "
                    f"{warmup_steps} < {first_cycle_max_steps}"
                )
            self.setup_optimizer(
                warmup_steps, first_cycle_max_steps, min_lr, self.num_steps
            )
        self.validate_optimizer()

        self._initial_step()

        # make sure the step counter exists in the optimizer state so it is present in
        # state_dict() even before the first optimizer.step()
        self.scheduler_state.setdefault(COUNTER_KEY, 0)

        # count optimization steps through optimizer.step (sd-scripts never calls scheduler.step)
        self._wrap_optimizer_step()

    # -- setup / validation ------------------------------------------------

    def _setup_extra_group(self, group):
        """Hook for subclass-specific per-group state initialization."""

    def _validate_extra_group(self, group, index: int):
        """Hook for subclass-specific validation of a restored param group."""

    def setup_optimizer(
        self,
        warmup_steps: int,
        first_cycle_max_steps: int,
        min_lr: float,
        num_steps: int,
    ) -> Optimizer:
        for group in self.optimizer.param_groups:
            if "warmup_steps" not in group:
                group.setdefault("warmup_steps", warmup_steps)
            if "current_cycle_max_steps" not in group:
                group.setdefault("current_cycle_max_steps", first_cycle_max_steps)
            if "min_lr" not in group:
                group.setdefault("min_lr", min_lr if min_lr < group["lr"] else 0)
            group.setdefault("current_cycle", 0)
            group.setdefault("current_cycle_step", -1)
            group.setdefault("initial_lr", group["lr"])
            group.setdefault("current_max_lr", group["lr"])
            if "total_steps" not in group:
                group.setdefault("total_steps", num_steps)
            self._setup_extra_group(group)
        return self.optimizer

    def validate_optimizer(self):
        for i, group in enumerate(self.optimizer.param_groups):
            for key in (
                "warmup_steps",
                "current_cycle_max_steps",
                "min_lr",
                "current_cycle",
                "current_cycle_step",
                "initial_lr",
                "current_max_lr",
                "total_steps",
            ):
                if key not in group:
                    raise KeyError(
                        f"param '{key}' is not specified in param_groups[{i}] when resuming an optimizer"
                    )
            if group["warmup_steps"] >= group["current_cycle_max_steps"]:
                raise ValueError(
                    f"[-] warmup_steps must be smaller than first_cycle_max_steps. "
                    f"{group['warmup_steps']} < {group['current_cycle_max_steps']}"
                )
            if int(group["total_steps"]) != self.num_steps:
                raise ValueError(
                    f"num_steps ({self.num_steps}) does not match total_steps ({group['total_steps']}) "
                    f"stored in the optimizer. When resuming, pass the same num_steps/total_steps that "
                    f"was used when the optimizer state was saved."
                )
            self._validate_extra_group(group, i)

    # -- step counting -----------------------------------------------------

    @property
    def scheduler_state(self) -> dict:
        """The non-param-group state dict of the optimizer holding this scheduler's counter.

        Keyed by a stable string (not the optimizer object, whose identity does not survive
        ``load_state_dict`` into a new optimizer instance).
        """
        return self.optimizer.state.setdefault(STATE_KEY, {})

    @property
    def step_count(self) -> int:
        """Number of optimizer steps taken so far (the scheduler's step count)."""
        return self.scheduler_state.get(COUNTER_KEY, 0)

    @step_count.setter
    def step_count(self, value: int):
        self.scheduler_state[COUNTER_KEY] = int(value)

    def _wrap_optimizer_step(self):
        """Advance the step counter and recompute the LR before each optimizer.step()."""
        method = self.optimizer.step
        if getattr(method, WRAPPER_ATTR, None) is self:
            return
        instance_ref = weakref.ref(self)
        func = method.__func__
        cls = instance_ref().__class__

        @wraps(func)
        def wrapper(*args, **kwargs):
            scheduler = instance_ref()
            if scheduler is None:  # scheduler was garbage collected; stop wrapping
                method.__func__ = func
                return func.__get__(self.optimizer, cls)(*args, **kwargs)
            scheduler._update_step()
            return func.__get__(self.optimizer, cls)(*args, **kwargs)

        setattr(wrapper, WRAPPER_ATTR, self)
        self.optimizer.step = wrapper

    # -- scheduler.step() (optional; sd-scripts training loop never calls it) --

    def step(self, epoch=None):
        # no-op: the step counter is advanced by the wrapped optimizer.step
        return None

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    # -- cycle / lr computation --------------------------------------------

    def _calc_first_step(self, group):
        while group["current_cycle_step"] >= group["current_cycle_max_steps"]:
            group = self._update_cycle(group)
        return group

    def _update_step(self):
        self.step_count = self.step_count + 1
        for i, group in enumerate(self.optimizer.param_groups):
            if group["current_cycle_step"] == -1:
                group = self._calc_first_step(group)
                self.optimizer.param_groups[i] = group
            if group["current_cycle_step"] + 1 >= self.num_steps:
                # training is over: clamp to min_lr instead of starting a new cycle
                group["current_cycle_step"] += 1
                self.optimizer.param_groups[i] = group
                group["lr"] = group["min_lr"]
                continue
            group["current_cycle_step"] += 1
            group = self._update_cycle(group)
            self.optimizer.param_groups[i] = group
            group["lr"] = self._compute_lr(group)

    def _update_cycle(self, group):
        if group["current_cycle_step"] < group["current_cycle_max_steps"]:
            return group
        group["current_cycle_step"] -= group["current_cycle_max_steps"]
        group["current_cycle"] += 1
        group["current_cycle_max_steps"] = (
            round(
                (group["current_cycle_max_steps"] - group["warmup_steps"])
                * self.cycle_multiplier
            )
            + group["warmup_steps"]
        )
        group["current_max_lr"] = group["initial_lr"] * (
            self.gamma ** group["current_cycle"]
        )
        return group

    def _compute_lr(self, group) -> float:
        raise NotImplementedError

    # -- common lr helpers --------------------------------------------------

    def _warmup_or_min_lr(self, group) -> float | None:
        """Returns the LR if the group is in warmup or clamped to min_lr, otherwise None."""
        if group["current_max_lr"] <= group["min_lr"]:
            return group["min_lr"]
        if group["current_cycle_step"] < group["warmup_steps"]:
            lr_range = group["current_max_lr"] - group["min_lr"]
            return (
                lr_range * group["current_cycle_step"] / group["warmup_steps"]
                + group["min_lr"]
            )
        return None

    def _progress(self, group) -> float:
        normalized_step = group["current_cycle_step"] - group["warmup_steps"]
        normalized_max_steps = group["current_cycle_max_steps"] - group["warmup_steps"]
        return normalized_step / normalized_max_steps
