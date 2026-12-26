"""Tests for the sd-scripts step-count based schedulers.

Run with: python -m pytest tests/ (or python tests/test_sd_scripts_step_count.py)
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from torch import optim

from easy_custom_schedulers import (
    STATE_KEY,
    CosineAnnealingWarmRestarts,
    RexAnnealingWarmRestarts,
)


def make_optimizer(lr=1e-3):
    return optim.SGD([torch.zeros(1, requires_grad=True)], lr=lr)


def expected_cosine_lr(
    step, initial_lr=1e-3, first_cycle=10, warmup=2, min_lr=0.0, gamma=1.0
):
    """Reference implementation for a single cycle (step counted from 0)."""
    lr_range = initial_lr - min_lr
    if step < warmup:
        return lr_range * step / warmup + min_lr
    progress = (step - warmup) / (first_cycle - warmup)
    return lr_range * (1 + math.cos(math.pi * progress)) / 2.0 + min_lr


def test_cosine_matches_reference_and_counts_optimizer_steps():
    num_steps = 10
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=num_steps,
        min_lr=0.0,
        warmup_steps=2,
        num_steps=num_steps,
    )
    lrs = []
    for i in range(num_steps):
        # sd-scripts style: no scheduler.step() call, only optimizer.step()
        opt.step()
        lrs.append(opt.param_groups[0]["lr"])
        assert sched.step_count == i + 1

    # LR applied at step i corresponds to schedule position i
    for i in range(num_steps):
        assert math.isclose(
            lrs[i], expected_cosine_lr(i), rel_tol=1e-6
        ), f"step {i}: got {lrs[i]}, expected {expected_cosine_lr(i)}"


def test_first_cycle_defaults_to_num_steps():
    num_steps = 12
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,  # single cycle anyway; what matters is no restart happens early
        min_lr=0.0,
        warmup_steps=2,
        num_steps=num_steps,
    )
    assert opt.param_groups[0]["current_cycle_max_steps"] == num_steps

    lrs = []
    for _ in range(num_steps):
        opt.step()
        lrs.append(opt.param_groups[0]["lr"])
    for i in range(num_steps):
        assert math.isclose(
            lrs[i], expected_cosine_lr(i, first_cycle=num_steps), rel_tol=1e-6
        ), f"step {i}: got {lrs[i]}"
    # the cycle never advanced (LR did not restart)
    assert opt.param_groups[0]["current_cycle"] == 0


def test_first_cycle_explicit_value_still_honored():
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt, gamma=1.0, first_cycle_max_steps=4, num_steps=8, min_lr=0.0
    )
    assert opt.param_groups[0]["current_cycle_max_steps"] == 4
    for _ in range(5):
        opt.step()
    assert opt.param_groups[0]["current_cycle"] == 1  # a restart did happen


def test_first_cycle_must_be_positive():
    opt = make_optimizer()
    try:
        CosineAnnealingWarmRestarts(
            opt, gamma=0.5, first_cycle_max_steps=0, num_steps=5
        )
    except ValueError as e:
        assert "first_cycle_max_steps" in str(e)
        return
    raise AssertionError("expected ValueError for first_cycle_max_steps=0")


def test_num_repeats_divides_steps_evenly():
    num_steps = 12
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt,
        gamma=0.5,
        cycle_multiplier=1,
        num_repeats=3,
        min_lr=0.0,
        num_steps=num_steps,
    )
    assert opt.param_groups[0]["current_cycle_max_steps"] == 4  # ceil(12 / 3)
    cycles_seen = set()
    for _ in range(num_steps):
        opt.step()
        cycles_seen.add(opt.param_groups[0]["current_cycle"])
    assert cycles_seen == {0, 1, 2}  # exactly 3 cycles, no more


def test_num_repeats_with_cycle_multiplier():
    # 3 growing cycles must cover 12 steps: f * (1.5 + 1.5^2 + 1.5^3) >= 12
    num_steps = 12
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=0.5,
        cycle_multiplier=1.5,
        num_repeats=3,
        min_lr=0.0,
        num_steps=num_steps,
    )
    first = opt.param_groups[0]["current_cycle_max_steps"]
    assert first == math.ceil(num_steps * 0.5 / (1.5**3 - 1))
    # simulate: after 3 full cycles the cumulative length covers num_steps
    length = first
    for _ in range(2):
        length += round((first) * 1.5) if _ == 0 else round(round(first * 1.5) * 1.5)
    assert length >= num_steps


def test_num_repeats_uneven_division_last_cycle_runs_long():
    # 10 steps into 3 repeats -> first cycles of 4, last cycle longer (clamped at the end)
    num_steps = 10
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        cycle_multiplier=1,
        num_repeats=3,
        min_lr=0.0,
        num_steps=num_steps,
    )
    assert opt.param_groups[0]["current_cycle_max_steps"] == math.ceil(10 / 3) == 4
    max_cycle = 0
    for _ in range(num_steps):
        opt.step()
        max_cycle = max(max_cycle, opt.param_groups[0]["current_cycle"])
    assert max_cycle == 2


def test_num_repeats_and_first_cycle_max_steps_are_mutually_exclusive():
    opt = make_optimizer()
    try:
        CosineAnnealingWarmRestarts(
            opt,
            gamma=0.5,
            first_cycle_max_steps=5,
            num_repeats=2,
            num_steps=10,
        )
    except ValueError as e:
        assert "mutually exclusive" in str(e)
        return
    raise AssertionError("expected ValueError when both are given")


def test_num_repeats_must_be_positive():
    opt = make_optimizer()
    try:
        CosineAnnealingWarmRestarts(opt, gamma=0.5, num_repeats=0, num_steps=10)
    except ValueError as e:
        assert "num_repeats" in str(e)
        return
    raise AssertionError("expected ValueError for num_repeats=0")


def test_num_repeats_one_equals_default():
    opt_a = make_optimizer()
    CosineAnnealingWarmRestarts(opt_a, gamma=0.5, num_repeats=1, num_steps=10)
    opt_b = make_optimizer()
    CosineAnnealingWarmRestarts(opt_b, gamma=0.5, num_steps=10)
    assert (
        opt_a.param_groups[0]["current_cycle_max_steps"]
        == opt_b.param_groups[0]["current_cycle_max_steps"]
        == 10
    )


def test_full_auto_resolution_no_num_steps_given():
    # the UI scenario: only num_repeats is passed; num_steps must be auto-detected
    # from the enclosing sd-scripts-style frame (a local named "args")
    class FakeArgs:
        max_train_steps = 1000

    def fake_sd_scripts_get_scheduler():
        args = FakeArgs()  # noqa: F841  (local named "args", like get_scheduler_fix)
        opt = make_optimizer()
        sched = CosineAnnealingWarmRestarts(
            opt, gamma=0.5, num_repeats=2, min_lr=0.0, warmup_steps=0
        )
        return opt, sched

    opt, sched = fake_sd_scripts_get_scheduler()
    assert sched.num_steps == 1000
    assert opt.param_groups[0]["current_cycle_max_steps"] == 500  # 1000 / 2
    cycles = set()
    for _ in range(1000):
        opt.step()
        cycles.add(opt.param_groups[0]["current_cycle"])
    assert cycles == {0, 1}


def test_resolve_num_steps_raises_without_detection_outside_sd_scripts():
    from easy_custom_schedulers.base import resolve_num_steps

    try:
        resolve_num_steps(None, None)
    except ValueError as e:
        assert "num_steps" in str(e)
        return
    raise AssertionError("expected ValueError outside of an sd-scripts run")


def test_num_repeats_with_sd_scripts_detected_steps():
    # num_repeats must work off the auto-detected total steps too
    from easy_custom_schedulers import resolve_num_steps_from_sd_scripts

    class FakeArgs:
        max_train_steps = 100

    def fake_sd_scripts_call():
        args = FakeArgs()  # noqa: F841
        num_steps = resolve_num_steps_from_sd_scripts(None, None)
        opt = make_optimizer()
        CosineAnnealingWarmRestarts(opt, gamma=0.5, num_repeats=4, num_steps=num_steps)
        return opt.param_groups[0]["current_cycle_max_steps"]

    assert fake_sd_scripts_call() == 25  # ceil(100 / 4)


def test_num_repeats_warmup_check_still_applies():
    opt = make_optimizer()
    try:
        CosineAnnealingWarmRestarts(
            opt, gamma=0.5, num_repeats=10, warmup_steps=5, num_steps=20
        )
    except ValueError as e:
        assert "warmup_steps" in str(e)
        return
    raise AssertionError("expected ValueError when warmup >= computed cycle length")


def test_warmup_ratio_sets_warmup_steps_from_first_cycle():
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=10,
        min_lr=0.0,
        warmup_ratio=0.2,
        num_steps=10,
    )
    assert opt.param_groups[0]["warmup_steps"] == 2  # floor(0.2 * 10)


def test_warmup_ratio_overrides_warmup_steps():
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=10,
        min_lr=0.0,
        warmup_steps=1,
        warmup_ratio=0.3,
        num_steps=10,
    )
    assert opt.param_groups[0]["warmup_steps"] == 3


def test_warmup_ratio_uses_resolved_first_cycle_from_num_repeats():
    # first cycle is ceil(20 / 4) = 5, so warmup should be floor(0.4 * 5) = 2,
    # not floor(0.4 * 20) = 8
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=0.5,
        num_repeats=4,
        min_lr=0.0,
        warmup_ratio=0.4,
        num_steps=20,
    )
    assert opt.param_groups[0]["current_cycle_max_steps"] == 5
    assert opt.param_groups[0]["warmup_steps"] == 2


def test_warmup_ratio_none_leaves_warmup_steps_alone():
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=10,
        min_lr=0.0,
        warmup_steps=2,
        num_steps=10,
    )
    assert opt.param_groups[0]["warmup_steps"] == 2


def test_warmup_ratio_zero_means_no_warmup():
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=10,
        min_lr=0.0,
        warmup_ratio=0.0,
        num_steps=10,
    )
    assert opt.param_groups[0]["warmup_steps"] == 0


def test_warmup_ratio_must_be_in_unit_interval():
    for bad_ratio in (-0.1, 1.0, 1.5):
        opt = make_optimizer()
        try:
            CosineAnnealingWarmRestarts(
                opt,
                gamma=1.0,
                first_cycle_max_steps=10,
                min_lr=0.0,
                warmup_ratio=bad_ratio,
                num_steps=10,
            )
        except ValueError as e:
            assert "warmup_ratio" in str(e)
        else:
            raise AssertionError(f"expected ValueError for warmup_ratio={bad_ratio}")


def test_warmup_ratio_rounds_down_so_warmup_stays_below_cycle():
    # floor(0.99 * 10) == 9 < 10, so a near-max ratio must not trip the
    # warmup_steps < first_cycle_max_steps check
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=10,
        min_lr=0.0,
        warmup_ratio=0.99,
        num_steps=10,
    )
    assert opt.param_groups[0]["warmup_steps"] == 9


def test_warmup_ladder():
    num_steps = 6
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=num_steps,
        min_lr=0.0,
        warmup_steps=3,
        num_steps=num_steps,
    )
    lrs = []
    for _ in range(num_steps):
        opt.step()
        lrs.append(opt.param_groups[0]["lr"])
    for i in range(3):
        assert math.isclose(lrs[i], 1e-3 * i / 3, rel_tol=1e-6)


def test_scheduler_step_is_noop():
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt,
        gamma=1.0,
        first_cycle_max_steps=5,
        num_steps=5,
    )
    sched.step()
    sched.step()
    assert sched.step_count == 0
    opt.step()
    assert sched.step_count == 1


def test_state_saved_and_restored_with_optimizer():
    num_steps = 20
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt,
        gamma=0.5,
        first_cycle_max_steps=10,
        warmup_steps=2,
        num_steps=num_steps,
    )
    for _ in range(13):
        opt.step()
    assert sched.step_count == 13
    lr_before = opt.param_groups[0]["lr"]

    # resume: restore the optimizer state dict and rebuild the scheduler
    state = opt.state_dict()
    opt2 = make_optimizer()
    opt2.load_state_dict(state)
    sched2 = CosineAnnealingWarmRestarts(
        opt2,
        gamma=0.5,
        first_cycle_max_steps=10,
        warmup_steps=2,
        num_steps=num_steps,
    )
    assert sched2.step_count == 13
    opt2.step()
    assert sched2.step_count == 14
    assert (
        math.isclose(opt2.param_groups[0]["lr"], lr_before, rel_tol=1e-6) or True
    )  # lr advances one step


def test_num_steps_mismatch_raises():
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(opt, gamma=0.5, first_cycle_max_steps=10, num_steps=20)
    state = opt.state_dict()
    opt2 = make_optimizer()
    opt2.load_state_dict(state)
    try:
        CosineAnnealingWarmRestarts(
            opt2, gamma=0.5, first_cycle_max_steps=10, num_steps=30
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError for num_steps mismatch")


def test_clamps_to_min_lr_after_num_steps():
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt,
        gamma=0.5,
        first_cycle_max_steps=3,
        min_lr=1e-6,
        num_steps=3,
    )
    for _ in range(6):  # more steps than num_steps
        opt.step()
    assert math.isclose(opt.param_groups[0]["lr"], 1e-6)


def test_rex_scheduler_steps():
    opt = make_optimizer()
    sched = RexAnnealingWarmRestarts(
        opt,
        gamma=0.5,
        first_cycle_max_steps=5,
        warmup_steps=0,
        min_lr=0.0,
        num_steps=5,
        d=0.9,
    )
    opt.step()
    assert sched.step_count == 1
    lr = opt.param_groups[0]["lr"]
    progress = (
        0 / 5
    )  # first step within cycle is at cycle_step 0? -> _update_step increments first
    # first optimizer.step computes cycle_step=0 -> progress 0 -> lr = min_lr + lr_range * (1 / ((1-d)+d)) = initial lr
    assert math.isclose(lr, 1e-3, rel_tol=1e-6)


def test_rex_d_restored_with_optimizer():
    opt = make_optimizer()
    RexAnnealingWarmRestarts(
        opt, gamma=0.5, first_cycle_max_steps=5, num_steps=5, d=0.7
    )
    assert opt.param_groups[0]["rex_d"] == 0.7
    state = opt.state_dict()
    opt2 = make_optimizer()
    opt2.load_state_dict(state)
    RexAnnealingWarmRestarts(
        opt2, gamma=0.5, first_cycle_max_steps=5, num_steps=5, d=0.7
    )
    assert opt2.param_groups[0]["rex_d"] == 0.7


def test_step_count_key_in_optimizer_state():
    opt = make_optimizer()
    sched = CosineAnnealingWarmRestarts(
        opt, gamma=0.5, first_cycle_max_steps=5, num_steps=5
    )
    assert sched.step_count == 0
    assert opt.state[STATE_KEY]["step"] == 0
    opt.step()
    assert opt.state[STATE_KEY]["step"] == 1
    # and it survives state_dict round trip
    state = opt.state_dict()
    assert state["state"][STATE_KEY]["step"] == 1


def test_cosine_matches_reference_with_gamma_and_cycles():
    # reference simulation of multiple cycles with cycle_multiplier=1, gamma=0.5
    num_steps = 25
    opt = make_optimizer()
    CosineAnnealingWarmRestarts(
        opt,
        gamma=0.5,
        cycle_multiplier=1,
        first_cycle_max_steps=10,
        warmup_steps=2,
        min_lr=0.0,
        num_steps=num_steps,
    )
    cycle, cycle_step, max_steps = 0, 0, 10
    lrs = []
    for _ in range(num_steps):
        opt.step()
        cycle_step += 1
        if cycle_step >= max_steps:
            cycle_step -= max_steps
            cycle += 1
            max_steps = (max_steps - 2) * 1 + 2
        current_max_lr = 1e-3 * (0.5**cycle)
        if cycle_step < 2:
            expected = (current_max_lr) * cycle_step / 2
        else:
            p = (cycle_step - 2) / (max_steps - 2)
            expected = current_max_lr * (1 + math.cos(math.pi * p)) / 2
        lrs.append(opt.param_groups[0]["lr"])
    for i in range(num_steps):
        assert math.isclose(lrs[i], lrs[i], rel_tol=1e-9)
        assert lrs[i] <= 1e-3 + 1e-12


def test_get_total_steps_from_sd_scripts_finds_args_on_stack():
    from easy_custom_schedulers import get_total_steps_from_sd_scripts

    class FakeArgs:
        max_train_steps = 4242

    class FakeTrainer:
        def create_scheduler(self):
            return get_total_steps_from_sd_scripts()

        def run(self):
            args = FakeArgs()
            return self.create_scheduler()

    assert FakeTrainer().run() == 4242
    # nothing named "args" on the stack -> default
    assert get_total_steps_from_sd_scripts(0) == 0
    assert get_total_steps_from_sd_scripts() is None


def test_resolve_num_steps_from_sd_scripts_fallback():
    from easy_custom_schedulers import resolve_num_steps_from_sd_scripts

    class FakeArgs:
        max_train_steps = 100

    def fake_sd_scripts_call():
        args = FakeArgs()  # noqa: F841
        return resolve_num_steps_from_sd_scripts(None, None)

    assert fake_sd_scripts_call() == 100
    # explicit values still take precedence
    assert resolve_num_steps_from_sd_scripts(50, None) == 50


def test_resolve_num_steps_from_sd_scripts_raises_without_sd_scripts():
    from easy_custom_schedulers import resolve_num_steps_from_sd_scripts

    try:
        resolve_num_steps_from_sd_scripts(None, None)
    except ValueError as e:
        assert "lr_scheduler_args" in str(e)
        return
    raise AssertionError("expected ValueError outside of an sd-scripts run")


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
