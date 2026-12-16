"""Time limits in the Sol job scripts (D-041). On the class QOS one user's running jobs may
hold at most 960 GPU-minutes, each job counting its GPUs times its time limit (D-039)."""

import re
from pathlib import Path

SLURM = Path(__file__).resolve().parents[1] / "slurm"
CLASS_GPU_MINUTES = 960
CORES_AT_ONCE = 2
MEASURED_CORE_HOURS = 4.0  # sol_throughput_d12_inmem (D-038)
MARGIN_HOURS = 2.0


def _sbatch_option(script: Path, pattern: str) -> re.Match[str]:
    match = re.search(rf"^#SBATCH {pattern}$", script.read_text(), re.MULTILINE)
    assert match, f"no '#SBATCH {pattern}' line in {script.name}"
    return match


def test_two_cores_fit_the_gpu_minute_cap_with_a_margin_over_the_measured_time():
    script = SLURM / "pretrain.sbatch"
    days, hours, minutes = map(int, _sbatch_option(script, r"-t (\d+)-(\d\d):(\d\d):00").groups())
    limit_minutes = (days * 24 + hours) * 60 + minutes
    gpus = int(_sbatch_option(script, r"-G a100:(\d+)").group(1))
    assert CORES_AT_ONCE * gpus * limit_minutes <= CLASS_GPU_MINUTES
    assert limit_minutes >= (MEASURED_CORE_HOURS + MARGIN_HOURS) * 60
