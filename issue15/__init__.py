"""Issue 15. Source-only queue with separately invoked target evaluation."""

import os
from pathlib import Path
import subprocess
from issue10.resources import Roots, OFFLINE_ENV

os.environ.update(OFFLINE_ENV)
CODE = Path(__file__).resolve().parents[1]
for name in ("HF_HOME", "TORCH_HOME"):
    os.environ[name] = str(CODE / "outputs/issue-15/cache" / name)


def stage_roots():
    code = CODE
    asset = (
        Path(
            subprocess.check_output(
                ["git", "-C", str(code), "rev-parse", "--git-common-dir"], text=True
            ).strip()
        )
        .resolve()
        .parent
    )
    if not (asset / "pretrained/encoders.lock.json").is_file() or asset == code:
        raise RuntimeError("Expected isolated checkout and locked asset root")
    return Roots(code, asset, code / "outputs/issue-15/stage_a", code / "reports/issue-15/stage_a")
