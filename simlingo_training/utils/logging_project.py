"""Record resolved configuration and source provenance for a training run."""
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from hydra.utils import get_original_cwd
from omegaconf import OmegaConf


def setup_logging(cfg, save_folder=None):
    working_dir = Path(get_original_cwd())
    destination = Path(save_folder) / "log" if save_folder is not None else Path("log")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "args.txt").write_text(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))
    provenance = [f"Run started at: {datetime.now(timezone.utc).isoformat()}"]
    for label, arguments in (("Commit", ["rev-parse", "HEAD"]),
                             ("Branch", ["branch", "--show-current"]),
                             ("Diff", ["diff", "HEAD"])):
        try:
            result = subprocess.run(["git", "-C", str(working_dir), *arguments],
                                    check=True, text=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            provenance.append("Git metadata unavailable (source archive).")
            break
        provenance.append(f"{label}: {result.stdout.strip()}")
    (destination / "git_info.txt").write_text("\n".join(provenance) + "\n")
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO)
