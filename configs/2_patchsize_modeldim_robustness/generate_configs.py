#!/usr/bin/env python3
"""Generate the per-seed YAML and SLURM files of experiment 2.

Experiment 2 repeats every (patch size, model dim) run of experiment 1 with
several seeds, so the files here are the experiment 1 files with three changes:

  YAML  - the ``BASE`` paths gain one ``../`` level and the seed config is
          appended, and the ``TAG`` gains a ``_<seed>`` suffix.
  SLURM - the job name gains a ``_<seed>`` suffix and ``--cfg`` points at the
          generated YAML.

Everything else (batch size, ``LEARNED_UPSAMPLE``, walltime, resources) is
inherited from experiment 1, which stays the single source of truth. ``p1_dm384``
is the one cell of the grid that is skipped: it does not fit in VRAM, so
experiment 1 does not launch it and the seeded repeats do not exist either.

Usage:
    uv run python configs/2_patchsize_modeldim_robustness/generate_configs.py
    uv run python configs/2_patchsize_modeldim_robustness/generate_configs.py --force
"""

import argparse
import re
from pathlib import Path

CONFIGS_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = CONFIGS_DIR / "1_patchsize_modeldim"
DST_DIR = CONFIGS_DIR / "2_patchsize_modeldim_robustness"
SEEDS_DIR = CONFIGS_DIR / "_seeds"

PATCH_SIZES = [1, 2, 4, 8]
EMBED_DIMS = [12, 24, 48, 96, 192, 384]
SEEDS = [376, 471, 690, 738]

# p1_dm384 does not fit in VRAM, so experiment 1 does not launch it and the
# seeded repeats are skipped as well. Nothing is substituted for it.
EXCLUDED = {(1, 384)}


def stem(patch_size: int, embed_dim: int) -> str:
    return f"p{patch_size}_dm{embed_dim}"


def make_yaml(text: str, tag: str, seed: int) -> str:
    """Re-root the BASE paths one level deeper, add the seed base and tag."""
    match = re.search(r"^BASE: \[(.*)\]$", text, flags=re.MULTILINE)
    if match is None:
        raise ValueError("no BASE list found in template")
    bases = [b.strip().strip('"') for b in match.group(1).split(",")]
    bases = [f"../{b}" for b in bases] + [f"../../_seeds/{seed}.yaml"]
    base_line = "BASE: [" + ", ".join(f'"{b}"' for b in bases) + "]"

    text = text[: match.start()] + base_line + text[match.end() :]
    return re.sub(
        r'^TAG: ".*"$', f'TAG: "{tag}_{seed}"', text, count=1, flags=re.MULTILINE
    )


def make_sh(text: str, tag: str, seed: int) -> str:
    """Point the job name and --cfg at the seed run."""
    text = re.sub(
        r"^#SBATCH --job-name=.*$",
        f"#SBATCH --job-name={tag}_{seed}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    return re.sub(
        r"--cfg configs/1_patchsize_modeldim/\S+\.yaml",
        f"--cfg configs/{DST_DIR.name}/{seed}/mit_umix_{tag}.yaml",
        text,
        count=1,
    )


def write(path: Path, content: str, force: bool, executable: bool = False) -> str:
    if path.exists() and not force:
        return "skipped (exists)"
    existed = path.exists()
    path.write_text(content)
    if executable:
        path.chmod(0o755)
    return "overwritten" if existed else "written"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="overwrite files that already exist"
    )
    args = parser.parse_args()

    for seed in SEEDS:
        seed_base = SEEDS_DIR / f"{seed}.yaml"
        if not seed_base.exists():
            raise FileNotFoundError(f"missing seed config: {seed_base}")

        seed_dir = DST_DIR / str(seed)
        seed_dir.mkdir(exist_ok=True)

        for patch_size in PATCH_SIZES:
            for embed_dim in EMBED_DIMS:
                if (patch_size, embed_dim) in EXCLUDED:
                    continue
                tag = stem(patch_size, embed_dim)

                src_yaml = SRC_DIR / f"mit_umix_{tag}.yaml"
                dst_yaml = seed_dir / src_yaml.name
                status = write(
                    dst_yaml, make_yaml(src_yaml.read_text(), tag, seed), args.force
                )
                print(f"{dst_yaml.relative_to(CONFIGS_DIR)}: {status}")

                src_sh = SRC_DIR / f"start_mit_umix_{tag}.sh"
                dst_sh = seed_dir / f"start_mit_umix_{tag}.sh"
                status = write(
                    dst_sh,
                    make_sh(src_sh.read_text(), tag, seed),
                    args.force,
                    executable=True,
                )
                print(f"{dst_sh.relative_to(CONFIGS_DIR)}: {status}")


if __name__ == "__main__":
    main()
