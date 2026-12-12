"""Launch with torchrun. Each worker receives the configured local batch size."""

import sys
from pathlib import Path

import torch.distributed as dist
from hydra import compose, initialize_config_dir

from graft_net.experiments import run_experiment
from graft_net.train.parallel import process_group
from graft_net.train.trainer import Trainer


def main() -> None:
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"
    ):
        cfg = compose("config", overrides=sys.argv[1:])
    with process_group(cfg.compute.device):
        paths = [str(cfg.output_dir)]
        dist.broadcast_object_list(paths, src=0)
        output = Path(paths[0])
        cfg.output_dir = str(output)
        if cfg.resume_from:
            trainer = Trainer.from_checkpoint(
                Path(cfg.resume_from), device=cfg.compute.device, output_dir=output
            )
            trainer.train(cfg.training.num_epochs)
            trainer.save_checkpoint()
        else:
            run_experiment(cfg, cfg.training.num_epochs, output)
        dist.barrier()


if __name__ == "__main__":
    main()
