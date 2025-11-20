"""Distributed setup utilities for JAX with Slurm/Open MPI.
Provides initialization, logging configuration, rank/world helpers, and RNG setup.
"""
import sys
import io
import os
import subprocess
import jax
import builtins as __builtin__
from loguru import logger
from omegaconf import OmegaConf, DictConfig
from scalax.utils import JaxRNG


def setup_distributed_jax(cfg: DictConfig = OmegaConf.create(), port=None):
    """Initialize distributed JAX under Slurm/Open MPI.

    Args:
        cfg (DictConfig): configuration to augment with distribution info.
        port (Optional[int]): master port override.

    Returns:
        Tuple[DictConfig, logger]: updated config and logger.
    """
    import logging; logging.disable(logging.CRITICAL);
    
    cfg.distributed = False
    if 'SLURM_NTASKS' in os.environ and (int(os.environ["SLURM_NTASKS"]) > 1):
        proc_id = int(os.environ["SLURM_PROCID"])
        ntasks = int(os.environ["SLURM_NTASKS"])
        node_list = os.environ["SLURM_NODELIST"]
        addr = subprocess.getoutput(f"scontrol show hostname {node_list} | head -n1")
        # specify master port
        if port is not None:
            os.environ["MASTER_PORT"] = str(port)
        elif "MASTER_PORT" in os.environ:
            pass  # use MASTER_PORT in the environment variable
        else:
            os.environ["MASTER_PORT"] = "29500"
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = addr
        os.environ["WORLD_SIZE"] = str(ntasks)
        os.environ["RANK"] = str(proc_id)
        jax.distributed.initialize()
        cfg.distributed = int(os.environ['WORLD_SIZE']) > 1
    
    setup_for_distributed_print_and_logging(get_rank() == 0)
    cfg.world_size = 1
    cfg.rank = 0  # global rank
    if cfg.distributed:
        cfg.world_size = jax.process_count()
        cfg.rank = jax.process_index()
        logger.bind(with_file=True).debug(f'Training in distributed mode with multiple processes, 1 GPU per process. Process {cfg.rank:d}, total {cfg.world_size:d}, GPUs {jax.device_count()}.', enqueue=True)
    else:
        logger.bind(with_file=True).debug(f'Training with a single process on {jax.device_count()} GPUs.')
    assert cfg.rank >= 0
    return cfg, logger


class ErrorStream(io.IOBase):
    global logger
    def write(self, s):
        print(s)
        logger.bind(file_only=True).error(s)


def setup_for_distributed_print_and_logging(is_master):
    """Disable printing/logging on non-master processes.

    Args:
        is_master (bool): whether current process is master.
    """
    global logger
    # Override the built-in print function
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print

    logger.remove()
    # is_master = True
    format = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <4} {extra[id]}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    if is_master:
        # logger.add(sys.stdout, format="<green>{extra[id]}</green>: <bold>{message}</bold>", colorize=True, backtrace=True, enqueue=True)
        logger.add(sys.stdout, format=format, filter=lambda record: not record["extra"].get("file_only", False), colorize=True, backtrace=True, enqueue=True)
    
    sys.stderr = ErrorStream()
    logger = logger.patch(lambda record: record["extra"].update(id=get_rank()))
    logger.info("Logging initialized.")


def is_dist_initialized():
    """Check if JAX distributed state is initialized.

    Returns:
        bool: True if initialized.
    """
    if jax._src.distributed.global_state.client is None:
        return False
    return True


def get_world_size():
    """Get total number of processes.

    Returns:
        int: world size.
    """
    if not is_dist_initialized():
        return 1
    return jax.process_count()


def get_rank():
    """Get current process rank.

    Returns:
        int: rank.
    """
    if not is_dist_initialized():
        return 0
    return jax.process_index()


# Example usage
if __name__ == "__main__":
    import sys
    
    cfg = setup_distributed_jax()    
    # logger.info(OmegaConf.to_yaml(cfg))
    # logger.info(is_dist_initialized())
    # logger.info(get_world_size())
    # logger.info(get_rank())
    
    # JaxRNG.init_global_rng(get_rank())
    JaxRNG.init_global_rng(555)
    key = JaxRNG.next_rng()
    logger.info(f'{key}')

    # print("This is a print statement.")
    # logger.info("This is an info log message.")
    # logger.warning("This is a warning log message.")
    # logger.error("This is an error log message.")
