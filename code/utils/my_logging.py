import functools
import inspect
import logging
import os
import sys

import torch

_logger = None


def rgb_color(text, hex_color):
    """Apply RGB color to text using ANSI escape codes."""
    # Convert hex to RGB
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"\033[38;2;{r};{g};{b}m{text}\033[0m"


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored level names."""

    LEVEL_COLORS = {
        "DEBUG": "\033[38;2;76;175;80m",  # #4CAF50
        "INFO": "\033[38;2;33;150;243m",  # #2196F3
        "WARNING": "\033[38;2;255;152;0m",  # #FF9800
        "ERROR": "\033[38;2;229;57;53m",  # #E53935
        "CRITICAL": "\033[38;2;229;57;53m",  # #E53935
    }
    RESET = "\033[0m"

    def format(self, record):
        levelname = record.levelname
        if levelname in self.LEVEL_COLORS:
            record.levelname = f"{self.LEVEL_COLORS[levelname]}{levelname}{self.RESET}"
        return super().format(record)


@functools.lru_cache()
def build_logger(debug_mode, output_dir, dist_rank=0, model_name=""):
    """Set up and return a configured logger."""
    level = logging.DEBUG if debug_mode else logging.INFO

    logger = logging.getLogger(model_name)
    logger.setLevel(level)
    logger.propagate = False

    fmt = "[%(asctime)s %(name)s] (%(filename)s:%(lineno)d): %(levelname)s %(message)s"
    color_fmt = (
        rgb_color("[%(asctime)s %(name)s]", "#BA68C8")
        + rgb_color("(%(filename)s:%(lineno)d)", "#9575CD")
        + ": %(levelname)s %(message)s"
    )

    # Create console handlers for master process
    if dist_rank == 0:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(
            ColoredFormatter(fmt=color_fmt, datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(console_handler)

    # Create file handlers for every GPU
    file_handler = logging.FileHandler(
        os.path.join(output_dir, f"log_rank{dist_rank}.txt"), mode="a"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(file_handler)

    return logger


def init_logger(*args, **kwargs):
    global _logger
    if _logger is None:
        _logger = build_logger(*args, **kwargs)
    return _logger


def get_logger():
    global _logger
    if _logger is None:
        raise RuntimeError("Logger not initialized. Call init_logger() first.")
    return _logger


# Helper to format block style logs
def log_block(title, **kwargs):
    """
    Formats a multi-line boxed log message with proper indentation.
    """
    # Calculate the maximum line width
    max_key_val_len = max(len(f"{k} = {v}") for k, v in kwargs.items()) if kwargs else 0

    box_width = max(len(title) + 20, max_key_val_len + 4)

    # Create header and footer
    header = "#" * 9 + f" {title} " + "#" * (box_width - len(title) - 11)
    footer = "#" * (box_width)

    # Build lines
    lines = [header]
    for k, v in kwargs.items():
        content = f"# {k} = {v}"
        padding = " " * (box_width - len(content) - 2)
        lines.append(content + padding + " #")
    lines.append(footer)

    offset = 11
    # Return with indent markers for the logger
    return "\n" + " " * offset + ("\n" + " " * offset).join(lines)


def log_shapes(log_level=logging.DEBUG, include_args=False):
    """
    Decorator to log input/output shapes of a function.

    Args:
        log_level: Logging level (default: DEBUG)
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            if not logger.isEnabledFor(log_level):
                return func(*args, **kwargs)

            # Extract input shapes
            input_info = {}
            for i, arg in enumerate(args):
                if isinstance(arg, torch.Tensor):
                    input_info[f"arg{i}"] = tuple(arg.shape)

            for k, v in kwargs.items():
                if isinstance(v, torch.Tensor):
                    input_info[k] = tuple(v.shape)

            # Execute function
            result = func(*args, **kwargs)

            # Extract output shapes
            output_info = {}
            if isinstance(result, torch.Tensor):
                output_info["output"] = tuple(result.shape)
            elif isinstance(result, (tuple, list)):
                for i, item in enumerate(result):
                    if isinstance(item, torch.Tensor):
                        output_info[f"output{i}"] = tuple(item.shape)

            logger.log(
                log_level, log_block(func.__qualname__, **{**input_info, **output_info})
            )

            return result

        return wrapper

    return decorator


def log_signature(log_level=logging.DEBUG, exclude=[], include=None):
    """
    Decorator to log all arguments passed to a function/method.

    Args:
        log_level: Logging level (default: DEBUG)
        exclude: List of parameter names to exclude (e.g., ['self', 'cls'])
        include: If provided, only log these parameters (overrides exclude)
    """
    exclude = ["self", "cls"] + exclude  # Default: exclude self and cls

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            if not logger.isEnabledFor(log_level):
                return func(*args, **kwargs)

            # Get function signature
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()

            # Extract arguments
            arg_info = {}
            for param_name, param_value in bound_args.arguments.items():
                # If include is specified, only log those parameters
                if include is not None:
                    if param_name not in include:
                        continue
                # Otherwise, use exclude list
                elif param_name in exclude:
                    continue

                # Format the value appropriately
                if isinstance(param_value, torch.Tensor):
                    arg_info[param_name] = f"Tensor{tuple(param_value.shape)}"
                elif isinstance(param_value, type):
                    # For class types (like nn.LayerNorm)
                    arg_info[param_name] = param_value.__name__
                elif callable(param_value):
                    # For functions/methods
                    arg_info[param_name] = getattr(
                        param_value, "__name__", repr(param_value)
                    )
                elif isinstance(param_value, (list, tuple)):
                    # For sequences
                    if len(param_value) > 10:
                        arg_info[param_name] = (
                            f"{type(param_value).__name__}(len={len(param_value)})"
                        )
                    else:
                        arg_info[param_name] = param_value
                else:
                    arg_info[param_name] = param_value

            logger.log(log_level, log_block(func.__qualname__, **arg_info))

            return func(*args, **kwargs)

        return wrapper

    return decorator
