"""Continuous states declared by user blocks (``BaseBlock.continuous_states``).

Built-in blocks have their states allocated per canonical name by the compiler
(``system_compiler.STATE_ALLOCATORS``). A user block declares them itself, and
the helpers here are the one place that reads that declaration, so the
compilability check, the state allocation and the replay agree on it. They
ignore the hook on built-in blocks.
"""

import numpy as np

from diablos.core.engine.block_params import runtime_params
from diablos.core.user_blocks import is_user_block


def is_user_dblock(block) -> bool:
    """True when the diagram block ``block`` is implemented by a user block class."""
    instance = getattr(block, "block_instance", None)
    return instance is not None and is_user_block(type(instance))


def user_initial_state(block):
    """Initial ODE state declared by a user block, or None if it has none.

    None for built-in blocks and for user blocks whose ``continuous_states()``
    returns None. The hook gets a copy of the resolved parameters and its
    result is copied, so neither side can later change the other's arrays.

    Raises:
        ValueError: the hook raised, or did not return a non-empty 1-D array
            of finite real numbers. The message does not name the block.
    """
    if not is_user_dblock(block):
        return None
    try:
        declared = block.block_instance.continuous_states(dict(runtime_params(block)))
        if declared is None:
            return None
        x0 = np.array(declared, dtype=float)
    except Exception as exc:  # noqa: BLE001 - any failure of user code is reported the same way
        raise ValueError(f"continuous_states() failed: {type(exc).__name__}: {exc}") from exc
    if x0.ndim != 1 or x0.size == 0:
        raise ValueError(
            "continuous_states() failed: it must return a non-empty 1-D array "
            f"(or None), got shape {x0.shape}"
        )
    if not np.all(np.isfinite(x0)):
        raise ValueError(f"continuous_states() failed: the initial state {x0} is not finite")
    return x0


def is_strictly_proper_user_block(block) -> bool:
    """True for a user block whose output depends on its declared states only.

    ``direct_feedthrough = False`` on a block without states is ignored: such
    a block can only compute its output from its inputs.
    """
    return (
        is_user_dblock(block)
        and not block.block_instance.direct_feedthrough
        and user_initial_state(block) is not None
    )
