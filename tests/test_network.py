import io

import pytest
import torch

from model.base import MLP
from network.client import state_dict_from_bytes, state_dict_to_bytes


class RunsCodeWhenUnpickled:
    def __reduce__(self):
        return (print, ("this would run on the receiving node",))


def test_weights_survive_the_round_trip():
    sd = MLP().state_dict()
    out = state_dict_from_bytes(state_dict_to_bytes(sd))
    assert all(torch.equal(out[k], sd[k]) for k in sd)


def test_pickled_code_is_refused():
    buf = io.BytesIO()
    torch.save({"x": RunsCodeWhenUnpickled()}, buf)
    with pytest.raises(Exception):
        state_dict_from_bytes(buf.getvalue())
