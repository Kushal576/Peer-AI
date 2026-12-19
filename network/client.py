import io

import requests
import torch


def state_dict_to_bytes(state_dict):
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getvalue()


def state_dict_from_bytes(data):
    """weights_only=True accepts tensors only, so a peer cannot send pickled
    code that would run on this node."""
    return torch.load(io.BytesIO(data), weights_only=True)


def send_model(peer: str, state_dict, **fields):
    """POST a model's weights, plus string fields, to a peer's /receive_model."""
    resp = requests.post(f"http://{peer}/receive_model",
                         files={"file": ("model.pt", state_dict_to_bytes(state_dict))},
                         data={k: str(v) for k, v in fields.items()}, timeout=120)
    return resp.status_code == 200
