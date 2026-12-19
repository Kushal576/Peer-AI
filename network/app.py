import copy
import os
import threading
import time

import requests
from flask import Flask, jsonify, request

from network.client import state_dict_from_bytes
from network.node import Aggregator, Trainer, peers_from_env

app = Flask(__name__)

# Peers by role, read from TRAINING_PEERS and AGGREGATING_PEERS ("ip:port,...").
peers = peers_from_env()

_node = None
_node_lock = threading.Lock()


def node():
    """This process's Trainer or Aggregator, built on first use (loads MNIST)."""
    global _node
    with _node_lock:
        if _node is None:
            _node = Aggregator(peers) if os.getenv("TYPE") == "aggregating" else Trainer(peers)
    return _node


@app.route('/receive_model', methods=['POST'])
def receive_model():
    """Aggregator: a local update from a training node.
    Training node: a new global model, which starts local training."""
    state_dict = state_dict_from_bytes(request.files['file'].read())
    fields = request.form.to_dict()
    if os.getenv('TYPE') == 'aggregating':
        status = node().on_local_model(state_dict, fields)
    else:
        status = node().on_global_model(state_dict, fields)
    return jsonify({"status": status})


@app.route('/start_train', methods=['POST'])
def start_train():
    """Start training: JSON with optimizer ("sgd" or "adagrad"), learning_rate,
    epoch (local epochs per round), rounds, batch_size and, optionally,
    dp_noise and dp_clip. Any node passes the request on to the aggregator."""
    params = {"optimizer": "sgd", "learning_rate": 0.05, "epoch": 1, "rounds": 10, "batch_size": 32}
    params.update(request.get_json(force=True) or {})
    if os.getenv('TYPE') != 'aggregating':
        resp = requests.post(f"http://{peers['aggregating'][0]}/start_train", json=params, timeout=30)
        return jsonify(resp.json()), resp.status_code
    threading.Thread(target=node().start, args=(params,), daemon=True).start()
    return jsonify({"message": "Started training in all the training nodes."})


@app.route('/status', methods=['GET'])
def status():
    if os.getenv('TYPE') != 'aggregating':
        return jsonify({"message": "Only the aggregating node keeps the training history."}), 400
    return jsonify(node().status())


# Endpoint to join the peer network
@app.route('/join', methods=['POST'])
def join_network():
    own = f"{os.getenv('IP')}:{os.getenv('PORT')}"
    for role in peers:
        for p in peers[role]:
            if p != own:
                requests.post(f"http://{p}/add", json={"peer": own, "type": os.getenv("TYPE")}, timeout=10)
    return jsonify({"peers": peers})


@app.route("/add", methods=['POST'])
def add():
    peer = request.json.get('peer')
    _type = str(request.json.get('type'))
    if _type not in peers:
        return jsonify({"message": f"Unknown peer type {_type}"}), 400
    if peer not in peers[_type]:
        peers[_type].append(peer)
    return jsonify({"message": f"Added peer {peer} to node"})


# Function to periodically check peer availability
def check_peer_availability():
    """Every 10 s, ping each known peer and drop those that do not answer."""
    while True:
        time.sleep(10)
        for role in peers:
            for peer in copy.copy(peers[role]):
                try:
                    ok = requests.get(f"http://{peer}/ping", timeout=5).status_code == 200
                except requests.RequestException:
                    ok = False
                if not ok:
                    peers[role].remove(peer)
                    print(f"{peer} removed from network")


# Endpoint for peers to ping and check availability
@app.route('/ping', methods=["GET"])
def ping():
    """
    returns status = OK if gets message
    required to check if the server is online
    """
    return jsonify({"status": "OK"})
