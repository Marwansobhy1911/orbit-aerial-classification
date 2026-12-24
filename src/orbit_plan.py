"""Cache only the inference graphs built by this installation, never model weights."""
import base64
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

import tensorflow as tf

SOURCE = Path(__file__).resolve().parent
# Graphs are executable. Keep them with trusted runtime files, never in the
# folder where users drop model downloads. A read-only installation works too.
CACHE = SOURCE.parent / "outputs" / "orbit-cache"


def fingerprint():
    key = hashlib.sha256(tf.__version__.encode())
    key.update(tf.keras.mixed_precision.global_policy().name.encode())
    for name in ("orbit_plan", "orbit_engine", "models", "dataset", "convnext", "hybrid_vit"):
        key.update((SOURCE / (name + ".py")).read_bytes())
    return key.digest()


def save(name, network):
    """Save a verified trace. All fold tensors are arguments of the function."""
    temp = None
    try:
        fn = network.forward.get_concrete_function()
        handles = {v.handle.ref(): i for i, v in enumerate(network.weights)}
        data = dict(inputs=[v.name for v in fn.inputs], output=fn.outputs[0].name,
                    indices=[handles[v.ref()] for v in fn.captured_inputs],
                    specs=[(v.shape.as_list(), v.dtype.name) for v in network.weights],
                    layers=network.layers,
                    graph=base64.b64encode(fn.graph.as_graph_def().SerializeToString()).decode('ascii'))
        body = json.dumps(data, separators=(',', ':')).encode()
        digest = hashlib.sha256(fingerprint() + name.encode() + body).digest()
        CACHE.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
            temp = Path(f.name)
            f.write(digest + body)
        os.replace(temp, CACHE / (name + '.plan'))
    except Exception as exc:
        logging.info("Skipping optional %s graph cache: %s", name, exc)
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def restore(name):
    """Rebind a local trace to fresh variables. Keras handles any cache miss."""
    try:
        content = (CACHE / (name + '.plan')).read_bytes()
        body = content[32:]
        if hashlib.sha256(fingerprint() + name.encode() + body).digest() != content[:32]:
            return None
        data = json.loads(body)
        graph = tf.compat.v1.GraphDef()
        graph.ParseFromString(base64.b64decode(data['graph'], validate=True))
        specs = [tf.TensorSpec(shape, dtype) for shape, dtype in data['specs']]
        variables = [tf.Variable(tf.zeros(s.shape, s.dtype), trainable=False) for s in specs]

        def imported(batch, *weights):
            handles = [tf.identity(variables[i].handle) for i in data['indices']]
            inputs = dict(zip(data['inputs'], [batch, *weights, *handles], strict=True))
            return tf.compat.v1.import_graph_def(
                graph, input_map=inputs, return_elements=[data['output']], name="")[0]

        image = tf.TensorSpec((None, 256, 256, 3), tf.float32)
        fn = tf.compat.v1.wrap_function(imported, [image, *specs])
        logging.info("Reused %s inference graph", name)
        return data['layers'], variables, lambda batch, weights: fn(batch, *weights)
    except FileNotFoundError:
        return None
    except Exception as exc:
        logging.info("Rebuilding %s inference graph: %s", name, exc)
        return None
