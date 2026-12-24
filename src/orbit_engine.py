"""Local inference for ORBIT. Only inference variables are loaded, never optimizer state."""
import csv
import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

from src import orbit_plan
from src.dataset import CLASSES
from src.models import get_model

ROOT = Path(__file__).resolve().parents[1]
# Mean of the five held-out weight searches in src/ensemble_search.py, in training order.
BLEND = dict(vgg=.24203851, resnet=.26588913, multiscale_se=.31070132,
             convnext=.10376837, hybrid_vit=.07760266)
ATTENTION_PARTS = ("query_dense", "key_dense", "value_dense", "output_dense")


def read_weights(net, path):
    """Read Keras 3 numeric variables in the TF 2.10 layer order or legacy VGG H5."""
    with h5py.File(path, "r") as h:
        if "layers" not in h:
            if "layer_names" not in h.attrs:
                raise ValueError("Expected a Keras weights file")
            # Read once in Keras save order, without assigning the whole
            # model and copying all variables back to the CPU.
            values = [h[n][k][()] for n in h.attrs['layer_names']
                      for k in h[n].attrs['weight_names']]
        else:
            counts, values = {}, []
            for name in net.layers:
                key = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
                key = {"conv2_d": "conv2d", "depthwise_conv2_d": "depthwise_conv2d"}.get(key, key)
                index = counts.get(key, 0)
                counts[key] = index + 1
                slug = key + (f"_{index}" if index else "")
                group = h["layers"][slug]
                groups = ([group[part]["vars"] for part in ATTENTION_PARTS]
                          if name == "MultiHeadAttention" else [group["vars"]])
                values.extend(g[str(j)][()] for g in groups for j in range(len(g)))
    if len(values) != len(net.weights):
        raise ValueError("Unexpected number of model weights")
    for var, a in zip(net.weights, values):
        if var.shape != a.shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid weights for {var.name}")
    return tuple(tf.convert_to_tensor(a, dtype=w.dtype) for a, w in zip(values, net.weights))


class ImageProblem(ValueError):
    """A user-facing validation error. Never put exception details here."""


def _visible_png(raw):
    # The preview uses the same opaque background. Prevent invisible RGB data
    # from influencing the classifier. Work in strips to bound intermediate RAM.
    offset = 8
    while offset + 12 <= len(raw):
        kind = raw[offset+4:offset+8]
        if kind == b'acTL':
            raise ImageProblem("Use a still PNG instead of an animated PNG.")
        if kind == b'IDAT':
            break
        offset += int.from_bytes(raw[offset:offset+4], 'big') + 12
    rgba = tf.io.decode_png(raw, channels=4).numpy()
    alpha = rgba[:, :, 3]
    if not alpha.any():
        raise ImageProblem("This PNG is completely transparent. Choose a visible image.")
    rgb = rgba[:, :, :3]
    if alpha.min() != 255:
        bg = np.array([7, 16, 28], dtype=np.uint16)
        for start in range(0, len(rgb), 128):
            part = rgb[start:start + 128]
            a = alpha[start:start + 128, :, None].astype(np.uint16)
            part[:] = (part * a + bg * (255 - a) + 127) // 255
    return tf.convert_to_tensor(np.ascontiguousarray(rgb))


def prepare(raw):
    """Bound decoded dimensions and match the shared RGB test pipeline."""
    jpeg = raw.startswith(b"\xff\xd8\xff")
    if jpeg:
        height, width, _ = tf.io.extract_jpeg_shape(raw).numpy()
    elif len(raw) >= 24 and raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[12:16] == b"IHDR":
        width, height = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    else:
        raise ImageProblem("Choose a readable JPG or PNG file.")
    if max(width, height) > 16384:
        raise ImageProblem("Resize the longest side to 16,384 pixels or less.")
    if not 0 < int(width) * int(height) <= 25_000_000:
        raise ImageProblem("Choose an image up to 25 megapixels.")
    with tf.device('/CPU:0'):
        x = tf.io.decode_jpeg(raw, channels=3) if jpeg else _visible_png(raw)
        if (height, width) != (256, 256):
            x = tf.cast(tf.image.resize(x, [256, 256]), tf.uint8)
        return tf.cast(x, tf.float32) / 255.


class Network:
    """One traced inference graph per architecture, shared by its resident fold tensors."""
    def __init__(self, name, use_cache=True):
        self.folds = {}
        plan = orbit_plan.restore(name) if use_cache else None
        self.cached = plan is not None
        if plan is not None:
            self.layers, self.weights, self.forward = plan
            return

        model = get_model(name)
        self.layers = [type(layer).__name__ for layer in model.layers if layer.weights]
        self.weights = model.weights
        specs = tuple(tf.TensorSpec(v.shape, v.dtype) for v in self.weights)

        @tf.function(input_signature=[tf.TensorSpec((None, 256, 256, 3), tf.float32), specs],
                     autograph=False)
        def forward(batch, weights):
            for v, tensor in zip(model.weights, weights):
                v.assign(tensor)
            return model(batch, training=False)
        self.forward = forward

    def run(self, batch, params):
        pred = self.forward(batch, params).numpy()
        if (pred.shape != (len(batch), len(CLASSES)) or not np.isfinite(pred).all()
                or np.any(pred < 0) or not np.allclose(pred.sum(axis=1), 1, atol=1e-4)):
            raise ValueError("Invalid prediction")
        return pred

    def predict(self, batch):
        return np.mean([self.run(batch, params) for params in self.folds.values()], axis=0)


def combine(probs):
    if probs.keys() != BLEND.keys():
        raise ValueError("All five architectures are required")
    return np.sum([BLEND[name] * probs[name] for name in BLEND], axis=0)


def signature(path):
    try:
        s = path.stat()
        return s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino
    except FileNotFoundError:
        return None


class Ensemble:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = threading.Lock()
        self.nets = {}
        self.seen = {}
        self.retries = {}
        self.errors = {}
        self.version = 0
        self.first_scan = True
        self.audit = {}
        self.alternate = set()
        try:
            checks = json.loads((ROOT / "src/orbit_convnext.json").read_text(encoding="utf-8"))
            self.alternate_checks = checks if isinstance(checks, dict) else {}
        except (OSError, ValueError):
            logging.debug("Using standard ConvNeXt references")
            self.alternate_checks = {}
        gpus = tf.config.list_physical_devices("GPU")
        self.device = "CPU"
        if gpus:
            gpu = gpus[0]
            tf.config.set_visible_devices(gpu, "GPU")
            tf.config.experimental.set_memory_growth(gpu, True)
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            self.device = "GPU"
        logging.info("Execution on %s", self.device)
        with (ROOT/"outputs/folds.csv").open(encoding="utf-8-sig") as h:
            self.rows = list(csv.DictReader(h))

    def probe(self, name, i, net, params):
        # Check the predicted vectors, not just the winning label. A renamed fold must fail.
        reference = np.load(ROOT/"outputs/oof_preds"/(name+".npy"), allow_pickle=False)
        ids = np.array([j for j, row in enumerate(self.rows) if int(row["fold"]) == i])
        chosen = ids[np.argsort(reference[ids].max(axis=1))[:6]]
        images = [ROOT/"Data"/(self.rows[j]["image_id"]+".jpg") for j in chosen]
        if not all(p.is_file() for p in images):
            raise ValueError("Local verification images missing in Data/")
        target = reference[chosen]
        alternate = False
        if name == "convnext":
            path = self.folder / f"{name}_fold{i}.weights.h5"
            check = self.alternate_checks.get(path.name)
            if isinstance(check, dict) and hashlib.sha256(path.read_bytes()).hexdigest() == check.get("sha256"):
                if [p.stem for p in images] != check["ids"]:
                    raise ValueError("Probe images changed")
                target = np.array(check["probs"])
                alternate = True
        actual = net.run(tf.stack([prepare(p.read_bytes()) for p in images]), params)
        error = float(np.abs(target-actual).mean())
        logging.info("%s fold %d verification MAE %.6f", name, i, error)
        if not np.isfinite(error) or error > .008:
            raise ValueError("Does not match this fold's saved predictions")
        return error, alternate

    def current(self):
        folds = {n: sorted(self.nets[n].folds) if n in self.nets else [] for n in BLEND}
        return dict(folds=folds, errors=dict(self.errors), version=self.version, alternate=sorted(self.alternate),
                    ready=all(folds.values()), weights=BLEND, classes=CLASSES)

    def refresh(self, name, i, notify=None):
        path = self.folder / f"{name}_fold{i}.weights.h5"
        net = self.nets.get(name)
        active = net is not None and i in net.folds
        stamp = None
        try:
            stamp = signature(path)
            if stamp == self.seen.get(path):
                if path not in self.retries:
                    return False
                if active and self.retries[path][0] is None:
                    # A transient stat error cleared without a change on disk.
                    self.errors.pop(path.name, None)
                    self.retries.pop(path, None)
                    return True
            if stamp is None:
                if active:
                    del net.folds[i]
                    self.version += 1
                self.audit.pop(path.name, None)
                self.seen.pop(path, None)
                self.alternate.discard(path.name)
            else:
                failed, attempts, retry_at = self.retries.get(path, (None, 0, 0))
                if stamp == failed and time.monotonic() < retry_at:
                    return False
                if notify is not None:
                    notify(self.current(), True)
                if net is None:
                    net = self.nets[name] = Network(name)
                try:
                    params = read_weights(net, path)
                    error, alternate = self.probe(name, i, net, params)
                except Exception:
                    if net.folds or not net.cached:
                        raise
                    # Retry the first probe with a fresh trace if a cached
                    # graph is unusable on this device or runtime.
                    logging.info("Retrying %s without its graph cache", name)
                    net = self.nets[name] = Network(name, use_cache=False)
                    params = read_weights(net, path)
                    error, alternate = self.probe(name, i, net, params)
                if signature(path) != stamp:
                    raise OSError("File still being copied")
                if not net.folds and not net.cached:
                    orbit_plan.save(name, net)
                # Publish only a fully verified replacement.
                net.folds[i] = params
                self.audit[path.name] = error
                self.seen[path] = stamp
                self.version += 1
                self.alternate.discard(path.name)
                if alternate:
                    self.alternate.add(path.name)
            self.errors.pop(path.name, None)
            self.retries.pop(path, None)
            return True
        except Exception as exc:
            failed, attempts, _ = self.retries.get(path, (None, 0, 0))
            attempts = attempts + 1 if failed == stamp else 1
            delay = min(60, 4 * 2 ** min(attempts - 1, 4))
            # An incomplete Windows copy may already have its final size and mtime.
            self.retries[path] = stamp, attempts, time.monotonic() + delay
            if isinstance(exc, FileNotFoundError) or "verification images missing" in str(exc):
                msg = "Restore the local verification images and reference predictions."
            elif isinstance(exc, PermissionError):
                msg = "File is locked. Orbit will retry."
            else:
                msg = "File not verified. Check the fold and wait for copying to finish."
            if active:
                msg += " Using the previous verified version."
            if self.errors.get(path.name) != msg:
                logging.warning("Skipped %s: %s", path.name, exc)
            self.errors[path.name] = msg
            return True

    def sync(self, publish):
        with self.lock:
            # Count the files present at launch, not missing folds. Continue
            # checking every slot so a new file can appear during the scan.
            pending = set()
            if self.first_scan:
                try:
                    files = {p.name for p in self.folder.iterdir()}
                    pending = {(n, i) for n in BLEND for i in range(5)
                               if f"{n}_fold{i}.weights.h5" in files}
                except OSError:
                    pass
            total = len(pending)

            def progress(state, checking):
                if total and pending:
                    state["loading"] = dict(done=total - len(pending), total=total, model=name)
                publish(state, checking)

            for name in BLEND:
                for i in range(5):
                    if self.refresh(name, i, progress):
                        progress(self.current(), True)
                    pending.discard((name, i))
            self.first_scan = False
            publish(self.current(), False)

    def predict(self, batch):
        # The traced functions assign the selected fold. Never interleave two requests.
        with self.lock:
            if not self.current()["ready"]:
                raise RuntimeError("Missing a valid model. Open Models to check weights.")
            probs = {n:self.nets[n].predict(batch) for n in BLEND}
            return probs, combine(probs), self.current()
