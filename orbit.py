"""ORBIT localhost launcher. Run python orbit.py --open from the repository root."""
import argparse
import csv
import errno
import http.client
import json
import logging
import os
import secrets
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'orbit_ui'
WEIGHTS = ROOT / 'outputs' / 'weights'
BIND = '127.0.0.1'
MAX_BYTES = 12 * 1024 * 1024
MAX_BATCH = 8
INSTANCE = secrets.token_hex(8)


def competition_ids():
    """Read only the ID column, preserving leading zeroes and official row order."""
    for filename in ('sample_submission.csv', 'test.csv'):
        try:
            with (ROOT / filename).open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f, strict=True)
                if (reader.fieldnames or []).count('image_id') != 1:
                    continue
                ids = []
                for row in reader:
                    value = row.get('image_id')
                    if not value or not value.strip() or len(ids) >= 1100:
                        break
                    ids.append(value)
                else:
                    if len(ids) == len(set(ids)) == 1100:
                        return ids
        except (OSError, UnicodeError, csv.Error):
            continue
    return []


SAMPLES = ['7a0eea445237', '4c3fe94fc4a9', 'f42050e83730', '8f7c1d59594b', '3772d3a31b72', '00256416b908']
ASSETS = {'/': ('index.html','text/html; charset=utf-8'), '/style.css': ('style.css','text/css'),
          '/app.js': ('app.js','text/javascript'), '/earth.js': ('earth.js','text/javascript'),
          **{f'/{n}.webp':(f'{n}.webp','image/webp') for n in ('day','lights','clouds')}}
STATUS = dict(app='orbit-local', instance=INSTANCE, ready=False, checking=True, folds={}, errors={}, version=0, samples=SAMPLES)
ENGINE = None
STOP = threading.Event()
BUSY = threading.Lock()
UPLOADS = threading.BoundedSemaphore(2)


def available_samples():
    samples = []
    for key in SAMPLES:
        try:
            stamp = (ROOT / 'test' / (key + '.jpg')).stat()
            if 0 < stamp.st_size <= MAX_BYTES:
                samples.append(key)
        except OSError:
            pass
    return samples


def public_status():
    current = STATUS
    folds = current.get('folds', {})
    return dict(current, folds=folds, samples=available_samples(), busy=BUSY.locked(),
                partial=current['ready'] and sum(map(len, folds.values())) < 25)


def publish(state, checking):
    global STATUS
    STATUS = dict(state, app='orbit-local', instance=INSTANCE, samples=SAMPLES, checking=checking)


def monitor():
    global ENGINE, STATUS
    try:
        if not (ROOT / 'outputs/folds.csv').is_file():
            STATUS = dict(STATUS, checking=False, preview=True, ready=False)
            return
        from src.orbit_engine import Ensemble
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        ENGINE = Ensemble(WEIGHTS)
        while not STOP.is_set():
            ENGINE.sync(publish)
            STOP.wait(4)
    except Exception as exc:
        logging.exception("Startup failed")
        error = "Check the local model files and restart Orbit."
        if isinstance(exc, (FileNotFoundError, PermissionError)):
            error = "Some project files are missing or inaccessible. Check the installation and restart Orbit."
        STATUS = dict(STATUS, ready=False, checking=False, fatal=error)


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    # SO_REUSEADDR can admit a second listening socket on Windows.
    allow_reuse_address = os.name != 'nt'

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    timeout = 20

    def log_message(self, fmt, *args):
        # Keep local requests and filenames out of the launcher and logs.
        pass

    def reply(self, value, status=200, mime='application/json'):
        data = value if isinstance(value,bytes) else json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        try:
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionError, TimeoutError):
            pass

    def allowed(self):
        if self.headers.get('Host') != self.server.local_host:
            self.reply({'error':'Local access only'},403)
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == '/api/status':
            return self.reply(public_status())
        if self.path == '/api/test-ids':
            return self.reply(competition_ids())
        if self.path in ASSETS:
            name,mime=ASSETS[self.path]
            path = WEB / name
        elif self.path in {f'/sample/{k}.jpg' for k in SAMPLES}:
            mime='image/jpeg'
            path=ROOT / 'test' / self.path.split('/')[-1]
        else:
            return self.reply({'error':'Not found'},404)
        try:
            data = path.read_bytes()
        except OSError:
            return self.reply({'error':'Local asset unavailable'},404)
        self.reply(data, mime=mime)

    def do_POST(self):
        if not self.allowed():
            return
        if self.path not in ('/api/predict', '/api/stop', '/api/copy-path'):
            return self.reply({'error':'Not found'},404)
        if (self.headers.get('Origin') != 'http://'+self.server.local_host or
                self.headers.get('X-Orbit') != 'local'):
            return self.reply({'error':'Use the local Orbit window'},403)
        if self.path == '/api/copy-path':
            # The full path is requested only by an explicit setup action.
            return self.reply({'folder': str(WEIGHTS)})
        if self.path == '/api/stop':
            if not BUSY.acquire(blocking=False):
                return self.reply({'error':'Finish the active prediction first.'},429)
            try:
                STOP.set()
                self.reply({'stopped':True})
            finally:
                # Request handlers run in a different thread from serve_forever.
                self.server.shutdown()
            return
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length', [])) != 1:
            return self.reply({'error':'Expected a known upload size.'},400)
        batch = self.headers.get('X-Orbit-Lengths')
        try:
            size = int(self.headers.get('Content-Length', 0))
            sizes = [int(n) for n in batch.split(',')] if batch is not None else [size]
        except ValueError:
            return self.reply({'error':'Invalid file lengths.'},400)
        if sum(sizes) != size or any(n <= 0 for n in sizes):
            return self.reply({'error':'Invalid file lengths.'},400)
        if not 1 <= len(sizes) <= MAX_BATCH or size > 2 * MAX_BYTES or max(sizes) > MAX_BYTES:
            return self.reply({'error':'Use up to 8 images, 12 MB each and 24 MB total.'},413)
        self.connection.settimeout(20)
        # Finish reading the bounded upload before any busy/error response.
        # Otherwise Windows may reset the connection mid-upload and the
        # browser never receives the JSON error or retryable 429.
        try:
            if not UPLOADS.acquire(blocking=False):
                # Drain overflow one block at a time to keep memory bounded.
                remaining = size
                while remaining:
                    block = self.rfile.read(min(65536, remaining))
                    if not block:
                        return
                    remaining -= len(block)
                return self.reply({'error':'Another upload is in progress.'}, 429)
            try:
                payload = self.rfile.read(size)
            finally:
                UPLOADS.release()
        except TimeoutError:
            return self.reply({'error':'Upload timed out. Try again.'},408)
        except ConnectionError:
            return
        if len(payload) != size:
            return self.reply({'error':'Incomplete upload. Try again.'},400)
        current = STATUS
        if STOP.is_set() or not current['ready'] or current['checking']:
            return self.reply({'error':'Weights are being checked. See Models.'},503)
        if not BUSY.acquire(blocking=False):
            return self.reply({'error':'Another image is being analyzed. Try again shortly.'},429)
        try:
            from src.orbit_engine import ImageProblem, tf, prepare
            start=time.perf_counter()
            images, offset = [], 0
            for index, length in enumerate(sizes):
                try:
                    images.append(prepare(payload[offset:offset+length]))
                    offset += length
                except ImageProblem as exc:
                    return self.reply({'index': index, 'error': str(exc)}, 400)
                except tf.errors.ResourceExhaustedError:
                    return self.reply({'error':'Not enough memory. Resize the image and try again.'},503)
                except (tf.errors.InvalidArgumentError, ValueError):
                    return self.reply({'index':index, 'error':'Image could not be read. Try exporting it as a new JPG or PNG.'},400)
            outputs, scores, meta = ENGINE.predict(tf.stack(images))
            common = dict(folds=meta['folds'], version=meta['version'], alternate=meta['alternate'],
                          instance=INSTANCE, classes=meta['classes'], seconds=round(time.perf_counter()-start,2))
            if batch is not None:
                self.reply(dict(common, scores=scores.tolist()))
            else:
                self.reply(dict(common, scores=scores[0].tolist(),
                                votes={k:v[0].tolist() for k,v in outputs.items()}))
        except Exception:
            logging.exception("Inference failed")
            self.reply({'error':'Analysis failed. Check Models and try again.'},500)
        finally:
            BUSY.release()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8766)
    parser.add_argument('--open',action='store_true')
    args=parser.parse_args()
    os.chdir(ROOT)
    dll=Path(sys.executable).parent.parent/'bin'
    if os.name=='nt' and dll.is_dir():
        os.environ['PATH']=str(dll)+os.pathsep+os.environ['PATH']
        dll_handle=os.add_dll_directory(str(dll))
    os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH','true')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS','4')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
    url=f'http://{BIND}:{args.port}/'
    try:
        server=LocalServer((BIND,args.port),Handler)
    except OSError as exc:
        # Windows may report WSAEACCES for an existing exclusive listener.
        if exc.errno != errno.EADDRINUSE and getattr(exc, 'winerror', None) not in (10013, 10048):
            raise
        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with local.open(url+'api/status', timeout=3) as response:
                existing = json.loads(response.read(65536))
            if not isinstance(existing, dict) or existing.get('app') != 'orbit-local':
                raise ValueError('Not Orbit')
        except (OSError, ValueError, http.client.HTTPException):
            parser.error(f'Port {args.port} is unavailable. Close the other app or choose another --port.')
        if args.open:
            webbrowser.open(url)
        return
    server.local_host=f'{BIND}:{server.server_port}'
    url=f'http://{server.local_host}/'
    try:
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        log = 'orbit.log' if args.port == 8766 else f'orbit-{args.port}.log'
        logging.basicConfig(filename=WEIGHTS.parent / log, filemode='w',
                            level=logging.INFO, encoding='utf-8', format='%(asctime)s %(message)s')
    except OSError:
        logging.basicConfig(level=logging.ERROR)
    if sys.stdout is not None:
        print('ORBIT at',url,'| Ctrl+C to stop.',flush=True)
    threading.Thread(target=monitor,daemon=True).start()
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STOP.set()
        server.server_close()


def start():
    if sys.stderr is not None:
        return main()
    # pythonw has no console. Keep startup diagnostics separate from the UI.
    try:
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        sys.stderr = (WEIGHTS.parent / 'orbit.err').open('a', encoding='utf-8', buffering=1)
        main()
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not exc.code:
            return
        if sys.stderr is not None:
            import traceback
            traceback.print_exc()
        if os.name == 'nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,
                'Orbit could not start. Check outputs/orbit.err in the project folder.', 'Orbit', 0x10)
        raise SystemExit(1)


if __name__=='__main__':
    start()
