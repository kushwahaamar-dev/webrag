import hashlib, json, math, socket, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 64

def vec(text, normalize=False):
    h = hashlib.sha256(text.encode()).digest()
    v = [((h[i % 32] + i) % 97) / 97.0 - 0.5 for i in range(DIM)]
    if normalize:
        n = math.sqrt(sum(x * x for x in v)); v = [x / n for x in v]
    return v

class State:
    base = 0.04; per_item = 0.002; rtt = 0.0; normalize = False
    drop_on_call = None  # drop the Nth request (1-based) once
    calls = 0; items = 0; log = []; status_on_call = {}; hang_on_call = None; hang_s = 30; lock = threading.Lock(); dropped = False

def make_server():
    S = State
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with S.lock:
                S.calls += 1; n = S.calls
                drop = S.drop_on_call == n and not S.dropped
                if drop: S.dropped = True
            if drop:
                self.close_connection = True; self.connection.shutdown(socket.SHUT_RDWR); return
            if self.path == "/api/embeddings":
                items = [body["prompt"]]
            else:
                inp = body["input"]; items = [inp] if isinstance(inp, str) else inp
            with S.lock: S.log.append((self.path, list(items)))
            if S.hang_on_call == n: time.sleep(S.hang_s)
            code = S.status_on_call.get(n)
            if code:
                data = b'{"error":"mock"}'
                self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
                return
            with S.lock: S.items += len(items)
            time.sleep(S.rtt + S.base + S.per_item * len(items))
            if self.path == "/api/embeddings":
                out = {"embedding": vec(items[0], S.normalize)}
            else:
                out = {"embeddings": [vec(t, S.normalize) for t in items]}
            data = json.dumps(out).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, S
