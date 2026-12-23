"""Short-lived authenticated OpenShell-to-loopback connection for one agent call."""
from contextlib import contextmanager
import hmac
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import threading

from assistant import vllm

NETWORK = ipaddress.ip_network("172.30.110.0/24")
ADDRESS = (str(NETWORK[1]), 18001)
MAX_BODY = 2 * 1024 * 1024


class Bridge(ThreadingHTTPServer):
    def verify_request(self, request, client_address):
        return ipaddress.ip_address(client_address[0]) in NETWORK


class InferenceRequest(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def authorized(self):
        headers = self.headers.get_all("Authorization", [])
        if len(headers) != 1 or not hmac.compare_digest(headers[0].encode(), self.server.bearer):
            self.send_error(401)
            return False
        if "Transfer-Encoding" in self.headers or "Upgrade" in self.headers:
            self.send_error(400)
            return False
        return True

    def do_GET(self):
        if self.authorized():
            if self.path != "/v1/models":
                return self.send_error(404)
            self.forward("/v1/models", None)

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or not sizes[0].isascii() or not sizes[0].isdigit() or len(sizes[0]) > 8:
            return self.send_error(400)
        size = int(sizes[0])
        if not 0 < size <= MAX_BODY:
            return self.send_error(413)
        body = self.rfile.read(size)
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            return self.send_error(400)
        if len(body) != size or not isinstance(data, dict) or data.get("model") != vllm.MODEL:
            return self.send_error(400)
        self.forward("/v1/chat/completions", body)

    def forward(self, path, body):
        # Build new headers. No upstream credentials, cookies, proxies or redirects.
        conn = HTTPConnection(vllm.HOST, vllm.PORT, timeout=230)
        started = False
        try:
            conn.request(self.command, path, body, {"Content-Type": "application/json"})
            with conn.getresponse() as answer:
                if 300 <= answer.status < 400:
                    return self.send_error(502)
                self.send_response(answer.status)
                self.send_header("Content-Type", answer.getheader("Content-Type", "application/json"))
                self.send_header("Connection", "close")
                self.end_headers()
                started = True
                # OpenClaw can consume server-sent events as tokens arrive.
                while chunk := answer.read1(65536):
                    self.wfile.write(chunk)
        except (OSError, HTTPException):
            if not started:
                self.send_error(502)
        finally:
            conn.close()


@contextmanager
def serve(key):
    try:
        server = Bridge(ADDRESS, InferenceRequest)
    except OSError as error:
        raise ValueError("Cannot bind the Docker bridge. Check ./lab nemo status and port 18001.") from error
    with server:
        server.bearer = ("Bearer " + key).encode()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join()
