"""Host-side gateway for network-less attempt containers.

Each container runs with ``--network=none`` and gets a directory with two Unix sockets mounted at /run/att:

- ``model.sock`` forwards raw TCP to the model server the attempt is assigned to (host:port).
- ``proxy.sock`` is an HTTP proxy (CONNECT and absolute-URI GET) that only reaches package registries, so builds and
  tests can fetch dependencies but the agent cannot reach the LAN, GitHub (upstream fixes) or the wider internet.

A forwarder inside the container (fwd.js, run with the mounted node) maps 127.0.0.1:8000 and 127.0.0.1:3128 onto
these sockets. Every proxy decision is appended to ``proxy.log`` next to the sockets.

Usage: gateway.py SOCKDIR MODEL_HOST MODEL_PORT  (runs until killed)
"""
import asyncio
import fnmatch
import os
import sys
import time

ALLOW = [
    # Go
    "proxy.golang.org", "sum.golang.org", "storage.googleapis.com", "golang.org", "go.dev", "dl.google.com",
    "gopkg.in", "go.googlesource.com", "go.uber.org", "google.golang.org", "k8s.io", "sigs.k8s.io",
    # Rust
    "crates.io", "index.crates.io", "static.crates.io", "static.rust-lang.org", "static.rust-lang.org",
    # Node / TypeScript
    "registry.npmjs.org", "registry.yarnpkg.com", "repo.yarnpkg.com", "*.npmjs.org", "nodejs.org",
    # .NET
    "api.nuget.org", "*.nuget.org", "globalcdn.nuget.org", "dotnetcli.azureedge.net", "builds.dotnet.microsoft.com",
    # Python (graders, tooling)
    "pypi.org", "files.pythonhosted.org",
    # Debian/Ubuntu packages
    "deb.debian.org", "security.debian.org", "archive.ubuntu.com", "security.ubuntu.com", "*.archive.ubuntu.com",
]


def allowed(host: str) -> bool:
    host = host.lower().rstrip(".")
    return any(fnmatch.fnmatch(host, pat) for pat in ALLOW)


async def pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def splice(r1, w1, r2, w2):
    await asyncio.gather(pipe(r1, w2), pipe(r2, w1))


def make_model_handler(host, port):
    async def handle(r, w):
        try:
            r2, w2 = await asyncio.open_connection(host, port)
        except OSError:
            w.close()
            return
        await splice(r, w, r2, w2)
    return handle


def make_proxy_handler(log):
    async def handle(r, w):
        try:
            head = await r.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
            w.close()
            return
        line = head.split(b"\r\n", 1)[0].decode("latin-1")
        try:
            method, target, _ = line.split(" ", 2)
        except ValueError:
            w.close()
            return
        if method == "CONNECT":
            host, _, port = target.rpartition(":")
            port = int(port or 443)
            rest = b""
        else:  # absolute-URI request: http://host[:port]/path
            if not target.startswith("http://"):
                w.close()
                return
            hostport = target[7:].split("/", 1)[0]
            host, _, port = hostport.partition(":")
            port = int(port or 80)
            rest = head
        ok = allowed(host)
        log.write(f"{time.strftime('%H:%M:%S')} {'ALLOW' if ok else 'DENY '} {method} {host}:{port}\n")
        log.flush()
        if not ok:
            w.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await w.drain()
            w.close()
            return
        try:
            r2, w2 = await asyncio.wait_for(asyncio.open_connection(host, port), 30)
        except (OSError, asyncio.TimeoutError):
            w.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await w.drain()
            w.close()
            return
        if method == "CONNECT":
            w.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await w.drain()
        else:
            w2.write(rest)
            await w2.drain()
        await splice(r, w, r2, w2)
    return handle


async def main(sockdir, mhost, mport):
    os.makedirs(sockdir, exist_ok=True)
    os.chdir(sockdir)  # bind relative names: AF_UNIX paths are capped at 108 bytes and run dirs of long task ids exceed it
    log = open("proxy.log", "a")
    paths = {name: name for name in ("model.sock", "proxy.sock")}
    for p in paths.values():
        if os.path.exists(p):
            os.unlink(p)
    s1 = await asyncio.start_unix_server(make_model_handler(mhost, mport), paths["model.sock"])
    s2 = await asyncio.start_unix_server(make_proxy_handler(log), paths["proxy.sock"])
    for p in paths.values():
        os.chmod(p, 0o777)
    async with s1, s2:
        await asyncio.gather(s1.serve_forever(), s2.serve_forever())


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3])))
