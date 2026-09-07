import io
import ipaddress
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

from config import settings
from fastapi import HTTPException

FETCH_TIMEOUT_S = 10

# urllib's `timeout` is a per-socket-operation timeout, not a deadline: every recv
# that returns a byte restarts it. A server dripping one byte every 9 s therefore
# holds the connection open indefinitely under FETCH_TIMEOUT_S = 10.
#
# This bounds the whole fetch instead. It is checked between reads, so the true
# worst case is this plus one socket timeout -- 30 s, not 20. Bounded is the point;
# unbounded was the bug.
FETCH_DEADLINE_S = 20
CHUNK = 64 * 1024


def max_upload_bytes() -> int:
    return settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024


def assert_declared_size(content_length: str | None) -> None:
    """Refuse an oversized upload from its header, before a byte of it is read."""
    if not content_length:
        return
    try:
        declared = int(content_length)
    except ValueError:
        return
    if declared > max_upload_bytes():
        raise HTTPException(413, "Image too large.")


def load_image_from_bytes(data: bytes):
    from PIL import Image

    if not data:
        raise HTTPException(400, "Empty image payload.")

    if len(data) > max_upload_bytes():
        raise HTTPException(413, "Image too large.")

    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file.") from None

    max_dim = settings.MAX_IMAGE_DIMENSION
    if max_dim and (image.width > max_dim or image.height > max_dim):
        image.thumbnail((max_dim, max_dim))

    return image


def assert_fetchable_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(400, "Only http and https URLs are supported.")
    if not parsed.hostname:
        raise HTTPException(400, "URL has no host.")

    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 0, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise HTTPException(400, "Could not resolve host.") from None

    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_reserved
            or address.is_multicast
            or address.is_unspecified
        ):
            raise HTTPException(400, "Refusing to fetch from a non-public address.")


class ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-check the address on every hop.

    Checking only the URL the caller supplied leaves the check trivially bypassed:
    a public host that answers 302 with a Location of 169.254.169.254 is fetched
    anyway, because urllib follows redirects without asking again.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        assert_fetchable_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(ValidatingRedirectHandler)


def _read_within(remote, max_bytes: int, deadline: float) -> bytes:
    """Read up to max_bytes + 1, giving up at the deadline rather than per recv."""
    chunks: list[bytes] = []
    total = 0
    while total <= max_bytes:
        if time.monotonic() > deadline:
            raise HTTPException(504, "The image took too long to fetch.")
        chunk = remote.read(min(CHUNK, max_bytes + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def fetch_image_bytes(url: str) -> bytes:
    assert_fetchable_url(url)
    max_bytes = max_upload_bytes()
    deadline = time.monotonic() + FETCH_DEADLINE_S

    try:
        with opener().open(url, timeout=FETCH_TIMEOUT_S) as remote:
            declared = remote.headers.get("Content-Length")
            if declared and int(declared) > max_bytes:
                raise HTTPException(413, "Image too large.")
            data = _read_within(remote, max_bytes, deadline)
    except HTTPException:
        raise
    except urllib.error.HTTPError as exc:
        raise HTTPException(status_code=exc.code, detail=f"Could not fetch image: {exc}") from exc
    except Exception as exc:
        raise HTTPException(400, f"Could not fetch image: {exc}") from exc

    if len(data) > max_bytes:
        raise HTTPException(413, "Image too large.")
    return data
