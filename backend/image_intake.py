import io
import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request

from config import settings
from fastapi import HTTPException

FETCH_TIMEOUT_S = 10


def load_image_from_bytes(data: bytes):
    from PIL import Image

    if not data:
        raise HTTPException(400, "Empty image payload.")

    if len(data) > settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024:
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


def fetch_image_bytes(url: str) -> bytes:
    assert_fetchable_url(url)
    max_bytes = settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024

    try:
        with opener().open(url, timeout=FETCH_TIMEOUT_S) as remote:
            declared = remote.headers.get("Content-Length")
            if declared and int(declared) > max_bytes:
                raise HTTPException(413, "Image too large.")
            data = remote.read(max_bytes + 1)
    except HTTPException:
        raise
    except urllib.error.HTTPError as exc:
        raise HTTPException(status_code=exc.code, detail=f"Could not fetch image: {exc}") from exc
    except Exception as exc:
        raise HTTPException(400, f"Could not fetch image: {exc}") from exc

    if len(data) > max_bytes:
        raise HTTPException(413, "Image too large.")
    return data
