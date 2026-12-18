"""Windows DPAPI vault or a single-process memory store for loopback-only Compose."""
import ctypes
import hashlib
from ipaddress import IPv4Address
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, HTTPException, Request

from app.config import settings

router = APIRouter()
KEY = re.compile(r"sk-or-v1-[0-9a-f]{64}")
MODEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,140}")


def vault_path():
    project = hashlib.sha256(str(Path(__file__).resolve().parent).lower().encode()).hexdigest()[:16]
    return Path(os.environ["LOCALAPPDATA"]) / "PromptLineageLab" / project / "openrouter.bin"


class Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def protect(data: bytes, decrypt=False) -> bytes:
    # DPAPI, user scope, UI forbidden. No plaintext fallback.
    lib = ctypes.WinDLL("crypt32", use_last_error=True)
    call = lib.CryptUnprotectData if decrypt else lib.CryptProtectData
    buf = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.addressof(buf))
    result = Blob()
    if not call(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError("DPAPI")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.data))


_session_key: str | None = None


def _bridge_gateway():
    """Docker port forwarding typically arrives from the default IPv4 gateway."""
    try:
        for line in Path("/proc/net/route").read_text(encoding="ascii").splitlines()[1:]:
            fields = line.split()
            if fields[1] == "00000000" and int(fields[3], 16) & 2:
                return str(IPv4Address(bytes.fromhex(fields[2])[::-1]))
    except (OSError, ValueError, IndexError):
        pass
    return None


def read_key():
    if settings.promptlab_container:
        if _session_key is None:
            raise ValueError("No key configured")
        return _session_key
    value = protect(vault_path().read_bytes(), decrypt=True).decode("ascii")
    if not KEY.fullmatch(value):
        raise ValueError("Invalid credential")
    return value


def status():
    if settings.promptlab_container:
        return {"supported": True, "configured": _session_key is not None, "temporary": True}
    supported = sys.platform == "win32" and bool(os.environ.get("LOCALAPPDATA"))
    return {"supported": supported, "configured": supported and vault_path().is_file()}


def local(request: Request, action: str):
    host = request.headers.get("host", "").lower()
    peer = request.client.host if request.client else None
    allowed = peer in ("127.0.0.1", "::1")
    if not allowed and settings.promptlab_container and peer:
        allowed = peer == _bridge_gateway()
    if (not allowed
            or not re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?", host)
            or request.headers.get("origin", f"{request.url.scheme}://{host}") != f"{request.url.scheme}://{host}"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or "x-forwarded-for" in request.headers or "forwarded" in request.headers
            or request.headers.get("x-promptlab") != action):
        raise HTTPException(403, "Доступ к облаку разрешён только из локального приложения.")


@router.get("/api/cloud/openrouter")
@router.put("/api/cloud/openrouter")
@router.delete("/api/cloud/openrouter")
async def credentials(request: Request):
    global _session_key
    local(request, "settings")
    if request.method == "GET":
        return status()
    if not status()["supported"]:
        raise HTTPException(409, "Для хранения ключа нужен профиль Windows.")
    try:
        if request.method == "DELETE":
            if settings.promptlab_container:
                _session_key = None
            else:
                vault_path().unlink(missing_ok=True)
        else:
            if (request.headers.get("content-type", "").split(";")[0] != "application/json"
                    or not 0 < int(request.headers.get("content-length", 0)) <= 512):
                raise HTTPException(400, "Ожидается JSON с ключом OpenRouter.")
            body = await request.json()
            key = body.get("key") if isinstance(body, dict) else None
            if not isinstance(key, str) or not KEY.fullmatch(key.strip()):
                raise HTTPException(422, "Проверьте формат ключа OpenRouter (sk-or-v1- и 64 символа hex).")
            if settings.promptlab_container:
                _session_key = key.strip()
                return status()
            path = vault_path()
            encrypted = protect(key.strip().encode("ascii"))
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(encrypted)
            try:
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Проверьте формат запроса.") from None
    except OSError:
        raise HTTPException(503, "Не удалось изменить локальное хранилище Windows.") from None
    return status()


def authorize(request, config, child=False):
    if config.provider != "openrouter":
        return
    local(request, "run-openrouter")
    if settings.promptlab_mock_ollama:
        raise HTTPException(409, "Облако отключено в тестовом режиме.")
    if not MODEL.fullmatch(config.model) or config.model.lower().startswith("sk-") or "/sk-" in config.model.lower() or len(config.model) > 180:
        raise HTTPException(422, "Введите ID модели OpenRouter в формате автор/модель.")
    versions = 1 if child or config.optimizer == "none" else 5 if config.optimizer == "manual_evolution" else 2
    minimum = versions * (config.dev_size + config.test_size)
    if minimum > config.cloud_max_requests:
        raise HTTPException(422, f"Только на оценку нужно не менее {minimum} запросов. Уменьшите выборку или измените лимит.")
    try:
        read_key()
    except (KeyError, ValueError, OSError, AttributeError):
        raise HTTPException(409, "Сохраните ключ OpenRouter в разделе «Облако».") from None
