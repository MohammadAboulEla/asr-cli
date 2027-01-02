from __future__ import annotations

import base64
import email.utils
import hashlib
import hmac
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import quote, urljoin

import requests

VALID_PROVIDERS = ("auto", "google", "microsoft", "bing")
DEFAULT_FALLBACK_ORDER = ("google", "microsoft", "bing")

_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class TranslationError(RuntimeError):
    """Raised when a translation provider fails or returns an invalid response."""


@dataclass(slots=True)
class TranslationResult:
    text: str
    provider: str
    source_lang: str
    target_lang: str
    elapsed_sec: float


def _map_ms_lang(code: str) -> str:
    if code.lower() == "zh-cn":
        return "zh-Hans"
    return code


def _split_chunks(text: str, max_length: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    total = len(text)
    while start < total:
        remaining = total - start
        if remaining <= max_length:
            chunks.append(text[start:])
            break
        end = start + max_length
        split_at = text.rfind("\n", start, end)
        if split_at <= start:
            split_at = text.rfind(". ", start, end)
        if split_at <= start:
            split_at = text.rfind(" ", start, end)
        if split_at <= start:
            split_at = end
        else:
            split_at += 1
        chunks.append(text[start:split_at].strip())
        start = split_at
    return chunks


class BaseTranslator(ABC):
    id: str

    @abstractmethod
    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        timeout: float = 10.0,
    ) -> str:
        """Translate text from source_lang to target_lang."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying HTTP resources."""


class MicrosoftTranslator(BaseTranslator):
    id = "microsoft"
    _ENDPOINT_HOST = "api.cognitive.microsofttranslator.com"
    _PRIVATE_KEY = bytes(
        [
            0xA2, 0x29, 0x3A, 0x3D, 0xD0, 0xDD, 0x32, 0x73,
            0x97, 0x7A, 0x64, 0xDB, 0xC2, 0xF3, 0x27, 0xF5,
            0xD7, 0xBF, 0x87, 0xD9, 0x45, 0x9D, 0xF0, 0x5A,
            0x09, 0x66, 0xC6, 0x30, 0xC6, 0x6A, 0xAA, 0x84,
            0x9A, 0x41, 0xAA, 0x94, 0x3A, 0xA8, 0xD5, 0x1A,
            0x6E, 0x4D, 0xAA, 0xC9, 0xA3, 0x70, 0x12, 0x35,
            0xC7, 0xEB, 0x12, 0xF6, 0xE8, 0x23, 0x07, 0x9E,
            0x47, 0x10, 0x95, 0x91, 0x88, 0x55, 0xD8, 0x17,
        ]
    )

    def __init__(self, session: requests.Session | None = None) -> None:
        self._owns_session = session is None
        self._session = session or requests.Session()

    def _build_signature(self, raw_path_and_query: str) -> str:
        escaped_url = quote(raw_path_and_query, safe="")
        # RFC 2822 GMT date guaranteed to use English names regardless of OS locale.
        date_str = email.utils.formatdate(usegmt=True)
        guid = os.urandom(16).hex()
        msg = f"mstranslatorandroidapp{escaped_url}{date_str}{guid}".lower().encode("utf-8")
        sig = base64.b64encode(hmac.new(self._PRIVATE_KEY, msg, hashlib.sha256).digest()).decode(
            "ascii"
        )
        return f"MSTranslatorAndroidApp::{sig}::{date_str}::{guid}"

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        timeout: float = 10.0,
    ) -> str:
        to_lang = _map_ms_lang(target_lang.strip() or "en")
        path = f"{self._ENDPOINT_HOST}/translate?api-version=3.0&to={quote(to_lang, safe='')}"

        src = source_lang.strip()
        if src and src.lower() not in {"auto", "auto-detect"}:
            path += f"&from={quote(_map_ms_lang(src), safe='')}"

        headers = {
            "X-MT-Signature": self._build_signature(path),
            "Content-Type": "application/json",
            "User-Agent": _BROWSER_USER_AGENT,
        }
        try:
            resp = self._session.post(
                f"https://{path}",
                json=[{"Text": text}],
                headers=headers,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise TranslationError(f"Microsoft Translator request failed: {exc}") from exc

        if resp.status_code == 429:
            raise TranslationError("Microsoft Translator rate-limited (HTTP 429).")
        if not resp.ok:
            raise TranslationError(f"Microsoft Translator HTTP {resp.status_code}.")

        try:
            data = resp.json()
        except ValueError as exc:
            raise TranslationError("Microsoft Translator returned invalid JSON.") from exc

        if not isinstance(data, list) or not data:
            raise TranslationError("Microsoft Translator returned empty response.")
        translations = data[0].get("translations") if isinstance(data[0], dict) else None
        if not isinstance(translations, list) or not translations:
            raise TranslationError("Microsoft Translator response missing translations.")
        translated = translations[0].get("text", "") if isinstance(translations[0], dict) else ""
        if not isinstance(translated, str) or not translated.strip():
            raise TranslationError("Microsoft Translator returned empty translation.")
        return translated.strip()

    def close(self) -> None:
        if self._owns_session:
            self._session.close()


class GoogleTranslator(BaseTranslator):
    id = "google"
    _MAX_CHUNK_LENGTH = 4000

    def __init__(self, session: requests.Session | None = None) -> None:
        self._owns_session = session is None
        self._session = session or requests.Session()

    def _translate_single(
        self,
        text: str,
        target_lang: str,
        source_lang: str,
        timeout: float,
    ) -> str:
        sl = quote(source_lang.strip() or "auto", safe="")
        tl = quote(target_lang.strip() or "en", safe="")
        url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={sl}&tl={tl}&dt=t"
        try:
            resp = self._session.post(
                url,
                data={"q": text},
                headers={"User-Agent": _BROWSER_USER_AGENT},
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise TranslationError(f"Google Translate request failed: {exc}") from exc

        if resp.status_code == 429:
            raise TranslationError("Google Translate rate-limited (HTTP 429).")
        if not resp.ok:
            raise TranslationError(f"Google Translate HTTP {resp.status_code}.")

        try:
            data = resp.json()
        except ValueError as exc:
            raise TranslationError("Google Translate returned invalid JSON.") from exc

        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            raise TranslationError("Google Translate returned unexpected payload.")

        parts = [
            seg[0]
            for seg in data[0]
            if isinstance(seg, list) and seg and isinstance(seg[0], str)
        ]
        translated = "".join(parts).strip()
        if not translated:
            raise TranslationError("Google Translate returned empty translation.")
        return translated

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        timeout: float = 10.0,
    ) -> str:
        if len(text) <= self._MAX_CHUNK_LENGTH:
            return self._translate_single(text, target_lang, source_lang, timeout)
        chunks = _split_chunks(text, self._MAX_CHUNK_LENGTH)
        out: list[str] = []
        for chunk in chunks:
            if chunk:
                out.append(self._translate_single(chunk, target_lang, source_lang, timeout))
        return " ".join(out).strip()

    def close(self) -> None:
        if self._owns_session:
            self._session.close()


class BingTranslator(BaseTranslator):
    id = "bing"
    _HOST_URL = "https://www.bing.com/Translator"
    _TRANSLATE_URL = "https://www.bing.com/ttranslatev3"
    _ABUSE_TOKEN_RE = re.compile(r"var params_AbusePreventionHelper\s*=\s*(\[[^\]]+\]);")
    _IG_RE = re.compile(r'IG:"([^"]+)"')
    _IID_RE = re.compile(r'<div\s+id="tta_outGDCont"\s+data-iid="([^"]+)"')

    def __init__(self) -> None:
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _BROWSER_USER_AGENT})
        self._lock = threading.Lock()
        self._auth: tuple[str, str, str | None, str | None] | None = None

    def _get_auth(
        self,
        *,
        force: bool,
        timeout: float,
    ) -> tuple[str, str, str | None, str | None]:
        with self._lock:
            if self._auth is not None and not force:
                return self._auth
            try:
                resp = self._session.get(self._HOST_URL, timeout=timeout)
            except requests.RequestException as exc:
                raise TranslationError(f"Bing init request failed: {exc}") from exc
            if not resp.ok:
                raise TranslationError(f"Bing init HTTP {resp.status_code}.")

            html = resp.text
            abuse_match = self._ABUSE_TOKEN_RE.search(html)
            if not abuse_match:
                raise TranslationError("Bing init: missing abuse prevention token.")

            try:
                import json

                arr = json.loads(abuse_match.group(1))
            except ValueError as exc:
                raise TranslationError("Bing init: invalid token payload.") from exc

            if not isinstance(arr, list) or len(arr) < 2:
                raise TranslationError("Bing init: invalid token array.")

            key = str(arr[0]) if arr[0] is not None else ""
            token = str(arr[1]) if arr[1] is not None else ""
            if not key or not token:
                raise TranslationError("Bing init: empty key or token.")

            ig_match = self._IG_RE.search(html)
            iid_match = self._IID_RE.search(html)
            self._auth = (
                key,
                token,
                ig_match.group(1) if ig_match else None,
                iid_match.group(1) if iid_match else None,
            )
            return self._auth

    def _post_translate(
        self,
        auth: tuple[str, str, str | None, str | None],
        text: str,
        target_lang: str,
        source_lang: str,
        timeout: float,
    ) -> str:
        key, token, ig, iid = auth
        src = source_lang.strip()
        from_lang = (
            "auto-detect"
            if not src or src.lower() in {"auto", "auto-detect"}
            else _map_ms_lang(src)
        )
        to_lang = _map_ms_lang(target_lang.strip() or "en")

        query = "?isVertical=1"
        if ig:
            query += f"&IG={quote(ig, safe='')}"
        if iid:
            query += f"&IID={quote(iid, safe='')}"

        endpoint = self._TRANSLATE_URL + query
        form = {
            "text": text,
            "fromLang": from_lang,
            "to": to_lang,
            "tryFetchingGenderDebiasedTranslations": "true",
            "key": key,
            "token": token,
        }
        headers = {
            "Referer": self._HOST_URL,
            "User-Agent": _BROWSER_USER_AGENT,
        }
        try:
            resp = self._session.post(
                endpoint,
                data=form,
                headers=headers,
                allow_redirects=False,
                timeout=timeout,
            )
            # Re-send as POST on 301/302 so form fields are preserved.
            if resp.status_code in {301, 302} and resp.headers.get("Location"):
                next_url = urljoin(endpoint, resp.headers["Location"])
                resp = self._session.post(
                    next_url,
                    data=form,
                    headers=headers,
                    allow_redirects=False,
                    timeout=timeout,
                )
        except requests.RequestException as exc:
            raise TranslationError(f"Bing Translate request failed: {exc}") from exc

        if resp.status_code == 429:
            raise TranslationError("Bing Translate rate-limited (HTTP 429).")
        if not resp.ok:
            raise TranslationError(f"Bing Translate HTTP {resp.status_code}.")

        try:
            data = resp.json()
        except ValueError as exc:
            raise TranslationError("Bing Translate returned invalid JSON.") from exc

        if not isinstance(data, list) or not data:
            raise TranslationError("Bing Translate returned empty response.")
        translations = data[0].get("translations") if isinstance(data[0], dict) else None
        if not isinstance(translations, list) or not translations:
            raise TranslationError("Bing Translate response missing translations.")
        translated = translations[0].get("text", "") if isinstance(translations[0], dict) else ""
        if not isinstance(translated, str) or not translated.strip():
            raise TranslationError("Bing Translate returned empty translation.")
        return translated.strip()

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        timeout: float = 10.0,
    ) -> str:
        auth = self._get_auth(force=False, timeout=timeout)
        try:
            return self._post_translate(auth, text, target_lang, source_lang, timeout)
        except TranslationError:
            # Token/IG may have expired; refresh session once and retry.
            auth = self._get_auth(force=True, timeout=timeout)
            return self._post_translate(auth, text, target_lang, source_lang, timeout)

    def close(self) -> None:
        self._session.close()


class TranslationService:
    """Free no-API translation service with provider fallback and LRU cache."""

    def __init__(self, max_cache_entries: int = 64) -> None:
        self._max_cache_entries = max_cache_entries
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str, str, str], str] = OrderedDict()

        self._providers: dict[str, BaseTranslator] = {
            "microsoft": MicrosoftTranslator(),
            "google": GoogleTranslator(),
            "bing": BingTranslator(),
        }

    def _cache_get(self, key: tuple[str, str, str, str]) -> str | None:
        with self._cache_lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
            return val

    def _cache_set(self, key: tuple[str, str, str, str], value: str) -> None:
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)

    def translate(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "auto",
        provider: str = "auto",
        bypass_cache: bool = False,
        timeout: float = 10.0,
    ) -> TranslationResult:
        prov = (provider or "auto").strip().lower()
        if prov not in VALID_PROVIDERS:
            raise ValueError(
                f"Unknown translator '{provider}'. Choose one of: {', '.join(VALID_PROVIDERS)}."
            )

        cleaned = text.strip()
        src = (source_lang or "auto").strip() or "auto"
        tgt = (target_lang or "en").strip() or "en"

        if not cleaned:
            return TranslationResult(
                text="",
                provider=prov,
                source_lang=src,
                target_lang=tgt,
                elapsed_sec=0.0,
            )

        if src.lower() not in {"auto", "auto-detect"} and src.lower() == tgt.lower():
            return TranslationResult(
                text=cleaned,
                provider="noop",
                source_lang=src,
                target_lang=tgt,
                elapsed_sec=0.0,
            )

        candidates = DEFAULT_FALLBACK_ORDER if prov == "auto" else (prov,)
        errors: list[str] = []

        for prov_id in candidates:
            key = (prov_id, cleaned, tgt, src)
            if not bypass_cache:
                cached = self._cache_get(key)
                if cached is not None:
                    return TranslationResult(
                        text=cached,
                        provider=prov_id,
                        source_lang=src,
                        target_lang=tgt,
                        elapsed_sec=0.0,
                    )

            t0 = time.perf_counter()
            try:
                translated = self._providers[prov_id].translate(
                    cleaned,
                    target_lang=tgt,
                    source_lang=src,
                    timeout=timeout,
                )
            except TranslationError as exc:
                errors.append(f"{prov_id}: {exc}")
                continue
            elapsed = time.perf_counter() - t0
            self._cache_set(key, translated)
            return TranslationResult(
                text=translated,
                provider=prov_id,
                source_lang=src,
                target_lang=tgt,
                elapsed_sec=elapsed,
            )

        raise TranslationError("All translation providers failed: " + " | ".join(errors))

    def close(self) -> None:
        for translator in self._providers.values():
            translator.close()
