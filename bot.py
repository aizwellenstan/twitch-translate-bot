import asyncio
import random
import re
import ssl
import time
from collections import deque
from pathlib import Path
from typing import Any
import certifi
import deepl
import yaml

CONFIG_PATH = Path(__file__).parent / "config-v3.yaml"

DeepLClientClass = getattr(deepl, "Translator", None) or getattr(deepl, "DeepLClient", None)
if DeepLClientClass is None:
    raise ImportError(f"Incompatible deepl module at {getattr(deepl, '__file__', 'unknown')}")

# Matches Hiragana, Katakana, and CJK Unified Ideographs.
JAPANESE_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
KANA_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")

# Matches IRCv3 PRIVMSG with optional @tags, handling spaces inside tag values safely.
PRIVMSG_RE = re.compile(
    r"^(?:@(?P<tags>\S+)\s+)?:(?P<nick>[^!\s]+)![^\s]+\s+PRIVMSG\s+#(?P<channel>\S+)\s+:(?P<text>.*)$"
)


class OutboundRateLimiter:
    """Sliding-window limiter for Twitch IRC PRIVMSG (18 msgs / 30s)."""

    def __init__(self, max_msgs: int = 18, window_sec: float = 30.0) -> None:
        self.max_msgs = max_msgs
        self.window_sec = window_sec
        self.timestamps: deque[float] = deque()

    async def acquire(self) -> None:
        while True:
            now = time.monotonic()
            while self.timestamps and now - self.timestamps[0] >= self.window_sec:
                self.timestamps.popleft()
            if len(self.timestamps) < self.max_msgs:
                self.timestamps.append(now)
                return
            sleep_for = self.window_sec - (now - self.timestamps[0]) + 0.05
            await asyncio.sleep(max(sleep_for, 0.05))


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=certifi.where())
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def parse_privmsg(line: str) -> tuple[str, str] | None:
    match = PRIVMSG_RE.match(line)
    if not match:
        return None
    author = match.group("nick").strip()
    text = match.group("text").strip()
    # Unwrap /me CTCP actions if present.
    if text.startswith("\x01ACTION ") and text.endswith("\x01"):
        text = text[8:-1].strip()
    return author, text


def is_japanese(text: str, threshold: float = 0.35) -> bool:
    """Return True if text contains Kana or enough Japanese/CJK characters to skip."""
    if KANA_CHAR_RE.search(text):
        return True
    compact = "".join(ch for ch in text if not ch.isspace())
    if not compact:
        return False
    jp_count = len(JAPANESE_CHAR_RE.findall(compact))
    return (jp_count / len(compact)) >= threshold


def sanitize_irc_message(text: str, max_len: int = 450) -> str:
    cleaned = text.replace("\r", " ").replace("\n", " ").strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1] + "…"
    return cleaned


def translate_sync(translator: Any, text: str, target_lang: str) -> str:
    result = translator.translate_text(text, target_lang=target_lang)
    return result.text


async def send_chat_message(
    writer_holder: dict[str, asyncio.StreamWriter | None],
    channel_login: str,
    message: str,
    limiter: OutboundRateLimiter,
) -> None:
    writer = writer_holder.get("writer")
    if writer is None or writer.is_closing():
        print(f"[send-skip] Writer closed, did not send: {message}")
        return
    await limiter.acquire()
    writer = writer_holder.get("writer")
    if writer is None or writer.is_closing():
        print(f"[send-skip] Writer closed during rate wait: {message}")
        return
    payload = f"PRIVMSG #{channel_login} :{message}\r\n".encode("utf-8")
    try:
        writer.write(payload)
        await writer.drain()
        print(f"[sent -> #{channel_login}] {message}")
    except Exception as exc:
        print(f"[send-error] {exc} | msg: {message}")


async def translation_worker(
    queue: asyncio.Queue,
    translator: Any,
    target_lang: str,
    post_to_chat: bool,
    channel_login: str,
    bot_username: str,
    max_chat_len: int,
    min_post_interval_sec: float,
    writer_holder: dict[str, asyncio.StreamWriter | None],
    limiter: OutboundRateLimiter,
    delay_sec: float = 0.35,
) -> None:
    backoff = delay_sec
    last_post_time = 0.0

    while True:
        author, text = await queue.get()
        try:
            translated = await asyncio.to_thread(
                translate_sync, translator, text, target_lang
            )
            print(f"[{author}] {translated}\n    (orig: {text})")

            if post_to_chat:
                if bot_username and author.lower() == bot_username.lower():
                    print("[send-skip] Skipping self message to prevent loop.")
                else:
                    now = time.monotonic()
                    if now - last_post_time >= min_post_interval_sec:
                        outgoing = sanitize_irc_message(
                            f"{author}: {translated}", max_len=max_chat_len
                        )
                        await send_chat_message(
                            writer_holder, channel_login, outgoing, limiter
                        )
                        last_post_time = time.monotonic()
                    else:
                        remaining = min_post_interval_sec - (now - last_post_time)
                        print(f"[cooldown] Skipped posting ({remaining:.1f}s left)")

            backoff = delay_sec
        except deepl.QuotaExceededException:
            print(f"[{author}] (DeepL quota exceeded) | orig: {text}")
            await asyncio.sleep(5)
        except deepl.TooManyRequestsException:
            print(f"[{author}] (DeepL rate limit, backing off...) | orig: {text}")
            backoff = min(backoff * 2, 30.0)
            await asyncio.sleep(backoff)
        except Exception as exc:
            print(f"[{author}] (translate error: {exc}) | orig: {text}")
        finally:
            await asyncio.sleep(backoff)
            queue.task_done()


async def listen_and_translate() -> None:
    config = load_config(CONFIG_PATH)
    twitch_cfg = config.get("twitch", {})
    tr_cfg = config.get("translator", {})

    channel_login = str(twitch_cfg.get("channel_login", "henyathegenius")).strip().lower()
    username = str(twitch_cfg.get("username", "")).strip().lower()
    oauth_token = str(twitch_cfg.get("oauth_token", "")).strip()

    deepl_api_key = str(tr_cfg.get("deepl_api_key", "")).strip()
    target_lang = str(tr_cfg.get("target_lang", "JA")).strip().upper()
    post_to_chat = bool(tr_cfg.get("post_to_chat", False))
    ignore_commands = bool(tr_cfg.get("ignore_commands", True))
    ignore_links = bool(tr_cfg.get("ignore_links", True))
    skip_own_messages = bool(tr_cfg.get("skip_own_messages", False))
    skip_japanese = bool(tr_cfg.get("skip_japanese", True))
    log_raw_messages = bool(tr_cfg.get("log_raw_messages", True))
    max_chat_len = int(tr_cfg.get("max_chat_len", 450))
    min_post_interval_sec = float(tr_cfg.get("min_post_interval_sec", 5.0))

    if not deepl_api_key or deepl_api_key == "your_deepl_api_key_here":
        raise ValueError("Please set translator.deepl_api_key in config-v2.yaml")

    if post_to_chat:
        if not username or not oauth_token:
            raise ValueError(
                "post_to_chat=true requires twitch.username and twitch.oauth_token"
            )
        if not oauth_token.startswith("oauth:"):
            oauth_token = f"oauth:{oauth_token}"
        nick = username
        pass_line = f"PASS {oauth_token}\r\n"
    else:
        nick = f"justinfan{random.randint(10000, 99999)}"
        pass_line = "PASS SCHMOOPIIE\r\n"

    translator = DeepLClientClass(deepl_api_key)
    ssl_ctx = build_ssl_context()
    writer_holder: dict[str, asyncio.StreamWriter | None] = {"writer": None}
    limiter = OutboundRateLimiter(max_msgs=18, window_sec=30.0)

    queue: asyncio.Queue = asyncio.Queue(maxsize=200)
    worker = asyncio.create_task(
        translation_worker(
            queue=queue,
            translator=translator,
            target_lang=target_lang,
            post_to_chat=post_to_chat,
            channel_login=channel_login,
            bot_username=username,
            max_chat_len=max_chat_len,
            min_post_interval_sec=min_post_interval_sec,
            writer_holder=writer_holder,
            limiter=limiter,
            delay_sec=0.35,
        )
    )

    try:
        while True:
            writer = None
            try:
                reader, writer = await asyncio.open_connection(
                    "irc.chat.twitch.tv",
                    6697,
                    ssl=ssl_ctx,
                    server_hostname="irc.chat.twitch.tv",
                )

                writer.write(b"CAP REQ :twitch.tv/commands twitch.tv/tags\r\n")
                writer.write(pass_line.encode("utf-8"))
                writer.write(f"NICK {nick}\r\n".encode("utf-8"))
                writer.write(f"JOIN #{channel_login}\r\n".encode("utf-8"))
                await writer.drain()
                writer_holder["writer"] = writer

                mode = "READ+WRITE" if post_to_chat else "READ-ONLY"
                print(
                    f"Connected (TLS) as {nick} | Watching #{channel_login} "
                    f"[{mode}] -> {target_lang} (skip_ja={skip_japanese}, cooldown={min_post_interval_sec}s)\n"
                )

                while True:
                    raw = await reader.readline()
                    if not raw:
                        print("[info] Disconnected by Twitch, reconnecting in 3s...")
                        break

                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue

                    if line.startswith("PING"):
                        writer.write(b"PONG :tmi.twitch.tv\r\n")
                        await writer.drain()
                        continue

                    if (
                        " NOTICE " in line
                        or " CLEARCHAT " in line
                        or " USERNOTICE " in line
                    ):
                        print(f"[twitch-irc] {line}")

                    parsed = parse_privmsg(line)
                    if not parsed:
                        if " PRIVMSG " in line and log_raw_messages:
                            print(f"[unparsed-privmsg] {line}")
                        continue

                    author, text = parsed
                    if log_raw_messages:
                        print(f"[raw] <{author}> {text}")

                    if not text:
                        continue
                    if skip_own_messages and username and author.lower() == username:
                        continue
                    if ignore_commands and text.startswith("!"):
                        continue
                    if ignore_links and ("http://" in text or "https://" in text):
                        continue
                    if skip_japanese and target_lang.startswith("JA") and is_japanese(text):
                        continue

                    try:
                        queue.put_nowait((author, text))
                    except asyncio.QueueFull:
                        print(f"[{author}] (skipped, queue full) {text}")

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[error] Connection failed: {exc} (retrying in 5s...)")
                await asyncio.sleep(5)
            else:
                await asyncio.sleep(3)
            finally:
                writer_holder["writer"] = None
                if writer is not None:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except Exception:
                        pass
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(listen_and_translate())
    except KeyboardInterrupt:
        print("\nStopped.")
