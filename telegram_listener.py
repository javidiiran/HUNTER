import asyncio
import base64
from datetime import datetime, timezone
import json
import logging
import os
import time
from pathlib import Path

import aiohttp
import scanner

API = "https://api.telegram.org"
GITHUB_API = "https://api.github.com"
REPO = os.getenv("GITHUB_REPOSITORY", "javidiiran/XAUT-DIRECTION-1H")
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = str(os.getenv("TELEGRAM_CHAT_ID", ""))
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
LISTENER_WINDOW_SECONDS = 5 * 60 * 60 + 40 * 60
LONG_POLL_SECONDS = 15
OFFSET_FILE = "telegram_listener_state.json"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


async def telegram_api(session, method, payload):
    url = f"{API}/bot{TOKEN}/{method}"
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=30)) as response:
        response.raise_for_status()
        data = await response.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram {method}: {data.get('error_code')} {data.get('description')}")
        return data.get("result")


async def github_api(session, method, path, payload=None):
    if not GITHUB_TOKEN:
        raise RuntimeError("GITHUB_TOKEN is required for persistent listener offsets and snapshots")
    url = f"{GITHUB_API}/repos/{REPO}/{path.lstrip('/')}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    async with session.request(method, url, headers=headers, json=payload,
                               timeout=aiohttp.ClientTimeout(total=30)) as response:
        body = await response.text()
        if response.status >= 400:
            raise RuntimeError(f"GitHub {method} {path}: HTTP {response.status}: {body[:500]}")
        return json.loads(body) if body else {}


async def read_repo_json(session, path, default):
    try:
        item = await github_api(session, "GET", f"contents/{path}")
        raw = base64.b64decode(item["content"]).decode("utf-8")
        return json.loads(raw)
    except Exception as exc:
        if "HTTP 404" in str(exc):
            return default
        raise


def merge_cleared_state(current, requested):
    """Clear only the signal archive while preserving the newest scanner state."""
    merged = {**requested, **current}
    merged["saved_signals"] = []
    merged["saved_signals_cleared_at"] = requested.get("saved_signals_cleared_at")
    merged["sent_signal_keys"] = sorted(
        set(current.get("sent_signal_keys", []))
        | set(requested.get("sent_signal_keys", []))
    )
    merged["sent_setup_keys"] = sorted(
        set(current.get("sent_setup_keys", []))
        | set(requested.get("sent_setup_keys", []))
    )
    return merged


async def write_repo_json(session, path, value, message):
    # Re-read and merge on every retry: a concurrent scanner commit must not be overwritten.
    for attempt in range(4):
        current = await github_api(session, "GET", f"contents/{path}")
        outgoing = value
        if path == "state.json":
            try:
                current_raw = base64.b64decode(current.get("content", "")).decode("utf-8")
                current_state = json.loads(current_raw) if current_raw else {}
            except (ValueError, json.JSONDecodeError):
                current_state = {}
            outgoing = merge_cleared_state(current_state, value)
        encoded = base64.b64encode(
            json.dumps(outgoing, ensure_ascii=False, indent=2).encode("utf-8")
        ).decode("ascii")
        payload = {"message": message, "content": encoded, "sha": current["sha"], "branch": "main"}
        try:
            await github_api(session, "PUT", f"contents/{path}", payload)
            return
        except Exception as exc:
            if "HTTP 409" not in str(exc) and "HTTP 422" not in str(exc):
                raise
            if attempt == 3:
                raise
            await asyncio.sleep(1 + attempt)


def split_telegram_text(text, limit=3800):
    """Split long reports below Telegram's 4096-character sendMessage limit."""
    remaining = str(text)
    chunks = []
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit + 1)
        if cut <= 0:
            cut = limit
        chunks.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        chunks.append(remaining)
    return chunks or [""]


async def latest_report_keyboard(session, extra_markup=None):
    """Build every report menu from the current persisted top-10, never stale symbols."""
    snapshot = await read_repo_json(session, "top10.json", {"candidates": []})
    basket = scanner.build_signal_basket(
        snapshot.get("candidates", []), snapshot.get("reserve_candidates", [])
    )
    symbols = [item.get("symbol") for item in basket]
    menu = scanner.report_menu_keyboard(symbols, snapshot.get("market_window"))
    # Preserve confirmation controls (e.g. clear/cancel), then append the live menu.
    if extra_markup and extra_markup.get("inline_keyboard"):
        rows = extra_markup["inline_keyboard"]
        is_report_menu = any(
            str(button.get("callback_data", "")).startswith(("asset|", "report|top10"))
            for row in rows for button in row
        )
        if not is_report_menu:
            menu = {"inline_keyboard": rows + menu["inline_keyboard"]}
    return menu


async def send_text(session, text, markup=None):
    chunks = split_telegram_text(text)
    for index, chunk in enumerate(chunks):
        # Every report ends with the always-available report button and the
        # individual buttons for the current top-10 only.
        chunk_markup = await latest_report_keyboard(session, markup) if index == len(chunks) - 1 else None
        delivered = await scanner.telegram(session, chunk, chunk_markup)
        if not delivered:
            raise RuntimeError(
                f"Telegram sendMessage was not delivered (part {index + 1}/{len(chunks)})."
            )
    return True


async def render_chart_with_feedback(session, symbol, state):
    try:
        await scanner.send_chart(session, symbol, state)
    except Exception as exc:
        logging.exception("Chart rendering failed for %s", symbol)
        await send_text(session, f"⚠️ ساخت تصویر {symbol} ناموفق بود: {type(exc).__name__}: {str(exc)[:300]}")


async def handle_update(session, update):
    message = update.get("message") or {}
    if message:
        chat = str((message.get("chat") or {}).get("id", ""))
        command = (message.get("text") or "").strip().split(" ", 1)[0].lower()
        if chat == CHAT_ID and command in ("/start", "/menu"):
            snapshot = await read_repo_json(session, "top10.json", {"candidates": []})
            basket = scanner.build_signal_basket(
                snapshot.get("candidates", []), snapshot.get("reserve_candidates", [])
            )
            symbols = [item.get("symbol") for item in basket]
            await send_text(session, "XAUT DIRECTION | منوی کنترل ربات\nگزارش‌ها از آخرین داده ذخیره‌شده خوانده می‌شوند.", scanner.report_menu_keyboard(symbols))
        return

    callback = update.get("callback_query")
    if not callback:
        return
    chat = str(((callback.get("message") or {}).get("chat") or {}).get("id", ""))
    if chat != CHAT_ID:
        await telegram_api(session, "answerCallbackQuery", {
            "callback_query_id": callback["id"], "text": "این دکمه برای این گفتگو مجاز نیست."
        })
        return

    action = str(callback.get("data") or "")
    notice = "گزارش ذخیره‌شده در حال ارسال است." if action in (
        "report|top10", "report|basket", "report|filters", "report|signals", "report|clear", "report|btc", "report|xaut"
    ) else "جزئیات و نمودار ارز در حال آماده‌سازی است." if action.startswith("asset|") or action.startswith("chart|") else "درخواست دریافت شد."
    await telegram_api(session, "answerCallbackQuery", {
        "callback_query_id": callback["id"], "text": notice
    })

    if action == "report|btc":
        state = await read_repo_json(session, "state.json", {})
        await scanner.send_btc_status(session, state)
    elif action == "report|xaut":
        state = await read_repo_json(session, "state.json", {})
        await scanner.send_xaut_status(session, state)
    elif action == "report|basket":
        snapshot = await read_repo_json(session, "top10.json", {"candidates": []})
        basket = scanner.build_signal_basket(
            snapshot.get("candidates", []), snapshot.get("reserve_candidates", [])
        )
        symbols = [item.get("symbol") for item in basket]
        await send_text(session, scanner.format_basket_report(snapshot),
                        scanner.report_menu_keyboard(symbols, snapshot.get("market_window")))
    elif action == "report|top10":
        snapshot = await read_repo_json(session, "top10.json", {"candidates": []})
        basket = scanner.build_signal_basket(
            snapshot.get("candidates", []), snapshot.get("reserve_candidates", [])
        )
        symbols = [item.get("symbol") for item in basket]
        await send_text(session, scanner.format_candidate_report(snapshot), scanner.report_menu_keyboard(symbols))
    elif action == "report|filters":
        snapshot = await read_repo_json(session, "top10.json", {"candidates": []})
        symbols = [
            x.get("symbol") for x in snapshot.get("candidates", [])
            if x.get("symbol") and scanner.candidate_report_eligible(x)
        ]
        await send_text(session, scanner.format_filter_report(snapshot),
                        scanner.report_menu_keyboard(symbols))
    elif action == "report|signals":
        state = await read_repo_json(session, "state.json", {})
        await scanner.send_saved_signals(session, state)
    elif action == "report|clear":
        keyboard = {"inline_keyboard": [
            [{"text": "بله، پاک شود", "callback_data": "report|clear_yes"},
             {"text": "انصراف", "callback_data": "report|clear_no"}]
        ]}
        await send_text(session, "⚠️ آیا تمام سوابق سیگنال‌های ذخیره‌شده پاک شوند؟ فهرست ده ارز و ستاپ‌های فعال حفظ می‌شوند.", keyboard)
    elif action == "report|clear_yes":
        state = await read_repo_json(session, "state.json", {})
        removed = len(state.get("saved_signals", []))
        state["saved_signals"] = []
        state["saved_signals_cleared_at"] = datetime.now(timezone.utc).isoformat()
        await write_repo_json(session, "state.json", state, "Clear archived Telegram signals")
        await send_text(session, f"✅ سوابق {removed} سیگنال پاک شد. فهرست ده ارز و ستاپ‌های فعال حفظ شدند.")
    elif action == "report|clear_no":
        await send_text(session, "عملیات پاک کردن لغو شد.")
    elif action.startswith("asset|") or action.startswith("chart|"):
        symbol = action.split("|", 1)[1]
        if not symbol.startswith("PF_") or len(symbol) > 32:
            await send_text(session, "⚠️ شناسه ارز معتبر نیست.")
            return
        state = await read_repo_json(session, "state.json", {})
        if action.startswith("asset|"):
            snapshot = await read_repo_json(session, "top10.json", {"candidates": []})
            candidate = next((
                x for x in snapshot.get("candidates", []) + snapshot.get("reserve_candidates", [])
                if x.get("symbol") == symbol and scanner.candidate_report_eligible(x)
            ), None)
            if candidate is not None:
                await send_text(session, scanner.format_candidate_detail(candidate, snapshot),
                                scanner.report_menu_keyboard([symbol]))
            else:
                archived = next((
                    item for item in state.get("saved_signals", [])
                    if isinstance(item, dict) and item.get("symbol") == symbol
                ), None)
                if archived is not None:
                    await send_text(session, scanner.format_saved_signal(
                        archived, 1, snapshot.get("btc_context") or {}
                    ), scanner.report_menu_keyboard([symbol]))
                else:
                    await send_text(session, f"ℹ️ {symbol} از فهرست فعلی خارج شده است؛ تصویر بر اساس داده‌های جاری بازار ارسال می‌شود.")
        # Chart work is detached from the long-poll loop so other button clicks remain responsive.
        asyncio.create_task(render_chart_with_feedback(session, symbol, state))
    else:
        await send_text(session, "فرمان ناشناخته است؛ /menu را بزنید.")


async def dispatch_successor(session):
    path = "actions/workflows/telegram-listener.yml/dispatches"
    payload = {"ref": "main"}
    last_error = None
    for attempt in range(5):
        try:
            await github_api(session, "POST", path, payload)
            logging.info("Next Telegram listener runner dispatched.")
            return
        except Exception as exc:
            last_error = exc
            delay = min(30, 2 ** (attempt + 1))
            logging.warning("Listener restart dispatch attempt %d failed: %s", attempt + 1, exc)
            if attempt < 4:
                await asyncio.sleep(delay)
    raise RuntimeError(f"Could not dispatch successor listener: {last_error}")


async def main():
    if not TOKEN or not CHAT_ID or not GITHUB_TOKEN:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID or GITHUB_TOKEN")
    connector = aiohttp.TCPConnector(limit=20)
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            await telegram_api(session, "deleteWebhook", {"drop_pending_updates": False})
        except Exception as exc:
            logging.warning("deleteWebhook failed (continuing with long polling): %s", exc)

        state = await read_repo_json(session, "state.json", {})
        offset_state = await read_repo_json(session, OFFSET_FILE, {})
        offset = int(offset_state.get("offset", state.get("telegram_offset", 0)))
        snapshot = await read_repo_json(session, "top10.json", {"candidates": []})
        symbols = [
            x.get("symbol") for x in snapshot.get("candidates", [])
            if x.get("symbol") and scanner.candidate_report_eligible(x)
        ]
        await send_text(session, "XAUT DIRECTION | لیسنر مستقل تلگرام فعال شد.\nبرای گزارش فهرست ذخیره‌شده، دکمه زیر را بزنید.",
                        scanner.report_menu_keyboard(symbols))

        deadline = time.monotonic() + LISTENER_WINDOW_SECONDS
        errors = 0
        logging.info("Independent Telegram long-poll listener started for 340 minutes.")
        while time.monotonic() < deadline:
            try:
                pending = await telegram_api(session, "getUpdates", {
                    "offset": offset, "timeout": LONG_POLL_SECONDS,
                    "allowed_updates": ["message", "callback_query"],
                })
                errors = 0
            except Exception as exc:
                errors += 1
                delay = 5 if "409" in str(exc) else min(30, 2 ** min(errors, 5))
                logging.warning("Telegram long-poll error (%d): %s; retry in %ss", errors, exc, delay)
                await asyncio.sleep(delay)
                continue

            for item in sorted(pending or [], key=lambda x: x.get("update_id", 0)):
                next_offset = int(item["update_id"]) + 1
                try:
                    await handle_update(session, item)
                    offset = next_offset
                    await write_repo_json(session, OFFSET_FILE, {"offset": offset},
                                           "Persist Telegram listener update offset")
                except Exception as exc:
                    logging.exception("Telegram update %s failed", item.get("update_id"))
                    try:
                        await send_text(session, f"⚠️ اجرای درخواست ناموفق بود: {str(exc)[:500]}\nلطفاً دوباره دکمه را بزنید.")
                        offset = next_offset
                        await write_repo_json(session, OFFSET_FILE, {"offset": offset},
                                               "Advance Telegram listener after reported error")
                    except Exception:
                        # Keep this update pending; the next long-poll iteration retries it.
                        break

        await write_repo_json(session, OFFSET_FILE, {"offset": offset},
                              "Save Telegram listener offset before chaining")
        await dispatch_successor(session)


if __name__ == "__main__":
    asyncio.run(main())
