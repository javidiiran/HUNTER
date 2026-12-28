import asyncio
import os

import aiohttp

API = "https://api.github.com"
REPO = os.getenv("GITHUB_REPOSITORY", "javidiiran/XAUT-DIRECTION-1H")
TOKEN = os.getenv("GITHUB_TOKEN", "")
WORKFLOW = "telegram-listener.yml"


async def main():
    if not TOKEN:
        raise RuntimeError("GITHUB_TOKEN is required")
    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
        url = f"{API}/repos/{REPO}/actions/workflows/{WORKFLOW}/runs?per_page=20"
        async with session.get(url) as response:
            response.raise_for_status()
            data = await response.json()
        active = [
            run for run in data.get("workflow_runs", [])
            if run.get("status") in ("in_progress", "queued", "waiting", "pending")
        ]
        if active:
            print("Telegram listener is already active or queued:", active[0].get("html_url"))
            return
        dispatch_url = f"{API}/repos/{REPO}/actions/workflows/{WORKFLOW}/dispatches"
        async with session.post(dispatch_url, json={"ref": "main"}) as response:
            if response.status not in (201, 204):
                raise RuntimeError(f"Listener dispatch failed: HTTP {response.status}: {(await response.text())[:500]}")
        print("Independent Telegram listener dispatched successfully.")


if __name__ == "__main__":
    asyncio.run(main())
