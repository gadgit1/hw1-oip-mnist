"""Нагрузочный тест без внешних инструментов, пишет отчёт в Markdown.

python loadtest/loadtest.py --url http://localhost:8080 --out loadtest/REPORT.md
"""
import argparse
import asyncio
import os
import platform
import statistics
import time

import httpx


async def run(client, url, payload, concurrency, duration):
    latencies, errors = [], 0
    stop = time.perf_counter() + duration

    async def worker():
        nonlocal errors
        while time.perf_counter() < stop:
            start = time.perf_counter()
            try:
                ok = (await client.post(url, json=payload)).status_code == 200
            except httpx.HTTPError:
                ok = False
            if ok:
                latencies.append((time.perf_counter() - start) * 1000)
            else:
                errors += 1

    began = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - began
    q = statistics.quantiles(latencies, n=100) if len(latencies) > 1 else [float("nan")] * 99
    return len(latencies) / elapsed, q[49], q[94], q[98], errors


async def main(args):
    url = f"{args.url}/v2/models/mnist/infer"
    lines = ["# Отчёт о нагрузочном тестировании", "", f"Окружение: {args.env}", "",
             f"Клиент: {platform.system()}, доступно CPU: {os.cpu_count()}. "
             f"Длительность каждого прогона: {args.duration} с.", "",
             "| Батч | Параллельность | RPS | картинок/с | p50, мс | p95, мс | p99, мс | Ошибки |",
             "|---|---|---|---|---|---|---|---|"]
    async with httpx.AsyncClient(timeout=60) as client:
        for batch in (1, 16):
            payload = {"inputs": [{"name": "Input3", "datatype": "FP32",
                                   "shape": [batch, 1, 28, 28], "data": [0.5] * 784 * batch}]}
            for concurrency in (1, 8, 32, 64):
                rps, p50, p95, p99, errors = await run(
                    client, url, payload, concurrency, args.duration)
                lines.append(f"| {batch} | {concurrency} | {rps:.0f} | {rps * batch:.0f} "
                             f"| {p50:.1f} | {p95:.1f} | {p99:.1f} | {errors} |")
                print(lines[-1], flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--out", default="loadtest/REPORT.md")
    p.add_argument("--duration", type=int, default=15)
    p.add_argument("--env", default="не указано")
    asyncio.run(main(p.parse_args()))
