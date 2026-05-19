#!/usr/bin/env python3
import requests, os, time, sys

url = "https://hf-mirror.com/datasets/JodieRuth/test123/resolve/main/GPT-SoVITS-v2pro-20250604.zip"
dst = os.path.expanduser("~/Resona-Desktop-Pet/GPT-SoVITS/sovits.zip")

head = requests.head(url, allow_redirects=True, timeout=30)
total = int(head.headers.get("Content-Length", 0))
print(f"目标: {total/1024/1024:.0f}MB (~{total/1024/1024/1024:.1f}GB)", flush=True)

local = os.path.getsize(dst) if os.path.exists(dst) else 0
print(f"已有: {local/1024/1024:.0f}MB ({local/total*100:.1f}%)", flush=True)

attempt = 0
while True:
    attempt += 1
    local = os.path.getsize(dst) if os.path.exists(dst) else 0
    if local >= total and total > 0:
        print(f"下载完成! {local/1024/1024/1024:.1f}GB", flush=True)
        sys.exit(0)

    remain = total - local
    pct = local / total * 100 if total > 0 else 0
    print(f"[{attempt}] 续传 {local/1024/1024:.0f}MB ({pct:.1f}%) 剩余 {remain/1024/1024:.0f}MB...", flush=True)

    try:
        headers = {"Range": f"bytes={local}-{total-1}"} if local > 0 else {}
        r = requests.get(url, headers=headers, stream=True, timeout=(30, 120))
        downloaded = 0
        with open(dst, "ab") as f:
            for chunk in r.iter_content(chunk_size=1024*1024):
                if chunk:
                    # 严格限制不超过预期大小
                    if local + downloaded + len(chunk) > total:
                        chunk = chunk[:total - local - downloaded]
                    if not chunk:
                        break
                    f.write(chunk)
                    f.flush()
                    downloaded += len(chunk)
                    if local + downloaded >= total:
                        break
        now = os.path.getsize(dst)
        print(f"  -> {now/1024/1024:.0f}MB (+{downloaded/1024/1024:.0f}MB)", flush=True)
        if now >= total:
            print(f"下载完成! {now/1024/1024/1024:.1f}GB", flush=True)
            sys.exit(0)
    except Exception as e:
        now = os.path.getsize(dst)
        print(f"  中断于 {now/1024/1024:.0f}MB (+{downloaded/1024/1024:.0f}MB), 5s后重试", flush=True)
        time.sleep(5)
