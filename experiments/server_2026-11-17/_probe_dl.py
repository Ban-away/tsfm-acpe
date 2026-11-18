import json, sys, urllib.request

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"

def get(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout).read()

for rid in [5841834, 5946808, 13860307, 14866092, 20716318, 15856441]:
    try:
        d = json.loads(get("https://zenodo.org/api/records/%d" % rid))
        md = d.get("metadata") or {}
        files = d.get("files", [])
        tot = sum(f.get("size", 0) for f in files)
        print("=== %d | %s" % (rid, (md.get("title") or "")[:70]))
        print("    license=%s  files=%d  total=%.2f GB" % (((md.get("license") or {}).get("id")), len(files), tot / 1e9))
        for f in files[:6]:
            print("      %-50s %8.1f MB" % (f.get("key", "")[:50], f.get("size", 0) / 1e6))
        if len(files) > 6:
            print("      ... +%d more" % (len(files) - 6))
    except Exception as e:
        print("=== %d  ERR %s %s" % (rid, type(e).__name__, e))
