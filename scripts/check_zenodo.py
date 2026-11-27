import urllib.request
import re

url = "https://zenodo.org/records/8312397"
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
        print("Zenodo Title:", re.findall(r"<title>(.*?)</title>", html))
        # Find file links
        links = re.findall(r'href="([^"]*(?:files|download)[^"]*)"', html)
        print("File links found:")
        for l in set(links):
            print(" ", l)
except Exception as e:
    print("Error:", e)
