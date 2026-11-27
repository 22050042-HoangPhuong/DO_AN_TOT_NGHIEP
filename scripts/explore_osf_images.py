import urllib.request
import json
import os

req = urllib.request.Request('https://api.osf.io/v2/nodes/4pwj8/files/osfstorage/5e68af270cd06c008a000360/', headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode())
    for item in data['data']:
        if item['attributes']['name'] == 'image':
            img_folder_url = item['relationships']['files']['links']['related']['href']
            print('Image folder URL:', img_folder_url)
            req2 = urllib.request.Request(img_folder_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req2) as resp2:
                data2 = json.loads(resp2.read().decode())
                print(f"Items in image folder: {len(data2['data'])}")
                for sub in data2['data'][:15]:
                    attr = sub['attributes']
                    sz_mb = (attr.get('size') or 0) / (1024 * 1024)
                    print(f"  - [{attr['kind']}] {attr['name']} ({sz_mb:.2f} MB)")
                    print('    Download:', sub['links'].get('download'))
