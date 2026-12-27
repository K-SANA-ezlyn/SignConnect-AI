import json
import urllib.request
from remotezip import RemoteZip

API_URL = "https://zenodo.org/api/records/4010759"
TARGET_ARCHIVE = "Adjectives_1of8.zip"

print("Getting archive download URL...")

request = urllib.request.Request(
    API_URL,
    headers={"User-Agent": "SignConnectAI"}
)

with urllib.request.urlopen(request, timeout=30) as response:
    data = json.loads(response.read().decode("utf-8"))

archive = next(
    item for item in data["files"]
    if item["key"] == TARGET_ARCHIVE
)

download_url = archive["links"]["self"]

print("Opening remote ZIP index...")
print("Archive:", TARGET_ARCHIVE)

try:
    with RemoteZip(download_url) as remote_zip:
        names = remote_zip.namelist()

        print("\nREMOTE ZIP INDEX READ SUCCESSFULLY")
        print("Number of files:", len(names))

        print("\nFirst 20 filenames:")
        for name in names[:20]:
            print(name)

except Exception as error:
    print("\nREMOTE ZIP TEST FAILED")
    print(type(error).__name__, error)