
import json
import urllib.request

API_URL = "https://zenodo.org/api/records/4010759"

print("Checking Zenodo partial-download support...")

try:
    request = urllib.request.Request(
        API_URL,
        headers={"User-Agent": "SignConnectAI"}
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))

    # Find one archive
    archive = next(
        f for f in data["files"]
        if f["key"] == "Adjectives_1of8.zip"
    )

    download_url = archive["links"]["self"]

    # Request only the first 1024 bytes
    request = urllib.request.Request(
        download_url,
        headers={
            "Range": "bytes=0-1023",
            "User-Agent": "SignConnectAI"
        }
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        print("\nHTTP status:", response.status)
        print("Content length received:", len(response.read()))
        print(
            "Content-Range:",
            response.headers.get("Content-Range")
        )
        print(
            "Accept-Ranges:",
            response.headers.get("Accept-Ranges")
        )

        if response.status == 206:
            print("\nPARTIAL DOWNLOAD SUPPORTED")
        else:
            print("\nServer returned the full response.")

except Exception as error:
    print("\nTest failed:", error)
