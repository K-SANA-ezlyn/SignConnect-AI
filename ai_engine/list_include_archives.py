
import json
import urllib.request

API_URL = "https://zenodo.org/api/records/4010759"

print("Connecting to the official INCLUDE dataset...")

try:
    request = urllib.request.Request(
        API_URL,
        headers={"User-Agent": "SignConnectAI-Dataset-Inspector"}
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))

    print("\n========== AVAILABLE DATASET ARCHIVES ==========\n")

    total_size = 0

    for file_info in data.get("files", []):
        name = file_info.get("key", "")
        size = file_info.get("size", 0)

        if name.lower().endswith(".zip"):
            size_gb = size / (1024 ** 3)
            total_size += size

            print(f"{name} | {size_gb:.2f} GB")

    print("\nTotal archive size:")
    print(f"{total_size / (1024 ** 3):.2f} GB")

    print("\n===============================================")

except Exception as error:
    print("\nCould not retrieve archive information:")
    print(error)
