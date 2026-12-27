
from remotezip import RemoteZip

url = (
    "https://zenodo.org/record/4010759/files/"
    "Adjectives_1of8.zip"
)

print("Testing direct Zenodo archive URL...")

try:
    with RemoteZip(url) as remote_zip:
        filenames = remote_zip.namelist()

        print("\nDIRECT ARCHIVE ACCESS SUCCESSFUL")
        print("Files found:", len(filenames))

        for filename in filenames[:10]:
            print(filename)

except Exception as error:
    print("\nDIRECT ARCHIVE ACCESS FAILED")
    print(error)
