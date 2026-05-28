import os
import requests
from bs4 import BeautifulSoup

# ===== SETTINGS =====
BASE_URL = "https://physionet.org/files/challenge-2020/1.0.2/training/cpsc_2018/g1/"
SAVE_DIR = "data/cpsc2018/g1"

# ====================

os.makedirs(SAVE_DIR, exist_ok=True)

print("Connecting to PhysioNet...")

session = requests.Session()
response = session.get(BASE_URL)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

file_links = []

for link in soup.find_all("a"):
    href = link.get("href")
    if href and (href.endswith(".hea") or href.endswith(".mat")):
        file_links.append(href)

print(f"Found {len(file_links)} files.")

for file_name in file_links:
    file_url = BASE_URL + file_name
    save_path = os.path.join(SAVE_DIR, file_name)

    if os.path.exists(save_path):
        continue

    print(f"Downloading {file_name}...")
    r = session.get(file_url)
    with open(save_path, "wb") as f:
        f.write(r.content)

print("Download completed.")