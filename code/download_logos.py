import csv
import requests

with open("brands.csv", "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        brand = row["brand"]
        domain = row["domain"]

        url = f"https://{domain}"

        print(f"\nChecking {brand}...")
        print(f"URL: {url}")

        headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"
}

        response = requests.get(url, headers=headers)

        print("Status Code:", response.status_code)