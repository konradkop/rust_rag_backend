import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import json

BASE = "https://doc.rust-lang.org/book/"
TOC_URL = urljoin(BASE, "toc.html")


def get_title(main):
    for tag in ["h1", "h2", "h3"]:
        el = main.find(tag)
        if el:
            return el.get_text(strip=True)
    return "UNKNOWN_TITLE"

def get_links():
    html = requests.get(TOC_URL).text
    soup = BeautifulSoup(html, "html.parser")

    links = []
    for a in soup.select("a[href]"):
        href = a["href"]
        if href.endswith(".html"):
            links.append(urljoin(BASE, href))

    return links

links = get_links()
print(len(links))
print(links[:10])

def parse_page(url):
    soup = BeautifulSoup(requests.get(url).text, "html.parser")
    main = soup.find("main")
    title = None

    title = get_title(main)

    return {
        "url": url,
        "title": title,
        "html": str(main)
    }

all_pages = []

for url in links:
    print("Parsing:", url)
    page_data = parse_page(url)
    all_pages.append(page_data)

print(len(all_pages))

with open("rust_book_scrape.json", "w") as f:
    json.dump(all_pages, f, indent=2)