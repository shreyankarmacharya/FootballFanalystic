"""Check the deployable site offline, using only the files in a fresh checkout."""
import csv
import json
import unittest
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

from scripts import make_chart

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
HOME = "https://footballfanalystic.vercel.app/"
DATA = HOME + "chart-data/"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.html = path.read_text(encoding="utf-8")
        self.tags = defaultdict(list)
        self.ids = set()
        self.links = []
        self.feed(self.html)
        self.meta = {a.get("property", a.get("name")): a["content"]
                     for a in self.tags["meta"] if "content" in a}
        graph = self.html.split('<script type="application/ld+json">')[1].split("</script>")[0]
        self.entities = {item["@type"]: item for item in json.loads(graph)["@graph"]}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags[tag].append(attrs)
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise ValueError(f'Duplicate ID {attrs["id"]}')
            self.ids.add(attrs["id"])
        for key in ("href", "src", "srcset"):
            if key in attrs:
                self.links.append(attrs[key])


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = {HOME: Page(DOCS / "index.html"), DATA: Page(DOCS / "chart-data/index.html")}
        cls.results = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))

    def test_crawl_and_canonical_urls(self):
        robots = RobotFileParser()
        robots.parse((DOCS / "robots.txt").read_text().splitlines())
        self.assertEqual(robots.site_maps(), [HOME + "sitemap.xml"])
        sitemap = ET.parse(DOCS / "sitemap.xml")
        self.assertCountEqual([e.text for e in sitemap.findall(".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc")],
                              self.pages.keys())
        for url, page in self.pages.items():
            self.assertEqual([t["href"] for t in page.tags["link"] if t["rel"] == "canonical"], [url])
            self.assertEqual(page.meta["og:url"], url)
            self.assertNotIn("noindex", page.meta["robots"])
            for bot in ("Googlebot", "bingbot", "OAI-SearchBot", "Claude-SearchBot", "PerplexityBot"):
                self.assertTrue(robots.can_fetch(bot, url))

    def test_local_destinations_and_fragments(self):
        for url, page in self.pages.items():
            targets = [urljoin(url, link) for link in page.links]
            self.assertIn(DATA if url == HOME else HOME, targets)
            for link in targets + [page.meta["og:image"]]:
                if link.startswith(HOME):
                    parts = urlsplit(link)
                    if parts.path.endswith("/"):
                        dest = self.pages[HOME.rstrip("/") + parts.path]
                        if parts.fragment:
                            self.assertIn(parts.fragment, dest.ids, link)
                    else:
                        self.assertTrue((DOCS / parts.path.lstrip("/")).is_file(), link)

    def test_structured_data_and_preview(self):
        for url, page in self.pages.items():
            self.assertEqual(len(page.tags["h1"]), 1)
            self.assertEqual(page.entities["WebSite"]["url"], HOME)
            self.assertEqual(page.entities["WebSite"]["name"], page.meta["og:site_name"])
            item = page.entities["Article" if url == HOME else "Dataset"]
            self.assertEqual(item["url"], url)
            self.assertEqual(item.get("author", item.get("creator"))["name"], page.meta["author"])
            self.assertEqual(item["image"], page.meta["og:image"])
            self.assertEqual(item["image"], page.meta["twitter:image"])
            self.assertIn(f'<h1>{page.meta["og:title"]}</h1>', page.html)
            self.assertTrue(all(img["alt"] and img["height"] and img["width"] for img in page.tags["img"]))
        page = self.pages[HOME]
        self.assertEqual(page.entities["Article"]["datePublished"], page.tags["time"][0]["datetime"])
        self.assertEqual(page.meta["article:published_time"], page.tags["time"][0]["datetime"])
        dataset = self.pages[DATA].entities["Dataset"]
        self.assertEqual(dataset["distribution"]["contentUrl"], DATA + "matches.csv")

    def test_verification_and_redirects(self):
        config = json.loads((ROOT / "vercel.json").read_text())
        self.assertEqual(config["outputDirectory"], "docs")
        self.assertFalse(config.get("cleanUrls"))
        redirects = {r["source"]: r["destination"] for r in config["redirects"] if r["permanent"]}
        self.assertEqual(redirects["/index.html"], "/")
        self.assertEqual(redirects["/chart-data/index.html"], "/chart-data/")
        self.assertEqual(redirects["/chart-data"], "/chart-data/")
        token = DOCS / "googlefc0e927531cd4f0d.html"
        self.assertEqual(token.read_text().strip(), "google-site-verification: " + token.name)
        self.assertNotIn("/" + token.name, redirects)

    def test_tables_and_chart_match_the_study(self):
        make_chart.check_table(self.pages[HOME].html, self.results)
        with (DOCS / "chart-data/matches.csv").open(encoding="utf-8", newline="") as f:
            points = list(csv.DictReader(f))
        self.assertEqual(len(set(p["match_id"] for p in points)), self.results["main"]["n_matches"])
        self.assertEqual(Counter(p["season"] for p in points), self.results["sample"]["per_season"])
        page = self.pages[DATA].html
        self.assertEqual(make_chart.update_tables(page, make_chart.data_tables(points, self.results)), page)
        for layout in (make_chart.WIDE, make_chart.PHONE):
            chart = ET.parse(DOCS / layout["file"])
            dots = chart.findall('.//{http://www.w3.org/2000/svg}circle[@class="m"]')
            self.assertEqual(len(dots), len(points))
            self.assertIn(HOME + layout["file"], [urljoin(HOME, link) for link in self.pages[HOME].links])
            # The charts retain the analysis order. The downloadable file is chronological.
            ordered = sorted(points, key=lambda p: (p["season"], int(p["match_id"])))
            left, top, width, height = layout["plot"]
            xmin, xmax = make_chart.XLIM
            ymin, ymax = make_chart.YLIM
            for dot, point in zip(dots, ordered):
                x = float(point["completed_dribbles_per90_minus_expected"])
                y = float(point["creation_xg_per90_minus_expected"])
                # SVG rounds to 0.01 pixels and the CSV to six decimal places.
                self.assertAlmostEqual(float(dot.get("cx")), left + width * (x - xmin) / (xmax - xmin),
                                       delta=0.006, msg=point["match_id"])
                self.assertAlmostEqual(float(dot.get("cy")), top + height * (ymax - y) / (ymax - ymin),
                                       delta=0.006, msg=point["match_id"])
