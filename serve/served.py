"""The name of the model a server runs itself: one that also passes requests on to others refuses any other name."""
import json
import urllib.request


def model(url):
    """`url`: the server's address, with or without /v1 and what follows it."""
    with urllib.request.urlopen(url.split("/v1")[0].rstrip("/") + "/health", timeout=30) as r:
        return json.load(r)["model"]
