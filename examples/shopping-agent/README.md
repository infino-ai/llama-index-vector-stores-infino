# A shopping agent that can search, count and join

A LlamaIndex `FunctionAgent` answers shopping questions over 100,000 Amazon beauty
reviews with two tools and two Infino tables: hybrid search over `reviews` with
star and year filters, and SQL that joins search results to `products` and groups
them, in one query.

## Run it

```sh
pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY; set INFINO_URI to load elsewhere
python prepare.py           # once: downloads about 540 MB, embeds 100,000 reviews, loads two tables
jupyter notebook agent.ipynb
```

`prepare.py` takes a few minutes on a laptop. The notebook's tool cells run without
an API key; the agent cells need `ANTHROPIC_API_KEY`.

## Where the tables live

`INFINO_URI` decides: a local path (default `./shop-infino`), an `s3://bucket/prefix`
URI, or `https://api.platform.infino.ws/<database>` with `INFINO_API_KEY` for Infino
Cloud. Nothing else changes.

## Data

The All Beauty category of
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UC San
Diego): a fixed-seed sample of 100,000 reviews of 40 characters or more, and the
catalog entries of the products they review. Reviews are embedded with
`sentence-transformers/all-MiniLM-L6-v2`.
