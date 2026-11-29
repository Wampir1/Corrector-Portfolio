# Corrector

Corrector is a web proofreading tool for Russian, English and mixed-language text. It highlights findings in the submitted text and preserves every character, including spacing, punctuation and line breaks.

## How it works

- The Python rule engine uses spaCy, pymorphy3 and curated word families to find repeated words, inflections and related forms. All word-like tokens count toward a rolling twelve-position distance, while matches are evaluated within each language. The rules also flag long dashes, inconsistent currency notation and numbers that violate editorial conventions.
- An optional OpenAI adapter detects likely typos and agreement errors. A finding must match an exact source fragment. Neighboring text resolves duplicate occurrences, and the server deterministically resolves overlapping highlights.
- FastAPI serves the editor and check endpoint. SQLite stores account credentials as a password hash, session records and usage counters. Submitted text is processed in memory. When the OpenAI adapter is enabled, the submitted text is also sent to the selected API provider.

## Run locally

You need Docker with Compose. The initial image build downloads pinned dependencies and the two language models. Leave `OPENAI_API_KEY` blank for a demo that runs its checks locally.

1. Copy `.env.example` to `.env`. In PowerShell use `Copy-Item .env.example .env`. In a POSIX shell use `cp .env.example .env`.
2. Build the application and generate a password hash. Enter a new local password at the hidden prompt.

   ```sh
   docker compose build
   docker compose run --rm --no-deps --entrypoint python corrector -c "from getpass import getpass; from app.auth import hash_password; print(hash_password(getpass('Local password: ')))"
   ```

3. In `.env`, put the generated hash inside single quotes as `APP_PASSWORD_HASH='paste-hash-here'`, then run `docker compose up -d`.
4. Open [the local editor](http://127.0.0.1:8103/corrector/) and sign in as `corrector` with the password you entered. Paste the sample below into **Ваш текст**, then click **Проверить**.

   ```text
   Отчёт — обновлённый отчёт стоит 1200 USD. It includes a new forecast and another forecast for $20.
   ```

To enable the optional OpenAI checks, set `OPENAI_API_KEY` and `OPENAI_MODEL` in your local `.env` and recreate the container with `docker compose up -d`. To stop the demo, run `docker compose down`.

## Tests

The test container runs on synthetic fixtures, with no external API calls. It covers bilingual rule behavior, morphology, exact source preservation, overlap resolution, optional model response handling and session isolation.

```sh
docker build --target test -t corrector-portfolio:test .
docker run --rm --network none corrector-portfolio:test
```

## Dictionary and limits

The Russian derivational dictionary contains 104,266 lemmas in 26,320 families and is adapted from MorphyNet under CC BY-SA 3.0. The notice credits the authors, describes the adaptation and links the pinned upstream source. The dictionary can be recreated with `scripts/build_root_dictionary.py`. [MorphyNet attribution and license](app/data/MORPHYNET-NOTICE.txt)

Russian and English words are compared within their language. English derivational families are manually curated and cover a narrower vocabulary. The algorithms can miss uncommon forms and ambiguous words.
