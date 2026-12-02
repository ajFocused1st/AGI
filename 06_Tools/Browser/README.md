# Browser

`agi_web`: the body's access to the web.

- [web_search.py](src/agi_web/web_search.py): `web_search` - Brave Search API (key in the project's `.env`), cleaned snippets with their page address, a daily cap kept on disk.

Planned: reading a full page (`web_fetch`), limited to pages a search returned.
