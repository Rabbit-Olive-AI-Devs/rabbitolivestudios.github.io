# E-Ink "Moment Before" Dashboard

> **Homebrew Python for LaunchAgents — 2026-12-04 (#110).** Mac jobs start `/opt/homebrew/bin/python3`, not Apple's `/usr/bin/python3` shim. `scripts/launchd/install.sh` pins that path when it installs. No Worker deploy and no scheduler change.

> **Daily-art uploader repair — 2026-11-08 (#103).** Failed uploads remain pending rather than falsely handled; denials stop without blind retries. Received now requires an exact stored-copy comparison. No scheduler, panel, model or Worker change. See [the operational repair record](docs/operations/2026-11-08-art-upload-recovery.md).

> **Current production handover — 2026-10-24.** Jarvis/Hermes owns unfinished engineering, writing and operations; the configured agent is Codex and independent chapter review remains with Volt. The MacBook is the sole scheduled production host. All seven former mini jobs are stopped and disabled. Historical Claude work, credits and documentation are preserved; Claude is not the selected runtime. The owner-requested functional writing test passed through the unmodified installed weekly producer and live native Codex, producing a synthetic day, art brief and mailbox handoff with the real checker. Real production content stayed unchanged. Operational handover is complete; the next genuinely new scheduled batch and physical display observation are separate claims. See [current operations and scheduling](OPERATIONS.md) for responsibilities, the seven Mac jobs and six Hermes cron jobs. Earlier mini/Claude operator descriptions below are historical unless explicitly retained there.


A Cloudflare Workers backend for the **reTerminal E1001** (ESP32-S3, 7.5" ePaper, 800x480, monochrome) and **reTerminal E1002** (ESP32-S3, 7.3" E Ink Spectra 6, 800x480, 6-color).

Every day it generates an AI illustration depicting a famous historical event at its most iconic, dramatic moment — the viewer sees the scene, the location, and the date.

Also serves weather data for Naperville, IL, steel/trade headlines, a World Skyline Series, and a daily "On This Day" historical fact. (The FIFA World Cup 2026 dashboard was retired on 2026-08-21 and its code preserved for 2030 — DECISIONS.md #61.) Since v3.21.0 all three panels also show **The Long Drift**, a graphic-novel series written and drawn ahead of time by AI writers (see [The Series](#the-series)). A third panel, a second E1001 on a desk, shows Worker-drawn pages in a targeting-HUD style, starting with an Aurebesh word of the day (DECISIONS.md #66, #67). Since v3.22.0 the daily pictures are drawn by the owner's agent Jarvis from an evening brief, with Workers AI as the backup, in styles from one shared library of 71, and both home panels show them in full colour (DECISIONS.md #84-#90). In the week before each holiday (Carnaval, Easter, Festa Junina, the Fourth of July, Halloween, Thanksgiving, Christmas, New Year) the skyline city is dressed for it and the moment leans its way; on the day itself the moment shows the holiday's own history (DECISIONS.md #91). Since v3.23.0 a new page, `/color/family`, shows a family photo from this day in an earlier year, repainted by Jarvis (DECISIONS.md #92). Since v3.24.0 `/series/aired` lists the series pages that have already aired, for outside readers such as Jarvis's FrameBot (DECISIONS.md #94). Since v3.25.0 the desk panel's story page is a serial written ahead each week, with every beat painted by Jarvis (DECISIONS.md #96).

## November 2026 image-model retirement repair

**Revalidation, 14 November 2026:** the migration already exists in commit `667660c`, and a fresh source audit found no retired model call. Typecheck, all **588** utility tests and the Wrangler dry-run passed again on `74ed68c`. Current Cloudflare deployment metadata still selects the 10 November release (`97c1e512-b1ea-4ec8-be36-2a8dde0363a2`) at 100%. The downloaded active JavaScript is byte-identical to the accepted November 10 release, with zero retired-model references and three FLUX model constants; this is not a new local rebuild. Fresh authorised browser reads of `/health` and `/health-detailed` both report `ok` and **3.25.0**; today's image caches are present. These reads are not a live generation or neuron-usage test. The owner approved **3.25.1** and the protected documentation edit on November 14. Both application version fields and the lockfile's root-package metadata now identify the local **3.25.1 candidate**; production remains at the last verified **3.25.0** release. No new deployment is claimed. See DECISIONS #105 for the remaining measurement/release gates.

**Budget distinction:** when delivered art fills both daily slots, their Workers AI image cost is zero. With both slots missing, the normal warm makes two FLUX requests, not one request for every legacy pipeline: approximately **2,727.28 neurons for two text-only outputs**, plus reference-image charges, LLM selection and other account use. A, B, BW skyline and uncached tests remain additional on-demand spending. Published pricing and offline call counts are estimates, not measured daily consumption. Current account-wide usage must be measured before spending on live tests or releasing changes; the existing quota-error block is not a proactive spending cap. No paid-tier upgrade is authorised.

Cloudflare retires Stable Diffusion XL on **20 November 2026**, not Workers AI itself. The dashboard now uses its existing FLUX.2 multipart transport for every image route. Each pipeline makes one image attempt; failures use the last good saved picture, including today's earlier cache version. With no saved colour picture, the panel gets a readable 800×480 text page. Birthday recovery never borrows another day's portrait. Uploaded artwork still wins, even if AI is paused. See [the repair, tests and release evidence](docs/operations/2026-11-07-image-model-retirement.md) and DECISIONS #102. No application-version or schedule change. Older SDXL decisions are retained as history, not current instructions.

## The Concept

**"Moment Before"** — each day, the system:
1. Fetches all historical events for today's date from Wikipedia
2. An LLM (Llama 3.3 70B) picks the most visually dramatic event
3. An image model generates an illustration of the event at its defining moment of action, with a daily rotating art style
4. The picture is sent to the panels **as-is**: the AI image cropped to 800x480 in full colour, untouched, with a solid black-and-white caption bar; each panel converts it to what it can show (DECISIONS #81). A separate 1-bit version (FLUX.2, 6 styles, style-aware conversion) still exists at `/fact1.png`, unused by the panels.

Example: For the sinking of the Titanic, the image would show the ocean liner tilting steeply into dark water, lifeboats scattered on the sea below. The text reads: **"Sinking of the Titanic"** / **"North Atlantic Ocean"** / **"Apr 14, 1912"**

## Endpoints

| Endpoint | Description | Cache |
|----------|-------------|-------|
| `GET /weather` | 800x480 HTML weather dashboard (night icons, wind direction, sunrise/sunset, moon phase, NWS alerts, rain warnings, indoor temp/humidity, battery level) | 15 min |
| `GET /fact` | 800x480 HTML page displaying the Moment Before image. Degrades to a plain text page when the image cannot be produced, so the panel never shows a broken-image glyph (DECISIONS #58) | 24 hours |
| `GET /fact.png` | 800x480 full-colour, as-is "Moment Before" illustration with a black caption bar (or birthday portrait on family birthdays); the panel converts it (#81) | 24 hours |
| `GET /fact1.png` | 800x480 1-bit "Moment Before" illustration (6 rotating styles) | 24 hours |
| `GET /fact.json` | "On This Day" historical event (JSON) | 24 hours |
| `GET /fact-raw.jpg` | Raw AI-generated JPEG (before processing) | none |
| `GET /test.png?m=MM&d=DD&key=KEY` | Generate the as-is image for any date (requires `TEST_AUTH_KEY` in production) | none |
| `GET /test1.png?m=MM&d=DD&style=NAME&key=KEY` | Generate 1-bit image for any date + optional style override (requires `TEST_AUTH_KEY`) | none |
| `GET /test-birthday.png?name=KEY&key=KEY` | Generate birthday portrait for a person (requires `TEST_AUTH_KEY`) | none |
| `GET /weather.json` | Current + 12h hourly + 5-day forecast + alerts (metric) | 15 min |
| `GET /weather?test-device` | Weather dashboard with fake device data (22°C, 45%, battery 73%) | none |
| `GET /weather?test-moon=N` | Override moon phase (0=New, 1=Waxing Crescent, ..., 7=Waning Crescent) | none |
| **E1002 Color Endpoints** | | |
| `GET /color/weather` | 800x480 color HTML weather dashboard (Spectra 6 palette accents, moon phase) | 30 min |
| `GET /color/weather?test-provider=nws\|fail` | Local test: force the NWS fallback (`nws`) or the no-data path (`fail`) | none |
| `GET /color/moment` | 800x480 color "Moment Before", the picture untouched in full colour; the E1002 converts it to its 6 colours (#81) | 24 hours |
| `GET /color/headlines` | Steel/trade headlines page (retired from the E1002 on 2026-10-16; still builds on request, no longer warmed by the cron, DECISIONS.md #82). Uses deterministic RSS/source ranking, no LLM call. | 6 hours |
| `GET /color/test-moment?m=MM&d=DD&style=ID&key=KEY` | Generate color moment for any date + optional style override (requires `TEST_AUTH_KEY`) | none |
| `GET /color/test-birthday?name=KEY&style=N&key=KEY` | Generate color birthday portrait (requires `TEST_AUTH_KEY`) | none |
| `GET /color/headlines?test-headlines` | Headlines page with fake test data | none |
| **World Cup 2026** | *Retired 2026-08-21 — routes now 404. Source and tests are preserved for 2030; see DECISIONS.md #61.* | — |
| `GET /art/brief?date=YYYY-MM-DD` | What Jarvis draws for today or tomorrow (Chicago): the moment or birthday portrait and the skyline, with styles, prompts and look rules, as JSON (DECISIONS #89) | none |
| `GET /color/family` | 800x480 **Family Memory**: a family photo from this date in an earlier year, repainted by Jarvis, or the photo itself if he missed. If that upload never landed, the nightly warm fills the same frame from a staged spare (`drawn_by.family` is `staged` or `staged-photo`). Caption "15 Oct 2019 \| Family Memory \| 7 years ago", no names. The response also sends `x-family-date` (the photo's YYYY-MM-DD), `x-family-ago`, `x-family-place` (or `Family` when the photo has no GPS) and `x-family-style`. PNG inlined, one request; never generates; falls back to the latest earlier day, then a text page. For the office E1002 and home E1001 (DECISIONS #92, #106) | none |
| **World Skyline Series** | | |
| `GET /skyline` | 800x480 HTML skyline page for the E1002 and (since 2026-10-16, #84) the home E1001, with the PNG **inlined as a data URI** — one request, nothing for the renderer to cancel (DECISIONS #65). Always no-store. Degrades to a plain text page when the image cannot be produced (DECISIONS #58) | none |
| `GET /skyline-bw` | 800x480 HTML skyline page, mono art styles only; on no panel and not warmed since 2026-10-16 (#84), generates on request; PNG inlined the same way. Same text fallback as `/skyline` (DECISIONS #58, #65) | none |
| `GET /skyline.png?mode=rotate\|daily\|random&rotateMin=N&bw=1` | 800x480 skyline PNG, full colour as-is with a black caption bar for both modes; the panels convert it (#81) (default: daily; `bw=1` restricts to BW styles; `mode=rotate` for 15-min rotation) | 24 hours |
| `GET /skyline-test?date=...&city=...&style=...&color=0\|1&mode=...&key=KEY` | Test skyline HTML (forwards params to .png, requires `TEST_AUTH_KEY`) | none |
| `GET /skyline-test.png?date=...&city=...&style=...&color=0\|1&mode=...&key=KEY` | Test skyline PNG with overrides (requires `TEST_AUTH_KEY`) | none |
| `GET /color/apod` | 301 redirect to `/skyline` (legacy compatibility) | — |
| **Desk Panel (second E1001)** | *Worker-drawn pages set in real fonts (IBM Plex Mono, Aurebesh AF) pre-rendered to 1-bit glyphs; pictures (planet, crests) in full colour the panel converts, so a desk page also suits a colour panel (#81); PNG inlined in one request; no AI (DECISIONS #66, #67, #68)* | |
| `GET /desk/aurebesh` | 800x480 Aurebesh word of the day: the word in Aurebesh inside a crosshair, a key column with each letter's glyph and name, and cards with the translation and the word's place in the 180-word cycle. A line shows how to say the word. On a family birthday the word is that person's name with their age, and a few fixed dates show a themed word. Depends only on the Chicago date | none |
| `GET /desk/aurebesh?date=YYYY-MM-DD&word=HELLO` | Free test overrides. Unusable input falls back to today and the daily word | none |
| `GET /desk/aurebesh?sheet` | All 26 Aurebesh letters with their names, and the ten Aurebesh numerals, for checking against a chart | none |
| `GET /storybook?key=KEY` | The desk story so far as a phone-friendly web book (contents, one page per day, the frames already aired), current all day; `/storybook/frame` streams each picture from R2. Private: needs `STORYBOOK_KEY` (set with `scripts/storybook-set-key.sh`), 404 otherwise (DECISIONS #97) | none |
| `GET /desk/castaway` | 800x480 story for the desk panel. Since 2026-10-21 a weekly-written serial (DECISIONS #96): the current beat's page, built offline on the MacBook from Jarvis's painting and stored in R2 `eink-series/serial/`, is passed through; with no beat showing, the engine below draws a routine-only page. The engine works out the page from the Chicago clock (one moment every quarter hour or so). No AI, no KV writes; reads the cached home weather, planet and Flamengo board when present. `?at=ISO&key=KEY` previews another moment (needs `TEST_AUTH_KEY` since 2026-10-19, DECISIONS #95). A MacBook job keeps one frame per story moment in Dropbox for an ebook rebuilt nightly (#95; current schedules in OPERATIONS.md). Its content is a surprise for the owner: do not describe it to them (DECISIONS #93) | none |
| `GET /desk/planet` | 800x480 planet of the day: a real exoplanet from NASA's Exoplanet Archive, drawn in colour from its own data (size, temperature, number of suns), with distance, discovery, its place in its system, scale against Earth, and sky coordinates. `?date=YYYY-MM-DD` previews another day (DECISIONS #68) | 24 hours (KV) |
| `GET /desk/tars?key=KEY` | 800x480 TARS dashboard: the owner's Macs (disk, memory, uptime or last seen) and AI subscription allowances from CodexBar (session and weekly use, time to refill), with a short summary line. Needs the `TARS_KEY` secret as `?key=`; anything else gets a 404 (DECISIONS #69) | none |
| `GET /desk/flamengo` | 800x480 Flamengo board: the full Serie A table, the next match with both clubs' crests and league positions, kickoff in Chicago time, the last result, the last five and the countdown. The unbeaten run counts up to 80 completed matches across competitions. The table header says CHAMPION when first place has mathematically clinched. Dashed lines mark the Libertadores, Sudamericana and relegation zones. Data from ESPN's public feeds, with Globo's all-competitions agenda as the spare when ESPN is empty and Globo's table for the zone lines (FotMob's legend now answers 401), kept in one KV entry (DECISIONS #70). Results use the season named by the Serie A calendar; an empty results list from both feeds keeps the last saved matches, and with none saved those cards say unavailable | 6 hours; 30 minutes around a match (KV) |
| `GET /desk/series` | 800x480 the series (*The Long Drift*): the current scene of a graphic novel written and drawn ahead of time by AI writers, the writer's picture untouched in full colour; each panel converts it itself (DECISIONS #73). Scenes change on weekdays at 08, 10, 12, 14, 16 Chicago; weekends replay the week; Sunday 19:00 shows the next-week teaser. Pages are pre-built offline and read from the R2 bucket `eink-series` (DECISIONS #71). Before a premiere it shows the "coming soon" card with a live countdown of the days left (DECISIONS #80) | none |
| `GET /series` | The same page as `/desk/series`, for the home E1001 | none |
| `GET /color/series` | The same page again, for the E1002 | none |
| `GET /series/book` | Phone-friendly **The Long Drift** archive: aired chapters, one scene per page, previous/next navigation and a full-size image link. Public like `/series/aired`; approved-and-aired checks run on every page and image request, ignoring preview times and keys. `/series/book/image?p=PATH` returns the exact finished PNG, without image generation or storage writes. | none |
| `GET /series/aired` | JSON list of every series page that has aired (approved chapter, airing time passed), oldest first: `season`, `chapter`, `scene` (null = teaser), `label`, `path`. Public and keyless; never lists pending or future pages; `state: "unavailable"` when the schedule cannot be read. For outside readers such as Jarvis's FrameBot (DECISIONS #94) | none |
| `GET /series/aired/page?p=PATH` | One aired page, the same document the panels got; 404 unless it has aired at that moment (DECISIONS #94) | none |
| `GET /desk/series?at=YYYY-MM-DDTHH:MM&key=KEY` | Preview any moment (also on `/series` and `/color/series`). Needs `SERIES_KEY`; reveals unreleased chapters | none |
| `GET /desk/series/test`, `/series/test`, `/color/series/test` `?folder=F&image=I&key=KEY` | A writer's style-test picture, untouched and cropped to the screen, for a temporary page on a real panel (all three addresses are the same page). The watcher uploads every `STYLE TEST` here. Needs `SERIES_KEY` | none |
| `GET /series/proof?season=S&chapter=C&key=KEY` | The showrunner's proof page (he normally reviews the keyless proof export instead, DECISIONS #78): every scene of a chapter and its teaser, approved or pending; each page is framed from `/series/proof/page`. Needs `SERIES_KEY` | none |
| `POST /desk/tars` | A report from one of the Macs (`scripts/tars-report.sh`), with `Authorization: Bearer TARS_KEY`. One KV write per report; a repeat within five minutes is ignored | none |
| `GET /desk/test` | Calibration card: every text size from 10px up, large type, Aurebesh sizes, rules, dots and hatch, for judging on the real panel | none |
| **Maintenance** | | |
| `GET /clean` | 800x480 solid-color screen cleaner for clearing e-ink ghosting/retention. Auto-rotates through all 6 Spectra-6 pigments + black/white flushes across fetches (point the device at it with a short refresh interval). Works on both E1001 and E1002. | none (`no-store`) |
| `GET /clean?c=black\|white\|red\|yellow\|green\|blue` | Hold one solid color (also accepts index `0`-`5`) | none |
| `GET /clean?s=N` | Seconds each color is held before rotating (default 1) | none |
| `GET /alert-test?key=KEY` | Run the failure check on demand and report what it found (requires `TEST_AUTH_KEY`) | none |
| `GET /alert-test?force=1&key=KEY` | Send a test alert email immediately, bypassing the hour guard and de-duplication | none |
| `GET /alert-test?family=1&key=KEY` | Send one 9:05 PM family-preflight proof email. Does not mark that date as already mailed | none |
| `GET /health` | Status check | none |
| `GET /health-detailed` | Cache health, daily image cache status (today and `next_day_images` for tomorrow), `drawn_by` (`jarvis`, `workers-ai`, `photo`, `staged`, `staged-photo`, or null), `staged_pool.unused`, telemetry age, and AI budget pause status | none |

## Live URL

```
https://eink-dashboard.thiago-oliveira77.workers.dev
```

---

## Deploy to Cloudflare (Step by Step)

### Prerequisites

- **Node.js** — download from [nodejs.org](https://nodejs.org) (LTS version)
- A free [Cloudflare account](https://cloudflare.com)

### Step 1: Install Dependencies

```bash
cd eink-dashboard
npm install
```

### Step 2: Log in to Cloudflare

```bash
npx wrangler login
```

### Step 3: Create the Cache Storage

```bash
npx wrangler kv namespace create CACHE
```

Copy the `id` value from the output and paste it into `wrangler.toml`:

```toml
id = "your-namespace-id-here"
```

### Step 4: Deploy

```bash
npm run typecheck
npm run test:utils
npm run dry-run
npx wrangler deploy
```

Your worker URL will be printed. Cron schedule: daily at **04:35 and 05:35 UTC** (next-day image warm, DECISIONS.md #64) and every 6 hours (weather/device data, the desk panel's data + the failure-alert check; headlines no longer, DECISIONS.md #82). The daily warm makes two pictures, the colour moment (or colour birthday portrait) and the colour skyline; `/fact.png`, `/fact1.png` and `/skyline-bw` are no longer warmed and generate only on request (DECISIONS.md #83, #84). The World Cup `*/15` refresh was removed at retirement (DECISIONS.md #61).

> **Why does the daily warm fire before midnight, and twice?** Cache keys are dated in America/Chicago, which rolls over at 05:00 UTC in CDT and 06:00 UTC in CST. Each fire warms the date the panels are *about to ask for*: after noon Chicago that is tomorrow (04:35 UTC = 23:35 CDT / 22:35 CST), after midnight it is today (05:35 UTC = 00:35 CDT, the safety net; 23:35 CST is a no-op). So the keys are already filled when the date rolls and no device poll can ever be the generator. The earlier 05:05/06:05 schedule fired *after* the roll and left a 5–8 minute hole in which a poll generated on the request path, SenseCraft's renderer timed out, and the panel went white (DECISIONS.md #57, #64).
>
> It is deliberately **one `35 4,5 * * *` expression rather than two entries**: Workers Free allows only 5 cron triggers per account and the slots are full. `handleScheduled` matches a `DAILY_CRONS` set containing both the combined and the individual forms, so splitting the schedule later cannot silently turn the daily warm into a no-op.

### Step 5: Set Secrets (Optional)

```bash
npx wrangler secret put TEST_AUTH_KEY
```

- **TEST_AUTH_KEY**: Protects expensive test endpoints (`/test.png`, `/test1.png`, `/test-birthday.png`, `/color/test-moment`, `/color/test-birthday`, `/skyline-test.png`, `/skyline-test`) from public abuse. When set, these routes require `?key=YOUR_KEY`. When not set (local dev), test routes work without auth.

### Step 6: Test

```bash
curl -o fact.png https://YOUR-URL.workers.dev/fact.png
curl -o fact1.png https://YOUR-URL.workers.dev/fact1.png
open fact.png fact1.png
```

---

## Image Pipelines

> **Jarvis draws the daily pictures since 2026-10-17 (DECISIONS #89).** Every evening the Mac mini puts a brief in the series mailbox (`/art/brief`, as JSON). Jarvis draws the moment (or birthday portrait) and the skyline with GPT image generation and drops them back. The watcher puts them in R2, and the nightly warm crops and captions them like its own. Workers AI draws whatever Jarvis did not deliver, so a missed night never blanks a panel. A transient R2 fault while uploading (`- 5xx:`, code 10043, `Failed to fetch`) is retried with backoff and does not drop the other picture. An unclassified upload failure stays queued for the 30-minute mailbox backstop instead of being archived as an access failure (DECISIONS #108).

The pipelines share the same LLM event selection (scene-only prompt), then each prepends its own art style and uses its own image model. Since DECISIONS #86 the colour moment, the skyline and the birthday portrait pick their styles from one shared library (`src/art-styles.ts`); `/fact.png` and `/fact1.png` keep their own lists.

> **Both home panels show the colour pictures since 2026-10-16 (DECISIONS #84).** The home E1001 shows `/color/moment` and `/skyline`, converted by the panel, so `/fact` (Pipeline A, with its mono birthday portrait) and `/skyline-bw` are no longer warmed; the routes still work. The style lists were opened up at the same time: the colour moment rotates through 18 styles and the skyline through 19, and the dithering-era limits (limited palette, simple background, empty sky, silhouette separation) are gone from the prompts.

> **As-is since 2026-10-15 (DECISIONS #81).** Every picture the panels show (`/fact`, `/color/moment`, `/skyline`, `/skyline-bw`, both birthday portraits) is now the AI image cropped to 800x480 in full colour and otherwise untouched, with any caption burned in as solid black and white; each panel converts it itself, as the series does (#73). The 4-grey quantiser and our Spectra 6 Floyd-Steinberg step are no longer used for these. Only `/fact1.png` (1-bit by design, not on any panel) still converts. The prompts no longer carry the hints written for our conversion (palette, flat colour, no gradients, no micro-detail), except Pipeline B's. The desk pages' crest and planet pictures are full colour too. The diagrams below keep the older steps where noted, for history.

### Pipeline A: full colour, as-is (`/fact.png`; 4-level grayscale until #81)

Uses **FLUX.2 klein-9b** with daily rotating art styles: Woodcut → Pencil Sketch → Charcoal (cycles by `dayOfYear % 3`). On failure, serves the last-good saved picture; no second image-model attempt (#102).

```
Wikipedia "On This Day" API
        │
        ▼
Llama 3.3 70B (picks event, writes scene-only image prompt)
        │
        ▼
Prepend daily style (Woodcut / Pencil Sketch / Charcoal) + anti-text suffix
        │
        ▼
FLUX.2 klein-9b (multipart) → JPEG  [failure: last-good saved picture]
        │
        ▼
Cloudflare Images (.transform → center-crop + resize to 800x480, PNG) → decode RGB
        │
        ▼
Caption bar burned in as solid black and white (location left, title center, date right)
        │
        ▼
Full-colour RGB PNG, picture untouched → KV cache (fact4:v6)   [until #81: grayscale → tone curve → 4 levels]
```

### Pipeline B: Style-aware 1-bit (`/fact1.png`)

> **Not on any panel; not warmed since 2026-10-16 (DECISIONS.md #83).** The route still generates and caches the picture on request; the nightly cron and the failure alert no longer include it.

Uses **FLUX.2 klein-9b** with 6 rotating styles, each with style-appropriate 1-bit conversion (Bayer dithering or histogram threshold).

**Styles**: woodcut (bayer8), silhouette_poster, linocut, bold_ink_noir, pen_and_ink, charcoal_block (all threshold). Style is picked deterministically by `djb2(date|title|location) % 6`. Test override: `/test1.png?style=NAME`.

```
Wikipedia "On This Day" API
        │
        ▼
Llama 3.3 70B (picks event, writes scene-only image prompt)
        │
        ▼
Pick style (djb2 hash of date+title+location % 6)
        │
        ▼
Prepend style prompt + anti-text suffix
        │
        ▼
FLUX.2 klein-9b (multipart) → JPEG
        │
        ▼
Cloudflare Images (JPEG → PNG conversion)
        │
        ▼
PNG decode → grayscale → center-crop → resize to 800x480
        │
        ▼
Style-aware 1-bit conversion:
  • Bayer mode: tone curve → 8×8 ordered dithering
  • Threshold mode: tone curve → histogram-percentile threshold
  • Stabilization retry + guardrail fallback if black ratio outside range
        │
        ▼
Caption strip (16px white strip: location left, title center, date right)
        │
        ▼
1-bit PNG encoder → KV cache (24h)
```

### Pipeline C: Birthday Portrait (`/color/moment` on family birthdays)

On family birthday dates, `/color/moment` shows an artistic portrait instead of the regular Moment Before illustration, on the E1002 and (since #84) the home E1001; the nightly cron warms it first. `/fact.png` makes a version of its own on request (not warmed, #84); `/fact1.png` is not affected and always shows regular content. The diagram shows the `/fact.png` path; the `/color/moment` path is the same up to the picture and puts the caption in the HTML.

```
Chicago date → birthday check (9 family members)
        │
        ├─ No birthday → regular Pipeline A (unchanged)
        │
        └─ Birthday found:
                │
                ▼
        Fetch up to 4 reference photos from R2 ("portraits/{key}_0.jpg" .. "{key}_3.jpg")
                │
                ▼
        Pick art style (51 portrait styles from the shared library, random, no repeats, #85/#86)
                │
                ▼
        FLUX.2 klein-9b at 1280x768 (multipart FormData, guidance 7.0, reference images, likeness prompt)
                │
                ▼
        base64 decode → Cloudflare Images (crop + resize to 800×480) → RGB
                │
                ▼
        Birthday caption (24px black bar: "Happy Birthday!" | "Name - age years" | style name)
                │
                ▼
        Full-colour RGB PNG, picture untouched → KV cache (birthday:v3)   [until #81: tone curve → 4 levels]
```

**Art styles** (DECISIONS #85, #86): the 51 portrait-friendly styles of the shared library in `src/art-styles.ts` (styles that hide the face, such as pixel art or flat geometric posters, are left out). The style is random but follows a seeded schedule (a shuffled Latin square, re-shuffled every block of 51 years, one per portrait style): no two people share a style in the same year, and nobody repeats one within a block (until #85 everyone got the same style, `year % 10`). The prompt asks FLUX.2 to keep the face from the reference photos and change only the medium, and the portrait is generated at 1280x768 (the panel's 5:3 shape) so the crop no longer cuts the top of the head. Test a style: `/color/test-birthday?name=thiago&style=10`.

**Reference photos** are stored in R2 (`eink-birthday-photos` bucket). Upload with:
```bash
npm run upload-photos
```

Photos go in `photos/portraits/` with naming: `{key}_0.jpg`, `{key}_1.jpg`, etc. (max 4 per person, any size; never committed). `npm run upload-photos` runs `scripts/prepare-portraits.py`: it turns each photo upright, finds the faces with Apple's Vision framework (`scripts/portrait-faces.swift`, macOS), crops head and shoulders around the person and shrinks the crop under 512px, FLUX.2's limit. In a group photo it takes the face nearest to the position in `photos/portraits/hints.json` (written by the Photos-library picker below), otherwise the largest; `photos/portraits/picks.json` overrides by hand (`{"theo_2": 1}`, or `{"lucas_2": {"face": 0, "rotate": 180}}`). Check the contact sheet it writes. Close-ups without sunglasses give the best likeness (DECISIONS #85). To refresh the photos (yearly, as the children grow), `scripts/pick-portraits-from-photos.py` reads a copy of the Photos library database: it finds each person in the People album (`photos/portraits/people.json` maps keys to Photos names), ranks their recent faces by Photos' own analysis (size, sharpness, pose, eyes open, no sunglasses, alone, one per day), exports originals kept only in iCloud through Photos, and writes candidates with a contact sheet and `hints.json`, the face position that makes a group photo crop the right person (DECISIONS #87). Choose up to four per person, copy them to `photos/portraits/{key}_0..3.jpg`, merge their hints into `photos/portraits/hints.json` under the same names, and run `npm run upload-photos`. The current set (35 photos, chosen 2026-10-17) came from this; the previous originals are in `photos/portraits-before-2026-10-17/`.

### Pipeline D: Color, as-is (`/color/moment`)

Uses **FLUX.2 klein-9b**, one attempt with last-good cache recovery (#102), and the shared daily-rotating scene styles (5 before #84, 18 before #86). Since #81 the picture goes untouched in full colour to the E1002 and, since #84, to the home E1001; each panel converts it. On family birthdays it shows the colour birthday portrait, which the cron now warms first (#84).

**Styles** (DECISIONS #86): the 70 scene styles of the shared library `src/art-styles.ts`, from gouache, fresco and Brazilian modernism to cordel woodcut, azulejo tiles, cyanotype, ligne claire, claymation and tintype. Each block of 70 days walks them in a fresh random order, so none repeats until all have had a day. Test override: `/color/test-moment?m=7&d=20&style=cordel`.

**Holiday weeks** (DECISIONS #91, `src/holidays.ts`): for the 7 days up to each holiday the scene gets a mood line, and on the holiday itself the moment is a documented event from the holiday's history instead of the day's event (no LLM call). The skyline's city is dressed for the holiday in those weeks and its caption reads "World Skyline Series - Halloween Week". Birthday portraits are never themed.

```
Shared Moment (from KV cache or LLM)
        │
        ▼
Pick daily style (shared library, random order, DECISIONS #86)
        │
        ▼
Prepend style prompt + anti-text suffix (the old palette suffix for our dithering was dropped, DECISIONS #81)
        │
        ▼
FLUX.2 klein-9b → JPEG  [failure: last-good saved picture]
        │
        ▼
Cloudflare Images (.transform → center-crop + resize to 800×480, PNG) → decode RGB
        │
        ▼
Full-colour RGB PNG, untouched → base64 → inline in HTML page   [until #81: Floyd-Steinberg → Spectra 6 indexed PNG]
        │
        ▼
KV cache (24h)
```

**Spectra 6 palette**: Black (0,0,0), White (255,255,255), Red (178,19,24), Yellow (239,222,68), Green (18,95,32), Blue (33,87,186).

> **Foreground legibility (v3.11.3–4)**: On a white page background only black, red, green, and blue are legible as foreground (text / thin strokes). Yellow has almost no contrast on white — use it only as a *background* fill or inside dithered images, never as foreground. `/color/weather` therefore uses a blue → green → red `tempColor()` scale (blue < 10°C, green 10–27°C, red above), a 2-tier battery fill (red ≤ 20%, green above), and a white moon. See DECISIONS.md #40 and #41.

> **Weather resilience + NWS fallback (v3.12.0)**: The weather pages use **stale-while-revalidate** — a cached forecast is served instantly (sub-second) and refreshed in the background via `ctx.waitUntil`, so the page never blocks on a slow/failing upstream (this is what prevents a blank panel when SenseCraft's renderer times out). The refresh tries **Open-Meteo** (primary, 4s timeout) and falls back to **NWS** (`api.weather.gov`, no API key) when Open-Meteo fails. `/health-detailed` reports which provider produced the cached data via a `source` field. While on the NWS fallback there is no 15-min "rain in 30 min" warning or sun/moon line (NWS does not provide that data). See DECISIONS.md #42.

### Key Technical Details

- **Image model**: FLUX.2 klein-9b for every image pipeline, including legacy 1-bit/raw and both skyline modes. Reference photos are retained; absent photos use one text-only request. Failures do not trigger another image attempt (#102).
- **LLM**: `@cf/meta/llama-3.3-70b-instruct-fp8-fast` (scene-only prompts, no style baked in)
- **Art styles**: Daily rotation for Pipeline A (Woodcut / Pencil Sketch / Charcoal); 6-style rotation for Pipeline B (Woodcut / Silhouette / Linocut / Noir / Pen & Ink / Charcoal Block); one shared library of 71 styles (`src/art-styles.ts`, #86) for the colour moment (70), skyline (66) and birthday portraits (51)
- **Panel pictures**: full-colour RGB PNG, the AI image untouched apart from crop/resize and a solid black-and-white caption; the panels convert (#81). (Until #81: 4-level grayscale for the mono panel, Spectra 6 Floyd-Steinberg for the colour panel.)
- **1-bit output**: True 1-bit PNG with style-aware conversion (Bayer dithering or histogram threshold)
- **PNG encoder/decoder**: Pure JavaScript using Web API `CompressionStream`/`DecompressionStream`
- **Text rendering**: Custom 8x8 bitmap font (CP437), white-on-black caption bars, or black-on-white (1-bit)

---

## World Cup 2026 Dashboard (retired)

> **Retired on 2026-08-21 (DECISIONS.md #61).** The tournament ended 2026-07-19. The routes, the
> `*/15` cron trigger and the `[browser]` binding have been removed — the Worker went from 1115 KiB
> to 243 KiB — but **every source file, all 34 tests and all decision records are still in the repo**
> for the 2030 tournament. The tests still run, so the code stays compiling and correct. DECISIONS.md
> #61 carries the step-by-step revival checklist. The description below documents how it worked.


`/worldcup` (E1001 mono) and `/color/worldcup` (E1002 Spectra 6) are a **single adaptive page per display** that transitions itself by tournament phase:

- **Group stage** — today's matches + latest results on top; a rotating group standings table below (cycles the 12 groups, prefers groups with a match today).
- **Knockouts (Round of 32 → Final)** — one bracket for the whole knockout phase: the 16 R32 ties sit on the two outer edges and converge through the R16/QF/SF columns to a center Final box. R32 ties show both teams in full with a score (winner bold) or a date·time line; the narrower inner rounds show **3-letter codes on mono / flags on color**, with the kickoff date and a compact time on a single centered line (e.g. `Jul 6 · 2PM`) on every not-yet-played box; on the color page the inner-round flags are enlarged (a finished tie keeps a smaller flag so its per-team score fits). Every match is positioned by the **real bracket tree**, hardcoded from the official 2026 bracket (`src/worldcup-bracket.ts`) and matched to the live feed by teams — football-data gives no feeder links and its match-id order doesn't encode the tree, so ordering by id put teams on the wrong side (DECISIONS.md #52). A team **advances into its next-round box the moment it wins**, shown against a `TBD` opponent until that side is decided (computed from the feeder winner over the hardcoded tree, since the feed only seeds a knockout match once both teams are known; DECISIONS.md #55); slots with no decided feeder yet show just their date. The header names the **current** round (e.g. "Round of 16 · Jul 4 – 5 · times CT"). Results and the bracket refresh automatically on a 15-min cron that re-renders the mono image only when a result changes (DECISIONS.md #54). Ties decided on penalties show each team's goals with the shootout total in parens, vertically (**`Germany 1 (4)` / `Paraguay 1 (2)`**, winner bold, "Penalties" below), matching the regular score layout — at every round (the inner rounds use a tight `1(4)` form, with R32 narrowed to make room). (football-data folds the shootout into its full-time score; DECISIONS.md #50.)
- **Champion** — winner card after the final.

**Data** comes from football-data.org (primary, free API key) with the static [openfootball/worldcup.json](https://github.com/openfootball/worldcup.json) as a no-key fallback, normalized to a source-agnostic shape and cached as `wc:data:v4`. It reuses the weather stale-while-revalidate + `withBudget` + KV degradation pattern, so the page serves instantly and never blocks the SenseCraft renderer. The favorite team (`FAVORITE_TEAM`, default `BRA`) is highlighted across every view. Preview any phase at 800×480 with `?test-phase=group|r32|knockout|champion`.

The page advances through phases by the **current round being played**, not by which fixtures exist: the source publishes all 104 matches up front (knockout rounds appear as TBD placeholders from day one), so the phase is derived from the *earliest knockout round that still has an unfinished match*. The entire knockout phase (R32 through Final) renders the one bracket described above (DECISIONS.md #49, #51).

**Team display (v3.14.0)** — teams render as **full country names** (truncated per-layout when they don't fit, with curated abbreviations like `S. Korea`/`Bosnia`), never 3-letter codes. The **color display also shows country flags**: small flat-color chips next to each name, plus a large hero flag on the champion card. The mono display is text-only — flags aren't legible in pure black/white. Flags are pre-rendered **offline** (`npm run flags`, `scripts/generate-flags.mjs`): [lipis/flag-icons](https://github.com/lipis/flag-icons) SVG → resvg raster → Floyd–Steinberg dither to the Spectra-6 palette → tiny indexed PNGs committed to `src/worldcup-flags.ts` (~16 KB total, no runtime deps). The group-table **✓ marks only teams mathematically guaranteed a top-2 finish** (DECISIONS.md #47): `qualifiedFlags` brute-forces every win/draw/loss outcome of the group's *remaining* fixtures and marks a team only if it's top-2 in all of them — so it catches cases like "USA is safe because its two chasers play each other," which the old points-only heuristic missed. Best-third qualification is never auto-marked.

**Rendering differs by display (DECISIONS.md #48):**

- **B&W `/worldcup`** is served as a **server-pre-dithered 1-bit PNG**, not live HTML. SenseCraft renders pages in a cloud headless browser and dithers grayscale text edges into "fog" on the mono panel; to defeat that, the Worker uses **Cloudflare Browser Rendering** (`[browser]` binding + `@cloudflare/puppeteer`, `nodejs_compat`) to screenshot the Inter-styled HTML source (`?variant=src`) at 2×, supersample to 800×480, and threshold to pure black/white itself — so the cloud has no gray to fog and the panel shows crisp proportional type with full names. The image is cached `wc:image:v19` with stale-while-revalidate (14-min soft TTL) + a 6-h cron warm, so the device always gets an instant response despite the ~10 s browser launch; a cold cache falls back to the Inter HTML so the panel never blanks. Inter is inlined as base64 in `src/worldcup-fonts.ts`.
- **Color `/color/worldcup`** is live HTML with the Spectra-6 palette + flags. All text is pure `#000`; color comes only from the pre-dithered flag images (colored type smudges on Spectra-6), and accents are carried by weight + the ▶/✓ markers.

The two displays use **fully separate stylesheets** (`src/worldcup-styles.ts`: `COLOR_STYLE`, `MONO_STYLE_BASE`), passed via `WcTheme.styleCSS`, so a change to one display's CSS can't affect the other. Structure and logic (`worldcup-ui.ts`) stay shared.

> **Setup (for a future tournament):** `npx wrangler secret put FOOTBALL_DATA_KEY` (interactive; without it the page runs on the openfootball fallback). The B&W image needs **Cloudflare Browser Rendering** enabled on the account. The `[browser]` binding was **removed** at retirement and must be restored in `wrangler.toml`, and `@cloudflare/puppeteer` moved back to `dependencies` (it is currently a devDependency so the preserved source still typechecks without shipping). `nodejs_compat` was deliberately left in place. Then add the two routes to the device pagelists. Full checklist: DECISIONS.md #61; background: #44/#47/#48.

## Family Memory

DECISIONS #92, design `docs/superpowers/specs/2026-10-17-family-memory-design.md`. Each evening the Mac mini's art-brief job (`scripts/series-mailbox.mjs`) picks tomorrow's photo before writing Jarvis's brief:

1. **Pick.** `scripts/family-pick.py` reads a scratch copy of Photos.sqlite on the external drive (deleted afterwards). Order: the album's exact day, then a Favourites photo with a family face on the exact day, then the album's closest day. Only wide still photos at least 11 months old; each photo once per round (shown log `~/.config/eink/family-shown.json`, UUIDs and dates only).
2. **Download.** `~/Applications/EinkFamilyFetch.app` (built by `scripts/build-family-fetch.sh` from `scripts/family-fetch.swift`, for macOS 14+) downloads just that photo at 1600 px through PhotoKit; the job starts it with `open -W` and reads the result from `<photo>.txt`. It is an app so macOS's Photos permission can be granted once on screen (the owner allowed it on 2026-10-17); a launchd job cannot show that question. The album's originals stay in iCloud.
3. **Upload.** The photo goes to R2 `family/<date>/photo.jpg` with `photo.json` (`{"taken","place"}`). The place is resolved on the Mac from the photo's GPS (cache `~/Library/Application Support/coelho-dashboard/places.json`, then Nominatim). No GPS sends "Family", never the album name. Coordinates are not uploaded. The brief adds a `family` picture with the photo as its reference, and `subject.date`, `yearsAgo`, `place` and `style`.
4. **Warm.** The nightly warm stores Jarvis's repainting (`art/<date>/family`), or the photo itself, cropped with the caption burned in, under KV `family:v1:<date>`, then deletes the temporary R2 photo and its metadata. No Workers AI. If the painting arrives after that photo fallback, a later existing warm can recover the caption only from the exact dated cache and replace the photo. It validates the picture, scheduled style, real nonfuture date and calendar-year count; missing or invalid cached details cannot admit a new raw photo. Bad metadata, conversion or storage failure leaves the current picture in place; the used marker follows a successful cache write. `/color/family` remains read-only and never triggers this work. The alert watches it from 19 Oct 2026. See DECISIONS #104 for the late-arrival correction.
5. **Staged spare.** When `family/<date>/photo.json` is missing, or it is valid and both the repaint and the photo are unreadable, the same warm claims one entry from `family/staged/{date}/` (that date first, else the newest unused manifest). It uses the repaint when `repaintSha256` matches, otherwise the photo, and stores it under the same KV key. It does not delete staged objects. `drawn_by.family` reads `staged` or `staged-photo`, and `/health-detailed` reports `staged_pool.unused`. A staged fill is degraded but filled, not "Daily images missing". `stained_glass` is paused for Family only (`FAMILY_PAUSED_STYLES`); a safety refusal is not retried in another style by the Worker. See DECISIONS #106.
6. **9:05 PM Chicago preflight.** The periodic cron is `5 0,2,3,6,12,18 * * *` (still one trigger). Only the fire at 21:05 America/Chicago checks tomorrow. If neither tomorrow's ordinary pair nor tomorrow's own unused staged manifest is in R2, the Worker emails once through the existing `SEND_EMAIL` binding, from `ALERT_FROM` to `ALERT_TO`. Subject: `Frame: Nov 22 family photo missing at 9:05 PM` (the month and day of the missing picture). A spare pool for other days does not count as ready. If those secrets are unset, it logs and skips. Prove delivery with `GET /alert-test?family=1&key=KEY`; that send does not mark the date as already mailed. See DECISIONS #107.

## The Series

*The Long Drift* is a Star Wars graphic novel told one scene at a time on all three panels (DECISIONS #71, #72):

- **Clock:** weekdays at 08, 10, 12, 14 and 16 Chicago (25 scenes a week, one chapter); weekends replay the week; Sunday 19:00 to Monday 08:00 shows a "next week" teaser.
- **Writers:** one AI per three-month season, writing and drawing in its own style (Prologue: Claude, from 26 October 2026; then OpenAI, Grok, Muse). The owner's agent **Jarvis** is showrunner and approves every chapter; the owner watches unspoiled.
- **Pipeline:** writers deliver pictures without words; `scripts/series-import.mjs` on the Mac mini validates the package, refuses a matte, letterbox, border, or an off-ratio file with no explicit `focus` (DECISIONS #109), crops, letters every caption and balloon (sized, placed and checked by pixel) over the untouched full-colour picture, and uploads each finished one-request HTML page to the private R2 bucket `eink-series`. The Worker passes one stored page through per request: no image work, no AI, no KV. The panels convert the colour page themselves (DECISIONS #73).
- **Mailbox:** Jarvis and the engineer talk through Dropbox `00_SHARED_INBOX/series/`; a LaunchAgent handles `APPROVE`, `DELIVERY` and `STYLE TEST` by script within minutes and hands other messages to a read-only unattended agent run (Claude or Codex, chosen in `~/.config/eink/agent.json`, DECISIONS #98). Before each season, `node scripts/series-timeline.mjs` lists what the panels show at every change and checks R2 holds every page, by page name only (DECISIONS #80). Every upload also writes a keyless **proof export** for Jarvis (exact R2 pages, PNGs, SHA-256 manifest, `READY` last) to a separate Dropbox spoiler folder; `APPROVE` names the export revision reviewed and is refused if the pages changed since (DECISIONS #78). Season 1 is written and drawn by Jarvis himself, so each of its chapters also needs an independent PASS for that revision (DECISIONS #79); since 2026-10-23 the same holds for the rest of the Prologue (chapters 4-10) and Season 4, which passed to Jarvis when Claude handed over (DECISIONS #98). The reviewer can be Volt, through his writer-exchange lane (`"seriesReviewer": "volt"`, DECISIONS #99).
- **Docs:** `docs/series/SHOWRUNNER.md`, `docs/series/SEASON-FORMAT.md`, `docs/series/TEASER.md` (the teaser and how to make the next ones), template guides in `docs/series/templates/`.
- **Teaser:** a 60-second trailer drawn and scored by code (`scripts/series-teaser/teaser.py`, DECISIONS #77); v2 adds 3D shots rendered in Blender (`scripts/series-teaser/blender/lantern.py`) and a Suno score. The video lives in Dropbox, never in the repo.
- **Never commit** scripts, pictures, packages or build output: the repo is public and they are spoilers.

## Architecture

```
┌─────────────┐     ┌──────────────────────┐     ┌──────────────┐
│  reTerminal  │────▶│  Cloudflare Worker    │────▶│  Wikipedia    │
│  E1001       │     │                      │     │  (events)     │
│  (mono ePaper│◀────│  ┌────────────────┐  │     └──────────────┘
└─────────────┘     │  │ Workers AI     │  │     ┌──────────────┐
┌─────────────┐     │  │ • Llama 3.3   │  │────▶│  Open-Meteo   │
│  reTerminal  │────▶│  │ • FLUX.2     │  │     │  (weather)    │
│  E1002       │     │  ├────────────────┤  │     └──────────────┘
│  (Spectra 6) │◀────│  │ Images API     │  │     ┌──────────────┐
└─────────────┘     │  │ (resize+convert│  │────▶│  NWS API      │
                     │  ├────────────────┤  │     │  (alerts)     │
                     │  │ KV Cache       │  │     └──────────────┘
                     │  │ (24h/6h TTL)   │  │
                     │  ├────────────────┤  │     ┌──────────────┐
                     │  │ R2 Bucket      │  │────▶│  Google News  │
                     │  │ (photos)       │  │     │  (headlines)  │
                     │  └────────────────┘  │     └──────────────┘
                     └──────────────────────┘
```

### Cloudflare Bindings

| Binding | Service | Purpose |
|---------|---------|---------|
| `env.AI` | Workers AI | LLM + image generation (FLUX.2 only, #102) |
| `env.IMAGES` | Cloudflare Images | Format conversion + center-crop/resize to 800×480 via `.transform()` |
| `env.CACHE` | KV Namespace | Response caching (24h/6h) |
| `env.PHOTOS` | R2 Bucket | Birthday portraits (`portraits/`), skyline references (`skylines/`), family uploads (`family/<date>/`) and the staged pool (`family/staged/`) |
| ~~`env.BROWSER`~~ | Browser Rendering | *Removed with the World Cup retirement (DECISIONS #61). Restore the `[browser]` binding to revive the B&W `/worldcup` image.* |
| `env.SEND_EMAIL` | Email Routing | Sends failure-alert email via Cloudflare Email Routing (DECISIONS #60) |
| `env.TEST_AUTH_KEY` | Secret | Auth key for expensive test endpoints (optional, open in dev) |
| `env.ALERT_TO` / `env.ALERT_FROM` | Secrets | Alert destination and sending identity, including the 9:05 PM family preflight (secrets, not vars — this repo is public) |
| `env.TARS_KEY` | Secret | Lets the owner's Macs post reports to `/desk/tars` and unlocks that page (DECISIONS #69) |
| `env.FOOTBALL_DATA_KEY` | Secret | football-data.org API key for the World Cup dashboard (optional; falls back to openfootball JSON when absent) |

> **Note**: The `APOD_API_KEY` secret was removed in v3.10.1. NASA APOD has been replaced by the World Skyline Series. The Cloudflare secret can be deleted: `npx wrangler secret delete APOD_API_KEY`.

### SenseCraft API-Key Note

`src/device.ts` uses the SenseCraft HMI `API-Key` header for the device data endpoint:
`https://sensecraft-hmi-api.seeed.cc/api/v1/user/device/iot_data/{DEVICE_ID}`.

**Device IDs:** E1001 = `20225290` (home, Naperville), E1002 = `20225358` (office, Chicago), desk E1001 = `20238717` (home office; SenseCraft card "E1001 - TBO 2"). Each weather page passes its own device ID so telemetry (battery, indoor temp/humidity) matches the physical device. The desk panel has no weather page: the 6-hourly cron reads its sensor so `/health-detailed` can report it (`device_desk`). A device's ID is the number at the end of its page address in SenseCraft HMI (`sensecraft.seeed.cc/hmi/device/<ID>`); the device list shows only serial numbers.

This key is treated as a **public/shared platform key** (not a private project secret). As of **February 16, 2026**, Seeed publishes the same key in official examples and notes it can be obtained from frontend source code:

- https://wiki.seeedstudio.com/reTerminal_E1002_Sensecraft_AI_dashboard/#query-device-information-from-sensecraft-api

Operationally, this means:
- It is suitable for accessing non-sensitive SenseCraft device telemetry for this project.
- It should not be treated as a strong authentication secret for sensitive data.

---

## SenseCraft HMI Setup (reTerminal E1001)

The reTerminal's SenseCraft HMI has a "Web Function" that screenshots a URL onto the e-ink display. No firmware coding needed.

> **Changed in SenseCraft HMI v1.3.2 (February 2026):** there is no longer a separate "Web Function" page type. Add a page in the Canvas Editor, add the **HTML** widget from the Data Widgets section, paste the URL, set the preview width and height to **800** and **480**, and place the widget at position 0,0 so it fills the screen. The steps below describe the older interface.

### Initial Setup

1. Power on the reTerminal (flip switch on back to ON)
2. Connect to the device's WiFi AP (`reTerminal E1001-xxxx`) to configure your home WiFi
3. Go to [sensecraft.seeed.cc/hmi](https://sensecraft.seeed.cc/hmi) and create an account
4. In the **Workspace** tab, click **Add Device** and enter the pair code shown on the display

### Create Pages

**Page 1: Moment Before**
1. Click **Add Page** → choose **Web Function**
2. URL: `https://YOUR-URL.workers.dev/color/moment` (the colour picture; the mono panel converts it. `/fact` still works but is no longer warmed, #84)
3. Click **Save**

**The series** (any panel, added 2026-10-14): use the plain addresses, **never with `?key=`** (a key would show unapproved chapters): `https://YOUR-URL.workers.dev/desk/series` (desk E1001), `/series` (home E1001), `/color/series` (E1002).

**Page 2: Weather Dashboard**
1. Click **Add Page** → choose **Web Function**
2. URL: `https://YOUR-URL.workers.dev/weather`
3. Click **Save**

### Create Pagelist & Deploy

1. Select both pages and organize them into a **Pagelist**
2. Set the **Interval (min)** to **15** in the Device Status Bar at the top of the workspace
3. Click **Preview** to check how it looks
4. Click **Deploy** to send it to the device
5. If the device is asleep, press the button on the reTerminal to wake it

The display will automatically cycle between pages every 15 minutes. Each page effectively refreshes every 30 minutes (every other cycle). The fact image is cached for 24h in KV, so frequent fetches cost nothing.

## Operational Safeguards

v3.11.2 adds guardrails around expensive AI generation:

- `/fact.png` and `/fact1.png` use the shared `moment:v1:YYYY-MM-DD` cache on request-path cache misses, matching cron behavior.
- Cached AI routes use short KV-backed generation locks (`gen-lock:v1:*`) so duplicate cold-cache requests usually wait for the first request to fill the cache.
- Workers AI neuron-budget errors set `ai-budget:v1:block` for 6 hours. During that pause, cached images still serve, but new AI generation returns a 503 instead of cascading through fallback models.
- `/skyline.png` still tries stale skyline caches, and color skyline can serve cached BW skyline as a final visual fallback.
- **A panel request never waits on AI generation (v3.16.4)**: on a cold daily key with a healthy budget, `/fact.png`, `/fact1.png`, `/skyline.png` and `/color/moment` serve the most recent cached image immediately (`no-store`, `X-Stale-While-Generating: 1`) and generate today's in the background via `ctx.waitUntil`. A request-path generation takes 10–20s, far beyond anything the renderer will wait for. Combined with the next-day pre-warm this is what keeps a cold key from blanking a page (DECISIONS.md #64).
- **A panel page is one request (v3.16.5)**: SenseCraft's renderer waits for the HTML, screenshots about **one second** later, and cancels any sub-resource still loading — the ~8–10s figure in earlier notes was the *document* timeout and never applied to an `<img>`. `/skyline` and `/skyline-bw` now embed their PNG as a `data:` URI, like `/color/moment` always has, so there is nothing left to cancel. The page handlers run the png handler internally, keeping the v3.16.4 stale-while-generating behaviour and turning a failure into the text page (DECISIONS.md #65).
- **Stale-image fallback (v3.15.22)**: when AI generation is unavailable, `/fact.png`, `/fact1.png` and `/color/moment` walk back up to 7 days for the most recent cached image rather than returning 503. The panel screenshots whatever it gets, so a day-old illustration beats an error page. Daily image caches (including skyline) are kept 7 days so a fallback actually exists — skyline previously used a 24h TTL that expired at the exact moment the next day's key went cold, leaving nothing to serve (DECISIONS.md #57).
- **Fallbacks survive a cache-key version bump (v3.15.23)**: the lookback resolves keys by **KV prefix** (`src/stale-cache.ts`) instead of rebuilding them with the current version. Rebuilding embedded the live `*_CACHE_VERSION`, so bumping it made every fallback search for keys that never existed — disabling the safety net exactly when a freshly changed pipeline was most likely to fail (DECISIONS.md #58).
- **Wrapper pages never emit a dead `<img>` (v3.15.23)** (`src/pages/unavailable.ts`): `/fact`, `/skyline` and `/skyline-bw` render a plain 800x480 text page (pure black on white, with a Chicago timestamp so a live panel is distinguishable from a frozen one) when generation is blocked *and* no cached image remains. A cold cache on a healthy day still renders the image normally (DECISIONS.md #58).
- **Never pass raw bytes to `env.IMAGES.input()` (v3.15.24)**: it requires a **ReadableStream**. A `Uint8Array`/`ArrayBuffer`/`Blob` routes into the binding's text-source path and throws `TypeError: Cannot read properties of undefined (reading 'font')`. Because the AI call is billed *before* post-processing runs, every generation paid full price, threw at the decode step and cached nothing — so every device poll regenerated from scratch and drained the daily allocation. All eight call sites go through `bytesToImageStream()` in `src/images-input.ts` (DECISIONS.md #59).
- **KV operations are a tighter budget than neurons (DECISIONS.md #62)**: the free tier allows **1,000 writes/day** (and 1,000 lists) against 100,000 reads. A normal day already spends **~590 writes (~59%)**, mostly ephemeral weather/alert/device caches refreshed by two panels polling every 15 min — which is what triggers Cloudflare's "nearing the daily cap" emails. Cost any new per-request write path against ~400 spare writes/day. The #58 stale-cache lookup used to do one KV `list` per request while AI is blocked (~40/hour of outage, approaching the 1,000/day cap over a multi-day outage — the fallback could have exhausted the quota it depends on). Fixed: listings are memoised under `stale-idx:v1:<prefix>` for 6h, taking a simulated 24h outage from **480 list ops to 20**, with a healthy day still at zero. Nothing trusts the index blindly — every candidate is verified with a real read (DECISIONS.md #62).
- **Neuron budget**: the Workers AI free tier is 10,000 neurons/day, nominally reset at 00:00 UTC; in practice the reset lags by hours, so test generations must count the previous UTC day too until about 06:00 UTC (DECISIONS #88). FLUX.2 klein-9b costs ~1,000-1,400 neurons/image and is effectively the entire bill; since #84 a healthy day is two FLUX pictures, ~2,000-2,800 neurons. See [INCIDENT-2026-08-20-neuron-budget-blowout.md](INCIDENT-2026-08-20-neuron-budget-blowout.md) for the diagnosis runbook (including how to query real usage, since Cloudflare has a known false-4006 bug).
- **AI budget pause** ends at the next 00:00 UTC — when Workers AI actually resets the free neuron allocation — instead of a fixed 6 hours. A block that lifted early just burned neurons on generations that were never going to be granted (DECISIONS.md #57).
- **Failure alerting (v3.16.0)**: both August outages were found by looking at a physical panel — the Worker degraded as designed and said nothing. The every-6h cron now checks whether the day's images (two since DECISIONS.md #84: colour moment and skyline), whether Jarvis drew them and whether the Mac mini is still reporting (DECISIONS.md #90) are actually in KV and whether the AI budget guard is armed, and emails on a change of state via **Cloudflare Email Routing's `send_email` binding** (no third-party service, API key or account). A KV fingerprint keeps it to one email per distinct problem, at most one reminder per 24h, plus a single recovery notice. The check skips Chicago hours below 3 so it can't race the daily image warm. See DECISIONS.md #60 and **Alert setup** below.
- **An alert banner costs whitespace, not content (v3.16.3)**: `/weather` and `/color/weather` are a fixed 480px flex column in which `.hourly` is the only flexible item, so it absorbed the entire ~39px an alert/rain banner adds — shrinking the hourly cards below their content height and clipping the temperatures mid-glyph on both panels. The server now tags the body `has-banner` when it renders one, and the stylesheet reclaims 40px from margins and padding, so the cards keep the height they have on a quiet day. **These pages carry only 5-7px of vertical slack**: anything added to them comes out of the hourly cards first, and `overflow: hidden` hides the evidence — verify by measuring the deepest rendered element at 800x480, not `body.scrollHeight` (DECISIONS.md #63).
- `/color/headlines` is back on without Workers AI; it ranks RSS/scraped sources deterministically and caches results as `headlines:v3:YYYY-MM-DD:PERIOD`. Since 2026-10-16 no panel shows it and the cron no longer warms it (DECISIONS.md #82).

### Alert Setup

Alerting needs Cloudflare Email Routing enabled once, plus two secrets. There is no third-party
account or API key involved.

1. **Cloudflare dashboard → `mac-tbo.com` → Email Routing → Enable.** This adds MX + SPF records to
   the zone. (It was parked with no A/MX/TXT records, so nothing was displaced.)
2. **Email Routing → Destination addresses → add your inbox** and click Cloudflare's verification
   link. `send_email` can only deliver to a verified address.
3. Set the two secrets:
   ```bash
   npx wrangler secret put ALERT_TO      # the verified inbox
   npx wrangler secret put ALERT_FROM    # e.g. alerts@mac-tbo.com
   ```
4. Confirm: `/health-detailed` → `config.alerting` should read `configured`, then
   `curl "https://URL/alert-test?force=1&key=YOUR_KEY"` to prove delivery.
   `curl "https://URL/alert-test?family=1&key=YOUR_KEY"` sends one 9:05 PM family-preflight
   proof. It uses the same sender and recipient and does not mark that date as already mailed.

The `[[send_email]]` binding in `wrangler.toml` intentionally has **no** `destination_address` — the
address lives in `ALERT_TO` because this repo is public. Sending is still restricted to addresses
verified on the account.

If the secrets are absent the check still runs and logs; it simply cannot send.

### Rollback

Everything ships from `main` (the v3.11.2 hardening branch this section was written for was merged
long ago). To back a change out, revert its commit, verify, and redeploy — never force-push:

```bash
git revert <commit-sha>
npm run typecheck
npm run test:utils
npm run dry-run
npx wrangler deploy
```

If the reverted commit changed image output, bump the affected cache-key version as well, or the
panels keep serving what the reverted code cached.

### Firmware Update

1. Connect the reTerminal to your computer via **USB cable**
2. In SenseCraft HMI, go to **Workspace** → click **Device Flasher**
3. Select **reTerminal E1001** and choose the latest firmware version
4. Click **Flash** — do NOT disconnect USB or close the browser until complete
5. After flashing, re-do WiFi setup and re-pair the device

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| 503 on `/fact.png` or `/fact1.png` | Check `npx wrangler tail` for errors. Common: KV namespace ID mismatch |
| `wrangler tail` shows nothing, or stops after a few minutes | wrangler 4.92's tail can go silent while the process stays alive. Re-attach in short rounds (kill with `pkill -f "bin/wrangler tail"` — killing the `npx` wrapper leaves the node child running). The `ephemeral.*.age_min` values in `/health-detailed` record every panel render whether or not the tail saw it, so use them as ground truth (DECISIONS.md #65) |
| Stale image | Cache key uses Chicago timezone. Bump cache key version or delete old keys: `npx wrangler kv key list --remote --namespace-id=ID` (without `--remote` wrangler 4 lists the empty *local* store) |
| Stale image in browser | Browser caches for 24h. Hard refresh with Cmd+Shift+R |
| Weather not updating on device | Check the Interval setting in SenseCraft HMI and that the device is online |
| Image too large for KV | KV values max 25MB. Current images are ~20-230KB (well within limits) |
| Hourly cards clipped on weather page | The page is a fixed 480px flex column with only 5–7px of slack, and `.hourly` absorbs every deficit while `overflow: hidden` hides it. A banner is paid for by `body.has-banner` reclaiming 40px of margins/padding (v3.16.3); anything else added to the page comes out of the hourly cards. `body.scrollHeight` reports 480 even when cards are cut — measure the deepest rendered element at 800x480 instead (DECISIONS.md #63). |
| Wrong location weather | Edit `src/weather.ts` — coordinates are hardcoded for Naperville, IL (60540) |
| No weather alerts showing | NWS alerts only cover active US warnings. Check `api.weather.gov` for your area. Alerts cache for 5 min in KV. |
| Emoji not showing on display | ESP32-S3 renderer doesn't support emoji. Use inline SVG or text labels. |
| Faint text on display | All text must be pure black (#000). Grays are invisible on e-ink. |
| Smudged / blurry HTML text on the panel | Two causes (both bit the WC pages — see DECISIONS.md #46): font weights above 700 blob at small sizes (keep body `500`–`600`, emphasis `700`); and stretch-to-fill layouts (`height:100%`, `justify-content:space-evenly/around`) put text on fractional pixels — size rows to content with fixed `gap`/padding + integer `line-height` so baselines land on whole pixels. |
| Mono panel shows a black, ghosted mess | The mono E1001 was pointed at a `/color/...` route — color fills + flag images render as black mush in 1-bit. Use the mono route (`/worldcup`, not `/color/worldcup`). |
| A page is **fully white** (no text, no alt text) on the panel | The renderer screenshotted while a sub-resource was still loading. SenseCraft waits for the document, then screenshots about **one second** later and cancels anything still in flight — in `wrangler tail` that shows as outcome `canceled` with no status and no log line. Panel pages must therefore be a single request with the image inlined (DECISIONS.md #65); `curl -I` the page and confirm `Content-Type: text/html` with `X-Skyline-*` headers and no separate `<img src="/...png">`. A cold key should still answer with a stale image via `X-Stale-While-Generating` (DECISIONS.md #64). The device keeps the blank frame until a later render succeeds — the pagelist re-renders every ~15 minutes, or re-deploy it in SenseCraft HMI to force one. |
| A page shows a large "could not be generated" text panel | Expected degradation, not a fault: AI generation is paused **and** no cached image remains. It clears itself when the quota resets at 00:00 UTC. The timestamp on the page confirms the display is still refreshing (DECISIONS.md #58). |
| Cloudflare emails "KV operations are nearing the daily cap" | Writes are the binding limit (1,000/day free) and a healthy day already uses ~590. Measure with the GraphQL `kvOperationsAdaptiveGroups` dataset grouped by `actionType`. If `list` is elevated, AI generation is blocked and the #58 stale lookup is listing on every request (DECISIONS.md #62). |
| Every image pipeline fails but the AI bill is normal-to-high | Check whether anything is actually being **written**: `npx wrangler kv key list --remote --namespace-id=ID \| grep fact4:`. If the newest key predates today, generation is failing *after* the model call — most likely `env.IMAGES`. Reproduce in isolation with `env.IMAGES.input(stream).output({format:"image/png"})`; `env.IMAGES.info()` keeps working even when `.output()` is broken, so a healthy `info()` does not mean Images is fine (DECISIONS.md #59). |
| `TypeError: Cannot read properties of undefined (reading 'font')` from an image route | `env.IMAGES.input()` was handed raw bytes instead of a ReadableStream. Wrap them with `bytesToImageStream()` from `src/images-input.ts` (DECISIONS.md #59). |
| All AI pages fail at once ("temporarily unavailable" / broken image) | The Workers AI free neuron allocation (10,000/day) is spent. Check `/health-detailed` → `config.ai_budget`. Confirm real usage rather than trusting the error — Cloudflare has a known false-4006 bug — by querying the GraphQL `aiInferenceAdaptiveGroups` dataset for `totalNeurons` by `modelId`. The quota resets at 00:00 UTC; pages serve the most recent cached image until then. FLUX.2 klein-9b costs ~1,364 neurons/image and is effectively the entire bill. |
| One page keeps regenerating instead of using the cron's cached image | The daily image warm must fill the *next* Chicago date before it rolls. `wrangler.toml` must schedule `35 4,5 * * *` (23:35/00:35 CDT, 22:35/23:35 CST) and `dailyWarmTargetDate()` picks tomorrow after noon — check `/health-detailed` → `next_day_images` late in the evening (DECISIONS.md #57, #64). |
| `wrangler deploy` fails with `code: 10072` (5 cron triggers per account) | Workers Free caps cron triggers account-wide. Combine fire times into one expression (`35 4,5 * * *` rather than two entries). Note this failure still **uploads the Worker** — only the schedule update is rejected — so production ends up running new code on the old schedule. Verify with `GET /accounts/{id}/workers/scripts/{name}/schedules`. |

---

## License

MIT
