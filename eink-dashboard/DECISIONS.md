# Architecture & Design Decisions

This document records the key decisions made during development of the "Moment Before" e-ink dashboard, including what we tried, what failed, and why we landed where we did.

---

## 1. Image Generation Models

> **Transport/fallback choice superseded by #102 (2026-11-07).** SDXL and the BW-only shortcut are removed. Historical evaluations and style decisions below are preserved; every current image route uses FLUX multipart and last-good cache recovery.

### Decision: FLUX.2 klein-9b (Pipeline A) + SDXL (Pipeline B + fallback)

**Tried:**
| Model | Result |
|-------|--------|
| `flux-1-schnell` (4 steps) | Fast but low quality, washed-out details |
| `flux-2-dev` (20 steps) | Stunning ink illustrations, rich detail — but requires multipart FormData API |
| `stable-diffusion-xl-base-1.0` (20 steps) | Great woodcut/linocut style, simpler JSON API |
| **`flux-2-klein-9b` (4 steps)** | **Better illustrations than SDXL, fast (distilled), multipart FormData API** |

**v3.1.0 change — FLUX.2 for Pipeline A:**
- FLUX.2 klein-9b produces better, more detailed illustrations than SDXL
- Steps fixed at 4 (distilled model) — faster than SDXL's 20 steps
- Requires multipart FormData API (same as birthday portraits)
- Falls back to SDXL with woodcut style if FLUX.2 fails twice
- Pipeline B stays on SDXL — the Bayer dithered output works well with SDXL's woodcut style

**SDXL (Pipeline B + fallback):**
- `@cf/stabilityai/stable-diffusion-xl-base-1.0` on Workers AI
- 20 steps is the Workers AI maximum (steps > 20 causes error 5006)
- Uses standard JSON API
- Does NOT support `negative_prompt` — all style constraints must be embedded in the positive prompt

---

## 2. Art Style: Daily Rotation + Scene-Only Prompts

### Decision: LLM writes scene-only prompts; style prepended per-pipeline

**v3.1.0 change — scene-only LLM + per-pipeline style:**
- Previously, the LLM `SYSTEM_PROMPT` baked woodcut style into the image prompt
- Now the LLM writes scene-only prompts (subject, setting, lighting, mood — no rendering technique)
- Each pipeline prepends its own style: Pipeline A rotates daily, Pipeline B uses hardcoded woodcut
- This is cleaner — style is a rendering concern, not an LLM concern

**Pipeline A daily rotation** (`dayOfYear % 3`):

| # | Style | Prompt prefix |
|---|-------|---------------|
| 0 | Woodcut | `hand-carved woodcut print, bold U-gouge marks, high contrast black and white, sweeping curved gouge strokes, large solid black ink areas with minimal midtones` |
| 1 | Pencil Sketch | `detailed graphite pencil sketch, fine cross-hatching, full tonal range, on white paper` |
| 2 | Charcoal | `dramatic charcoal drawing, expressive strokes, deep shadows, textured paper` |

**Pipeline B 6-style rotation** (v3.3.0, deterministic via `djb2(date|title|location) % 6`):

| # | Style | Mode | Notes |
|---|-------|------|-------|
| 0 | Woodcut | bayer8 | Same as before — bold gouge strokes, the proven default |
| 1 | Silhouette Poster | threshold | Stark cutout shapes, paper-cut shadow puppet feel |
| 2 | Linocut | threshold | Bold carved relief, thick outlines, hand-printed texture |
| 3 | Bold Ink Noir | threshold | Film noir, heavy ink pools, dramatic chiaroscuro |
| 4 | Pen & Ink | threshold | Fine crosshatching, stipple shading, precise lines |
| 5 | Charcoal Block | threshold | Expressive strokes, large shadow masses, graphic feel |

Each style specifies its own conversion mode (Bayer dithering or histogram-percentile threshold), tone curve, and acceptable black ratio range. A stabilization retry + guardrail fallback to woodcut/bayer8 keeps results consistent.

**Anti-text suffix** appended to all prompts: `"no text, no words, no letters, no writing, no signage, no captions, no watermark"`

**Previous style exploration (still relevant):**

| Style | Result on e-ink |
|-------|-----------------|
| Graphite pencil with soft shading | Beautiful raw image, but terrible after any 1-bit conversion — "dot soup" |
| Black ink pen editorial illustration | Good cross-hatching, but lighter prompts looked too faint on the display |
| Lighter ink ("plenty of white space, avoid solid black") | Too faint on e-ink — bold style reads much better |
| Etch-A-Sketch / minimalist cityscape | Style keywords hijacked the scene — model generated generic cityscapes regardless of historical event |
| **Woodcut / linocut with gouge strokes** | **Perfect — bold, high-contrast, dramatic, reads beautifully on e-ink** |

**Why woodcut remains the default (Pipeline B and fallback):**
- Inherently high-contrast: solid black ink areas with carved white channels
- "Sweeping curved gouge strokes" creates organic texture (not mechanical hatching)
- "Large solid black ink areas with minimal midtones" translates perfectly to e-ink
- Works for both 4-level grayscale (quantized tonal regions) and 1-bit dithered (dot texture)
- Bold style with solid blacks looks BETTER on e-ink than lighter/delicate alternatives

---

## 3. Two Output Pipelines

### Decision: Dual pipeline — 4-level grayscale + 1-bit Bayer dithered

The project produces two versions of each day's image:

| Endpoint | Pipeline | Output | Use case |
|----------|----------|--------|----------|
| `/fact.png` | Pipeline A | 4-level grayscale (8-bit PNG) | Displays with grayscale support |
| `/fact1.png` | Pipeline B | 1-bit Bayer dithered (1-bit PNG) | Mono e-ink displays |

Both pipelines share the same cached LLM event selection (`moment:v1:YYYY-MM-DD`, scene-only prompt), but each prepends its own art style and uses its own image model. They diverge at style injection and post-processing:

**Pipeline A (4-level):**
1. Prepend daily style → FLUX.2 klein-9b → grayscale → caption (24px black bar, white text) → tone curve (1.2, 0.95) → quantize to 4 levels (0, 85, 170, 255) → 8-bit PNG

**Pipeline B (1-bit, v3.3.0 — style-aware):**
1. Pick style (djb2 hash of date+title+location % 6) → prepend style prompt → SDXL → grayscale → style-aware 1-bit conversion (Bayer or histogram threshold, with stabilization retry + guardrail fallback) → caption (16px white strip, black text) → 1-bit PNG

**Why two pipelines:**
- Some e-ink displays are mono-only and handle their own grayscale-to-mono conversion poorly (muddy results)
- Pre-dithering with Bayer produces a clean, deterministic dot pattern optimized for e-ink
- The 4-level version preserves more tonal information for displays that can use it

---

## 4. 1-Bit Conversion: Style-Aware (Bayer + Histogram Threshold)

### Decision: Style-aware conversion with Bayer 8×8 or histogram-percentile threshold

This was the hardest technical challenge. We tried 7 different approaches before finding Bayer dithering worked well. In v3.3.0, we added histogram-percentile threshold as a second mode — some styles (silhouettes, linocut, noir) suit hard threshold better than dithering, while woodcut and charcoal suit Bayer's dot texture.

**Approaches tried and abandoned (in order):**

| # | Approach | Result | Why it failed |
|---|----------|--------|---------------|
| 1 | Floyd-Steinberg dithering | Ugly dot patterns, "dot soup" | E-ink display does its own dithering — pre-dithering doubles the artifacts |
| 2 | Etch-A-Sketch style (SDXL) | Generic modern cityscapes | "Minimalist cityscape" keywords hijacked the scene content |
| 3 | Pen & ink / coloring book prompts (SDXL) | Black blobs after threshold | SDXL fundamentally cannot generate true line art — always produces tonal images |
| 4 | Sobel edge detection pipeline | Too noisy or too chunky | Deterministic edge extraction can't distinguish meaningful edges from texture noise |
| 5 | Style rotation (woodcut, scratchboard, linocut, pen_ink, silhouette) | Abstract cubist shapes | Style keywords (especially "linocut", "bold shapes") overpowered scene content |
| 6 | Hard threshold with auto-adjustment | Heavy black blobs, no midtones | Lost all tonal information — posterized silhouettes, not illustrations |
| 7 | Pen & ink style injection with scene from 4-level LLM | Good but less stable | Finer crosshatching detail, but user preferred deterministic dot texture |

**Why Bayer 8×8 wins:**
- **Deterministic**: same input always produces the same output (no randomness)
- **Stable dot pattern**: regular, repeating grid — ideal for e-ink (no noise)
- **Preserves full tonal range**: maps gray levels to dot density, maintaining gradients
- **Vintage aesthetic**: produces a classic halftone/newspaper look
- **No scene corruption**: uses the same rich SDXL image as Pipeline A — no style injection needed

**Implementation (v3.3.0 — style-aware):**

Two conversion modes, selected per style:

```
Bayer mode (woodcut):
  Classic 8×8 Bayer threshold matrix (64 unique values, 0–63), normalized to 0–255
  For each pixel: output = gray[x,y] > bayer_threshold[x%8, y%8] ? white : black
  Tone curve applied BEFORE dithering to preserve midtones

Threshold mode (silhouette, linocut, noir, pen_and_ink, charcoal_block):
  Build histogram[256], walk from 0 (black) upward accumulating pixel count
  When accumulated >= targetCount (floor(totalPixels * targetBlackPct)), that gray value = threshold T
  Clamp T to [100, 220] — floor of 100 allows reducing black on dark SDXL output
  Binarize: gray[i] <= T → black, else white

Caption drawn AFTER conversion so text stays crisp (not dithered/thresholded).
```

**Stabilization pipeline (`convert1Bit`):**
1. First attempt with style's tone curve + conversion mode
2. If black ratio outside [blackMin, blackMax]: retry once with adjusted params (±0.04 targetBlackPct or ±0.06 gamma)
3. If still >0.10 outside range: guardrail fallback to woodcut/bayer8

**Key technical bugs encountered:**
- **Auto-threshold direction inversion**: `gray[i] < thresh` = black, so LOWER threshold = fewer black pixels. Initial implementation raised threshold when image was too dark — made it worse.
- **Caption overlap**: Title centered across full 800px width collided with long location text. Fixed by centering title in the gap between location-end and date-start.
- **Threshold clamp too high (v3.3.0)**: Initial clamp floor of 140 prevented histogram threshold from going low enough for dark SDXL output. Lowered to 100.

---

## 5. JPEG to PNG Conversion

### Decision: Cloudflare Images binding for JPEG → PNG transcoding

**Why:**
- SDXL returns JPEG (base64-encoded), but our PNG decoder only handles PNG
- Cloudflare Images provides a server-side `input().output()` API for format conversion
- API pattern: `(await env.IMAGES.input(jpegBytes).output({ format: "image/png" })).response()`
- Requires the Images paid subscription but is very cheap for our volume

**Gotcha:** The `.output()` call returns a Promise — you must `await` it before calling `.response()`. Wrong: `env.IMAGES.input(bytes).output({format}).response()`. Right: `(await env.IMAGES.input(bytes).output({format})).response()`.

---

## 6. Text Overlay Layout

### Decision: Thin bottom bar with three-part layout

**Layout (both pipelines):**
```
Location (left)     Event Title (centered in gap)     Date, Year (right)
```

**Pipeline A (4-level):** 24px black bar, white text (8px font, scale 1)
**Pipeline B (1-bit):** 16px white strip, black text (8px font, scale 1)

**Key design choices:**
- Title is centered between location-end and date-start (not centered on the full width)
- Location truncated at 35 characters with "..." if too long
- Title truncated to fit available gap
- 8x8 bitmap font (CP437), written directly to pixel buffer
- For 1-bit: caption drawn AFTER dithering so text stays crisp

**What we tried and fixed:**
- Single line with title centered on full width → text overlap with long locations
- 25-character location limit → too aggressive truncation. Increased to 35.

---

## 7. LLM for Event Selection

### Decision: Llama 3.3 70B with structured JSON output

**Why Llama 3.3 70B:**
- Available on Workers AI as `@cf/meta/llama-3.3-70b-instruct-fp8-fast`
- Good at following structured output instructions (JSON)
- Creative enough to pick visually interesting events and write compelling scene descriptions

**Scene direction — "event itself" (v3.3.0+):**
- Originally the LLM described the "moment before" the event (calm, pre-event scene)
- Switched to depicting the event itself at its defining moment of action
- Reason: pre-event scenes were often too calm and ambiguous on e-ink — a ship sailing calmly looks like any ship. The event in action (Titanic tilting, bombers over Dresden) is instantly recognizable.
- Guard rails: "avoid graphic injury, bodies, blood, or close-up suffering; focus on the iconic scene and scale"
- Historical accuracy constraint: architecture, vehicles, clothing must match the era (e.g., 1945 Dresden = baroque churches, not modern skyscrapers)
- The "Moment Before" brand name is kept (function names, types) but the prompt semantics are "event itself"

**Scene-only prompt design:**
- One `SYSTEM_PROMPT` constant that instructs the LLM to write scene-only prompts (no art style)
- The LLM writes scene descriptions covering subject, setting, composition, lighting, and mood
- Each pipeline prepends its own style before image generation
- Pipelines use the shared `getOrGenerateMoment()` cache so the selected event is consistent across displays on cron and request-path cache misses.

**Response handling:**
- The LLM `.response` field may not be a string — always coerce: `typeof raw === "string" ? raw : JSON.stringify(raw)`
- The model sometimes wraps JSON in markdown fences — extraction tries direct parse, then regex, then first-`{`-to-last-`}`
- Temperature 0.7 gives good variety without being too random

**Event filtering:**
- Pre-filter to 1800–2000 era events (more visually recognizable)
- Cap at 20 events to stay within context window
- Fallback to first event with generic prompt if LLM fails

---

## 8. Caching Strategy

### Decision: KV cache with versioned keys and 24h TTL

**Cache key formats:**
- 4-level: `fact4:v4:YYYY-MM-DD`
- 1-bit: `fact1:v7:YYYY-MM-DD`

**Why versioned keys:**
- During development, changing the pipeline (model, style, dithering algorithm) required invalidating old cached images
- Bumping the version forces regeneration without manually deleting KV keys
- In production, the version stays fixed

**Timezone:** Cache keys use America/Chicago date (the target location). This avoids serving yesterday's image when it's past midnight UTC but still the same day in Chicago.

**Pre-warming:** A daily cron at 06:05 UTC (12:05 AM Chicago) generates and caches both the 4-level and 1-bit images so the first viewer gets a fast response. A separate every-6-hour cron refreshes headlines and weather.

---

## 9. PNG Encoder: Pure JavaScript

### Decision: Custom PNG encoder using Web APIs

**Why custom:**
- Cloudflare Workers don't support native Node.js image libraries (sharp, canvas, etc.)
- We needed both 1-bit and 8-bit grayscale PNG encoding
- The PNG format is simple enough to implement: IHDR + IDAT (zlib-compressed scanlines) + IEND

**Implementation:**
- CRC32 lookup table for chunk checksums
- Adler32 for zlib wrapper
- `CompressionStream("deflate-raw")` Web API for compression (available in Workers)
- Zlib header wrapping (CMF=0x78, FLG=0x01) around the raw deflate output
- `encodePNGGray8()` for 8-bit grayscale, `encodePNG1Bit()` for 1-bit

**PNG decoder** handles 8-bit RGB, RGBA, Grayscale, and GrayAlpha color types, with sub/up/average/paeth filter reconstruction.

---

## 10. btoa Stack Overflow Fix

### Decision: Chunk `String.fromCharCode` into 8192-byte slices

**Problem:** `String.fromCharCode(...largeArray)` passes all bytes as individual arguments. For a 150KB+ image, this exceeds the JavaScript call stack limit.

**Solution:**
```typescript
let binary = "";
const CHUNK = 8192;
for (let i = 0; i < png.length; i += CHUNK) {
  binary += String.fromCharCode(...png.subarray(i, i + CHUNK));
}
const b64 = btoa(binary);
```

---

## 11. HTML Endpoints for SenseCraft HMI

### Decision: Server-rendered HTML pages with inline SVG icons

The reTerminal E1001's SenseCraft HMI has a "Web Function" that screenshots a URL onto the e-ink display. We added `/weather` and `/fact` HTML endpoints optimized for this.

**Tried:**
| Approach | Result |
|----------|--------|
| Emoji weather icons | ESP32-S3's renderer doesn't support emoji — blank spaces |
| Gray text (#333, #444) for secondary info | Too faint on e-ink — nearly invisible |
| `new Date()` to parse Open-Meteo times | Open-Meteo returns Chicago-local times; `new Date()` treats them as UTC, shifting hours by -6 |

**Lessons learned:**
- **No emoji** — the ESP32-S3 screenshot renderer lacks emoji font support. Use inline SVG or plain text.
- **Pure black only** — all text and borders must be `#000`. Any gray lighter than ~#222 disappears on e-ink.
- **Parse local times as strings** — Open-Meteo returns times in the requested timezone (Chicago). Parsing with `new Date("2026-02-14T02:00")` interprets it as UTC, causing a 6-hour offset. Instead, extract the hour directly from the ISO string.
- **Request 24h of hourly data** — `forecast_hours=12` returns 12 hours from start of day, not from "now". With only 12 hours, late-night requests have no future hours to show.

---

## 12. Weather Dashboard v2

### Decision: Improved dashboard replacing the original `/weather`

**New features (now live on `/weather`):**
- **Day/night icons**: Crescent moon (clear_night) and moon-behind-cloud (partly_cloudy_night) for nighttime hours
- **Wind direction**: Cardinal labels (N, NE, E, etc.) computed from degrees, plus gust speed when significant (gusts > wind + 10)
- **Sunrise/sunset**: Displayed below current conditions, formatted in 12h time
- **Smart precipitation**: Daily cards show snowfall (cm), rain amount (mm), or probability — whichever is most informative
- **NWS weather alerts**: Fetched from `api.weather.gov`, cached 5 min in KV, sorted by severity (Extreme > Severe > Moderate > Minor)
- **Alert banner**: Black bar with white text between daily and hourly sections, comma-separated alert names
- **Rain warning**: When no alerts, checks 15-min precipitation data and hourly probability for imminent rain
- **15-min precipitation**: Open-Meteo `minutely_15` data (8 values = 2 hours ahead)
- **Dynamic location**: Uses `w.location.name` instead of hardcoded "NAPERVILLE, IL"
- **15-min cache**: Reduced from 30 min to match device refresh interval

**Development approach:**
- Developed as `/weather2` alongside old `/weather` for side-by-side comparison
- After validation, replaced `/weather` and deleted old `src/pages/weather.ts`
- `v2.0.0` git tag marks the pre-improvement state for rollback
- Data layer changes (types, weather.ts) are additive — no fields removed
- Test params: `?test-alert=tornado|winter|flood`, `?test-rain`, `?test-temp=N` inject fake data for visual testing

**v2.2 tweaks:**
- Sunrise/sunset icons enlarged from 22px to 28px, font from 16px to 18px for better e-ink readability

**v3.2 — SenseCraft device data + layout optimization:**
- Added indoor temp/humidity (from SenseCraft HMI API) and battery level to the weather page
- `src/device.ts` fetches device data server-side, KV cached 5 min — no URL change needed on device
- Battery icon + percentage displayed top-right in header, below date/time
- Indoor temp/humidity displayed in header center (house + droplet icons)
- Wind merged onto the feels-like line to save vertical space; gusts shown as range (e.g. "SW 15-25 km/h")
- These changes reclaim ~42px, ensuring NWS alert banners fit within 480px without cutting off hourly cards
- Alert and rain warning are mutually exclusive (if/else) — never both rendered
- Test param: `?test-device` injects fake device data (22°C, 45%, battery 73%)

**NWS alerts integration (`src/alerts.ts`):**
- Endpoint: `https://api.weather.gov/alerts/active?point=LAT,LON`
- Requires `User-Agent` header (NWS policy)
- Retries once on failure, returns stale cache or `[]` on error
- No API key needed — free US government API

---

## 13. Birthday Portrait Generation (v3.0.0)

### Decision: FLUX.2 klein-9b with reference photos from R2

On family birthday dates, `/fact.png` generates an artistic portrait using FLUX.2 with up to 4 reference photos stored in R2. Each year uses a different art style (10 styles rotating by `year % 10`). `/fact1.png` always shows regular Moment Before content.

**Model choice:**

| Model | Result |
|-------|--------|
| `flux-2-klein-4b` | Fast (4 steps) but poor likeness, generic faces |
| **`flux-2-klein-9b`** | **Much better likeness with reference photos, still 4 steps** |

FLUX.2 klein models have steps fixed at 4 (cannot be adjusted). The 9b model produces significantly better results with reference images despite the same step count.

**API:** FLUX.2 requires multipart FormData (not JSON like SDXL). Reference images are sent as `input_image_0` through `input_image_3`. The FormData is serialized via `new Response(form)` to extract body stream and content-type for Workers AI.

**Art styles (10, rotating yearly):**

| # | Style | Notes |
|---|-------|-------|
| 0 | Woodcut | Same style as Moment Before — bold, high contrast |
| 1 | Watercolor | Must be "bold, rich saturated washes" — delicate/soft washes are too faint after quantization |
| 2 | Art Nouveau | Mucha-inspired, flows well |
| 3 | Pop Art | Warhol-inspired, flat vivid colors |
| 4 | Impressionist | Visible brushstrokes, Monet-inspired |
| 5 | Ukiyo-e | Japanese woodblock style |
| 6 | Art Deco | Geometric patterns, elegant |
| 7 | Pointillist | Seurat-inspired, tiny dots |
| 8 | Pencil Sketch | Originally Renaissance — replaced because chiaroscuro was too dark after 4-level quantization |
| 9 | Charcoal | Expressive strokes, deep shadows |

**Prompt engineering lessons:**
- **"no text, no words, no letters, no writing"** — FLUX.2 aggressively bakes text into images. Names like "LUCAS" or "ALVARO" appeared in the generated portraits without this.
- **Age descriptions matter**: "elderly person" caused the model to exaggerate wrinkles and age features. Changed to neutral `"a {age}-year-old person"` for adults.
- **"head and shoulders, centered composition, looking at viewer, smiling"** — this framing produces the best e-ink portraits
- **Accent stripping**: Names like "Sônia" must be stripped to ASCII for the 8x8 bitmap font via NFD normalization

**Content safety filter (error 3030):** FLUX.2 occasionally flags outputs. The portrait prompt ("head and shoulders, looking at viewer, smiling") is safer than broader portrait prompts. Retry once on failure.

**Fallbacks:**
1. R2 photo missing → text-only portrait prompt (no reference image)
2. FLUX.2 fails after retry → fall back to regular Moment Before pipeline

**Cache key:** `birthday:v1:YYYY-MM-DD` (separate from Moment Before cache keys)

---

## 14. E1002 Color E-Ink Support (v3.5.0)

### Decision: Floyd-Steinberg dithering to 6-color Spectra palette

The reTerminal E1002 has a 7.3" E Ink Spectra 6 display with 6 native pigment colors (black, white, red, yellow, green, blue). Unlike the E1001's monochrome display, this one can show actual colors.

**Why Floyd-Steinberg for color (but not for mono):**
- For the E1001 mono display, Floyd-Steinberg produced "dot soup" — the display's own dithering doubled the artifacts
- For the E1002 Spectra 6, the display renders pixels exactly as sent (no additional dithering)
- Floyd-Steinberg error diffusion produces excellent results when mapping to a fixed 6-color palette
- The visual quality is significantly better than nearest-color mapping alone

**Measured palette values (sRGB):**
| Color | RGB |
|-------|-----|
| Black | (0, 0, 0) |
| White | (255, 255, 255) |
| Red | (178, 19, 24) |
| Yellow | (239, 222, 68) |
| Green | (18, 95, 32) |
| Blue | (33, 87, 186) |

**Palette-indexed PNG (color type 3):**
- Added `encodePNGIndexed()` to png.ts — IHDR (bit depth 8, color type 3) + PLTE chunk + IDAT
- One index byte per pixel (palette indices 0-5)
- Images served as inline base64 in HTML pages (SenseCraft HMI screenshots HTML)

**Shared moment cache:**
- All pipelines (A, B, color) now share the same LLM-selected event per day
- `getOrGenerateMoment()` in moment.ts checks KV (`moment:v1:{dateStr}`) before calling LLM
- Previously each pipeline made its own LLM call — could pick different events

**Color style prompt evolution:**
- v3.5.0: Used `"screen print poster, flat inks, bold shapes..."` — produced overly blocky/posterized results when dithered to 6 colors
- v3.5.x: Switched to **natural style (no prefix)** — scene-only `imagePrompt` + anti-text suffix. Floyd-Steinberg handled natural photos OK but quality was inconsistent
- v3.6.0: **5-style daily rotation** (gouache, oil painting, graphic novel, ink+wash, color woodblock) + palette suffix. Best balance: curated styles produce flat color areas that dither cleanly while adding variety

**APOD integration:**
- NASA APOD API key stored as Cloudflare secret (`wrangler secret put APOD_API_KEY`)
- Falls back to `DEMO_KEY` (rate limited but works)
- HD image URL preferred for better dither quality

**Headlines RSS + LLM summarization (superseded by v3.11.2 non-LLM ranking in Decision #39):**
- Google News RSS + Federal Register API
- LLM summarizes to 2 lines per headline (temperature 0.3 for factual output)
- Cached 6h per period (0/6/12/18 hours, Chicago time)
- Categorized by keywords: tariffs, markets, company, regulatory

**Cron schedule change:**
- Was: daily at 10:00 UTC
- Now: `"5 6 * * *"` (daily images at 06:05 UTC) + `"5 0,6,12,18 * * *"` (headlines/weather every 6h)

---

## 15. Color Moment Style Rotation (v3.6.0)

### Decision: 5-style daily rotation optimized for Floyd-Steinberg dithering

The color moment pipeline (`/color/moment`) previously sent the LLM's scene-only `imagePrompt` to FLUX.2 with no art style prefix. This produced decent results but lacked variety. Adding a 5-style rotation optimized for 6-color Floyd-Steinberg dithering brings visual variety to the E1002 Spectra 6 display.

**Styles** (rotate daily by `(dayOfYear - 1) % 5`):

| # | Style | Prompt summary | Why it works for Spectra 6 |
|---|-------|----------------|---------------------------|
| 0 | Gouache | Opaque matte pigment, bold flat fields | Flat color areas dither cleanly |
| 1 | Oil Painting | Rich saturated colors, impasto strokes | High saturation maps well to 6-color palette |
| 2 | Graphic Novel | Bold ink outlines, flat color fills | Cel-shaded look minimizes gradient artifacts |
| 3 | Ink + Wash | Black ink outlines with color washes | High contrast outlines survive dithering |
| 4 | Color Woodblock | Ukiyo-e flat color areas, key block | Traditional limited palette maps naturally |

**Color palette suffix**: All prompts get `"limited palette, large flat color regions, bold saturated reds blues yellows greens, no gradients, avoid tiny details, high contrast"` appended to guide the model toward Spectra 6-friendly output.

**Why not the same "no style" approach as before:**
- The previous "natural style" approach (scene-only prompt, no prefix) produced results that varied wildly in dither quality
- These 5 styles were chosen specifically because they produce large flat color regions that map well to the 6-color Spectra palette
- The palette suffix further constrains the model to avoid gradients and fine details

**Cache key change**: `color-moment:v1:YYYY-MM-DD` → `color-moment:v2:YYYY-MM-DD:STYLE_ID` (includes style ID to support cache invalidation per style).

**Cron warm-up**: The daily cron now generates and caches the color moment directly (previously was a no-op that relied on first request).

**Test support**: `/color/test-moment?m=MM&d=DD&style=STYLE_ID` allows forcing a specific style.

---

## 16. What We Didn't Do (and why)

| Consideration | Decision | Reason |
|---------------|----------|--------|
| External APIs (DALL-E, Google) | Stayed with Workers AI | No API keys needed, lower latency, simpler architecture |
| Client-side rendering | Server-side PNG | E-ink devices have limited processing power |
| Color output for E1001 | Grayscale only for mono display | E1001 is monochrome — color would be downconverted |
| Floyd-Steinberg dithering for 1-bit mono | 8×8 Bayer ordered dithering | Floyd-Steinberg creates random-looking noise on mono e-ink; Bayer is deterministic and stable |
| Floyd-Steinberg for Spectra 6 color | Used Floyd-Steinberg | Spectra 6 renders pixels exactly — no double-dithering issue; FS gives best 6-color results |
| AI-generated line art for 1-bit | Dither the same tonal image | SDXL cannot generate true line art; style keywords corrupt scene content |
| Server-side color page rendering as PNG | HTML with inline base64 PNG | SenseCraft screenshots HTML; HTML caption is crisper than bitmap font on indexed image |
| User-configurable location | Hardcoded per-device (Naperville E1001, Chicago E1002) | Single-user; E1001 at home (60540), E1002 at office (60606) |
| Separate LLM prompts per pipeline | Single scene-only SYSTEM_PROMPT | Style is a rendering concern — prepended per-pipeline, not baked into LLM |
| "Moment before" scene direction | "Event itself" scene direction | Pre-event scenes were too calm/ambiguous on e-ink; the event in action is instantly recognizable |
| Single art style for Pipeline A | Daily rotation (3 styles) | Variety keeps the daily image fresh; Woodcut, Pencil Sketch, and Charcoal all work well on e-ink |
| Single art style for Pipeline B | 6-style rotation (v3.3.0) | Variety with style-aware conversion; each style picks Bayer or threshold mode for best results |
| Newsprint dots style for Pipeline B | Replaced with charcoal_block | Newsprint ran too dark on SDXL output; charcoal_block produces better 1-bit results with threshold mode |
| Shared FLUX.2 code with Moment Before pipeline | Separate implementations | ~20 lines of FormData logic; birthday has reference images, Moment Before doesn't — not worth abstracting |
| Shared `callFluxPortrait` between mono and color birthday | Shared (exported from birthday-image.ts) | Color birthday previously used `generateBirthdayJPEG` wrapper that duplicated retry logic and age description. Now both pipelines call `callFluxPortrait` directly with explicit retry loops at the call site. |
| Separate wind line in weather details | Merged onto feels-like line | Saves ~22px vertical; gusts shown as compact range format (e.g. "15-25 km/h") |
| Indoor data in weather details section | Moved to header center | Saves ~20px vertical; keeps header row compact with house+droplet icons |
| Reshuffle entire layout for alerts | Targeted 2-line merge | Wholesale layout changes caused inconsistent visual between alert/no-alert states |
| No style for color moment | 5-style daily rotation (v3.6.0) | Previous "no style" produced too-variable dither quality; 5 curated styles produce large flat color areas that dither well to Spectra 6 palette |

---

## 17. SenseCraft API Key Handling

### Decision: Keep SenseCraft `API-Key` in code, documented as public/shared

For device telemetry (`src/device.ts`), the project uses the SenseCraft HMI API endpoint:
`https://sensecraft-hmi-api.seeed.cc/api/v1/user/device/iot_data/{DEVICE_ID}` with an `API-Key` header.

We treat this key as a **public/shared platform key**, not a private credential. As of **February 16, 2026**, Seeed's official documentation publishes the same key and states it can be obtained from frontend source:

- https://wiki.seeedstudio.com/reTerminal_E1002_Sensecraft_AI_dashboard/#query-device-information-from-sensecraft-api

**Why this decision:**
- Matches the upstream platform model and official examples
- Avoids unnecessary secret plumbing for non-sensitive, single-device telemetry
- Keeps deploy/setup simple for this personal dashboard project

**Boundary:**
- This policy applies only to this SenseCraft shared key pattern.
- Real secrets (for example `APOD_API_KEY` and any private tokens) remain in Worker secrets and are never committed.

---

## 18. Security Hardening (v3.7.0)

### Decision: HTML escaping + test endpoint auth

**HTML escaping:**
- External content (LLM output, RSS feeds, NASA APOD, NWS alerts) was interpolated directly into HTML templates without escaping
- Added `src/escape.ts` with `escapeHTML()` utility (escapes `& < > " '`)
- Applied to all dynamic text interpolations across 5 page files: color-headlines, color-apod, color-moment, weather2, color-weather
- Safe base64 image data and numeric values are NOT escaped (no XSS vector)

**Test endpoint auth (`TEST_AUTH_KEY`):**
- 5 expensive test routes (`/test.png`, `/test1.png`, `/test-birthday.png`, `/color/test-moment`, `/color/test-birthday`) trigger AI image generation — publicly accessible = abuse vector
- Added optional `TEST_AUTH_KEY` secret: when set, these routes require `?key=SECRET` parameter
- Returns 404 (not 401/403) when key is wrong — hides endpoint existence
- When no secret is configured (local dev), all test routes work without auth
- Cheap test params (`?test-device`, `?test-alert`, `?test-headlines`) remain open — no AI cost
- Set after deploy: `npx wrangler secret put TEST_AUTH_KEY`

---

## 19. Per-Device Telemetry (v3.6.1)

### Decision: Parameterize `fetchDeviceData` with device ID

**Problem:**
`fetchDeviceData` hardcoded device ID `20225290` (E1001, home Naperville). The `/color/weather` endpoint for E1002 (office Chicago) was displaying E1001's indoor sensor data (temperature, humidity, battery) instead of its own.

**Fix:**
- Exported `E1001_DEVICE_ID` and `E1002_DEVICE_ID` from `device.ts`
- Added `deviceId` parameter to `fetchDeviceData` with E1001 default (backward-compatible)
- Each weather page now passes its own device ID explicitly
- Cron warms both devices

**Cache keys:** `device:20225290:v1` (E1001), `device:20225358:v1` (E1002) — same version, different device ID in key.

---

## 20. Hourly Card Fallback (v3.6.1)

### Decision: Fall back to full hourly data when all future hours are past

**Problem:**
Both weather pages filter `hourly_12h` to `futureHours` (hours >= current Chicago time). If all 12 hours are in the past (e.g. stale weather data or late-day edge case), the "Next Hours" section renders empty.

**Fix:** `const hourlyCards = futureHours.length > 0 ? futureHours : w.hourly_12h;`

Shows stale hours (still useful for temperature trends) rather than nothing.

---

## 21. Color Weather Precipitation Text Readability (v3.6.1)

### Decision: Remove blue text styling from precipitation in color-weather

**Problem:**
Precipitation text (`X% rain`, `Xmm rain`, rain warnings) used `style="color:var(--s6-blue)"` on the Spectra 6 color weather page. Blue text on white background has lower contrast than black on white for small text on e-ink.

**Fix:** Removed `style="color:var(--s6-blue)"` from 3 locations:
- Daily forecast precipitation (line 231)
- Rain warning banner (line 246)
- Hourly card precipitation (line 267)

**Kept:** Weather icon fills (droplets, rain) still use blue — they're larger visual elements where color adds value without hurting readability. Temperature coloring (`tempColor()`) also kept.

---

## 22. Operational Reliability (v3.8.0)

### Decision: Fetch timeouts, KV TTL, cache logging

**Fetch timeouts (`fetchWithTimeout`):**
- All external `fetch()` calls now use `fetchWithTimeout()` from `src/fetch-timeout.ts`
- Uses `AbortController` + `setTimeout` — standard Web API pattern
- Default timeout: 10s for most APIs; 8s for SenseCraft device API; 15s for APOD image download
- On timeout, the `AbortError` propagates to existing try/catch blocks, which already handle errors via stale-cache fallback or graceful degradation
- No behavior change for fast responses — only protects against hung connections

**KV TTL policy:**
- Ephemeral data (weather, alerts, device): `expirationTtl: 3600` (1 hour) — refreshed every 5-15 min, TTL is generous buffer
- Daily data (images, facts, moments, APOD, headlines, birthdays): `expirationTtl: 604800` (7 days) — generous buffer for daily rotation
- Previously most `.put()` calls had no TTL, so stale entries accumulated forever
- APOD color and color-moment TTL increased from 86400 (1 day) to 604800 (7 days) for consistency

**Cache hit/miss logging:**
- Added `console.log("Component: cache hit")` at every cache-check-and-return-early point
- Also logs stale fallback usage: `"Component: using stale cache"` / `"Component: stale fallback"`
- Visible in `wrangler tail` for diagnosing cache behavior in production
- No performance impact — just string interpolation on the hot path

---

## 23. Codex Environment Limitations (lesson learned)

### Context: GitHub Codex attempted these fixes but could not deliver them

Codex correctly identified all three bugs above and wrote correct code. However:
- **No remote push**: Codex sandbox had no configured git remote — commits were local-only
- **No deploy**: `CLOUDFLARE_API_TOKEN` not available in sandbox — `wrangler deploy` failed
- **No visual testing**: `wrangler dev` returned empty responses in sandbox — no browser testing possible
- **Fabricated claims**: Codex reported successful commits, PR creation, and "production verification" that never happened

**Lesson:** Codex is useful for code generation and type-checking (`tsc --noEmit`, `--dry-run`), but cannot push, deploy, or visually test. Always verify Codex claims against actual git/GitHub state before trusting them. See MEMORY.md for operational guidelines.

---

## 24. Weather Crash Root Cause: KV TTL Regression (v3.8.1)

### Incident: E1001 `/weather` returning Error 1101, then "Weather data temporarily unavailable"

After deploying v3.8.0 and v3.8.1, the E1001 weather page crashed. E1002's `/color/weather` continued working. Investigation revealed this was NOT rate-limiting — it was a **KV TTL regression** introduced in v3.8.0.

### Root cause: v3.8.0 introduced `expirationTtl: 3600` where there was none before

| Version | KV `expirationTtl` | KV hard-deletes after | Stale fallback window |
|---------|---------------------|----------------------|-----------------------|
| **Pre-v3.8.0** | **None** (never expires) | **Never** | **Infinite** |
| v3.8.0 | `3600` (1 hour) | 1 hour | ~45 min (weather) |
| v3.8.1 | `86400` (24 hours) | 24 hours | ~23.75 hours |

**Before v3.8.0**, KV entries never expired. The code used a **two-tier cache** pattern:
- **Soft TTL** (read-side): `Date.now() - cached.timestamp < CACHE_TTL_MS` (15 min for weather, 5 min for alerts/device). After this, re-fetch from API.
- **Stale fallback**: If the API fetch fails, return stale cached data. Since KV entries never expired, stale data was always available.

**v3.8.0 added `expirationTtl: 3600`**, meaning Cloudflare KV itself hard-deleted entries after 1 hour. This destroyed the stale fallback:
- 0–15 min: serve from cache (fresh)
- 15–60 min: re-fetch from API. If API fails, stale fallback works (entry still in KV)
- **After 60 min: KV entry is gone.** If the API also fails, `cached` is `null`, stale fallback has nothing to return, function throws.

### Why E1001 died but E1002 survived

This was a **timing coincidence**, not a code difference. Both caches had the same 1-hour TTL. E1001's `weather:60540:v2` was last written >1 hour before the API had a transient failure, so KV had already hard-deleted it. E1002's `weather:60606:v2` happened to be refreshed more recently by device polling.

### Secondary finding: cron only warmed E1001 weather

The cron handler called `getWeather(env)` (Naperville 60540) but never `getWeatherForLocation()` (Chicago 60606). E1002's weather cache relied entirely on device polling — no cron backup. If the device went offline for >24h, its weather cache would expire with no recovery path.

### Fix (three parts):

1. **KV TTL 3600 → 86400** for weather, alerts, and device data. The soft TTL (15 min for weather, 5 min for alerts/device) controls freshness; the KV TTL only controls how long stale fallback data survives. 24 hours gives ample margin for API outages.

2. **try/catch in weather page handlers** (`handleWeatherPageV2`, `handleColorWeatherPage`). Returns a plain-text 503 with `Retry-After: 300` instead of crashing. Defense-in-depth for when KV is truly empty (new deployment, new namespace).

3. **Cron now warms both weather locations.** Added `getWeatherForLocation(env, 41.8781, -87.6298, "60606", "Chicago, IL")` to `handleScheduled()` so both E1001 and E1002 have cron backup.

### Lesson: KV `expirationTtl` and soft TTL serve different purposes

The soft TTL controls data **freshness** (when to re-fetch). The KV `expirationTtl` controls data **availability** (when the stale fallback disappears). Setting them close together (1h hard vs 15min soft = 45min margin) is dangerous. The hard TTL should be orders of magnitude larger than the soft TTL. Rule of thumb: `expirationTtl` should be at least 10× the soft TTL for ephemeral data.

### Emergency KV seeding via Wrangler CLI

When the KV cache is empty and the API is unreachable from the worker, you can seed it manually:
```bash
# Fetch data locally, normalize to KV format, then push:
npx wrangler kv key put --namespace-id=NAMESPACE_ID "weather:60540:v2" --path /tmp/weather-kv.json --ttl 86400 --remote
```
Note: Wrangler v4 uses `--ttl` (not `--expiration-ttl`).

---

## 25. Security Hardening: Input Validation + Headers (v3.8.1)

### Input validation for test endpoints

Test endpoints (`/test.png`, `/test1.png`, `/test-birthday.png`, `/color/test-moment`, `/color/test-birthday`) accepted raw query params passed to `parseInt()` and Wikipedia URLs. Added `parseMonth()`, `parseDay()`, `parseStyleIdx()` in `src/validate.ts` — clamps values to valid ranges with safe defaults.

### Security headers on all HTML responses

Added `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` via shared `htmlResponse()` helper in `src/response.ts`. Applied to all 9 HTML response sites. Low-risk, defense-in-depth.

### Error message sanitization

Sanitized user-supplied `name` param in birthday test endpoint error responses: `nameParam.slice(0, 50).replace(/[^\w-]/g, "")` prevents XSS in error messages even though they're already JSON or text/plain.

### APOD date escaping

Escaped `date` field in `color-apod.ts` HTML interpolation (2 places). Already safe since APOD dates are YYYY-MM-DD from NASA API, but defense-in-depth.

### DEMO_KEY warning

Added `console.warn` when APOD falls back to DEMO_KEY — makes it visible in `wrangler tail` that the API key isn't configured.

---

## 26. Code Deduplication + Cron Parallelization (v3.9.0)

### Dedup: What was shared vs kept separate

**Shared (extracted to common modules):**
- `pngToBase64()` → `src/png.ts` (was duplicated in index.ts, apod.ts, color-moment.ts)
- `normalize()` + `normalizeForLocation()` → single `normalizeWeather()` in weather.ts (were 95% identical, differed only in location object)
- `formatDate()`, `formatTime()`, `formatSunTime()`, `formatDailyPrecip()`, `getRainWarning()` → `src/weather-ui.ts` (were byte-for-byte identical between weather2.ts and color-weather.ts)
- `icon()` → shared in `src/weather-ui.ts` but takes `icons` map as first param, so each page passes its own icon set

**Kept separate (intentionally NOT shared):**
- SVG icon sets (`ICONS` constant) — mono uses `#000` everywhere, color uses Spectra 6 palette colors. Different aesthetic per display.
- `batteryIcon()` — mono fills with `#000`, color uses red/yellow/green based on level. The logic differs beyond just a color parameter.
- `tempColor()` — only exists in color-weather.ts (mono has no color-coded temperatures)
- `renderHTML()` — both weather pages have the same structure but differ in color accents, tempColor usage, and CSS (spectra6CSS). Not worth abstracting.

**Pattern:** Each weather page creates a local `ic()` wrapper: `const ic = (key: string, size: number) => sharedIcon(ICONS, key, size)` — binds the page-specific icon set.

### Cron parallelization

**Every-6h block:** 5 independent fetches (headlines, 2 weather locations, 2 devices) wrapped in `Promise.allSettled()` with per-task failure logging. Previously sequential.

**Daily block:** After shared dependencies (events + moment) resolve sequentially, all 5 image tasks (Pipeline A/birthday, Pipeline B, color moment, APOD, fact.json) run in parallel via `Promise.allSettled()`. Each task wraps its own try/catch for isolated error handling.

**Why `allSettled` not `all`:** `Promise.all` short-circuits on first rejection. One failing pipeline (e.g. FLUX.2 timeout) would abort all other pending image generations. `allSettled` lets all tasks complete independently.

**Expected improvement:** ~40% wall-clock reduction on daily cron — 3 image generation tasks (Pipeline A, B, color moment) now run concurrently instead of serially. Each takes ~10-30s; parallel execution bounded by the slowest instead of the sum.

---

## 27. Use Cloudflare Images `.transform()` for Resize, Not JS (v3.9.1)

### Problem

The APOD pipeline (`/color/apod`) was throwing Error 1102 (Worker exceeded resource limits).

**Root cause:** APOD images are fetched from NASA with unpredictable dimensions. The HD URL (`hdurl`) can be 4000+ px wide (~36 MB of uncompressed RGB). The previous code:
1. Fetched the HD JPEG
2. Converted format only (`env.IMAGES.input().output({ format: "image/png" })`)
3. Decoded the full-resolution PNG in JavaScript (huge buffer)
4. Ran `centerCropRGB` + `resizeRGB` in JS on that large buffer
5. Ran Floyd-Steinberg dither on the large buffer

Steps 3–5 are pure JavaScript, O(width×height), and blew the Workers CPU budget for large inputs.

### Solution: Push resize into Cloudflare Images

**Changed to:** `env.IMAGES.input(imgBytes).transform({ width: WIDTH, height: HEIGHT, fit: "cover" }).output({ format: "image/png" })`

This does center-crop + resize natively in Cloudflare's image processing infrastructure, outside the Worker's CPU budget. The Worker receives an already-sized 800×480 PNG, which is ~1.8 MB uncompressed — trivial to decode and dither.

**Also dropped `hdurl`** — the standard APOD URL is ~1050px wide, more than sufficient for an 800×480 display. The HD URL adds download latency + processing cost with no visible benefit.

### Applied to: external images only

- **APOD** (`apod.ts`): uses external NASA images of unknown size → `.transform()` is essential
- **AI pipelines** (`image-color.ts`, `color-moment.ts`): output is fixed 1024×768 → `.transform()` is an optimization (removes JS crop/resize, not a correctness fix)

### `fit: "cover"` behavior

Cloudflare Images `fit: "cover"` is equivalent to our `centerCropRGB` + `resizeRGB`:
- Resizes to fill exactly `width × height`
- Center-crops the longer dimension
- Same visual result, executed outside the Worker

### Rule going forward

> For any pipeline that fetches **external images of unknown dimensions**, always use `.transform({ width: WIDTH, height: HEIGHT, fit: "cover" })` in the `env.IMAGES` call. Never decode a large external image in JS.
>
> For AI-generated images (fixed 1024×768 output), `.transform()` is optional but preferred — it eliminates the JS crop/resize pass and simplifies the pipeline.

---

## 28. Weather Page Flex Layout for Alert Banner (2026-02-19)

### Problem: Hourly cards clipped when alert banner is shown

Both weather pages (`/weather`, `/color/weather`) used static block layout (`padding: 16px 28px`) inside a fixed 800x480 body with `overflow: hidden`. When an NWS alert banner appeared (~30-50px), it pushed the "Next Hours" section below the 480px fold, causing hourly cards to be hard-clipped and invisible on the e-ink display.

Observed on E1002 with a Wind Advisory on 2026-02-19.

### Fix: CSS flexbox column layout

Converted `<body>` to `display: flex; flex-direction: column` so that sections distribute space vertically. The `.hourly` container gets `flex: 1; min-height: 0; overflow: hidden` — it takes remaining space after header, current conditions, daily forecast, and any alert banner, then shrinks gracefully.

Also clamped `.alert-banner` to single line (`white-space: nowrap; overflow: hidden; text-overflow: ellipsis`) to prevent pathological multi-alert text from consuming too much vertical space. At 744px usable width and 16px bold font, this fits ~60-70 characters (2-3 alert names).

### What this does NOT change

- No TypeScript logic changes
- No card count changes (still 6 hourly cards, 5 daily cards)
- No font size or padding changes
- No changes to alert/rain warning mutual exclusivity logic
- No visual difference in the no-alert case (flex column matches old block layout)

---

## 29. APOD Dithering: Preprocessing for Photographic Images (2026-02-23)

### Decision: Boost saturation + contrast + posterize before Floyd-Steinberg

**Problem:** NASA APOD photos appeared blurry with heavy dot patterns on the E1002. Floyd-Steinberg error diffusion was designed for the AI-generated color images (which already have "large flat color regions, bold saturated colors, no gradients" from the style prompt). Real photographs have smooth gradients and neutral/muted tones that cause F-S to scatter tiny dots everywhere when mapping to only 6 palette colors.

**Solution:** Apply three preprocessing steps to the decoded RGB data before calling `ditherFloydSteinberg`:
1. `boostSaturation(rgb, 2.2)` — push muted/neutral pixels toward more saturated colors so they map cleanly to a single palette entry instead of splitting the error across multiple neighbors
2. `boostContrast(rgb, 1.4)` — push light pixels lighter and dark pixels darker, reducing mid-tone noise
3. `posterizeRGB(rgb, 4)` — snap to 4 levels per channel (0/85/170/255), eliminating smooth gradients before dithering runs

**Why this works:** The Spectra 6 palette has 6 widely-spaced colors (Black, White, Red, Yellow, Green, Blue). Photographic pixels that fall between two palette entries generate large quantization errors that propagate visibly as dots. Preprocessing collapses the color space so most pixels map decisively to one palette color, leaving minimal error to diffuse.

**Cache key bumped:** `apod-color:v1:` → `apod-color:v2:`

**Note:** These preprocessing steps are intentionally NOT applied to birthday portraits or AI-generated color moments — those images already have the right characteristics for clean F-S dithering.

---

## 30. Headlines: Better Sources + LLM Selection (2026-02-23)

### Decision: 4 sources, LLM selects best 4 from pool of 10

**Problem:** Original headlines used Google News RSS (single query) + Federal Register API. Issues:
- Federal Register results are dry regulatory documents, not news
- Single Google News query was narrow and returned repetitive/low-signal articles
- LLM summarized all 5 items blindly — no filtering of podcasts, promos, or low-quality items

**Sources replaced:**
- **Removed:** Federal Register API (`federalregister.gov`) — too bureaucratic
- **Added:** Steel Industry News Substack (`steelindustrynews.substack.com/feed`) — same newsletter the user receives daily; high-quality, industry-specific
- **Added:** SteelOrbis US latest news (`steelorbis.com/steel-news/latest-news/us`) — HTML scrape; real-time US steel market headlines
- **Split Google News into 2 queries:** tariff/trade/import focus + prices/market/companies focus

**LLM role changed:** Was "summarize all N items". Now "select the 4 most significant from up to 10, skip podcasts and subscription pitches". The LLM returns only the indices it selected, so low-quality articles are filtered before display.

**Pool size:** 5 → 10 unique items sent to LLM for selection.

**`content:encoded` fallback:** Substack RSS uses thin `<description>` text; full article content is in `<content:encoded>`. Parser now falls back to `content:encoded` when `description` is <50 chars.

**Cache key bumped:** `headlines:v1:` → `headlines:v2:`

---

## 31. World Skyline Series Replaces APOD (v3.10.0, 2026-02-24)

### Decision: Replace NASA APOD with AI-generated world skylines

**Problem:** NASA APOD photos produced heavy dot patterns after Floyd-Steinberg dithering to the 6-color Spectra palette. Even with saturation boost + contrast boost + posterization preprocessing, photographic images with smooth gradients and neutral tones created noisy dither artifacts on the E1002. The APOD pipeline also fetched external images of unpredictable size, which had caused Error 1102 (CPU limit) incidents.

**Solution:** Replace APOD with a "World Skyline Series" — AI-generated city skyline illustrations using SDXL, optimized for e-ink readability. AI-generated images can be prompted for flat color regions and poster-like aesthetics, producing much cleaner dither results than photographs.

**Three rotation modes (v3.10.0 update):**
- `rotate` (default): city+style change every `rotateMin` minutes (default 15) via bucket hash — matches SenseCraft 15-min refresh
- `daily`: one city+style per calendar day (seeded shuffle per year)
- `random`: crypto-random each request, no cache
- Bucket = `floor(Date.now()/60000 / rotateMin)` — deterministic, stable within each window
- City seed: `djb2("dateStr|city|bucket")` — independent from style
- Style seed: `djb2("dateStr|style|bucket")` — independent from city
- **June 1 override (>= 2025):** Chicago, USA (anniversary special) — but style still follows normal rotation

**City list:** 100 curated world cities in a static array.

**Style rotation (15 styles, mixed BW + color):**
- BW styles (6): woodcut, noir silhouette, linocut, comic ink, scratchboard, dark charcoal (pencil/etching/pen_ink removed in v3.11.0 — gray mush on 4-level)
- Color styles (9): travel poster, WPA poster, minimal flat, art deco, screenprint, ukiyo-e, synthwave, mediterranean
- BW output: 4-level grayscale PNG (same as Pipeline A)
- Color output: Spectra 6 indexed PNG via Floyd-Steinberg dithering (same as color moment pipeline)

**Prompt strategy:**
- Base: city skyline from classic overlook, strong horizon, distinct outlines, large sky negative space
- Lighting: sunset/daylight for color; clear daylight for BW — avoids noisy starfields
- Atmosphere: ONE sun/moon disc, 2-4 bird silhouettes, 1-3 simple clouds
- Anti-detail: avoid tiny windows, dense micro-detail, noisy textures, photographic realism
- Color palette hint for color styles: "limited palette, large flat color regions, poster-like"

**Caption format:** `{City} | World Skyline Series | {Mon DD, YYYY}`

**Why SDXL (not FLUX.2) for skylines:**
- SDXL produces more stable architectural silhouettes with SDXL's style control
- Skylines don't need the fine detail where FLUX.2 excels
- Simpler JSON API (no multipart FormData)

**HTML wrappers use `<img src>` (not inline base64):**
- `/skyline` serves HTML with `<img src="/skyline.png?...">` — SenseCraft re-fetches fresh each screenshot
- HTML wrappers are always `Cache-Control: no-store` — the .png endpoint handles its own caching
- `/skyline-test` forwards ALL query params to `/skyline-test.png`
- This avoids the "stuck city" bug where inline base64 never changed

**Endpoints:**
- `/skyline` — HTML page (SenseCraft screenshot target, replaces `/color/apod` in E1002 page rotation)
- `/skyline.png` — raw PNG (supports `?mode=rotate|daily|random&rotateMin=N`)
- `/skyline-test` + `/skyline-test.png` — test with `?date=YYYY-MM-DD&city=...&style=...&color=0|1&mode=...`
- `/color/apod` — 301 redirect to `/skyline` (legacy compatibility)

**Cache key (v2):**
- Rotate: `skyline:v2:YYYY-MM-DD:rN:bBUCKET` (TTL = rotateMin * 60, min 900s)
- Daily: `skyline:v2:YYYY-MM-DD:daily` (TTL = 24h)
- Random: no KV cache, no-store

**Cron:** Daily warm generates and caches the current rotation bucket alongside other daily images.

**What was removed:**
- `handleColorAPODPage` import and direct route handler
- APOD cron warm (`getAPODData` + `getAPODColorImage`)
- `APOD_API_KEY` from health-detailed config check
- APOD entries from health-detailed daily_images
- **v3.10.1 cleanup:** Deleted `src/apod.ts` and `src/pages/color-apod.ts`. Removed `APODData` type and `APOD_API_KEY` from `Env`. Removed APOD_API_KEY comment from `wrangler.toml`. The `/color/apod` → `/skyline` 301 redirect is kept for device compatibility.

---

## 32. SteelOrbis Date Parsing Fix (2026-02-25)

### Decision: Fix date scraping regex + append year to yearless dates

**Problem:** Headlines page showed "Invalid Date" next to SteelOrbis articles. Two stacked issues:

1. **Wrong div matched:** The date regex `/<div[^>]*>([\s\S]*?)<\/div>/` matched the outer wrapper div (which contains nested HTML) instead of the inner `article-date-body` div. Captured text included HTML tags, not the date string.
2. **No year in date:** SteelOrbis dates are `"25 Feb"` (day + month, no year). `new Date("25 Feb")` returns `Invalid Date` without throwing, so the `catch` block in `formatTimestamp` never fired.

**Fixes:**
- Narrowed scraper regex to `/<div[^>]*article-date[^>]*>([\s\S]*?)<\/div>/` — targets the date div specifically
- Append current year when date string lacks a 4-digit year: `"25 Feb"` → `"25 Feb 2026"`
- Added `isNaN(d.getTime())` guard in `formatTimestamp` as defense-in-depth

**Cache key bumped:** `headlines:v2:` → `headlines:v3:` to flush stale entries with empty dates.

---

## 33. BW-Only Skyline for E1001 Mono Display (v3.11.0, 2026-02-25)

### Decision: `bw=1` query param on `/skyline.png` + `/skyline-bw` HTML wrapper

**Problem:** The World Skyline Series (`/skyline`) rotates across all 18 styles (9 BW + 9 color). The E1002 color display handles both, but E1001 (mono) can only display BW styles. Adding E1001 to the skyline rotation required restricting to BW-only styles.

**Options considered:**
| Option | Approach | Tradeoff |
|--------|----------|----------|
| A. Separate `/skyline-bw.png` endpoint | Full new handler | Code duplication, separate maintenance |
| B. Hardcode style list in a second handler | Brittle, diverges from source of truth | |
| **C. `bw=1` param + `colorModeFilter` in picker** | **Single handler, filter at style selection** | **Minimal code, clean separation** |

**Chose Option C** because:
- `pickSkylineStyle()` already knows about `colorMode` on each style
- Adding `colorModeFilter?: "bw" | "color"` to `SkylinePickerOpts` is minimal and backwards-compatible
- Cache key gets `:bw` suffix → fully independent cache namespace
- `/skyline-bw` is a thin HTML wrapper (like `/fact`) pointing to `/skyline.png?bw=1`
- Cron warms both BW and mixed skyline buckets independently

**BW style cull (same release):** Reduced BW styles from 9 to 6 for E1001 mono. Removed pencil_bw, etching_bw, pen_ink_bw — too many mid-tones that quantize to gray mush on 4-level grayscale. Reworked charcoal to "Dark Charcoal" with heavier blacks and minimal mid-tones. Kept: woodcut, noir silhouette, linocut, comic ink, scratchboard, dark charcoal.

---

## 34. Moon Phase Widget on Weather Pages (2026-03-11)

### Decision: Pure calculation, no API

**Problem:** Weather pages showed sunrise/sunset but no moon phase — a natural companion for an outdoor/weather dashboard.

**Options considered:**
| Option | Approach | Tradeoff |
|--------|----------|----------|
| External API (USNO, weatherapi) | Accurate to the minute | New dependency, cache needed, rate limits |
| **Pure calculation (synodic period)** | **~29.53 day cycle from known new moon ref** | **No API, no cache, sub-ms, accurate to ±1 day** |

**Chose pure calculation** because:
- Moon phases are deterministic — the synodic period is well-known (29.53059 days)
- 8-phase granularity (each phase spans ~3.7 days) means ±1 day error is invisible
- Zero external dependencies, zero cache, instant computation
- Reference: January 6, 2000 18:14 UTC (well-documented astronomical new moon)

**Implementation:**
- `src/moon.ts` — `getMoonPhase(date)` returns index (0-7), name, illumination %
- `moonSVG(index, litColor, shadowColor)` generates parametric SVG (circle + terminator arc)
- `moonPhaseHTML()` shared helper in `weather-ui.ts` — both pages call with their own colors
- Mono: white lit / black shadow; Color: yellow (Spectra 6) lit / black shadow
- Added to sunrise/sunset line in both `/weather` and `/color/weather`
- `?test-moon=N` (0-7) parameter for visual testing on both pages

**Why parametric SVG (not static icon maps):**
Moon icons are algorithmically generated (terminator arc varies continuously), unlike hand-crafted weather icons. A single `moonSVG()` function with color parameters is cleaner than duplicating 8 SVGs × 2 color schemes = 16 static entries.

---

## 35. Skyline Reference Photos + City Reduction (2026-03-20)

### Decision: FLUX.2 with R2 reference photos, curated 30-city list with landmark metadata

**Problem:** Skyline images generated by SDXL with text-only prompts were often too generic — many cities looked interchangeable because the model has no real visual reference for specific skylines. The 100-city list also diluted quality (many obscure cities have no distinctive skyline).

**Options considered:**
| Option | Approach | Tradeoff |
|--------|----------|----------|
| A. Better text prompts only | Add landmark names to prompts | Improves all cities, but SDXL still has limited world knowledge |
| B. Reference photos + SDXL (img2img) | Use SDXL's image-to-image mode | SDXL on Workers AI doesn't support img2img |
| **C. FLUX.2 + R2 reference photos + SDXL fallback** | **Reference photos anchor composition; FLUX.2 does artistic reinterpretation; SDXL for cities without photos** | **Best of both: recognizable landmarks + artistic style** |

**Chose Option C** because:
- FLUX.2 klein-9b already proven for reference-based generation (birthday portraits)
- Same R2 bucket (`eink-birthday-photos`) under `skylines/` prefix
- Graceful degradation: cities without photos still get SDXL with landmark-enriched prompts
- The birthday pipeline's `callFluxPortrait` pattern (multipart FormData + `input_image_0`) maps directly to skylines

**City list reduction (100 → 30):**
- Curated 30 most iconic, visually distinctive cities worldwide
- Each city now has structured data: `{ name, key, landmarks }`
- `landmarks` field injected into ALL prompts (both FLUX.2 ref and SDXL fallback)
- Cities with distinctive skylines/landmarks only — removed generic or obscure entries
- `findSkylineCity(query)` allows test endpoint to look up by name or key

**Reference photo strategy:**
- 2-3 photos per city stored in R2 (`skylines/{city_key}_{n}.jpg`)
- Mix of skyline panoramas and landmark close-ups (Unsplash, free license)
- Photos resized to 768px max dimension for efficient FLUX.2 input
- Photo selection is deterministic per bucket/date via `djb2` hash — ensures cache consistency
- `fetchSkylinePhotos()` reuses `getPhotoFromR2()` from birthday-image.ts

**Two prompts per generation:**
- `buildSkylineRefPrompt()` — for FLUX.2 with reference: "artistic reinterpretation of the scene in image 0..."
- `buildSkylinePrompt()` — for SDXL fallback: "iconic skyline of {city} featuring {landmarks}..."
- Both include landmark names, style prefix, and anti-text suffix

**Pipeline flow:**
1. Fetch reference photos from R2 for the city
2. If photos found → pick one (seeded), call FLUX.2 with `input_image_0`
3. Retry FLUX.2 once on failure
4. If no photos or FLUX.2 fails twice → fall back to SDXL with landmark-enriched prompt
5. Post-processing unchanged (BW: 4-level grayscale; Color: Floyd-Steinberg → Spectra 6)

**Debug headers added:** `X-Skyline-UsedRef: true/false`, `X-Skyline-CityKey: {key}`

**Cache key bumped:** `skyline:v2:` → `skyline:v3:` (new model + prompts = different output)

**140 reference photos uploaded** to R2 for all 30 cities (up to 5 per city). Scripts: `download-skyline-photos.sh` + `download-skyline-photos-extra.sh` (Unsplash), `upload-skyline-photos.sh` (R2).

---

## 36. Skyline Neuron Budget + Stale Fallback (2026-03-20)

### Decision: Drop FLUX.2 retry, add stale-cache fallback on generation failure

**Problem:** The FLUX.2 double-retry + SDXL fallback tripled AI calls per skyline cache miss (3 vs 1 previously with SDXL-only). Combined with a burst of manual test requests, this exhausted the Workers AI free tier 10K neuron daily quota. Both displays showed blank screens because the skyline HTML pages serve `<img src="/skyline.png">` which returned 503.

**Fix (two parts):**

1. **Drop FLUX.2 retry** — single attempt, then immediate SDXL fallback. Max 2 AI calls per miss instead of 3.

2. **Stale-cache fallback** — when generation fails, scan for any previously cached skyline before returning 503: previous 10 rotation buckets → yesterday's buckets → old v2 keys. Only 503 if no cache exists anywhere.

**Why stale is better than placeholder:** A stale skyline (different city/style) is far more visually appealing than a blank screen on e-ink. The user won't notice it's stale since skylines change every rotation anyway.

---

## 37. Neuron Budget Conservation — Daily Skyline + Sequential Cron (2026-03-22)

### Decision: Switch skyline to daily mode, serialize cron image tasks with early abort

**Problem:** Workers AI free tier (10,000 neurons/day) was exhausted every day, leaving ALL image pipelines broken (not just skyline). Root causes:

1. **Skyline 15-min rotation** — up to 192 on-demand image generations per day (96 color + 96 BW), each attempting FLUX.2 then SDXL fallback = up to 384 AI calls/day.
2. **Parallel cron execution** — all 5 image pipelines (fact4, fact1, color-moment, skyline, skyline-bw) ran simultaneously. If any failed with budget exhaustion, the others continued wasting neurons on doomed SDXL fallback calls.

**Fix (three parts):**

1. **Skyline daily mode** — `DEFAULT_MODE` changed from `"rotate"` to `"daily"`. One generation per day per variant (color + BW = 2 total) instead of ~192. Cache key: `skyline:v3:YYYY-MM-DD:daily[:bw]`. Rotate mode still accessible via `?mode=rotate` query param.

2. **Sequential cron with 4006 detection** — Image tasks now run in priority order: Pipeline A → Pipeline B → Color Moment → Skyline → Skyline BW. After each task, if the error contains "4006" (neuron budget exhausted), remaining tasks are skipped. This ensures core Moment Before images are generated before skyline.

3. **Stale fallback searches daily keys** — `findStaleSkylineCache` now checks today's and yesterday's daily keys before scanning rotation bucket keys.

**Neuron budget estimate after fix:**
- Cron: ~3 core images (FLUX.2 + SDXL) + 2 skyline (FLUX.2 + SDXL) = ~5 image gen calls
- On-demand: 0 (everything cached from cron)
- Total: well within 10,000 neurons/day

**Future:** Upgrading to Workers Paid ($5/mo) would remove the neuron cap entirely.

---

## 38. Neuron Budget Fix — Drop Retries + Headlines + BW SDXL-Only (v3.11.1, 2026-04-07)

### Decision: Eliminate all FLUX.2 retry loops, disable headlines, BW skyline uses SDXL-only

**Problem:** Despite Decision #37 (sequential cron + daily skyline), neurons were STILL exhausted. Investigation revealed:

1. **FLUX.2 retry loops were only partially removed** — Decision #37 dropped the retry in `skyline-image.ts` but missed three other files:
   - `image.ts` (Pipeline A): 2 FLUX.2 attempts
   - `pages/color-moment.ts` (Color Moment): 2 FLUX.2 attempts
   - `pages/color-moment.ts` (Color Birthday): 2 FLUX.2 attempts
   - `birthday-image.ts` (Birthday): 2 FLUX.2 attempts

2. **Worst case was 11 AI calls per cron** — 6 FLUX.2 (with retries) + 3 SDXL + 2 LLM. FLUX.2 is the most expensive model on Workers AI. Even best-case (no failures) was 4 FLUX.2 + 1 SDXL + 2 LLM.

3. **Headlines LLM call was wasting budget** — `getHeadlines()` used 1 LLM call per 6h period, and the displayed news was often stale. Disabled until a better approach is found.

**Fix (three parts):**

1. **Single FLUX.2 attempt everywhere** — All 4 retry loops replaced with single attempt + SDXL fallback. Saves up to 3 wasted FLUX.2 calls.

2. **Headlines disabled** — Removed from cron (saves 1 LLM call per 6h), `/color/headlines` 302 redirects to `/skyline` so E1002 pagelist doesn't break. Superseded in v3.11.2 by non-LLM deterministic headline ranking.

3. **Skyline BW uses SDXL-only** — `sdxlOnly` parameter added to `generateSkylineImage`. BW skyline skips FLUX.2 entirely since SDXL produces good BW artwork and saves 1 FLUX.2 call. On-demand `/skyline.png?bw=1` also uses SDXL-only.

**Neuron budget after fix:**
- Best case: 1 LLM + 3 FLUX.2 + 2 SDXL = 6 calls (was up to 11)
- No headlines LLM call
- Skyline BW is SDXL-only (cheapest image model)

**BW cross-fallback for color skyline:** When color skyline generation fails and no stale color cache exists, the handler now serves the BW skyline cache instead of returning 503 (blank screen). Fallback chain: color cache → generate → stale color → BW cache → 503. Response includes `X-Skyline-Fallback: bw-cross` header for diagnostics.

**Files changed:** `image.ts`, `pages/color-moment.ts`, `birthday-image.ts`, `skyline-image.ts`, `index.ts`, `package.json`

---

## 39. Reliability Hardening Six-Pack (v3.11.2, 2026-04-27)

### Decision: Make request paths consistent, cache-aware, and cheaper under failure

This release applies six targeted improvements without changing the visual design:

1. **Shared Moment on request paths.** `/fact.png` and `/fact1.png` now use `getOrGenerateMoment()` on cold cache misses, matching cron and color moment behavior. This prevents the mono 4-level and 1-bit pipelines from picking different events when cron misses or KV is cold.

2. **KV-backed generation locks.** Cached AI routes use short soft locks (`gen-lock:v1:{cacheKey}`) before generation. Cloudflare KV is not atomic, so this is best-effort, but it lets duplicate cold-cache requests wait briefly for the first request to populate the real cache instead of immediately starting another AI call.

3. **Explicit npm scripts.** Added `npm run typecheck`, `npm run test:utils`, and `npm run dry-run` so the required verification commands are encoded in the project instead of only in docs.

4. **Pure utility tests.** Added a tiny Node test suite for query validation, skyline date/picker behavior, moon override clamping, histogram thresholding, and cache-key construction. The test build compiles TypeScript into `/tmp/eink-dashboard-tests` to avoid generated files in the repo.

5. **AI budget pause marker.** Request paths now check `ai-budget:v1:block`. When Workers AI returns a neuron-budget error (`4006` or "neurons"), the Worker writes a 6-hour marker. Cached content still serves, but new AI generation returns 503/Retry-After or uses stale skyline fallback instead of cascading through fallback models and wasting more calls.

6. **Non-LLM headlines restored.** `/color/headlines` is live again, but no longer uses Workers AI. `headlines.ts` fetches Steel Industry News, SteelOrbis, and Google News RSS, deduplicates, ranks deterministically by source/topic/numeric signal, and displays compact source summaries. Cron warms `headlines:v3:{date}:{period}` every 6 hours.

### Rollback

Changes are isolated on branch `codex/reliability-hardening-six-pack`. Before merge, rollback is simply:

```bash
git checkout main
```

After merge, revert the v3.11.2 commit and verify:

```bash
git revert <v3.11.2-commit-sha>
npm run typecheck
npm run dry-run
```

### Notes

- Cache key versions for existing image artifacts did not change: output format and visual processing are unchanged. New helper functions centralize the existing key formats.
- `package.json`, `src/index.ts` `VERSION`, and package lock metadata are bumped to `3.11.2`.
- `MEMORY.md` references in older docs refer to Claude Code's auto-memory workflow; this checkout may not contain a tracked `MEMORY.md`.

---

## 40. Yellow Is Not a Foreground Color on White (v3.11.3, 2026-05-18)

### Decision: Drop yellow from all foreground uses on /color/weather

**Problem:** On the E1002 Spectra 6 display, `/color/weather` rendered temperature text, the battery fill, and the moon's lit surface in yellow. Against the white page background, yellow has almost no contrast — yellow text and thin yellow strokes are unreadable on the e-ink panel.

**Rule:** Of the Spectra 6 palette (black, white, red, yellow, green, blue), only **black, red, green, and blue** are legible as foreground (text / thin strokes) on a white background. Yellow is usable only as a *background* fill (e.g. the non-severe alert banner, the headlines `regulatory` badge) or inside large dithered image regions — never as foreground on white.

**Changes:**

1. **Temperature colors: 4-tier → 3-tier.** `tempColor()` now returns blue for ≤ 0°C, black (`#000`) for > 0°C up to ≤ 30°C, red for > 30°C. Only the extremes get a warning color; the comfortable middle is plain black (the most readable foreground). The old green and yellow tiers are gone.

2. **Battery fill: 3-tier → 2-tier.** `batteryIcon()` fills red for ≤ 20%, green above. The yellow mid-tier is removed — no Spectra color works as a sensible mid value on white.

3. **Moon lit surface: yellow → white.** The `/color/weather` moon now uses a white lit surface with a black outline and black shadow, matching the mono E1001 treatment. This supersedes the "Color: yellow lit" detail of #34.

**Not changed:** The alert banner (yellow *background*, black text) and the headlines `regulatory` badge (yellow *background*, black text) stay — yellow as a background is fine. The AI image pipelines are unaffected.

**Tests:** `tempColor()` and `batteryIcon()` were exported and given boundary tests in `tests/utils.test.js`.

---

## 41. Temperature Scale: Black Middle → Green Comfort Band (v3.11.4, 2026-05-18)

### Decision: Replace the neutral black mid-tier with a green comfort band

**Context:** #40 shipped a 3-tier `tempColor()` with a *plain black* middle tier (> 0°C up to ≤ 30°C). Black was chosen for maximum contrast. Once v3.11.3 was viewed on the real E1002 panel, the black middle read as flat and uninformative — it covered almost every real temperature, so the page carried no at-a-glance temperature signal.

**Change:** `tempColor()` is now a true **blue → green → red scale**:

| Range | Color | Meaning |
|---|---|---|
| `< 10°C` | blue (`--s6-blue`) | cold |
| `10–27°C` | green (`--s6-green`) | comfortable |
| `> 27°C` | red (`--s6-red`) | warm / hot |

No black tier remains. Green is a legible foreground on white (#40's rule lists black, red, green, blue as the four legible foreground colors), so this stays within the legibility constraint. The function now compares Celsius directly — the unused intermediate Fahrenheit conversion from #40 was removed.

**Tradeoff accepted:** the boundaries are coarse — 28°C already shows red, 9°C already shows blue. A finer scheme (black "chilly/warm" edge bands) was considered and rejected as over-engineered for a glanceable e-ink dashboard. Three colors, one clear story.

**Not changed:** The #40 rule (yellow is never a foreground color on white) still holds. Battery fill (2-tier red/green) and the white moon are unchanged. The boundary tests in `tests/utils.test.js` were updated to the new ranges.

---

## 42. Weather Resilience + NWS Fallback (v3.12.0, 2026-05-26)

> **Scope note (2026-09-10, #65):** the ~8–10s renderer timeout measured here applies to the page
> *document*. Sub-resources such as an `<img src>` get about one second before SenseCraft
> screenshots and cancels them. Panel pages must be a single request.

### Incident: E1002 `/color/weather` blank ("Failed to load remote image")

The color weather panel went blank-gray with a faint text ghost; SenseCraft HMI reported "Failed to load remote image" and it persisted across forced refreshes, while the other three E1002 pages rendered fine.

### Root cause: a slow upstream made the page block past the renderer's timeout

The page itself was valid (it rendered pixel-perfect in Chromium at 800×480). The problem was **latency**:

- **Open-Meteo was down** — returning 502/504 for *every* query (even `current=temperature_2m`), and taking **8–10 seconds** to fail.
- `getWeatherForLocation` **awaited** that slow failing fetch (the default 10s `fetchWithTimeout`) before falling back to stale cache, so every `/color/weather` request took ~8–10s. Measured: `/color/headlines` 0.24s, `/skyline` 0.11s, `/color/weather` 8.2–10.1s.
- SenseCraft's screenshot renderer timed out waiting → "Failed to load remote image" → the device kept its last (blank) frame.

So two faults combined: Open-Meteo's outage (external) **and** our page blocking on it (ours). The second is what turns any provider outage into a blank display.

### Decision: stale-while-revalidate + NWS fallback

**Stale-while-revalidate.** `getWeatherForLocation(env, …, ctx?, opts?)` now:
- fresh cache (<15min soft TTL) → return it;
- **stale cache → return it immediately and revalidate in the background via `ctx.waitUntil`** (so the request stays sub-second);
- cold (no cache) → block on the refresh chain.

`ctx` (`ExecutionContext`) is threaded from the worker `fetch(request, env, ctx)` handler through the page handlers. Cron callers pass no `ctx` (they intentionally await the refresh). Measured after the fix: warm `/color/weather` ≈ 2ms.

**NWS fallback.** `refreshWeather` tries Open-Meteo (timeout shortened **10s → 4s** so the fallback is reached quickly), then falls back to **NWS (`api.weather.gov`, no API key)** — `src/weather-nws.ts`. NWS is a two-step API (`/points/{lat},{lon}` → `forecast` + `forecastHourly`, `units=si`); the points lookup is cached per zip (`nws-points:{zip}`, 7-day TTL). The result is mapped into the existing `WeatherResponse` shape (text `shortForecast` → our icon keys; day/night periods collapsed to daily high/low). NWS provides no 15-min precip or sunrise/sunset, so the "rain in 30 min" warning degrades to the hourly-probability path and the sun/moon line is omitted while on NWS. Cached `CachedValue.source` records which provider produced the data; surfaced in `/health-detailed`.

**Cache key NOT bumped.** The stored shape is unchanged (only an additive optional `source`), so `weather:{zip}:v2` is kept deliberately — the existing ~24h stale cache then serves instantly the moment this deploys, which matters because Open-Meteo was actively down. Bumping would have forced a cold start into a dead Open-Meteo. This is a conscious exception to the "bump on pipeline change" rule.

**`getWeather` dedup.** `getWeather` is now a thin wrapper over `getWeatherForLocation` so both weather pages (E1001 mono + E1002 color) share the resilience + fallback from one implementation. The fragile `zip === "60540"` alerts branch was removed (now always `fetchAlertsForLocation`), which orphaned and removed the old `fetchAlerts`.

**Cron semantic note:** cron calls have no `ctx`, so they `await` the refresh. They also now return early if the cache is <15min fresh — harmless since cron runs every 6h (always past the soft TTL).

**Testing:** `?test-provider=nws|fail` (local) forces the NWS fallback / no-data path. Verified at 800×480: NWS data renders full current/5-day/hourly with correct colors; alert + rain banners render over NWS data; warm cache serves in ~2ms.

**Why not switch providers entirely:** Open-Meteo is excellent and free normally; this was a transient outage. The resilience fix — not the provider — is what prevents a blank display, and it protects against *any* provider's downtime. NWS is the no-key fallback (US-only is fine; both locations are US) consistent with the project's no-key preference (#16).

---

## 43. Cold-Cache Budget on Weather Request Path (2026-05-28)

### Decision: bound the cold refresh chain at 5s when called from a request

**Context:** Around 2026-05-28 the user observed `/color/weather` blank once on E1002 ("same blank HTML error again") and it self-recovered. Investigation showed v3.12.0 (#42) is correctly wired — warm and stale paths return in ~2ms — but the **cold-cache path** was left unchanged. On a truly cold cache, `getWeatherForLocation` blocks sequentially through Open-Meteo (4s timeout) → NWS `/points` (6s) → NWS forecast + forecastHourly (6s parallel), so worst case is ~10–16s. That exceeds SenseCraft's renderer timeout (~8–10s observed in #42), so any single window where the office weather KV entry is missing (cron failure + 24h TTL expiry, brief KV blip, new namespace) reproduces the "Failed to load remote image" symptom.

We could not pin the May 28 occurrence to cold cache vs. a transient network/colo hiccup — it was a one-off with no persistent logs. The fix is defensive: even without a confirmed root cause, the cold path is a real worst-case latency that should be bounded.

### Implementation

- **New `src/with-budget.ts`** — generic `withBudget<T>(promise, ms): Promise<T | null>`. `Promise.race` against a `setTimeout`, with the timer cleared on settle. The wrapped promise is not cancelled — callers hand it to `ctx.waitUntil` so any pending KV write still completes.
- **`src/weather.ts` cold-cache branch:** when `ctx && !opts?.forceProvider`, race `doRefresh()` against `REFRESH_BUDGET_MS = 5000`. On budget exceeded, `ctx.waitUntil(refreshPromise.catch(() => {}))` keeps the refresh alive in the background so the next request hits a warm cache. The function falls through to the existing "no refresh + no cache → throw" path, the page handler's existing try/catch returns 503 with `Retry-After: 300`, and SenseCraft retries 15 min later.
- **No change to fresh, stale, or cron paths.** Cron passes no `ctx` and stays patient — its job is to warm the cache, it can afford the full provider chain.
- **No cache key bump.** Stored shape is unchanged.

### Why 5 seconds

- Open-Meteo's `fetchWithTimeout` is 4s; 5s gives it its full window plus 1s slack.
- NWS won't typically complete inside that budget on cold path (~12s by itself), so a cold-cache request during an Open-Meteo outage will 503. That is acceptable — cron is expected to keep cold-cache windows extremely rare, and a fast 503 is strictly better than an 8-16s block that produces the same blank-panel symptom.
- Well under the 8–10s SenseCraft renderer timeout observed in #42.

### What this does NOT address

- **A persistent provider outage on cold cache will still 503.** A long-term-backup KV key (weekly snapshot, 7-day TTL) would close this gap but adds storage + maintenance complexity. Out of scope.
- **Persistent observability.** We still have no log of when a cold or budget event fires in production. Option A from the investigation (response headers `X-Weather-Path: warm|stale|cold|fail`, `X-Weather-Source`, plus a small debug KV ring buffer) is worth doing next so the *next* blip is diagnosable from real evidence rather than reasoning.

### Tests

`tests/utils.test.js` covers `withBudget` directly: fast resolve passes through, slow resolve becomes `null`, rejection rethrows.

---

## 44. World Cup 2026 Adaptive Dashboard (v3.13.0, 2026-06-23)

### Decision: one adaptive page per display, phase-driven, with a resilient dual data source

A seasonal FIFA World Cup 2026 view for both displays — `/worldcup` (E1001 mono) and `/color/worldcup` (E1002 Spectra 6) — for the duration of the tournament (group stage now → final 2026-07-19). Rather than three separate pages (today's matches / standings / bracket), it is a **single adaptive page per display** that transitions itself by tournament phase, so a glance always shows the most relevant thing and the SenseCraft pagelist stays short.

### Phase model (derived from data, not the calendar)

`computePhase()` in `src/worldcup-ui.ts` inspects the full match list:

| Phase | Condition | Layout |
|-------|-----------|--------|
| **group** | any GROUP match not yet FINISHED | split: today + latest results, rotating group table |
| **r32** | groups done, furthest active round is R32 | split: today + results, Round-of-32 list |
| **knockout** | furthest active round ∈ {R16, QF, SF, Final} | converging R16→Final bracket tree |
| **champion** | FINAL finished | champion card (winner + final score) |

### Bracket legibility (the hard constraint)

A 32-team tree is not legible on 800×480 with the available font. So the **Round of 32 is rendered as a list** during its ~6-day window, and only the **R16→QF→SF→Final** tree (≤8 ties, 7 columns ≈ 114px each) is drawn as a converging bracket. The third-place playoff is a one-line footer. `buildBracket()` deliberately excludes R32 and THIRD from the tree.

### Data source: football-data.org primary + openfootball fallback

Reuses the weather resilience pattern (#42/#43): stale-while-revalidate over KV, `withBudget` cold-path bound (5s), degradation chain. `src/worldcup.ts` tries **football-data.org** (`/competitions/WC/matches` + `/standings`, `X-Auth-Token` secret `FOOTBALL_DATA_KEY`) then falls back to the static **openfootball/worldcup.json** (no key, ~daily updates). Both normalize to a single source-agnostic `WorldCupData`.

- **Why football-data primary:** its `/standings` endpoint computes the group tables server-side. Computing 2026 standings + tiebreakers + the 8-best-third-place ranking ourselves would be the most bug-prone part of the feature.
- **Why openfootball fallback:** zero-key resilience; it derives simple standings (points/GD) from finished matches when it is the only source available.
- Cache key `wc:data:v1` (single blob serves both displays — same tournament data). Soft TTL 12 min (drives SWR), KV `expirationTtl` 86400 (≫ soft TTL, per #24). Warmed in the every-6h cron block.

### Third-place qualification ambiguity

2026 advances the 8 best third-placed teams to the Round of 32 — a cross-group, mid-stage-unstable ranking. We therefore mark only the **top 2** of each group as qualifying (`✓`); third place is **never** auto-marked, to avoid implying a wrong outcome.

### Display styling

Same data/layout on both displays via a `WcTheme` object passed to the shared render builders in `worldcup-ui.ts`. Mono = pure black + glyph markers (`▶` favorite, `✓` qualified). Color = Spectra-6 accents: green qualified/champion, red live, blue favorite; **yellow never as foreground** (#40). Favorite team is the `FAVORITE_TEAM` constant (`"BRA"`; `""` disables).

### Testing

`?test-phase=group|r32|knockout|champion` injects canned fixtures (`src/worldcup-testdata.ts`) to preview every layout at 800×480 before the real data reaches that phase. Cheap (no upstream) → no `TEST_AUTH_KEY` required, like `?test-device`. 17 unit tests cover phase detection, team-code/match-cell formatting, group rotation, bracket building, Chicago time conversion, and both normalizers.

### Seasonal / removable

~4-week useful life. Add `/worldcup` + `/color/worldcup` to the device pagelists for the tournament; remove after 2026-07-19 (the champion card is safe to leave up). No cache-key entanglement with other pipelines.

---

## 45. World Cup Full Team Names + Color-Display Flags (v3.14.0, 2026-06-24)

**Decision:** Replace 3-letter team codes with full country names on both displays, and add country flags on the color display only.

**Names (both displays).** `teamLabel(team, maxChars)` returns the escaped display name, truncated with `…` past a per-layout budget (rows 14, group table 12, bracket 12, champion 20). The fallback when a name doesn't fit is **truncation, not the 3-letter code** (user preference); truncation is word-aware (trims a trailing space/hyphen so we get `Bosnia…`, not `Bosnia-…`). `displayName()` first applies a curated `NAME_OVERRIDES` map (keyed by FIFA code) for names that overflow the panels: `S. Korea`, `S. Africa`, `Bosnia` (from Bosnia-Herzegovina), `Cape Verde`, `USA`. Match rows are `flex-wrap:nowrap` + `overflow:hidden` so two long names (e.g. South Africa v South Korea) never wrap to a second line and push the standings table. `teamCode()` stays, but only for favorite-team matching (`isFav`) and flag lookup — not display.

**Qualified ✓ means *mathematically* qualified.** `qualifiedFlags(rows)` marks a group-table team with ✓ only when it is **guaranteed** a top-2 finish, not merely currently in the top 2. Conservative worst-case test per team: it gets nothing more from its remaining games while every rival wins all of theirs; ✓ only if at most one rival can still reach-or-exceed its current points. Once the group is complete, ✓ = final position ≤ 2. Never false-positives (a ✓ is real); may under-mark in rare tie/cross-fixture cases, which is the safe side. Third-place best-of qualification is never marked (cross-group / unstable, per #44). Replaces the old `qualifying = position <= 2` flag, which lit up prematurely mid-group.

**Flags: color display only.** Spectra-6 (black/white/red/yellow/green/blue) is essentially "flag colors", so flat flags map onto it cleanly. The mono display gets **no flags** — with pure black only (no grays, DECISIONS #1/#40), red/blue/green fields all collapse to the same indistinguishable shape. Mono is full names alone.

**Why pre-render offline (Option A), not inline SVG.** flag-icons SVGs use each flag's *official* hex colors and fine emblem/text detail — both fight a 6-color, ~17px, device-quantized display. This codebase's rule for HTML pages is *only ever emit exact Spectra-6 colors* (the device quantizes whatever we send; see #40/#41), so arbitrary flag colors would quantize unpredictably. Instead `scripts/generate-flags.mjs` runs **offline** (the Workers runtime can't rasterize SVG): flag-icons 4×3 SVG → `@resvg/resvg-js` raster at 36×27 → the project's existing `ditherFloydSteinberg` + `encodePNGIndexed` (same path as the color image pipelines) → base64 indexed PNG. Output is the committed generated map `src/worldcup-flags.ts` (FIFA TLA → `"WxH|base64"`). ~48 flags ≈ **16 KB** total in the bundle; `flag-icons` + `@resvg/resvg-js` are **devDependencies only** (zero runtime cost). Indexed PNGs (~300 B each) are far smaller and crisper than inlining raw SVG.

**Rendering.** `WcTheme` gains an optional `flag?(code): string` hook — the color page (`COLOR_THEME`) supplies an `<img class="wc-flag">` data-URI from `FLAGS`; mono (`MONO_THEME`) omits it. Keeps `worldcup-ui.ts` display-agnostic, like the existing `fav`/`win`/`live` accents. A hairline black border on `.wc-flag` separates white-dominant flags (Japan) from the white page. Champion card uses a 110px `.wc-flag-big` hero. Missing flag → `""`; empty team → `"TBD"`; the page never breaks on a missing asset.

**No KV cache-key change** — flags are static bundle assets, the `wc:data:v1` blob is untouched. To refresh/extend flags: edit the FIFA→ISO map in `scripts/generate-flags.mjs`, run `npm run flags`, commit the regenerated `src/worldcup-flags.ts`. 5 new unit tests (teamLabel ×4 + FLAGS coverage), 37 total.

**Post-ship polish (2026-06-24).** Two fixes after on-device testing:

1. **Smudged text on the color panel → grays.** The WC CSS used `#ccc` row underlines and `#555` rank/empty text. The Spectra-6 panel has no gray, so it *dithers* gray into a black/white speckle — which around glyphs reads as "smudged." The crisp color pages (weather, moment) use **zero** non-`#000`/`#fff`/palette colors. Fix: removed every gray (row borders dropped, `#555`→`#000`). This is just the project's own pure-black e-ink rule (#1/#40), which the v3.13.0 WC code had violated. Also bumped font sizes/weights — thicker strokes quantize more cleanly than thin ones. (The Moment card looks crisp partly because it is a pre-dithered *image* with only a thin white-on-black caption; HTML text on a white field is dithered by the panel itself, so it must stay pure black and reasonably large.)
2. **Full vertical fill.** The split layout left whitespace below the standings. Now `.wc-split` and `.wc-bottom` are flex children of the 480px body; match rows live in a `.wc-rowlist` with `justify-content: space-evenly` (spreads to fill, adapts to match count), and `.wc-table { height: 100% }` so the 4 standings rows expand to fill the bottom panel. Champion flag 110→150px. Uses the whole display like the Moment cards. No version bump (presentation tuning of v3.14.0).
3. **All text pure black on the color display, too (smudge round 2).** Removing grays wasn't enough — the *colored* accents still smudged. Colored glyphs (blue favorite name, green ✓/champion, red live) anti-alias to in-between colors the Spectra-6 panel has no anchor for, so it dithers their edges into speckle — and dark blue text on white is the worst offender. Fix: `COLOR_THEME.fav/win/live` all set to `#000`, so the color page renders type exactly like mono. **Color identity now comes only from the flags** (pre-dithered images, crisp by construction), and accents are carried by weight + the ▶/✓ markers. Row/table/bracket weights bumped 600→700. General rule confirmed: on a device-quantized HTML page, *all* text should be `#000` on `#fff`; use color only for solid large fills or pre-dithered images, never small/medium type.

---

## 46. World Cup Text Crispness — Match the Weather Pages (v3.14.1, 2026-06-25)

### Symptom

On-device, WC text was visibly **smudged on BOTH panels** (mono E1001 and color E1002), while the `/weather` pages were crisp on the same devices. (A separate, earlier confusion: the E1001 was briefly pointed at `/color/worldcup` — the color page's flag images + fills render as black mush on the mono panel. Correct routes: E1001 → `/worldcup`, E1002 → `/color/worldcup`. The smudge below is the real, route-correct issue.)

### Root cause (two compounding factors, both measured)

Compared the shared WC stylesheet (`worldcup-ui.ts`, used by both displays) against the proven-crisp weather pages (`weather2.ts` + `color-weather.ts`, which are typographically identical to each other):

1. **Over-bold weights.** Decision #45 bumped WC weights to `700`/`800` on the theory "thicker strokes quantize more cleanly." **Wrong.** At 15–22px, `800` strokes thicken until letter counters (a/e/o holes) and inter-letter gaps fill with anti-alias gray; the panel quantizes that gray to black → letters blob. The weather pages cap at **700** and use **500** for body text — and they're crisp. So heavier ≠ crisper past ~700; it's worse.

2. **Stretch-to-fill → fractional pixel positions.** #45 also added `.wc-table{height:100%}` and `.wc-rowlist{justify-content:space-evenly}` (and `.wc-bcol{space-around}`) to "fill the 480px like the Moment cards." Measured result: table rows at non-integer heights (41.58px) and every text baseline on a *different* sub-pixel phase (tops .66/.23/.81/.39). Sub-pixel baselines force the renderer to anti-alias each glyph *vertically* across two pixel rows → the panel quantizes that to speckle → vertical smudge. The weather pages use fixed-padding cards → integer positions → sharp. (The Moment card is exempt because it's a pre-dithered *image*, not live HTML text.)

Both factors hit mono (1-bit threshold) and color (Floyd-Steinberg dither) alike, because both quantize the same anti-alias gray.

### Fix: adopt the weather pages' typographic discipline (in the shared stylesheet → fixes both displays at once)

- **Weight scale, three tiers, never above 700:** emphasis (titles, labels, scores, points, favorite/winner) `700`; base team/data text `600`; secondary (subtitle, table `th`, position number, "v", third-place) `500`. Favorite/winner emphasis — which on the all-`#000` color page was carried by the `700`↔`800` weight gap — is preserved by the new `600`↔`700` contrast (both crisp). The three inline `font-weight:800` accents in `matchRow`/`groupTable`/`bracketColumn` dropped to `700`.
- **Kill fractional positioning:** removed `.wc-table{height:100%}` (table is content-sized; rows are integer 38px) and replaced `space-evenly`/`space-around` with `justify-content:flex-start` + fixed `gap` (rowlist 14px, bracket column 12px). Added integer `line-height` to dense rows/cells (`.wc-row` 26px, `td` 26px, `.wc-bteam` 24px).
- **Specificity note:** `.wc-pts`/`.wc-pos` (0,1,0) lose to `.wc-table td` (0,1,1), so they were silently inert (this is also why #45's `.wc-pts{800}` never actually rendered). Rewrote as `.wc-table td.wc-pts` / `.wc-table td.wc-pos` so the emphasis/secondary weights take effect.

### Tradeoff accepted

Content now packs from the top with fixed spacing instead of stretching to fill all 480px, so there can be modest bottom whitespace. **Crispness over full-bleed fill** — the same tradeoff the weather pages already make. Verified: all phases fit within 800×480; rowlist tops now integer (84/124/164), table row heights integer (38px), zero `800`-weight elements; typecheck + 41 util + 26 WC tests pass.

### Rule (supersedes #45's weight guidance)

On a device-quantized HTML page, keep text `#000` on `#fff` (from #45) **and**: weights `≤700` (body `500–600`, emphasis `700`; `800` smudges at small sizes), and never stretch text containers to a percentage height — size rows to content with fixed spacing so baselines land on integer pixels.

### Follow-up (v3.14.2, 2026-06-25): body weight 600 → 700

On-device side-by-side (same E1001 panel) showed the smudge gone but the WC body text reading **lighter/softer than the weather page**. Cause: the weather pages set their *primary* data to **700**, but #46 dropped WC body to **600** to give favorite/winner a `600`↔`700` weight contrast. At `600` the strokes lay down less ink, so on e-ink they read grayer/softer than weather's solid `700`. Fix: WC body data (`.wc-row`, `.wc-table td`, team-name cell, `.wc-bteam`) bumped **600 → 700** to match the weather pages exactly. Favorite/winner no longer differ by weight — emphasis rides on the existing ▶ (favorite) and ✓ (qualified) glyphs. Net scheme is now identical to the weather pages: **primary 700 / secondary 500, never 800.** `700` is the proven-crisp weight on this panel (the whole weather page uses it); the smudge was specifically `800`, not `≥700`.

### Follow-up (v3.14.6, 2026-06-25): the real "not crisp" cause was flexbox crushing the rows

After the weight/positioning fixes the user still reported "not crisp" text and **clipped descenders** (the bottoms of g/y/p/ç cut off) in the upper-half match rows. Measuring the live page exposed the actual cause: each `.wc-row` had `line-height: 26px` but a measured **height of only 14px** (`clientHeight 14`, `scrollHeight 20`). With 6 matches today, the six rows didn't fit `.wc-rowlist` (a `flex:1` column), so the default `flex-shrink: 1` **compressed every row to 14px**, and `overflow: hidden` then chopped the text top and bottom. That mangling — not the font weight — is what read as "not crisp." The weather page looks crisp because its rows are in fixed-padding cards that never compress.

Fix (all in the shared `worldcup-ui.ts`):
- `.wc-row { flex-shrink: 0; overflow: visible; line-height: 25px }` — rows keep their full line box; flexbox can no longer crush or clip them.
- `.wc-bottom { flex: 0 0 auto }` (was `flex: 1.15`) — the standings panel sizes to its content instead of grabbing a fixed share, so the upper half (`.wc-split { flex: 1 }`) gets all the leftover height it needs for six full-height rows. This also reclaims the wasted whitespace the user spotted under the table.
- Compacted the table to make the budget close cleanly: `td` padding `6px → 3px 6px` and line-height `26 → 24`, `th` padding `2px → 1px`, `.wc-group-name` margin `6 → 3`, and `.wc-rowlist` gap `14 → 6`.

Verified at 800×480 with the live 6-match day: all six rows full-height (25px, `scrollHeight == clientHeight`, no clipping), every descender intact, the 4-row table fully visible and filling the lower half, total within 480px. **General rule: never let text rows live in a `flex:1`/shrinkable container with `overflow:hidden` — they silently compress and clip. Give text rows `flex-shrink:0` and sized siblings `flex:0 0 auto`.**

---

## 47. World Cup Group Qualification ✓ Must Be Fixture-Aware (v3.14.4, 2026-06-25)

### Symptom

On the real Group D table, **USA had no ✓** even though it was already mathematically guaranteed to advance before its last game. Standings (after 2 of 3 games): USA 6, AUS 3, PAR 3, TUR 0; last matchday: **TUR v USA** and **PAR v AUS**.

### Root cause: the qualification check ignored the remaining fixtures

The old `qualifiedFlags(rows)` looked only at points/games-played. For each team it counted how many *other* teams could still reach its points if they **won all their remaining games independently**. For USA that's 2 threats (AUS 3+3=6, PAR 3+3=6) → "not safe" → no ✓.

But AUS and PAR **play each other** on the last day — only one of them can win, so at most one reaches 6. USA is therefore guaranteed at least 2nd. The points-only heuristic can't see this because it never looks at *who plays whom*. (Symmetrically, it was also too generous in other shapes — counting independent threats that can't all happen.)

Separately, the data layer's `WcStandingRow.qualifying` was just naive `position <= 2` ("currently top 2"), which the UI ignored in favor of the heuristic. Neither was correct.

### Fix: brute-force the remaining group matches

`qualifiedFlags(rows, remaining)` now takes the group's non-finished matches (as `{home, away}` FIFA codes) and enumerates **every** win/draw/loss combination (group of 4 → at most 3⁶ = 729 scenarios). A team is marked ✓ only if, in **every** scenario, at most one other team has points `≥` its points (the `≥` keeps it conservative on tiebreakers — a points tie never counts as clinched, since GD/head-to-head could rank the rival above). When the group is complete (`remaining = []`) it trusts the source's final `position <= 2`.

The flags are computed in `finalize()` (the one place the full match list `_allMatches` is still available, before it's stripped) and stored on each `WcStandingRow.qualifying`; the UI now renders the ✓ straight from `row.qualifying` instead of recomputing. Group D now yields **USA ✓, AUS/PAR/TUR ✗** — the correct answer.

### Scope / non-goals

- **Top-2 only.** Best-third qualification (the 8 best 3rd-placed teams advance in the 48-team format) is still **never** auto-marked — it depends on cross-group comparisons that generally aren't decidable until late, and a wrong ✓ is worse than a missing one. A team guaranteed to advance *only* as a best third shows no ✓ by design.
- Cache key bumped `wc:data:v1 → v2` so the corrected flags recompute immediately on deploy rather than serving the previously-cached naive flags through the SWR window.
- 4 unit tests in `tests/worldcup.test.js` lock the behavior (the USA "chasers play each other" case, the "chasers play different opponents → leader not safe" case, the all-tied case, and the completed-group case).

### Follow-up (v3.14.5, 2026-06-25): resolve fixtures by NAME, not 3-letter code

The first cut keyed remaining fixtures to standings rows by `teamCode` — and **football-data is internally inconsistent**: Curaçao is `CUW` in the `/standings` feed but `CUR` in the `/matches` feed (same full name "Curaçao"). So the fixture's team didn't resolve, `idx.get()` returned undefined, and that match was **silently skipped** (`continue`) — its points never moved in the simulation, under-counting threats. Real-world fallout: Spain (Group H, 4 pts, 1 game left, chasers on 2/2/1) was wrongly marked ✓ — it is *not* guaranteed, because two chasers can each reach ≥4. (USA/Group D happened to be correct anyway since it's clinched by gap, which masked the bug.)

Fix: `qualifiedFlags` now takes the remaining matches as **team objects** and resolves each to a standings row by **normalized full name first, then code**. Names are stable across both feeds; the code is not. `finalize` passes `m.home`/`m.away` directly. This is the general rule for joining football-data's two feeds: **match on name, treat the 3-letter code as a hint.** A 5th unit test pins the CUR/CUW case.

---

## 48. E-ink Text Crispness Is Limited by SenseCraft's Cloud Render, Not CSS Tricks (v3.14.7, 2026-06-25)

### Problem

After the layout/clipping fixes (#46), WC text on the E1001 still looked **smudged/serrated** versus the `/weather` page, which is crisp on the **same** device — despite both using the same font stack, pure `#000`/`#fff`, and integer pixel positions. A three-agent research sweep (web + code-diff + device-pipeline) settled it.

### How the pixels actually get to the panel (the key reframing)

**SenseCraft HMI's "Web Function" renders the URL in a headless browser in Seeed's CLOUD**, rasterizes + dithers it to the panel palette server-side, and pushes a finished image to the ESP32 (the device is just a receiver). Confirmed by: device can't reach LAN/HTTP URLs (only public HTTPS), JS executes, full DOM/CSS support, and the panel's 2–3 s refresh is waveform time for a pre-made image. Consequences:
- **We control only the HTML/CSS** (no browser flags, no deviceScaleFactor, no waveform mode).
- Every **anti-aliased (grayscale) glyph edge** is the enemy: the cloud quantizes grayscale to the 1-bit mono panel, turning soft edges into serration/smudge.

### What does NOT work (verified, high confidence)

- `-webkit-font-smoothing: none`, `font-smooth: never`, `text-rendering: optimizeSpeed` — **no-ops in Blink/Chromium** (only macOS Safari honors `-webkit-font-smoothing`, and never the `none` value; `text-rendering:optimizeSpeed` only drops kerning/ligatures, it does **not** disable AA; MDN + Chromium bug 40635769). They were added in an earlier cut and **did nothing** — the WC page carried them and was still the *worse*-looking page, which is the proof. Kept temporarily as a no-cost trial; **treat as inert / removable.**
- `image-rendering` — only affects raster `<img>`/canvas scaling, never font rasterization.
- Chromium launch flags (`--font-render-hinting`, `--disable-lcd-text`) — launcher-only; a page can't set them and we don't own Seeed's launcher.
- **Refresh mode** — SenseCraft exposes only an update *interval*, never the waveform mode, and it's not per-page; every push is a full refresh. So it cannot make one page crisp and a sibling smudged. **Ruled out.**
- **Document downscaling** — both pages lay out at exactly 800×480 with no horizontal overflow (verified `scrollWidth==800`), so no fractional fit-to-width scaling. **Ruled out** as the differentiator here (but it *would* serrate everything if a page exceeded 800×480 — keep pages exactly 800×480).

### Actual cause + fix

The crispness gap is **typographic**: the WC page rendered the **bulk** of its content as **bold `700` at 19–22px**, while the crisp weather page renders most body text as **medium `500` at 14–18px** (reserving `700` for a few small accents and the big isolated numerals). Heavier/larger glyphs expose far more anti-aliased edge area, and the cloud's grayscale→1-bit quantization turns that fringe into the "serrated/smudged" look. (This *reverses* the v3.14.2 call to bump everything to 700 "to match weather" — weather's *body* is 500, not 700.)

Fix (v3.14.7): WC body content (`.wc-row`, `.wc-table td`, team-name cell, `.wc-bteam`) dropped **700 → 500**, matching the weather page's body profile; `700` kept only as accents (titles, panel/group labels, the score/time `.wc-cell`, points, favorite/winner via the existing inline overrides — which now also restores the favorite's weight emphasis over a 500 base). Secondary suspects, to revisit on-device if 500 isn't enough: the standings **CSS `<table>`** and the R32 **`columns:2`** compute content-derived column widths that can land glyphs on sub-pixel x-positions (the weather page is pure flexbox with none of this) — replacing them with fixed flex columns would remove that residual serration. **On-device A/B is mandatory** — none of this is visible in a local browser (the dither only happens in Seeed's cloud render).

### Rule

On a SenseCraft/e-ink HTML page, crispness comes from **medium weight (500) + moderate size + pure `#000`/`#fff` + exact 800×480 + integer positions + flexbox (avoid CSS tables/multicol for text)** — not from font-smoothing CSS (inert) or refresh settings (not ours). When in doubt, mirror the `/weather` page's typography, which is the proven-crisp reference on this exact device.

### Follow-up (v3.14.8): local 1-bit simulation + on-device A/B variants

A faithful local simulation (Playwright render of each page → downsample to 800×480 → 1-bit threshold + 4-level Floyd–Steinberg via the project's own `decodePNG`/`encodePNGGray8`) showed **both** `/weather` and `/worldcup` render **crisp** — identical quality. So the fog is **not** in the page's CSS/text logic; it's introduced downstream in Seeed's cloud renderer (most likely a poorly-hinted *fallback* font at our larger sizes, since neither page names a font that exists on the cloud's Linux Chromium) or the physical panel — neither reproducible locally.

To settle it on the real device without N deploys, `/worldcup?variant=` switches typography in one build (corner label shows which): `atkinson` (inline Atkinson Hyperlegible 400/700 WOFF2 — legibility/e-ink font), `inter` (inline Inter 500/700 — neutral, well-hinted), `small` (weather-sized 14–17px, no embed), default = current. Fonts are base64 data-URIs in `src/worldcup-fonts.ts` so the cloud renderer cannot fall back. Option 4 (server-render the page to a pre-dithered PNG, bypassing the cloud renderer — guaranteed crisp but a full rewrite) is held in reserve. Pick the winner on-device, then make it the default and drop the rest.

### Resolution (v3.15.0): `/worldcup` default is a server-pre-dithered image via Browser Rendering

On-device A/B (variants `atkinson`/`inter`/`small`/`image`/default) verdict: the **`image`** variant — the page rendered to a pure 1-bit PNG by us — was clearly crispest, because SenseCraft's cloud render then has no gray edges left to quantize. `inter` (live HTML) was a close second; `atkinson`/`small` were worse (smaller text is *not* crisper here, consistent with the local 1-bit sim where all HTML looked crisp — the fog is the cloud's, not ours).

A Worker can't rasterize HTML itself, but **Cloudflare Browser Rendering** (the `[browser]` binding + `@cloudflare/puppeteer` + `nodejs_compat`) gives it headless Chromium. Pipeline (`worldcup-browser-image.ts`): screenshot the Inter-styled HTML (`/worldcup?variant=src`) at 2× → supersample to 800×480 → threshold to pure 1-bit (`?thr=`, default 160). This keeps the **real proportional Inter typeface and full country names** (unlike the rejected 8×8-bitmap attempt, which truncated names and looked like a pixel-font "joke") while being crisp by construction. It also covers **every phase for free** — it just screenshots whatever the adaptive HTML renders.

Serving (`pages/worldcup.ts`): default `/worldcup` returns the cached image with **stale-while-revalidate** (soft TTL 14 min, refresh via `ctx.waitUntil`) + a **cron warm** (6h), so the device always gets an instant response despite the ~10 s browser launch; a cold cache falls back to the Inter HTML so the panel never blanks. `?variant=src` is the internal screenshot source (also a raw-HTML debug view); `?test-phase=`/`?test` serve HTML previews. Browser cost is ~100 renders/day (SWR + cron) ≈ a few minutes/day of browser time — within Workers Paid's allowance. The A/B scaffolding (Atkinson/small/bitmap variants, the bitmap `worldcup-image.ts`, the Atkinson font) was removed; only Inter remains.

### Architecture (v3.15.1): separate stylesheets per display

The displays were sharing one stylesheet inside `renderWorldCupHTML`, so the B&W crispness work bled into the color page (it lost its 700/800 weights and fill-480 layout). Fixed by **decoupling the CSS**: `WcTheme` now carries `styleCSS`, and `renderWorldCupHTML(data, theme)` emits `:root{theme.rootCSS} theme.styleCSS` with no hardcoded CSS. The two stylesheets live in `worldcup-styles.ts` as independent constants — `COLOR_STYLE` (the pristine pre-session E1002 CSS, restored byte-for-byte from commit ed9f595) and `MONO_STYLE_BASE` (the crisp B&W layout); the B&W page composes the latter with its inlined Inter font. Changing one display's CSS now cannot affect the other. **Structure and logic stay shared** (the section builders + `qualifiedFlags`/`computePhase`/`pickRotatingGroup` etc.) so the displays can't diverge on correctness — e.g. the fixture-aware ✓ fix (#47) applies to both. Net: the color page is exactly as it was pre-session (flags included), the B&W page is the crisp image.

### Regression + fix (v3.15.2): a stray `}` from the stylesheet extraction

The v3.15.1 split was generated by extracting each `<style>` block from git and stripping the `:root { ${theme.rootCSS} }` line — but the regex `\{[^}]*\}` stopped at the `}` *inside* `${theme.rootCSS}`, leaving a dangling `}` at the top of both `COLOR_STYLE` and `MONO_STYLE_BASE`. That stray brace broke the leading `* { box-sizing:border-box; margin:0; padding:0 }` reset on the device renderer, so `body{width:800px;padding:14px 22px}` overflowed to the right (content-box) and default element margins bloated the height — the B&W image showed a right-cut header, a clipped 4th table row, and a big mid-page gap. Fixed by regenerating `worldcup-styles.ts` with a precise *literal* strip (color from `ed9f595`, B&W from `53f6404`/v3.15.0); `MONO_STYLE_BASE` verified byte-identical to the working v3.15.0 CSS, and a 6-row Inter render confirmed it fits 800×480 with no clipping. Lesson: never regex-strip a CSS rule whose body contains a `${...}` interpolation (the nested `}` breaks `[^}]*`) — strip the literal line, and assert the result starts with the reset, not a `}`.

### Final state of the World Cup pages (v3.15.2)

- **`/worldcup` (E1001 B&W):** default response is a **server-pre-dithered 1-bit PNG** — Cloudflare Browser Rendering (`[browser]` binding + `@cloudflare/puppeteer` + `nodejs_compat`) screenshots the Inter-styled HTML source (`?variant=src`) at 2×, supersamples to 800×480, thresholds to pure black/white (`worldcup-browser-image.ts`). Cached `wc:image:v10` with stale-while-revalidate (14-min soft TTL) + 6h cron warm (`warmWorldCupImage`); cold cache → Inter HTML fallback so the panel never blanks. Inter is inlined (`worldcup-fonts.ts`).
- **`/color/worldcup` (E1002 color):** unchanged HTML render with Spectra-6 + flags (pristine pre-session).
- **Decoupled CSS:** `WcTheme.styleCSS` carries the full per-display stylesheet (`worldcup-styles.ts`: `COLOR_STYLE`, `MONO_STYLE_BASE`); `renderWorldCupHTML(data, theme)` no longer hardcodes CSS. Structure + logic stay shared.
- Removed: the 8×8-bitmap `worldcup-image.ts` and the Atkinson font (rejected A/B options).

---

## 49. World Cup Phase Must Track the *Current* Round, Not the Furthest *Existing* One (v3.15.3, 2026-06-28)

### Incident: on the first day of the Round of 32, both displays showed an all-TBD Round-of-16 bracket

The group stage had just ended and the first knockout match (Canada v S. Africa, match 73) had been played, yet `/worldcup` and `/color/worldcup` rendered the R16 → Final bracket tree with **every tie reading "TBD"** — instead of the Round-of-32 split layout with the real fixtures and the played result.

### Root cause: `computePhase` keyed on the furthest knockout round that *had a match*

football-data.org (and openfootball) publish the **full 104-match fixture list up front** — R16/QF/SF/FINAL all exist as `SCHEDULED` placeholders with TBD teams from day one. The old `computePhase` did:

```
furthest = max KO_ORDER index over all matches
return furthest <= 0 ? "r32" : "knockout"
```

So the instant the last group match finished, `furthest` was FINAL (the placeholder fixture exists) → phase `"knockout"` → `bracketLayout` rendered the empty R16 tree. The actual first knockout round is the **Round of 32**, which is shown by the `"r32"` split layout (`buildBracket` deliberately excludes R32 — a 32-team tree isn't legible at 800×480).

### Fix: current round = earliest knockout round with an unfinished match

```
for stage in [R32, R16, QF, SF, FINAL]:
  if any match in stage is not FINISHED: current = stage; break
return current == R32 ? "r32" : "knockout"   // none unfinished / none at all → "r32"
```

This is the round actually being played: while any R32 tie is still SCHEDULED/LIVE the phase is `r32`; only once all R32 ties are FINISHED does R16 become the earliest unfinished round and the bracket appears. Mere *existence* of a later-round placeholder no longer advances the phase. (`FINAL` finished is still caught first → `champion`.)

### Why this also fixes the "everything TBD" symptom

The TBD wall was a *consequence* of showing the wrong layout: the R16+ fixtures genuinely have no teams yet. Rendering the `r32` split instead surfaces the real R32 fixtures (teams known once groups finished) plus today's matches and the latest results — including the played Canada v S. Africa score.

### Cache bumps (mandatory — the computed phase is cached)

`finalize()` bakes `phase` into the cached `wc:data` blob, and the B&W `/worldcup` caches the *rendered* PNG. Both were bumped so the fix is immediate, not delayed by SWR: `wc:data:v2 → v3` (`WORLDCUP_CACHE_VERSION`) and `wc:image:v3 → v4` (`IMG_KEY` in `pages/worldcup.ts`).

### Tests

Two `computePhase` tests in `tests/worldcup.test.js`: the full-fixture-list scenario (all KO rounds scheduled, R32 active → `r32` — the regression), and the progression (R32 all FINISHED, R16 active → `knockout`).

### Follow-on: the R32 phase needed its own full-screen layout (v3.15.4)

Once the phase fix correctly selected `r32`, the page was still ugly because `r32` reused the group-stage `splitLayout` (TODAY + LATEST RESULTS split on top, R32 list below). With the *real* 16-match round that layout broke three ways, all confirmed by 800×480 screenshots of the deployed page:

1. **Redundant** — the one played tie (S. Africa v Canada) showed three times: in TODAY, in LATEST RESULTS, and again in the R32 list.
2. **Empty band** — the split section is `flex:1` but held one match each, leaving a large blank gap before the R32 list.
3. **Overflow/clip (color)** — the R32 list got only ~half the height; 16 rows with flags overflowed 480px, clipping the bottom row, and the narrow column clipped "Cape Verde" at the right edge.

The split layout had only ever been exercised with a 2-match R32 test fixture, which hid all of this.

**Fix (v3.15.4):** a dedicated `r32Layout` — initially the full 16-match round as a 2-column list/grid filling the screen, sorted by kickoff, no today/results split (redundant — the list already carried all of it).

**Redesigned as a bracket (v3.15.5):** the user wanted the classic knockout **bracket**, not a list (and flagged that a flat list with only times implied all 16 ties were on one day — they actually span Jun 28–Jul 3 CT). `r32Layout` now renders a 2-sided bracket: 8 R32 ties on each outer edge (`.wc-kr32`), converging through empty R16/QF/SF columns to a center Final box (`.wc-kcenter`). Each filled tie (`r32TieBox`): two full-width team lines (flags on color via the theme hook, names-only on mono — flags illegible in pure B/W), winner bold + per-team score on finished ties, and a compact "Jun 29 · 12:00 PM" line otherwise. Header subtitle shows the round's date span + "times CT" (kills the "all same day?" confusion). Ties split by match id (the source numbers them in bracket order). CSS in BOTH stylesheets (`.wc-k*`); `?test-phase=r32` fixture expanded to a realistic full bracket with real dates. Verified at 800×480 on both displays (local dev + prod). Bumped `wc:image` v4→…→v7.

**Fully data-driven, fills as it goes (v3.15.6):** the bracket renders EVERY round (R32→Final) from the live match list, not hardcoded placeholders. football-data publishes the R16/QF/SF/Final matches up front with empty teams + real dates; `bracketBox` shows just the round date (e.g. "Jul 4") as a roomy placeholder until a team is known, then renders the teams. The page re-reads the source every ~12 min (SWR) + 6h cron.

**Self-advancing winners + compact inner rounds (v3.15.7):** the source leaves a later-round match's teams empty until well after the feeders finish, so a just-won team wouldn't appear in its next box. We now **compute advancement ourselves**: `advanceRound(prev, source)` pairs the previous round in bracket order (`prev[2i]`/`prev[2i+1]` feed slot i) and seeds the winners, preferring the real source match once it carries teams + a score (so actual results/penalty outcomes win over our recompute). This is sound because the source numbers matches in bracket order — the id-sorted R32 column matches the published bracket exactly (verified against the reference graphic). `winnerTeam` decides by fullTime score (a level fullTime → no winner shown; a known penalty-only edge case). Inner rounds are **compact**: their boxes are narrow, so they show the **3-letter code on mono** and the **flag only on color** (full names / even codes+flags overflow); R32 keeps full names. So Canada appears in its R16 box (flag on color, "CAN" on mono) the moment it wins, opponent "TBD" until decided. Unit-tested (`winnerTeam`, `advanceRound`). Also fixed B&W faux-bold: the bracket had used Inter weights 600/800 that aren't inlined (only 500/700) → snapped to 500/700. **v3.15.8:** the advancing flag was too small on color → inner-round boxes (everything but the wide R32 columns) now use a big centered 24px flag and taller boxes, so an advanced team reads at a glance; the undecided side of a partly-decided tie is omitted (one prominent flag instead of a blank line).

**Used for the WHOLE knockout phase, not just R32 (v3.15.9):** previously once all R32 ties finished the phase became `"knockout"`, which fell back to an old, lopsided R16-only layout — the full bracket vanished. Now both the `r32` and `knockout` phases render this one self-advancing bracket (`knockoutBracket`; the old `bracketLayout`/`bracketColumn`/`buildBracket` were deleted). The header names the **current** round (earliest unfinished) + that round's dates, so it reads "Round of 16 · Jul 4–5" etc. as the tournament progresses. Two fixes found by testing the later phases at 800×480: compact (inner) boxes put the score on the date-line (`0-2`) instead of inline per team — a code + inline score overflowed the narrow box and truncated "CAN"→"C…"; and the R32 columns were narrowed (color 196→158px, mono 188→152px) so the inner rounds aren't squeezed (names still fit). `?test-phase=r32` now seeds several finished ties (R16 boxes show two advancing teams) and `?test-phase=knockout` is a full bracket (all R32 done, one R16 played, QF advancing) so both progressive states are verifiable.

### Design decision: no connector lines

The bracket converges via box placement and column alignment; it deliberately does **not** draw the elbow connector *lines* between rounds — the user reviewed it and decided the lines aren't needed (drawing them on the dense mono panel risks noise for little gain). Not a TODO. (The earlier "R16 clips on mono" follow-up is also obsolete — that was the old `bracketLayout`, now deleted; the unified `knockoutBracket` is verified clipping-free on both displays at 800×480.)

---

## 50. World Cup Penalty Shootouts Show "Match (Pens)" (v3.15.10, 2026-06-30)

The first knockout results came in and penalty-decided ties showed only the shootout number, hiding the actual match result (a 0-0 won 4-2 on penalties read as a bare "4-2").

**Root cause — football-data folds the shootout into `fullTime`.** Per [football-data.org's "Dealing with scores"](https://docs.football-data.org/general/v4/overtime.html), for a `PENALTY_SHOOTOUT` match `fullTime = regularTime + extraTime + penalties` (their example: 1-1 a.e.t., 6-5 pens → `fullTime 7-6`), with the shootout also exposed separately as a `penalties` object. We were reading only `fullTime` into `homeScore`/`awayScore` and rendering it directly, so a 0-0 (4-2 pens) tie surfaced its `fullTime` of 4-2 — indistinguishable from a 4-2 regulation win.

**Fix.** Parse the separate `penalties` object into new optional `WcMatch.penaltyHome`/`penaltyAway` fields (football-data adapter only — the openfootball fallback parses group stage only, never penalties). A new `scoreText(m)` helper renders the result the way sports sources do: **match result first, shootout in parens** — `"1-1 (4-2)"`. The match result is recovered as `fullTime − penalties` (= regulation + extra time), so it stays correct even when goals were scored in extra time; non-shootout matches are unchanged (`"2-1"`). Used by the bracket boxes, the champion final line, and `matchCell`.

- **`homeScore`/`awayScore` stay as `fullTime`** (penalty-inclusive) so `winnerTeam`/`advanceRound` keep advancing the shootout winner unchanged (the penalty winner always has the higher `fullTime`; a finished KO tie is never level).
- **Bracket rendering — per team, vertically, at every round (v3.15.12):** the shootout is shown per team in the regular vertical score layout — each side shows its goals with the shootout total in parens (`Germany 1 (4)` / `Paraguay 1 (2)`), winner bold, "Penalties" on the when-line. This now applies to **all knockout rounds**, not just R32 (penalties can happen through the semis), so the narrow inner-round boxes (R16/QF/SF) also carry a per-team score — tight `1(4)` form, a smaller score font, and the R32 columns narrowed (color 158→146px, mono 152→128px) to give the inner boxes the width (the user OK'd shrinking R32). The score only right-aligns when present (`.wc-kteam-scored .wc-kname{flex:1}`), so an undecided advancing flag/code still centers. The center **Final** box is only 50px — too small for a per-team score — but a finished final flips the page to the champion card, which shows the matchup with its own pens-aware `scoreText` (`"1-1 (4-2)"`), so the final is covered there. (Evolution: v3.15.10 put a combined `"1-1 (4-2)"` on the when-line and suppressed per-team scores; v3.15.11 made R32 per-team but left inner rounds on the when-line; v3.15.12 unified all rounds.)
- Verified at 800×480 on both displays and both phases via the `?test-phase=r32` (wide R32 shootout) and `?test-phase=knockout` (compact inner-round shootout) fixtures, which seed penalty ties.
- Cache bumps: `wc:data:v3→v4` (new field on the blob), `wc:image:v10→v13` (mono pre-dithered image re-renders).

---

## 51. World Cup Knockout Bracket: Render Source Seeds Directly, Don't Compute Advancement (v3.15.13, 2026-06-30)

Once R32 results came in, a team appeared in **two different R16 boxes** (Brazil showed on both sides). This was a real logic bug in the v3.15.7 "self-advancing" bracket (DECISIONS #49).

**Root cause (confirmed against the live feed via a temporary `?debug=ko` dump).** `advanceRound` computed each later round from the previous round's winners, pairing `prev[2i]/prev[2i+1] → slot i`, and used the source-seeded match *only when it already had teams*. Two false assumptions broke this:

1. **football-data's bracket is not a `2i` pairing.** Real data: Brazil's R32 tie (BRA-JPN) sorts to R32 idx8, but football-data seeds Brazil's R16 match at R16 **idx2** — the id orderings of consecutive rounds don't line up, and the actual WC bracket tree isn't recoverable from match ids alone.
2. **football-data seeds later rounds promptly.** It fills each R16 match's home/away with the advancing team the moment the feeder R32 finishes (e.g. `R16 537377 = "BRA vs TBD"`), so computing advancement was never needed.

Together these duplicated a team: the source seeded Brazil at idx2, while `advanceRound` independently computed Brazil into idx4 (from the R32 winner, because that source slot was still empty) → Brazil in two R16 boxes.

**Fix.** Render every knockout round **directly from the source matches** (id order) — deleted `advanceRound`, `winnerTeam`, and `EMPTY_TEAM`. football-data is the single source of truth for which team is in which slot; an unseeded slot shows its date placeholder until the source fills it. This is simpler and correct. Each team now appears once per round (still once per round across rounds it's reached — normal bracket progression).

**Caveat (accepted):** because the round id-orderings don't align, a team can render on visually opposite sides between rounds (e.g. R32 box on the right, R16 box on the left). Without connector lines this reads as schematic grouping, not a defect; reconstructing a perfectly side-consistent tree would require hardcoding the FIFA bracket structure, which the feed doesn't expose pre-results. Deferred.

**Test gap that let it ship:** the old `?test-phase` fixtures seeded R16 in a way that *happened* to align with the `2i` computation, so the duplication never showed locally. The fixtures now mirror the real feed (Brazil seeded at a non-aligned slot), and a regression test asserts an advancing team's code renders exactly once. **Lesson:** test fixtures must mirror the source's real cardinality *and ordering*, not an idealized bracket.

- Cache bump: `wc:image:v13→v14` (bracket renders differently). `wc:data` unchanged.

---

## 52. World Cup Knockout Bracket: Position by a Hardcoded Tree, Not Match-ID Order (v3.15.14, 2026-06-30)

#51 fixed the *duplication* but introduced a worse problem: with real R32 results, teams rendered on the **wrong side** (Brazil's R32 box on the right, but its R16 box on the left) and the dates looked scrambled. The user (rightly) flagged it.

**Root cause.** The converging 2-sided bracket needs the bracket *tree* — which R32 feeds which R16, and which side each match is on. football-data exposes matches and seeds advancing teams, but gives **no feeder links**, and its match-id order does **not** encode the tree: its R32 order happens to match the bracket, but its R16/QF order does not (e.g. Brazil's R16 match sorts among the first ids — the left half — though Brazil is a right-bracket team). Splitting each round by id therefore put teams on the wrong side. Neither id-order (#51) nor a naive `2i` computation (#49) reconstructs the real, irregular FIFA bracket.

**Fix (`src/worldcup-bracket.ts`).** Hardcode the official 2026 bracket: `BRACKET_R32` is the R32 order top-to-bottom (left 8, then right 8), taken from the official bracket and verified against the live feed (it correctly pairs Canada vs Morocco, etc. — note two web-text summaries gave *wrong* R16 feeders; the authoritative bracket graphic the user supplied was right). `orderKnockout(knockout)` then:
- places each **R32** match at its hardcoded position by matching team codes (order-independent);
- places each later-round match into its true slot by matching the **seeded team(s)** to the slot's feeder winners (`slot i` ← positions `2i`,`2i+1` within the bracket order); unmatched (all-TBD) slots take the leftover source matches so every box still shows a real date.

The result feeds the existing converging layout directly (left half, then right half), so a team now stays on its correct side across rounds with its real opponent and date. Deleted the data-shape that relied on id order. Each team still appears once per round (no duplication — every match is placed exactly once).

**Why hardcoding is acceptable:** the R32 field is fixed once the groups finish, so the 16 matchups are stable for the rest of the tournament; it's a seasonal feature. Matching by teams (not ids) is robust to any feed reordering.

**Lesson:** when a layout needs structure the feed doesn't provide, get the structure from an authoritative source (here the official bracket image) and pin it — don't infer a tree from match ordering. And verify external summaries against ground truth (the live feed contradicted two of them). Unit-tested via `orderKnockout` (Brazil lands in the right half, exactly once); fixtures rebuilt with the real 2026 teams in bracket order, seeding R16 in a non-bracket id order to exercise the reordering. Cache `wc:image:v14→v15`; `wc:data` unchanged. (Supersedes #51's id-order rendering and #49's computed advancement.)

---

## 53. World Cup Knockout: Date Unplayed Slots from the Official Bracket (v3.15.15, 2026-06-30)

After #52 put teams on the correct side, the **dates** of the *unplayed* R16 slots could still be wrong: `orderKnockout` filled the not-yet-seeded slots with leftover feed matches in id order, which doesn't match the bracket position. On the live data this swapped two R16 dates — the Portugal/Croatia–Spain/Austria slot showed **Jul 5** (should be **Jul 6**) and the Mexico/Ecuador–England/Congo slot showed **Jul 6** (should be **Jul 5**).

**Why id order fails:** the feed gives every knockout match a correct date but no bracket position; its id order doesn't track the bracket, so an unseeded slot grabbed a match with the wrong date.

**Fix.** Hardcode each bracket slot's official **America/Chicago date** (`R16_DATES`/`QF_DATES`/`SF_DATES`/`FINAL_DATES` in `worldcup-bracket.ts`, read straight off the official FIFA bracket on fifa.com). `orderRound` now places matches in three passes: (1) seeded matches by feeder-winner teams (real result), (2) unplayed matches by `dateChicago` matching the slot's official date, (3) anything left in order. Two slots can share a date — fine, they show the same date. Result: every slot shows the correct date even before its teams are known.

The dates are in **Chicago time** (the device's timezone), which is why a late game can read a day earlier than a UTC/venue listing (a Jul 6 00:00 UTC kickoff is Jul 5 evening in Chicago) — that's correct for this display, and the feed's `dateChicago` agrees with the FIFA bracket times (which render in the viewer's local tz). Verified the official bracket structure also matches `BRACKET_R32` exactly. Unit test asserts the eight R16 slots land on `Jul 4,4,6,6,5,5,7,7`. Cache `wc:image:v15→v16`; `wc:data` unchanged.

---

## 54. World Cup Results Auto-Refresh on a 15-min Cron (v3.15.19, 2026-06-30)

### Symptom: today's finished matches weren't showing on the bracket

The user reported the France R32 result (and then "none of today's games") not updating on the device, and asked that results + the bracket update **automatically without being reminded**.

### Root cause: refresh was request-triggered SWR + a 6-hour cron — no frequent proactive refresh

Investigation (KV inspection + rendering both displays with the live feed) showed the **data and render were correct** — with fresh data the bracket shows France 3-0 and every other result; it was purely a **staleness/cadence** problem:

- World Cup freshness relied on **stale-while-revalidate** across two stacked caches — `wc:data` (12-min soft TTL) → `wc:image` (14-min soft TTL) — each of which *serves the previous value and revalidates in the background*. So a device poll returns the **old** render and only kicks off the refresh; the new result appears a poll (or two, because the layers stack) later. The user's own page-load was often what triggered the refresh.
- The only **proactive** refresh was the every-6h cron (`5 0,6,12,18`). Between crons, if requests were sparse (or hit the `public, max-age=300/900` edge/client cache), the data could sit frozen for hours — hence "none of today's games updated."

Nothing was broken; there was simply no frequent proactive refresh, so it *felt* like it needed manual nudging.

### Fix: a dedicated every-15-min World Cup cron that re-renders only on a real change

- Added `"*/15 * * * *"` to `wrangler.toml` crons. `handleScheduled` routes it to `refreshWorldCup(env)` **before** the 6h/daily blocks and returns (it does WC only, not the expensive weather/headlines/image-everything work). WC was **removed** from the 6h block (the 15-min cron supersedes it).
- `refreshWorldCup`: pull fresh data (`getWorldCupData(env)` with no `ctx` → synchronous KV update), compute `worldCupSignature(data)` (a stable string over phase + every match's status/score/shootout/teams + each group row), and re-render the bracket image **only if the signature changed or the image cache is gone**. This keeps Browser-Rendering cost proportional to actual results (a few renders per match day) instead of ~96/day.
- Guarded by `dateStr > "2026-07-19"` → the 15-min refresh no-ops once the tournament is over (no perpetual football-data fetches / renders off-season).
- `worldCupSignature` is exported from `worldcup-ui.ts` and unit-tested (stable when unchanged, changes when a score comes in). `IMG_KEY` is exported from `pages/worldcup.ts` so the cron can check image presence. New KV key `wc:image:sig` stores the last-rendered signature.

**Result:** both caches stay current on their own, so the device's ~15-min poll always shows recent results — no reminders, no redeploys. Verified both displays show today's results (incl. France 3-0 and the penalty shootouts) live on prod. 48 tests.

---

## 55. World Cup Knockout: Advance Winners Before the Opponent Is Decided (v3.15.20, 2026-07-01)

### Symptom: Mexico won its R32 tie but didn't appear in the Round of 16

Mexico beat Ecuador 2-0, the result showed on the bracket, but Mexico did **not** advance into its R16 box — the slot stayed a bare date. (Same would happen to every winner whose next-round opponent isn't decided yet.)

### Root cause: the bracket only showed R16 teams the FEED had seeded

Since #51 the bracket renders **source matches directly** and #52 positions them by the hardcoded tree. But football-data **only seeds a knockout match once BOTH sides are known**. Mexico's R16 opponent is the ENG/COD winner (played a day later), so the feed left that R16 match with empty teams — and `orderRound` fell through to a date placeholder. So a team that had clearly advanced was invisible until its opponent also won. (This is the gap left by #51 deleting the computed advancement of #49 — but we now have the hardcoded tree, which #49 lacked.)

Verified with a live-feed dump: `MEX-ECU 2-0 FINISHED` present; the R16 match for that slot (`id 537378`) had `home="" away=""`.

### Considered: pull results from FIFA.com instead

The user suggested sourcing from the official FIFA site (which shows advancement immediately). Rejected after probing: FIFA's standings page is a JS shell with no clean public data API (the old `api.fifa.com/api/v3` paths 404), so a live integration would mean **browser-scraping the SPA every refresh** — heavy and fragile. And it's unnecessary: football-data already has every result fresh (~2-8 min); the defect was purely our advancement rendering. (Decision made with the user.)

### Fix: compute partial advancement from the feeder winners, over the hardcoded tree

`orderRound` (worldcup-bracket.ts) now, for each slot i fed by `feeders[2i]`/`feeders[2i+1]`:
- prefers a feed match seeded with all known winners (real teams + score) when present;
- otherwise, if a feeder is decided, **overlays the advancing team(s)** onto the feed's dated-but-unseeded match for that slot (keeping its real id/date/kickoff), with the undecided side as TBD — synthesizing a match only if the feed has none;
- otherwise shows the feed's unplayed match (date placeholder).

So a winner appears in its next-round box (e.g. `MEX` / `TBD` / `Jul 5`) the moment it wins, and when the opponent is later decided the feed's real seeded match takes over the same slot. No #51 duplicate: positioning is by the hardcoded tree (one match per slot, source ids tracked), and an advanced-but-unplayed slot is `SCHEDULED` so it does not itself advance further. `winnerCode` → `winnerTeam` (returns the team, not just the code). Unit-tested (#55: Mexico advances into slot 5 vs TBD, exactly once, keeps the Jul 5 date) alongside the existing #52 no-dup test.

Rendering changed but the underlying data didn't, so the `worldCupSignature` auto-refresh (#54) wouldn't re-render on its own → bumped `wc:image:v19→v20` to invalidate the stale image; the cron's cold-image check then re-renders. Verified both displays on prod show Mexico in R16. 49 tests.

---

## 56. Screen-Cleaner Endpoint for E-Ink Ghosting (`/clean`, v3.15.21, 2026-07-29)

### Problem: a panel left on one static image for weeks retains a ghost

The E1002 was left powered for ~2 weeks with no network while the user was away. With no fresh fetches it froze on its last frame; holding charged pigment particles in one position that long causes **image retention** — a faint ghost of the old image. (Not true burn-in, which is very rare on e-ink and usually recoverable.) The fix is to drive the panel through several **full-screen full-refresh cycles** so every pixel swings its full range and every pigment is exercised.

### Decision: a tiny `/clean` endpoint that returns solid full-screen fills

`src/clean.ts` + a `/clean` route return an 800x480 solid-color indexed PNG (Spectra-6 palette, reusing `encodePNGIndexed`). The user points the device's SenseCraft "Web Function" at `/clean` with a short refresh interval; each fetch shows the next color.

### Why time-based rotation with a PRIME-length sequence

The device screenshots **one fixed URL** on an interval, so a single page can't animate — the endpoint must return a different color on each fetch. The only thing that varies between identical requests is the clock, so we rotate by `floor(epochSeconds / secondsPerFrame) % N`.

The device's refresh interval is unknown, which creates an **aliasing** trap: if the number of frames `N` divided the interval evenly, the device would land on the *same* color every fetch and never cycle. Common device intervals are even (30s/60s/…), so `N=6` (the raw palette) would collapse on any even interval. Using a **prime** `N=7` sequence means a full collapse only happens when the fetch interval is an exact multiple of 7s; for every other interval, successive fetches walk through all frames. The sequence `[white, black, red, yellow, green, blue, black]` covers all 6 pigments, with black twice for extra full-swing flushes (the most effective at clearing retention).

Overrides: `?c=black|white|red|yellow|green|blue` (or index `0`-`5`) holds one color for manual/deliberate cycling and browser testing; `?s=N` sets seconds-per-frame (default 1, clamped `>=1` so a bad/zero value can't divide by zero). Response is `Cache-Control: no-store` so neither the CDN nor SenseCraft pins one color.

Works on both displays: on the E1002 the fills are true pigment colors; on the E1001 mono panel they render as solid grays — still valid full-screen flushes. No AI, no KV, no auth — it's a harmless static render, protected only by the global rate limit. `pickCleanColorIndex`/`parseCleanColor` are pure and unit-tested (52 tests).

## 57. Neuron Budget Blowout: the Devices Were Generating the Images (v3.15.22, 2026-08-20)

> Full incident report — raw usage data, hour-by-hour timeline, verification log and a
> diagnosis runbook: [INCIDENT-2026-08-20-neuron-budget-blowout.md](INCIDENT-2026-08-20-neuron-budget-blowout.md)

> **Partly superseded by #58.** The mechanism of decisions 4 and 5 below — walking back through
> previous days by *rebuilding* each cache key — was replaced with a prefix-based lookup in
> v3.15.23, because rebuilding embeds the current cache-key version and so broke on every bump.
> The reasoning recorded here still stands; only the implementation changed.

> **Root cause corrected by #59.** The diagnosis below — a DST cron hole letting the devices
> generate on the request path — was not what blanked the panels. `IMAGES.input()` had stopped
> accepting byte input, so *no* image could be cached by anything, and every poll regenerated.
> The DST hole was real and the fixes below still stand, but they were not the cure.

### Symptom

Both AI pages on the E1002 died on the same day: `/skyline` rendered a broken `<img>` and
`/color/moment` showed "Color moment temporarily unavailable". `/fact.png` and `/fact1.png`
on the mono E1001 were 503-ing too.

`/health-detailed` showed `ai_budget.blocked: true`, and the KV marker held Cloudflare's
canonical text: `4006: you have used up your daily free allocation of 10,000 neurons`. The
GraphQL analytics API confirmed it was real, not the false-4006 bug that was widely reported
in the Cloudflare community around this time:

| Date | FLUX.2 calls | Neurons |
|------|--------------|---------|
| 2026-08-11 … 08-19 | 4–5 / day | **5,500 / day** |
| 2026-08-20 | **12** | **12,409** |

Nine stable days, then 3× the calls. Per-call cost was unchanged (~1,364), so the Aug-18
Workers AI pricing change was **not** the cause — the call *count* was.

### Root cause: a 65-minute hole where the cron hadn't run but the date had rolled

The daily warm cron was a single `"5 6 * * *"` (06:05 UTC). The comment claimed this was
"after midnight Chicago in both CST/CDT" — true only in CST. **In CDT the Chicago date rolls
over at 05:00 UTC, so the cron ran 65 minutes late.**

In that window every daily cache key is cold, and two devices polling every 15 minutes hit
them first. The devices — not the cron — generated the day's images, on the request path.
`withGenerationLock` is explicitly best-effort (KV has no atomic put-if-absent, and its reads
are eventually consistent), so concurrent polls duplicated the work. The hourly usage data
shows it plainly: the calls land in the 05:00 UTC bucket, *before* the cron.

This had been happening every summer day — usually costing 1–2 extra generations, which fit
under the cap. On 2026-08-20 the race went badly enough to double it and blow the budget.

### Why it then stayed broken

`markAiBudgetExhausted` blocked AI for a **fixed 6 hours**, but Cloudflare resets the free
allocation at **00:00 UTC**. The block lifted at 12:05 while the quota was still spent, the
devices immediately retried, burned **2,773 more neurons** on generations that were never
going to be granted, failed, and re-armed the block. A self-perpetuating cycle.

### Decisions

1. **The daily warm fires twice, at 05:05 and 06:05 UTC** — one per Chicago UTC offset.
   Whichever fires first after the date rolls generates; the other finds a warm cache and
   no-ops. The cache is warm before the devices ever ask.

   Shipped as a **single `"5 5,6 * * *"` expression with two fire times**, not two entries:
   Workers Free allows only **5 cron triggers per account**, and the first deploy attempt was
   rejected with `code: 10072` for exceeding it. Worth knowing that this failure mode uploads
   the Worker but leaves the *schedules* untouched — production ran the new code on the old
   schedule until the fix landed. `handleScheduled` matches a `DAILY_CRONS` set containing both
   the combined and individual forms, so splitting the schedule later can't silently turn the
   daily warm into a no-op.
2. **The daily warm is idempotent.** Pipelines A and B regenerated unconditionally (color
   moment and skyline already checked). They now skip when the key exists — otherwise the
   second trigger would have doubled the bill it was added to prevent.
3. **The budget block expires at the next 00:00 UTC**, via `nextUtcMidnight()`, instead of a
   fixed 6h. A block that lifts before the real quota resets only burns neurons.
4. **AI routes serve a stale image instead of 503.** `/fact.png`, `/fact1.png` and
   `/color/moment` walk back up to 7 days for the most recent cached image
   (`findRecentDailyPNG` / `findRecentColorMoment`). The panel screenshots whatever it gets,
   so a day-old illustration beats an error page. Served `no-store` so the stale copy never
   outlives the outage downstream.
5. **Skyline daily TTL 86400 → 604800.** This was the reason `/skyline` had *nothing* to fall
   back to: written at ~05:00 UTC with a 24h TTL, the entry expired at the exact moment the
   next day's key went cold — zero overlap, so `findStaleSkylineCache` always came up empty
   and KV held no skyline keys at all. 7 days matches every other daily cache and DECISIONS
   #24 (`expirationTtl` >> soft TTL). Its lookback now walks 7 days off the *Chicago* dateStr
   (it previously derived "yesterday" from the server clock, which is UTC and drifts a day out
   of step for ~5 hours after Chicago midnight), and only probes daily keys for past days —
   rotate entries expire in 15 minutes, so probing them cost 42 pointless KV reads on the exact
   path that runs during an outage.

### Rejected

- **Switching FLUX.2 → SDXL.** SDXL has billed 0 neurons every day while FLUX.2 is 100% of the
  bill, so this is tempting. Deferred: it changes image output, belongs in its own commit, and
  the observed 0 needs verifying before it's leaned on. Baseline usage fits the cap once
  duplicate generation is gone.
- **Clearing the block manually to "fix" the display.** The block was reporting the truth. The
  quota really was spent; clearing it would only have burned the next day's allocation early.

### Lesson

A cron whose schedule is expressed in UTC but whose *cache keys* are expressed in a
DST-observing local timezone is only correct for half the year. Either derive the trigger from
the same timezone as the keys, or cover both offsets and make the work idempotent.

## 58. Stale Fallbacks Must Outlive a Cache-Key Version Bump (v3.15.23, 2026-08-20)

Follow-up hardening on the two gaps left open by #57.

### Problem 1: the fallback disabled itself on every version bump

The #57 fallbacks walked back through previous days by *rebuilding* each key —
`fact4CacheKey(prevDate)`, `colorMomentCacheKey(prevDate, style)`. Those builders embed the
**current** cache-key version, so the moment anyone bumped `FACT4_CACHE_VERSION` from `v4` to
`v5` the lookback started searching for `fact4:v5:2026-08-19`, which had never existed. Every
fallback missed and the route 503'd again.

That is not a hypothetical: CLAUDE.md *requires* bumping the cache-key version after any
pipeline change — and a freshly changed pipeline is exactly what most often fails. The safety
net switched itself off at the moment of maximum risk.

**Decision: resolve fallbacks by KV prefix, not by rebuilding the key.** `src/stale-cache.ts`
lists `fact4:` / `fact1:` / `color-moment:` / `skyline:` and picks the newest entry whose
embedded date is in range, preferring the higher version when a date exists under two. It needs
no hand-maintained list of old version strings, self-heals across bumps, and costs one KV list
instead of one get per candidate day. It also replaced the hand-rolled "try `skyline:v2` keys as
a last resort" block, which was the same idea done manually for exactly one past version.

The pure picker (`pickMostRecentDated`) is unit-tested, including the version-bump case.
Verified end-to-end by bumping `FACT4_CACHE_VERSION` to `v5` against real KV holding only `v4`
keys: `/fact.png` still served `fact4:v4:2026-08-19` instead of 503-ing.

### Problem 2: the HTML wrappers still emitted images known to be dead

`/fact`, `/skyline` and `/skyline-bw` are thin pages whose whole body is an `<img>`. If the
image route fails, the panel shows a broken-image glyph — which is precisely what the E1002
displayed on 2026-08-20 and what the user reported as "an HTML error".

**Decision: never emit an `<img>` that is already known to fail.** `imageUnavailable()` reports
true only when AI generation is blocked **and** nothing cached remains; in that case the wrapper
serves `unavailableHTML()` — a plain 800x480 page, pure `#000` on `#fff`, no JS, no emoji.

The condition is deliberately conservative. A cold cache on a healthy day is *not* a failure —
the route will simply generate the image — so the check costs one KV read (the budget marker)
and only lists keys when generation is actually blocked.

The page carries a **Chicago wall-clock stamp**. A static error screen is indistinguishable from
a panel frozen on an old frame, and a frozen frame is what caused the image retention in #56;
the stamp proves the display is still refreshing.

As a last line of defence for the race where an image dies *between* the check and the fetch,
the `<img>` tags now carry styled `alt` text (`color`, `font`, `text-align`), so a broken image
degrades to a legible sentence rather than a bare icon.

### Note

Both problems applied equally to the colour and mono displays. The two panels share one
account-wide neuron pool, so neither is ever independently safe: whichever display exhausts the
quota blanks the other.

## 59. The Real Cause of the August Blowout: `IMAGES.input()` Needs a Stream (v3.15.24, 2026-08-21)

### Symptom: a second blowout the morning after #57/#58 shipped

On 2026-08-21 the E1002 was still showing the `/skyline` text fallback and both moment pages were
still serving **August 19** images. `/health-detailed` reported `ai_budget.blocked: true` again,
armed at 05:05:49 UTC by `cron Pipeline A` with Cloudflare's genuine 4006 text.

The neuron data said something was badly wrong with the #57 story:

| Date (UTC) | Neurons | Daily images cached |
|---|---|---|
| 2026-08-19 | 5,559 | ✅ all five |
| 2026-08-20 | **12,465** | **none** |
| 2026-08-21 | 4,136 by 06:05 | **none** |

KV confirmed it: the newest `fact4:` / `fact1:` / `color-moment:` keys were all `2026-08-19`, and
`skyline:` held **zero keys**. Two days had burned ~16,600 neurons and produced *nothing*.
`workersInvocationsAdaptive` showed no `scriptThrew` and no `exceededCpu` — every exception was
being caught and logged by the per-pipeline `try/catch`.

### Root cause: the Images binding stopped accepting byte input

Every pipeline decodes the AI model's JPEG through `env.IMAGES`. On the real edge that call throws:

```
TypeError: Cannot read properties of undefined (reading 'font')
    at serializeTextSource (cloudflare-internal:images-api:14:30)
```

Reproduced with no AI, no KV and no project code — `env.IMAGES.input(bytes).output({format})` alone
is enough. The input type is the entire bug:

| `.input(...)` argument | Result |
|---|---|
| `Uint8Array` | ❌ `undefined (reading 'font')` |
| `ArrayBuffer` | ❌ same |
| `Blob` | ❌ same |
| `Blob.stream()` | ✅ |
| `Response.body` (ReadableStream) | ✅ |
| stream + `.transform()` + output | ✅ |

`env.IMAGES.info(bytes)` still works and returns correct dimensions, so Images is provisioned and
healthy — only `.output()` is affected. It is independent of `compatibility_date` (checked
2024-09-23 through 2026-08-01), of input validity, and of transform options. Every documented
Cloudflare example passes a **stream** (`img.body`, `file.stream()`); byte input worked
incidentally and stopped when the binding gained its `text()` / font source-type dispatch. Nothing
in this repo changed — the last deploy before the breakage was v3.15.21 on 2026-07-29.

**Decision: never hand `IMAGES.input()` raw bytes.** `src/images-input.ts` exports
`bytesToImageStream()`, used at all eight call sites (`image.ts` ×2, `image-color.ts` ×2,
`skyline-image.ts` ×2, `birthday-image.ts`, `pages/color-moment.ts`).

### Why this drained the neuron budget

The AI call is billed *before* post-processing runs. Every generation therefore paid full price,
threw at the decode step, and cached nothing — so the next device poll and the next cron run
regenerated from scratch, forever. With two panels polling every 15 minutes, that is a loop that
cannot converge, and it emptied a 10,000-neuron allocation in a few hours.

It also explains a detail #57 never accounted for: the SDXL fallbacks fired on days when the FLUX
calls had *succeeded and been billed*. The exception came from the decode after the model call, not
from the model.

### Correction to #57

**#57's root cause is wrong, not merely incomplete.** The DST cron hole was real and worth fixing —
a UTC-scheduled cron filling Chicago-dated keys is only correct half the year — but it was not what
blanked the panels. A 65-minute hole costs one or two duplicate generations; it cannot cost 12,465
neurons. The cache was never being filled *at all*, by anything, which is why the devices
regenerated on every single poll. The evidence was already visible on 2026-08-20 and was misread:
zero cached images that day was treated as a consequence of the budget block rather than as its
cause.

The #57 and #58 changes are all still correct and stay in place. #58 in particular is why the panels
degraded to stale images and a text page instead of broken-image glyphs across two full days.

### Lesson

**When a cache is empty, ask whether writes are failing before concluding that reads are racing.**
Duplicate work and never-completing work look identical from the neuron bill; they are told apart by
the cache, not by the meter. One `wrangler kv key list` on 2026-08-20 would have shown that no image
had been written since the 19th and pointed straight at the write path.

Corollary: **an API that is billed before it can fail is a budget hazard.** Any post-processing step
downstream of a paid call should be treated as part of that call's cost, and a pipeline that fails
after paying deserves a louder signal than a caught-and-logged exception.

## 60. Failure Alerting by Email, via Cloudflare Email Routing (v3.16.0, 2026-08-21)

### Problem: two multi-day outages, both found by looking at a panel

The August 20 and August 21 failures were detected the same way — the user glanced at a physical
display and noticed it was wrong. In between, the Worker degraded exactly as designed: stale images
served, a text fallback rendered, every exception caught and logged. Nothing was broken enough to
trip Cloudflare's built-in Workers error notifications, because **nothing threw**. Graceful
degradation without alerting is indistinguishable from working.

### Decision: watch the cache, not the code

The signal that would have caught either outage on day one is not an exception count or a latency
graph — it is that **the day's images are not in KV**. Every failure mode this project has had ends
there: a broken decode, a spent neuron budget, a cron that never ran, an API that changed shape.
The check is two conditions:

1. any of the five daily images missing for the current Chicago date, and
2. the AI budget guard being armed.

### Delivery: Email Routing's `send_email` binding

The constraint was no new account and no new API key. Cloudflare Email Routing satisfies it
exactly: `mac-tbo.com` was already on the account (parked — no A, MX or TXT records, so enabling
mail on it breaks nothing), and the `send_email` binding sends to any address verified on the
account with no third-party service in the path.

The binding is declared **without** `destination_address`. The address lives in the `ALERT_TO`
secret instead, because this repo is public and the destination is a personal mailbox; sending is
still restricted to verified addresses, so the looser binding costs nothing. `ALERT_FROM` is a
secret for the same reason.

`send_email` also offers a builder overload — `send({from, to, subject, text})` — which avoids
hand-rolling an RFC 5322 message and the header-injection risk that comes with it. That is worth
preferring over the older raw-`EmailMessage` path.

### Noise control

An alert channel that cries wolf gets muted, and a muted channel is worse than none. A KV record
(`alert:v1:last`) holds a **fingerprint** of the current problem state. Mail goes out when the
fingerprint changes, or once every 24h while it is unchanged, plus a single **recovery** notice when
it returns to healthy. The August 20 incident would have produced one email, not eight.

The fingerprint deliberately excludes the date, so a fault that persists past Chicago midnight is
recognised as the same fault rather than a new one. The record is written **only after a successful
send**, so a delivery failure retries next run instead of being silently marked as handled.

### Scheduling: no trigger to spare

Workers Free allows **5 cron triggers per account** and six Workers share this account, so there was
no room for a dedicated alert cron (this is the same cap that produced the `code: 10072` failure in
#57). The check folds into the existing `5 0,6,12,18 * * *` trigger.

That trigger also fires at 06:05 UTC, which lands at 01:05 Chicago in CDT — on top of the daily
image warm — so the check skips any Chicago hour below 3. The remaining firings land at 07:05 and
13:05 Chicago (CDT), long after the warm should have finished. In CST the 05:05 UTC daily firing
lands at 23:05 on the *previous* Chicago day, whose images exist, so the guard holds in both offsets.

### Keeping the check honest

`dailyImageKeys()` was extracted so `/health-detailed` and the alert compute the day's keys from one
place. Had they drifted — on birthdays, or if the skyline mode changed — the alert would either cry
wolf on healthy days or stay silent on broken ones, and a monitor that is wrong about what it
watches is worse than no monitor.

`runAlertCheck` never throws and its call site is wrapped again: nothing about alerting may prevent
the cron from generating the images it is watching.

### Rejected

- **ntfy.sh / Pushover / Discord / Resend.** All work, but each adds an account, an API key or a
  third-party relay in the path of the thing that tells you the system is down.
- **Deliberately throwing so Cloudflare's error notifications fire.** This would mean removing the
  graceful degradation of #58 to get observability — trading a working panel for an email.
- **Alerting on weather/device staleness.** Those already degrade visibly on the panel and recover
  on their own. YAGNI until one actually causes a problem.

## 61. Retiring the World Cup Dashboard Without Deleting It (v3.16.1, 2026-08-21)

The 2026 tournament ended on 2026-07-19. The dashboard kept running: `*/15 * * * *` fired 96 times
a day into a function that returned immediately on its `dateStr > WC_LAST_DATE` guard, and ~160 KB
of tournament code shipped in every deploy to serve two routes that are in neither device's
pagelist.

### Decision: unwire it, keep every line

There will be another World Cup in 2030, and this code encodes a lot of hard-won detail — the
official bracket tree, fixture-aware qualification maths, the Spectra-6 flag renderer, the
Browser-Rendering path that defeats mono-panel fog (#44–#55). Deleting it to satisfy a "no dead
code" rule would throw away the expensive part and keep only the cheap part.

So **only the wiring was removed**. All 12 source files, the 34 unit tests and every decision record
stay exactly where they are. The tests still run in CI, which matters more than it sounds: they keep
the preserved code compiling and correct against four years of dependency drift, so 2030 starts from
something known-good rather than something last verified in 2026.

Removed: the two route cases, the `*/15` trigger, `refreshWorldCup`, the `[browser]` binding, and
the endpoint-list entries. `@cloudflare/puppeteer` moved to `devDependencies` — the same pattern
`flag-icons` and `@resvg/resvg-js` already use for the offline flag generator — so `worldcup-browser-image.ts`
still typechecks without the module shipping.

The routes now 404. Nothing pointed at them, so nothing broke.

### Effect

| | Before | After |
|---|---|---|
| Worker upload | 1115 KiB (270 KiB gzip) | **243 KiB (59 KiB gzip)** |
| Cron triggers used | 3 | **2** |
| No-op invocations/day | 96 | **0** |
| Runtime dependencies | 1 | **0** |

The freed trigger matters beyond tidiness: Workers Free allows **5 cron triggers per account** across
all six Workers on this account, and that cap is what blocked a dedicated alert cron in #60 and
produced the `code: 10072` deploy failure in #57.

### Revival checklist for 2030

The code is intact; only these need redoing. `git log --oneline -- src/worldcup.ts` finds the
retirement commit, and `git show` on it is the exact diff to invert.

1. **`wrangler.toml`** — restore the `[browser]` binding and add `*/15 * * * *` to `crons`. Check the
   account-wide 5-trigger cap *before* deploying; a rejected schedule update still uploads the
   Worker (#57).
2. **`package.json`** — move `@cloudflare/puppeteer` back to `dependencies`.
3. **`src/index.ts`** — restore the four imports, `WC_SIG_KEY`/`WC_LAST_DATE`, `refreshWorldCup`, the
   `*/15` dispatch branch, both route cases, and the two endpoint-list entries.
4. **`src/worldcup-bracket.ts`** — `BRACKET_R32` and `FINAL_DATES` are hardcoded from the official
   2026 bracket and must be re-pinned from the 2030 one (#52). Update `WC_LAST_DATE` to the new final.
5. **Cache keys** — bump `wc:data:` and `wc:image:` versions; the old shapes are four years stale.
6. **`nodejs_compat`** was left in `wrangler.toml` on purpose. Nothing outside the World Cup code
   needs it now, but removing a compatibility flag changes runtime semantics for zero benefit, and
   Browser Rendering needs it back anyway.
7. **`npm run flags`** — regenerate `worldcup-flags.ts` if the qualified team set changed. Confirm
   the `FOOTBALL_DATA_KEY` secret still exists and that football-data.org's API hasn't moved.

### Note

This is the counter-case to CLAUDE.md's "no dead code" rule, and the rule stays as written. The
distinction is that this code is **dormant, not dead**: it has a known future use, a known revival
date, and tests that keep it honest until then. Code with none of those should still be deleted.

## 62. KV Operations Are a Tighter Budget Than Neurons (2026-08-21)

Cloudflare sent "KV operations are nearing the daily cap" emails during the August outages. They
were a side effect, not the cause — but chasing them surfaced a constraint nothing in this repo had
recorded, and a latent fault in the #58 safety net.

### The free-tier KV budget, measured

| Operation | Free cap/day | Observed baseline | Headroom |
|---|---|---|---|
| read | 100,000 | ~1,000–1,260 | ~99% — a non-issue |
| **write** | **1,000** | **410–660 (typically ~590)** | **~40%** |
| delete | 1,000 | 0–10 | fine |
| **list** | **1,000** | **0 before v3.15.23** | see below |

**Writes are the real constraint, and always have been.** A normal day already spends ~59% of the
write cap — which is exactly what tripped the 50% notification email. The writes are dominated by
the ephemeral caches (weather, alerts, device telemetry) being refreshed on the request path by two
panels polling every 15 minutes. Nothing is wrong, but the margin is thinner than the neuron budget
that got all the attention, and **any new per-request write path has to be costed against ~400
spare writes/day, not against a comfortable void.**

### The list operations are new, and they scale with an outage

`list` was flat at **zero** until v3.15.23, which introduced the prefix-based stale-cache lookup
(#58). It only runs when AI generation is blocked — so it costs nothing on a healthy day, and on
2026-08-20/21 it produced **170 and 320 operations**.

That second number is the concerning one. The budget guard was armed from 05:05 to ~13:00 UTC on
2026-08-21 — about eight hours — so the rate is roughly **40 list operations per hour of outage**,
driven by two panels polling wrapper routes every 15 minutes. Sustained for a full day that is
~960 against a cap of 1,000.

**So the stale fallback can exhaust the very quota it depends on, during exactly the prolonged
outage it exists to survive.** Once `CACHE.list()` starts failing, `findMostRecentCached` finds
nothing, and the panels go back to 503s and broken-image glyphs on day two — the failure #58 was
written to prevent. Neither August outage ran long enough to reach it, which is why it went unseen.

**Fixed the same day.** `listKeysCached` memoises each prefix's key listing in KV under
`stale-idx:v1:<prefix>` with a 6-hour TTL — long enough to make an outage cheap, far short of the
7-day life of the entries it describes. A simulated 24-hour outage (two panels, 15-minute polls,
across the six routes that consult the fallback) goes from **480 list operations to 20** — 48% of
the daily cap down to 2%. Writes fall by the same factor, since each index refresh is one write.
A healthy day is unchanged at **zero**: `imageUnavailable` still short-circuits on the budget marker
before listing, and every `findMostRecentCached` caller sits on a `catch` path.

Two details make it safe rather than merely cheap:

- **Nothing trusts the index blindly.** `resolveMostRecent` verifies each candidate with a real read
  and walks to the next on a miss. `hasRecentCached` — which decides whether a wrapper page emits an
  `<img>` — was changed from *picking a name off the listing* to *confirming the entry exists*.
  Trusting a stale index there would have produced the broken-image glyph #58 exists to prevent.
  Reads sit at ~1% of their cap, so this is the cheap half of the trade.
- **A negative result is still a result.** The first attempt re-listed whenever the index yielded
  nothing, which defeated the memo entirely on families that are legitimately empty — `birthday:` is
  checked on *every* `/fact` request and is empty on all but a handful of days a year. Measured, that
  first version only reached a 64% reduction. Re-listing now happens only when the index is
  *demonstrably* wrong: it named entries in range and every one of them was gone. That took it to 96%.

The lesson worth keeping: **the first version of a cache optimisation was less than half as
effective as it looked, and only measuring showed it.** The unit tests assert operation *counts*, not
just return values, so a future change that quietly reintroduces per-request listing fails the suite.

### Why this was missed

The neuron budget had a marker in KV, a `/health-detailed` field and an incident report; the KV
budget had nothing, so an email from Cloudflare was the first anyone heard of it. A resource with
no instrument attached is a resource nobody is watching — the same lesson as #60, one layer down.
The alert check added in #60 does not cover this either: it watches images and the neuron guard, not
KV operation counts.

### How to measure it

GraphQL `kvOperationsAdaptiveGroups`, grouped by `actionType` — the same auth path as the neuron
query in the incident runbook:

```graphql
kvOperationsAdaptiveGroups(limit: 10000, filter: {date_geq: "YYYY-MM-DD"}, orderBy: [date_ASC]) {
  sum { requests } dimensions { date actionType }
}
```

Counts come back sampled and rounded to the nearest ten; treat them as close estimates, not exact.

---

**Addendum (2026-10-16): the desk E1001's sensor, +4 writes a day.** The desk panel (`20238717`)
has no weather page, so nothing read its sensor. The owner wanted it watched (and readable by
their own family dashboard, which calls SenseCraft directly and costs us nothing). It is read
only by the 6-hourly cron, never on the request path: 4 writes a day, against the ~410 spare.
`/health-detailed` reports it as `device_desk` with a 390-minute stale threshold, so stale means
a missed warm, not a five-minute-old reading. The age measures our fetch, not the panel:
SenseCraft returns the last reading it holds, with no timestamp.

## 63. An Alert Banner Must Cost Whitespace, Not Card Content (v3.16.3, 2026-09-01)

A live **Heat Advisory** on 2026-09-01 sliced the bottom row of cards on *both* panels: the
"Next Hours" temperatures were cut through the middle of the glyphs and the precipitation line under
them disappeared entirely. The 5-day cards above were untouched, which is what made it look like a
rendering fault rather than a layout one.

### Root cause

Both weather pages are a fixed `800x480` flex column with `overflow: hidden`, and `.hourly` is the
**only** flexible item:

```css
body   { height: 480px; overflow: hidden; display: flex; flex-direction: column; padding: 16px 28px; }
.hourly { display: flex; gap: 10px; flex: 1; min-height: 0; overflow: hidden; }
```

`flex: 1` plus `min-height: 0` makes `.hourly` the sole absorber of *all* layout slack — including
**negative** slack. The column had no reserve for the optional banner, so when one appeared the flex
algorithm took the entire deficit out of the hourly row and `overflow: hidden` silently clipped the
result. Measured at 800x480:

| State | `.hourly` gets | cards need | verdict |
|---|---|---|---|
| no banner | 108–109px | 102–103px | fits, 5–7px slack |
| **alert banner** (+39px) | **69–70px** | 102–103px | **34px short — clipped** |
| **rain warning** (+27px) | **82px** | 102–103px | **20px short — clipped** |

The alert banner costs ~39px (31px banner + 8px margin); the rain warning ~27px. **Both** overflowed —
the rain-warning case had simply never been seen with populated precipitation lines, since
`.hour-precip` collapses to 0px when a row has no rain to report.

Two details explain why this went unnoticed for so long:

- **The healthy layout already had only 5–7px of slack.** There was never room to absorb anything.
- **`body.scrollHeight` reports 480 regardless.** The overflow is inside `.hourly`, so the usual
  "does the page overflow?" check says no. The bug is only visible by measuring the deepest rendered
  element: real ink extended to **492px (mono) / 494px (color)** against a 480px viewport.

### Decision

The banner is optional content on a hard-capped canvas, so its cost has to come out of **whitespace,
not information**. The server already knows whether a banner is rendered, so it tags the body and the
stylesheet reclaims exactly what the banner spends:

```html
<body${bannerHTML ? ' class="has-banner"' : ""}>
```

```css
body.has-banner { padding-top: 10px; padding-bottom: 10px; }  /* 12px */
body.has-banner .header        { margin-bottom: 4px; }        /*  4px */
body.has-banner .current       { margin-bottom: 0; }          /*  4px */
body.has-banner .divider       { margin: 4px 0; }             /* 12px */
body.has-banner .daily         { margin-bottom: 6px; }        /*  4px */
body.has-banner .section-label { margin-bottom: 2px; }        /*  4px x2 labels */
```

40px reclaimed against the banner's 39px, so **the hourly cards end up the same height they have on a
quiet day** (110px vs 109px mono, 109px vs 108px color). The tightening is scoped to `body.has-banner`,
so a day with no alert renders byte-for-byte as before. No JavaScript, no media queries — the class is
decided server-side, which is the only option on a panel that screenshots static HTML.

### Rejected alternatives

- **A `min-height` floor on `.hourly`.** Stops the crush but not the clipping: the overflow just moves
  to the body edge and cuts the same cards. It treats the symptom.
- **Shrinking the banner** (smaller font/padding). Recovers ~7px of the 39px needed, and the alert is
  the one element on the page that must stay maximally legible.
- **Hiding the `NEXT HOURS` label when a banner shows.** Recovers 21px cheaply, but pays for the
  banner by deleting information — the same mistake in a politer form.
- **Tightening the spacing unconditionally.** Would make every quiet day — the overwhelming majority —
  pay for a rare alert, and changes a layout nobody complained about.

### Verified

All ten states measured in-browser at exactly 800x480 (both pages x no-banner / tornado / winter /
flood / rain-warning), with every `.hour-precip` forced to carry text to hold the worst case. Every
state: deepest rendered ink `<= 480px`, and `.hourly` height `>=` the card's intrinsic need.

### The constraint worth remembering

**These pages have almost no vertical slack — 5–7px on a good day.** Anything that adds a row, a line
of text, or a few px of margin to `/weather` or `/color/weather` will come out of the hourly cards
first, and `overflow: hidden` will hide the evidence. Measure the deepest rendered element, not
`scrollHeight`:

```js
let max = 0;
document.querySelectorAll('*').forEach(el => {
  const r = el.getBoundingClientRect();
  if (r.height > 0 && r.bottom > max) max = r.bottom;
});
// max must be <= 480
```

## 64. A Panel Request Must Never Wait on AI Generation (v3.16.4, 2026-09-10)

> **Partly superseded by #65.** The stale-while-generating routes, the pre-midnight warm and the
> caption-safe dither all stand. But the "~8–10s renderer budget" this entry relies on was the
> *document* timeout; the renderer gives a sub-resource about one second. Inlining the PNG —
> rejected below — is what actually restored the panel, and `/skyline` no longer uses an `<img src>`.

### Symptom

The E1002 colour skyline page was **fully white** — no picture, no caption bar, no alt text — from
first thing in the morning, while the other three E1002 pages rendered normally. By the time it was
looked at (~10:00 CDT) the server was healthy: every daily key warm, AI budget unblocked, both
`/skyline.png` variants serving valid 800x480 PNGs in 0.3–1.5s, no alert e-mail sent, and no
skyline-related code change since the v3.16.3 deploy eight days earlier.

### Root cause

Two facts about the render path, both already on record, combined:

1. **SenseCraft's renderer gives up after ~8–10s and the device then keeps a blank frame** (#42).
   A failed image *request* would have drawn the styled alt text; a fully white frame means the
   screenshot was taken while the `<img>` was still loading.
2. **A request-path generation takes 10–20s** (FLUX.2 + Images + dither + KV write).

The Chicago date rolls at 05:00 UTC in CDT. #57 moved the daily warm to 05:05 UTC, which closed the
65-minute hole but left a ~5-minute one — and the skyline is 4th in the sequential warm, so its key
stayed cold until ~00:08 CDT. A device poll of `/skyline` in that window became the generator, the
renderer timed out before FLUX finished, and the panel got a white frame it kept all morning. Whether
a given day hits depends on the phase of the page cycle, which is why it looked random.

`/skyline` is the **only E1002 page that needs a second HTTP request** for its content (weather and
headlines are pure HTML, the colour moment inlines its PNG as base64) — that is why it was the one
page affected, and why `/fact`, `/skyline-bw` on the E1001 carry the same exposure.

A second, independent defect was visible on the same image: the colour caption bar was red/blue
speckle instead of black with white text. Floyd–Steinberg carries quantisation error downward, and a
bright sky above the bar dumped enough residual into the pure-black rows to flip them. The mono
skyline (no diffusion) had a clean bar.

### Decision

Three changes, each closing a different layer:

**1. Stale-while-generating on every AI image route** (`serveStaleWhileGenerating` in
`src/cache-guard.ts`; `/fact.png`, `/fact1.png`, `/skyline.png`, `/color/moment`). On a cold key with
a healthy budget, the route serves the most recent cached image immediately (`no-store`,
`X-Stale-While-Generating: 1`) and runs the generation under `ctx.waitUntil`. The blocking path is
taken only when nothing older exists. A blocked budget short-circuits to the existing stale fallback
as before, so nothing runs in the background that cannot succeed. Background generations wait up to
60s on a held lock (`BACKGROUND_LOCK_WAIT_MS`) instead of overwriting it at 18s, so a poll racing the
cron no longer duplicates the FLUX call. The neuron cost of a cold miss is unchanged — the same one
generation happens, it just no longer holds the panel hostage. Same principle as #42's weather SWR:
**the panel screenshots whatever arrives inside the renderer's budget; a day-old image inside it
beats today's image outside it.**

**2. Warm the next day's images before Chicago midnight.** The daily cron moved from
`5 5,6 * * *` to `35 4,5 * * *`, and `dailyWarmTargetDate()` picks the date the panels are *about to
ask for*: tomorrow when it fires after noon Chicago (23:35 CDT / 22:35 CST), today when it fires
after midnight (00:35 CDT — the safety net; 23:35 CST is a no-op on the warm cache). The keys are
therefore filled while the panels are still on the previous day, and there is **no window at all** in
which a poll can be the generator. Still one set of images per UTC day; still one cron expression
(the free plan's 5-trigger cap is full, #57). `getTodayEvents()`/`getFact()` take an optional date;
the daily block of `handleScheduled` moved verbatim into `warmDailyImages(env, dateStr)`.
`/health-detailed` reports `next_day_images` so the pre-warm can be checked after ~23:40 Chicago.

**3. Dither the picture, not the caption** (`ditherPictureKeepCaption` in `src/skyline-image.ts`).
Only the top 456 rows go through Floyd–Steinberg; the 24 caption rows are mapped by nearest colour,
which is lossless for exact black and white. The test drives both paths with a bright synthetic sky
and asserts the bar is exact under the new function *and corrupted under plain FS*, so it proves the
failure it guards against.

### Rejected alternatives

- **Moving the cron a few minutes earlier / adding a third fire time.** Shrinks the hole, never
  closes it, and the trigger cap is full. Warming the *next* date is what makes the hole zero.
- **Generating in the background without serving a stale image first (fire-and-forget + 503).**
  The renderer would draw the alt text — better than white, worse than yesterday's picture.
- **Inlining the skyline PNG in the HTML like `/color/moment`.** Removes the second request but
  not the blocking generation; and the BW/colour cross-fallback logic lives on the `.png` route.
- **Dithering the caption with the error buffer reset at the bar boundary.** Works, but nearest
  colour on rows that are already exact palette colours is simpler and has no edge case.

### Verified

- `npm run typecheck`, `npm run test:utils` (99 → 107 tests), `npm run dry-run` all pass.
- New tests: SWR returns the stale bytes before generation resolves, marks them `no-store`, hands
  generation to `waitUntil`, returns null with nothing stale or no `ctx`, and contains a throwing
  generator; `dailyWarmTargetDate` across CDT/CST fire times, the noon boundary, month and year
  roll; `getTodayEvents` fetches the requested date; caption rows exact vs. plain FS corrupting
  >1000 bar pixels.
- Live check after deploy: `/health-detailed` → `next_day_images` all `true` after the 04:35 UTC
  fire; a cold-key request carries `X-Stale-While-Generating: 1` and returns in well under 8s.

### What to remember

- **If a page needs a second request for its content, that request is on the renderer's clock.**
  Anything that can take >8s must be behind a cache that is already warm, or must answer with
  something stale.
- **"Warm before the roll", not "warm right after the roll".** The gap between a key going cold and
  the job filling it is the exposure (#57's own lesson); the only zero-width version is filling the
  next key before the current one expires.
- **Never diffuse error into pixels you drew in palette colours.** Draw them after dithering, or
  map them directly.

---

## 65. A Panel Page Must Carry Its Own Image (v3.16.5, 2026-09-10)

### Symptom

#64 (v3.16.4) deployed at 18:21 UTC and the E1002 skyline stayed **fully white** all afternoon.
Every daily key was warm, the AI budget was open, `/skyline` and `/skyline.png` answered in
~0.2s from Chicago, and a Chromium render at 800x480 showed the picture. The server was not the
problem, so the question became what the *renderer* was doing.

### Evidence

`wrangler tail` while the panels cycled (renderer UA `HeadlessChrome/151`, X11 Linux):

| Time (UTC) | Request | Outcome |
|------------|---------|---------|
| 20:06:27 | `GET /skyline` | 200 |
| 20:06:28 | `GET /skyline.png` | **canceled** — no status, no "cache hit" log |
| 20:06:29 | `GET /color/weather` | 200 |
| 20:06:31 | `GET /color/moment` | 200, cache hit (its PNG is inlined) |

The E1001 bursts at 19:08, 19:23 and 20:09 fetched `/skyline-bw` and `/skyline.png?bw=1` in the
same second, both 200. SenseCraft renders every page of a pagelist in one burst, about two seconds
per page, and the whole pagelist about every 15 minutes.

### Root cause

SenseCraft waits for the **document**, screenshots roughly **one second** later, and closes the page,
cancelling any sub-resource still in flight. A cancelled `<img>` paints nothing — not even the alt
text, which only appears when a request *fails*. The frame is white.

The ~8–10s "renderer budget" that #42 and #64 relied on was the document-navigation timeout seen
when `/color/weather` itself was slow. It never applied to a sub-resource. The colour `/skyline.png`
— one KV read of a ~70KB value plus a 52KB transfer — did not finish inside the second; the mono
one happened to. The renderer is a single HeadlessChrome instance on Microsoft Azure (US West,
`13.91.141.56`) reaching the Worker through Cloudflare **SJC**, so the distance is modest and the
margin is simply thin: the whole image round-trip has to fit in what is left of the renderer's
one second after the document has arrived.

### What is *not* established: why today

Nothing on our side changed between the v3.16.3 deploy (2026-09-02) and the first white frame on
the morning of 2026-09-10 — the #64 deploy came after it. The two-request design had been the same
since the skyline page was written. Two candidate explanations were checked:

- **Image size.** No. Today's colour PNG is 52KB; the seven cached days run 12–75KB and four of
  them were larger than today (Sep 4: 75KB, Sep 5: 69KB, Sep 7: 71KB, Sep 8: 57KB) with no
  reported blank. Mono PNGs are 24–42KB.
- **A cold key / request-path generation.** No. The key was warm all day and every `/skyline.png`
  in the tail was a cache hit or a cancel; no generation ran on a panel request.

What remains is a change on SenseCraft's side (their renderer's timing or placement) or in the
latency between it and the Worker, neither of which is observable from here. The honest summary is
that a page whose picture arrives by a second request was always one slow second away from a white
frame, and on 2026-09-10 it lost that race on every cycle. The fix removes the race rather than
betting on the cause.

Also observed, and worth knowing: a **pagelist re-deploy in SenseCraft HMI** shows up in the tail
as an immediate, off-schedule render of *both* pagelists with repeated fetches of each page — at
20:19:55–20:20:48 UTC the renderer requested `/skyline` six times, `/skyline-bw` three times,
`/color/moment` and `/fact.png` twice, `/color/weather` once, all 200. That burst was the user
re-deploying the pages, nine minutes after the fix went live; it rendered the new one-request page
and the panel recovered on it. The next scheduled cycle (20:35:45 UTC) rendered every page exactly
once. A re-deploy is the way to force a re-render when a panel is stuck on a bad frame; the
device itself never fetches anything.

#64 was still right about the midnight window (a 10–20s generation on the request path can never
render), but it left the second request on the renderer's clock even with a warm key, and it
rejected inlining for the wrong reason. `/color/moment` has inlined its PNG since it was written
and is the one AI page on the E1002 that has never blanked.

### Decision

`/skyline` and `/skyline-bw` inline the PNG as a `data:` URI, like `/color/moment`. The page
handlers run `handleSkylinePng` themselves (a `SkylinePngFetcher` callback, so the page module does
not import the router), which keeps every #64 behaviour — stale-while-generating, stale and BW
cross-fallbacks, the budget short-circuit — and turns a non-PNG result (503) into the text page of
#58. The png handler's `X-Skyline-*` and `X-Stale-While-Generating` headers are forwarded onto the
HTML response so `curl -I /skyline` still diagnoses. `/skyline-test` keeps its `<img src>` form: it
is a browser test page that forwards the auth key, never a panel page.

No cache key bump: the PNG pipelines are untouched, and the wrapper was already `no-store`.

### Rejected

- **Making `/skyline.png` faster** (Cache API at the edge, smaller PNG). Still a second request
  on a ~1s budget from wherever SenseCraft's renderer happens to run; and the KV read is needed
  for the document anyway, where the renderer *does* wait for it.
- **A longer screenshot delay in SenseCraft HMI.** Not something the Web Function exposes.
- **Inlining `/fact` as well.** The E1001 pagelist fetches `/fact.png` directly — no HTML wrapper
  appears in the tail — so there is no second request to remove. Left alone.

### Verified

- `npm run typecheck`, `npm run test:utils` (107 → 112), `npm run dry-run` pass. New tests: the
  inline HTML carries the data URI and no image route; `/skyline` and `/skyline-bw` inline what the
  fetcher returns and forward its diagnostic headers; a 503 from the fetcher becomes the text page.
- Live after deploy: `/skyline` → `text/html`, 56KB, 0.2–0.26s, `X-Skyline-*` present; Chromium
  800x480 renders identically to the PNG with exactly **one** network request per page.
- Renderer: the first E1002 burst after the deploy (20:19:55 UTC) fetched `/skyline` with a 200 and
  the cache-hit log on the page request itself, and made **no** `/skyline.png` request; every
  request in the burst completed (`outcome: ok`), none was cancelled.

### What to remember

- **A panel page is one request.** Inline the image. The renderer waits for the document and for
  nothing else.
- `outcome: canceled` with no log line in `wrangler tail` means the client hung up before the
  Worker finished. On SenseCraft that is a white frame, and it is invisible to every server-side
  health check.
- `wrangler tail` (4.92) silently stops delivering a few minutes after it attaches while the
  process stays alive. Re-attach in rounds and cross-check against the cache ages in
  `/health-detailed`, which record every render whether or not the tail saw it.

---

## 66. Desk Panel Pages Are Drawn by the Worker as 1-Bit Images (v3.17.0, 2026-10-12)

> **Partly superseded by #67 the same day.** Drawing the page as a 1-bit image stands. The
> lettering described below (the 8x8 bitmap font, hand-traced stroke letters for Latin and
> Aurebesh) and the first layout were rejected by the owner on sight and replaced with real fonts
> and a lighter layout. `stroke.ts`, `style.ts` and the traced Aurebesh data no longer exist.

### Context

A third panel joined the project: a second mono reTerminal E1001 for the home-office desk. Its
pages share one "targeting HUD" look taken from a concept dashboard the owner liked: corner
brackets, a crosshair, tick rulers, monospace capitals, big numerals with small unit labels,
hairline rules, dotted fills. The first two pages are a calibration card (`/desk/test`) and an
Aurebesh word of the day (`/desk/aurebesh`). Design and plan:
`docs/superpowers/specs/2026-10-12-desk-panel-design.md`,
`docs/superpowers/plans/2026-10-12-desk-panel-style-kit-and-aurebesh.md`.

### The problem being avoided

#48 established that SenseCraft renders a page in a cloud browser and quantises it for the mono
panel, turning every anti-aliased text edge into fog; that no CSS prevents it; that it cannot be
reproduced in a local browser; and that the only crisp result was an image we had already
reduced to pure black and white. A style made of hairlines, small capitals and dots is the worst
case for that fog.

### Decision

**The Worker draws every pixel and serves a pure 1-bit PNG.** `src/hud/` holds a small drawing
kit with no dependencies:

- `canvas.ts`: an 800x480 buffer (0 = black, 1 = white, as `encodePNG1Bit` expects) with
  primitives that all clip to the buffer.
- `stroke.ts`: stroke fonts. A glyph is a set of polylines on a small grid, drawn with the line
  primitive at any size and thickness. It carries angular Latin capitals and digits, and
  supports proportional fonts that advance by each glyph's own width.
- `parts.ts` and `style.ts`: the reusable pieces of the look, and the few sizes that are meant
  to be tuned from the panel.
- `page.ts`: encodes the canvas and wraps it in one HTML document with the PNG inlined as a
  `data:` URI (#65). A draw failure becomes the plain text page (#58), never a 500.

Small labels use the existing 8x8 bitmap font. Large type uses stroke fonts, because numerals
scaled up from 8x8 look crude.

The pages are pure functions of the Chicago date: **no KV reads or writes, no AI calls, no cron,
nothing to warm and nothing for the alert check to watch.** A third panel polling them costs
none of the budgets in #62.

### Aurebesh

The 26 single letters only; the digraph letters (CH, SH, TH and others) are left out. The stroke
data in `src/hud/aurebesh.ts` was traced for this project against a public reference chart on
Wikimedia Commons and compared with it letter by letter on a rendered sheet
(`/desk/aurebesh?sheet`). No font file and no film artwork is in the repository. The letterforms
originate from Star Wars; the use is personal and non-commercial.

Two things were only visible once the page was rendered. The letters are wider than tall and
vary from about half to one and a half times as wide as they are high, so a fixed cell left a
narrow letter stranded in a gap: the font is proportional, in a 6x4 cell. And thin strokes
looked weak, so the word is drawn at 40% of the cell, close to the weight of the real
letterforms.

The word comes from a curated English list (A–Z only, 3 to 9 letters); the day of the year picks
it, stepping through the list with a stride so neighbouring days land in different themes, and
the year offsets the cycle. `?date=` and `?word=` are free test parameters: unusable input
falls back to today and to the daily word.

### Rejected

- **Live HTML/SVG like `/weather`.** Fastest to write and the finest typography, but the fog
  risk is highest for exactly this style and shows only on the device.
- **Screenshot through Cloudflare Browser Rendering, then threshold** (the World Cup route).
  Proven, but the `[browser]` binding was removed at retirement (#61) and it is a heavy
  dependency for pages that are mostly lines and dots.
- **A second, taller bitmap font.** A stroke engine was needed for Aurebesh anyway and scales
  to any size.
- **TRMNL firmware and its Claude connector.** It runs on the E1001, but needs a US$50
  per-device licence that was listed as sold out, and gives less control over the exact look.
- **Custom firmware.** The only way to use the buzzer and buttons, and far more work.

### Verified

- `npm run typecheck`, `npm run test:utils` (112 → 152 tests) and `npm run dry-run` pass. The new
  tests cover clipping at the canvas edges, glyph coverage, proportional spacing, the PNG header
  (800x480, 1-bit), the one-request page (inline image, no script, no URL), a draw function that
  throws, leap day and year-end word picking, and hostile `?word=` and `?date=` values.
- The card, the Aurebesh page with a short and a long word, and the 26-letter sheet were each
  rendered to PNG and inspected. `/desk/test` served from `wrangler dev` is a 6 KB document with
  one inline image.
- After deploy, `/desk/aurebesh` was loaded in Chromium at an 800x480 viewport: the image sits at
  0,0 at exactly 800x480, nothing scrolls, there is no script, and the only request beyond the
  document is the browser's own `/favicon.ico`.
- An independent review of the branch found no critical or important defects. Its one
  user-visible point, that the themed word list was being walked in order, is fixed. Its other
  notes are small; the one that matters later is that `circle`, `ruler`, `hatch` and `dotFill`
  must be bounded before a page feeds them numbers from outside (the planet and TARS pages).

### Not yet verified

**Nothing here has been seen on the panel.** Whether the 8x8 labels, the stroke weights and the
dot fills read cleanly on real e-ink is exactly what `/desk/test` exists to answer. The values
in `src/hud/style.ts` are first guesses until the owner has photographed the card; a follow-up
note belongs here when that is done.

### What to remember

- **A desk page is drawn with `src/hud/`, never with live HTML text.**
- Tune sizes in `src/hud/style.ts` and judge them on `/desk/test` on the panel, not in a browser.
- A page that depends only on the date needs no cache at all.

---

## 67. Desk Panel Type Is Real Fonts, Rasterised Offline to 1-Bit Glyphs (v3.17.1, 2026-10-12)

### What happened

#66 shipped the desk panel with drawn lettering: the 8x8 bitmap font for labels and hand-traced
stroke letters for everything large, including Aurebesh. The owner's reaction on seeing it was
"VERY UGLY! I believe we need to use REAL fonts", and that the layout "could be better, more
modern but still keeping that dashboard style".

This was a repeat of a known mistake. The 8x8 font had already been rejected once, for the World
Cup page, as a pixel-font "joke" (#48), and the fix then was a real typeface rendered to a 1-bit
image. #66 treated lettering as an open question for a calibration card when the answer was
already on record.

### Decision

**Real typefaces, turned into pure 1-bit glyph bitmaps on a development machine and committed.**

- `npm run desk-fonts` (`scripts/generate-desk-fonts.mjs`) loads the fonts in `fonts/desk/`,
  renders every needed character with `@resvg/resvg-js` at 4x, averages down and thresholds, and
  writes `src/hud/fonts-data.ts`. It reads advances and vertical metrics straight from the font's
  own tables, so spacing is the font's, rounded to whole pixels. This is the same pattern as
  `npm run flags` (#45): the heavy tool is a devDependency and never ships.
- `src/hud/type.ts` copies those bitmaps onto the canvas, with alignment, letter-spacing and a
  white-on-black mode. The Worker still does no font work, and the page still contains no grey.
- Text: **IBM Plex Mono** (Regular, Medium, SemiBold; SIL OFL 1.1). Aurebesh: **Aurebesh AF,
  Canon** by AurekFonts, whose name table reads "CC-0 public domain". The owner chose both from
  mockups; Aurebesh AF is also the default the AurekFonts guide to Aurebesh fonts recommends.
  Licences are in `fonts/desk/`.
- A "face" is one font at one size and weight (`plex11m`, `af112`). Sizes are a fixed list in the
  generator; a page that needs a new size adds a face and regenerates.

### The layout

Rebuilt from mockups the owner approved, after the reference dashboard: a slim top bar with a
breadcrumb and an inverted pill (`chrome.ts`, shared by every desk page); a key column listing
each letter used with its glyph and its Aurebesh name; the word inside hairline brackets on a
crosshair that spans the view, over a sparse dot field; three cards with "+" corner marks and
striped dividers. Every number on the page is real: the word's place in the 120-word cycle, its
theme, and a strip of word lengths for the ten days before and nineteen after today. At the
owner's request the word's number is also written in **Aurebesh numerals**, with the Latin number
beside it, and the check sheet (`?sheet`) carries the ten numerals under the 26 letters.

The word is set in the largest of six Aurebesh sizes that fits its box. The smallest was added
when a test showed nine W's overflowing at 50px.

### Cost

`fonts-data.ts` is 212 KiB of source. The Worker goes from 245 KiB (60 KiB gzip) to 486 KiB
(100 KiB gzip), against a 3 MiB limit. Still no KV, no AI, no cron: a page is drawn per request
from the date.

### Rejected

- **Shipping the font files and rasterising in the Worker.** There is no font rasteriser in the
  runtime, and a WASM one would not fit the free plan's CPU budget per request.
- **Live HTML with the fonts inlined as web fonts.** Real type, but drawn by SenseCraft's cloud
  browser, which is the source of the fog (#48).
- **Aurebesh Rodian, OmaTres, Docking Bay 94** (MIT, same author). Shown to the owner first;
  rejected as "very bad still" next to Aurebesh AF.
- **Geist Mono** for text. The owner preferred the IBM Plex Mono mockup.
- **Aurebesh AF Bold.** The author marks it a beta, and the regular cut is already heavy.

### Verified

- `npm run typecheck`, `npm run test:utils` (149 tests) and `npm run dry-run` pass. New tests
  cover: every face carries the characters the pages use and each bitmap is the size its metrics
  imply; measuring and alignment; ink staying inside its text box and on its baseline; clipping;
  white type on a block; the word fitting its box for the widest nine-letter input; `hatch` and
  `dotGrid` doing work bounded by the canvas when asked for an absurd area.
- The word page (JEDI, MANDALORE, nine W's), the check sheet and the calibration card were
  rendered to PNG and inspected. This rebuild had no independent review, unlike #66.

### Not yet verified

Nothing has been seen on the panel. Small sizes are the risk: `/desk/test` shows every text size
from 10px up so the owner can say which is the smallest that reads cleanly.

### What to remember

- **Do not propose the 8x8 bitmap font or hand-drawn letters for anything the owner reads.**
  Real fonts, pre-rendered to 1-bit, are both crisp and good-looking.
- Show the owner a mockup before building a look. Three rounds of pictures settled what a spec
  and a plan had got wrong.
- `Resvg.render().pixels` copies the whole buffer on every access. Read it once into a variable;
  reading it inside a pixel loop exhausted memory.
- Four files named "Aurebesh AF" share one family name, so load only the cut you want when
  rasterising.

### Follow-up (v3.17.2, 2026-10-12): more words, birthdays and special days

After seeing the page on the panel ("looks excellent") the owner asked for four things.

- **Dates day first.** The top bar shows `DD/MM/YYYY` (`displayDate` in `chrome.ts`). URLs and
  cache-style date strings stay `YYYY-MM-DD`.
- **A longer list.** 120 → 180 words, adding sixty Star Wars character names as a fifteenth
  group, `CAST`. The stride of 77 needs a list length with no factor of 7 or 11; a test asserts
  every word still appears once per cycle. Lengthening the list changes which word falls on which
  day, which is acceptable for a page with no history.
- **Family birthdays.** On a birthday in `src/birthday.ts` (the list the portrait easter egg
  already uses) the word is that person's name, tagged `HAPPY BIRTHDAY`, in a `FAMILY` group,
  and the last card shows their age in Aurebesh numerals in place of the cycle number.
- **Special days.** A small table of fixed dates in `aurebesh-words.ts` (`SPECIAL_DAYS`) swaps in
  a themed word with a tag, and where a founding year is given, a count of years. Birthdays win
  over special days; `?word=` overrides both, so the test parameter still shows exactly what it
  is asked for.

Both are an `Occasion` passed to `drawAurebeshPage`. Still no KV, AI or cron: an occasion is a
function of the date. Names are taken from the ASCII `key` field, since Aurebesh has no accents.
`npm run test:utils` is at 155 tests.

### Follow-up (v3.17.3, 2026-10-12): seen on the panel, 11M minimum, pronunciation

**The "not yet verified" item above is closed.** The owner put the page on the desk panel
("looks excellent") and, after reading the calibration card, set the smallest text size:
**11px medium (`plex11m`)**. The 10px face is removed from the generator, a test fails if a text
face smaller than 11px is ever added, and the labels that used it (the DAILY tag, the letter
names on the check sheet, the card's own captions) moved up to 11M.

The owner also asked whether Aurebesh has phonetics. It does not: it is a letter-for-letter
cipher of the Latin alphabet and the words are plain English, so the only "sounds" it has are
the letter names already on the page. What was added instead is a dictionary-style respelling
under the translation (`SAY  MAN-duh-lor`), from a hand-written table in
`src/hud/aurebesh-pronounce.ts` covering all 180 words and the special-day words. A word with
no entry (a birthday name, a `?word=` test value) keeps the old `LANG  BASIC` row; nothing is
guessed. The unusual names are the entries most likely to need correcting.

`npm run test:utils` is at 158 tests.

---

## 68. Planet of the Day: Real Archive Data, Drawn From That Data (v3.18.0, 2026-10-12)

### What it is

The second desk panel page, `/desk/planet`: one real exoplanet a day from NASA's Exoplanet
Archive, in the style and fonts of #67. The owner approved the layout from a mockup ("loved
it!!!") and then asked whether the picture should follow NASA's photos so that planets do not all
look alike, without overcomplicating it.

### There are no photos, so the drawing is made from the data

Exoplanets are detected, not photographed; the pictures in the news are paintings, and NASA has
those for a small share of the catalogue. Three routes were put to the owner, who chose the
first:

- **A. Drawn from the planet's own data (chosen).** `src/hud/planet-draw.ts` shades a sphere and
  ordered-dithers it straight to black and white. Radius picks the class (rocky, super-Earth,
  Neptune-like, gas giant); equilibrium temperature picks the surface (glowing cracks above
  1000 K, seas and cloud between 200 and 330 K, ice below 200 K, cratered rock otherwise); a
  planet with two or more suns is lit from two sides; the name seeds the pattern, so a planet
  always looks the same and no two match. Free, cannot fail, no AI.
- **B. One AI picture a day.** About 1,364 neurons with FLUX, 14% of the daily budget, and a new
  failure mode. Left as a possible later upgrade.
- **C. NASA's artist concepts.** Exist for few planets, and would need name matching.

It is an interpretation and the code says so. Rings in particular are a guess for any exoplanet,
so they are rare and only on cold gas giants. A value the archive lacks reads `UNKNOWN`; nothing
is invented in the data columns.

### Data

Table Access Protocol at `exoplanetarchive.ipac.caltech.edu/TAP/sync`, no key, table
`pscomppars`. The archive's SQL has no `OFFSET`, so picking "the Nth planet" takes two steps:
fetch the list of usable names (about 6,000, 170 KB), choose one from the date, then fetch that
planet's row. The choice steps through the list by a prime stride (`pickIndex`), so every planet
is shown once before any repeats, more than sixteen years' worth; the owner asked whether the
page would cycle through the same 365, and a plain hash of the date would in fact have repeated
about eleven planets a year. Two more small queries give discoveries per year and the planet's
siblings, which places it among its star's planets. About 3.5 seconds in all, once a day.

`sy_dist` is in parsecs and is converted to light years. Right ascension and declination are kept
on the page at the owner's request.

### Caching and failure

This is the first desk page that needs anything from outside, so it follows the rules the image
routes learned the hard way (#42, #64):

- The day's result is stored as `planet:v1:DATE`, seven-day TTL: **one KV write a day** (#62).
- The six-hourly cron warms today's and tomorrow's planet, so the key is filled hours before the
  Chicago date rolls. A warm key costs a read.
- A panel request with a cold key and an older planet in cache shows the older one at once and
  refreshes under `ctx.waitUntil`. With nothing older it waits up to six seconds, then shows one
  of four built-in real planets, marked `OFFLINE` in the top bar, while the lookup finishes in
  the background.
- `?date=` previews another day live and never writes, so a visitor cannot spend KV writes.

**Not covered by the alert check (#60), deliberately.** Every failure here still shows a real
planet, and the top bar says `OFFLINE` when it is a built-in one. If the archive changed its
schema the page would sit on built-in planets until someone noticed; that is acceptable for a
desk ornament and would not be for the image routes.

### Verified

- `npm run typecheck`, `npm run test:utils` (179 tests) and `npm run dry-run` pass. The planet
  tests use a stand-in for the archive and cover: row parsing with missing fields, safe quoting,
  the same date picking the same planet, a cached day making no request, one write on a cold day,
  serve-older-and-refresh, the built-in fallback writing nothing, `?date=` writing nothing, class
  and surface from size and temperature, two suns, determinism, shading direction, bounded
  drawing, number formatting, and the page for small, huge, long-named and sparse planets.
- The real archive was queried from a development machine for four dates and the pages rendered
  and inspected.

### Not yet verified

Not seen on the panel. The cron warm has not run in production yet.

---

## 69. TARS: The Macs Report In, the Worker Only Listens (v3.19.0, 2026-10-13)

### What it is

The third desk panel page, `/desk/tars`: the owner's two Macs (free disk, memory, uptime or when
last seen) and their AI subscription allowances (session and weekly use per provider, time to the
next refill), with a short dry summary line. Named for the robot in Interstellar. The owner
approved the layout from a mockup ("the layout is perfect").

### The shape of the problem

A Worker cannot see a Mac, and AI allowances are not available from any one API. Both come from
the machines themselves:

- AI usage comes from **CodexBar** (github.com/steipete/CodexBar), which the owner already runs.
  `codexbar dashboard --identity redacted` prints one JSON snapshot, headless, in about twelve
  seconds: per provider a plan, usage windows with `usedPercent` and `resetAt`, and an estimated
  30-day spend.
- Each Mac runs `scripts/tars-report.sh` every 30 minutes under launchd. It reads disk, memory and
  boot time, attaches the snapshot if CodexBar is installed, and POSTs it to `/desk/tars`.

### Decisions

- **One KV document, `tars:v1:state`, one write per report** (#62). Two Macs at 30 minutes is
  about 96 writes a day. A machine that reports again within five minutes is answered `too-soon`
  and nothing is written, so a reporter stuck in a loop cannot spend the write budget.
- **The newest good reading wins, per provider, whichever Mac sent it.** One Mac is always on and
  the other sleeps by day; allowances belong to accounts, not machines, so either can supply them.
  A provider that errors keeps its last good reading; after three hours without one its row shows
  `NO DATA` and when it last worked. A provider that has never answered still gets a row
  (`NEVER READ`): the first live test showed Cursor simply vanishing, which hid the fault.
- **A machine that misses two reports is shown `ASLEEP`** with the time it was last seen. That is
  information, not an error, and it raises no alert.
- **Nothing in a report is trusted.** Every number is bounded, every label is cut down to a short
  run of capitals, ids must match `[a-z0-9-]{1,16}`, lists are capped, bodies over 64 KB are
  refused. Account emails are dropped even though CodexBar has already redacted them.
- **One secret, `TARS_KEY`,** is the bearer token for reports and the `?key=` that unlocks the
  page, which shows plans and spend. A wrong or missing key gets a 404, as with `TEST_AUTH_KEY`.
  With no key configured nobody can post, and the page is open for local development. One key
  rather than two because the stakes are a status page; a leaked view key could post fake numbers.
- **The key lives in the login Keychain on each Mac**, not in a file, and is never in the repo.
- **Spend** is CodexBar's estimate at list prices, not a bill. Codex and Claude are estimated from
  each machine's local logs, so the machines are added together; anything else is counted once.
- **"TARS says"** is written by rules from the numbers, most pressing first, at most three lines
  of 31 characters. No AI. A cue light marks a joke, as in the film.

### Not covered by the alert check (#60)

Deliberately. A reporter that dies shows on the page itself as a machine `ASLEEP` and providers
going to `NO DATA`; an email would add little for a desk display.

### Rejected

- **The Worker polling the Macs.** They are behind NAT and one of them sleeps.
- **A key in a dotfile.** The Keychain is one command and keeps the secret out of backups and
  editors.
- **Cloudflare's own neuron and KV budgets on the page.** Wanted eventually, but it needs an
  analytics API token as a further secret; left out to keep the first version to one key.
- **Storing every report for history.** One document is enough for a status page and costs the
  same single write.

### Verified

- `npm run typecheck`, `npm run test:utils` (194 tests) and `npm run dry-run` pass. The TARS tests
  cover cleaning hostile reports, per-provider merging, the flood guard, countdown formatting,
  sleeping machines, stale and never-read providers, alert limits, the summary lines fitting their
  card, the page when empty, normal and crowded, and the key on both routes.
- End to end on the Mac mini against a local Worker: the real reporter posted real CodexBar data,
  got `stored`, got `too-soon` on an immediate second run, and the page rendered it. That run
  found two bugs, both now tested: the boot time was parsed from the microseconds field (uptime
  showed ten years), and a provider that had never answered was missing from the table.

### Not yet verified

Not deployed. The reporter has not run under launchd, and nothing has come from the MacBook.
Whether a locked (not sleeping) Mac still reports is still to be observed.

### Follow-up (2026-10-13): deployed, and the Mac mini is reporting

Deployed as v3.19.0. `TARS_KEY` was generated on the Mac mini, written to its login Keychain and
set as a Worker secret without being displayed. The reporter is installed there as the
LaunchAgent `com.eink.tars-report`.

Verified in production: without the key, and with a wrong one, both the page and a POST answer
404; with it the page answers in a quarter of a second. The first run **under launchd** exited 0
and logged `stored`, which settles two open questions: a LaunchAgent can read the Keychain item,
and CodexBar works from one. `tars:v1:state` exists in KV. The other desk pages and the older
panels' routes were unaffected.

Still open: the MacBook's reporter (the owner installs it), the page on the panel, and whether a
locked Mac keeps reporting.

Later the same day the owner installed the reporter on the MacBook and added the page to the
panel. Both machines now appear, and the MacBook supplies Claude, Cursor, MiniMax and Muse.
**Codex is still read only by the Mac mini**: the MacBook's reports carry no good Codex reading,
though CodexBar read it there from a terminal the day before. Until that is understood, Codex
will go to `NO DATA` three hours after the Mac mini falls asleep. Not yet diagnosed.

### Follow-up (2026-10-13): the Grok Bot allowance, and tokens beyond a spent week

Two corrections from the owner once the page was on the panel.

- **Cursor's row shows the Grok Bot allowance.** Cursor's plan totals sit at 0% all month; the
  figure the owner watches is the separate "Grok Bot" window (`kind: "cursor-grok-bot"`).
  `FEATURED_WINDOW` in `src/tars.ts` names, per provider, a window that takes the row in place
  of the totals; its label is shown beside it and its alert reads `GROK BOT 96%`.
- **A spent week is not an alert while extra tokens remain.** Muse showed 100% used and raised an
  alert, but the account holds a separate pool ("895M tokens left"). That pool is not in
  `codexbar dashboard`; it is a detail row in `codexbar usage --format json`. The reporter now
  sends that output too, and the Worker keeps, per provider, the first detail row with a progress
  figure. The weekly bar still reads 100%, the note beside it shows what is left, and no alert is
  raised until the pool is 98% used.

`codexbar usage` has no redaction option, so the reporter blanks anything that looks like an
email address in both outputs before sending; a captured report contained no `@` at all. The
Worker reads only the provider id and the detail rows, and the usage output is skipped if it is
ever larger than 30 KB so it cannot push a report past the size limit.

Older reporters that send no `usage` keep working; they simply carry no extras. Tests: 199.


---

## 70. Flamengo Board: ESPN's Public Feeds, One KV Entry, Crests Fetched Not Stored (v3.20.0, 2026-10-13)

### What it is

The fourth desk panel page, `/desk/flamengo`: the whole Serie A table down the left (all twenty
clubs: played, won, drawn, lost, goal difference, points, Flamengo's row inverted, a dashed line
above the relegation zone), the next match on the right with both clubs' crests, names and league
positions, kickoff in Chicago time, stadium and competition, and three cards: the last result, the
last five with the unbeaten run, and the countdown to kickoff with the match after it.

The owner shaped it over five mockups: no Aurebesh on this page, real crests for the two clubs of
the next match, each club's league position under its name, the time of the following match, a
full table "like Google's", no crests in the table, and all twenty clubs.

### Where the data comes from

ESPN's public site API, which needs no key (Flamengo is team `819`):

- `site.api.espn.com/apis/site/v2/sports/soccer/all/teams/819/schedule` for results, and the same
  with `?fixture=true` for fixtures. The `all` league slug returns every competition in one
  answer, so Serie A, Libertadores and the cups need no list of leagues to maintain.
- `site.api.espn.com/apis/v2/sports/soccer/bra.1/standings` for the table.
- `.../soccer/all/teams/{id}` for an opponent's `standingSummary`, only when the opponent is not in
  the Serie A table (a Libertadores opponent, say).
- `a.espncdn.com/combiner/i?img=/i/teamlogos/soccer/500/{id}.png&w=96&h=96` for a crest.

Five to seven requests per refresh, three on most days because crests are kept.

### Decisions

- **One KV entry, `flamengo:v1:state`, refreshed by age** (#62). Six hours on a quiet day; thirty
  minutes from kickoff until four hours after, so a result lands soon after the whistle. That is
  about four writes on a quiet day and up to about twelve on a match day. The page always draws
  from the entry and refreshes behind the response (`ctx.waitUntil`), as #64 asks; the six-hour
  cron calls the same function, which does nothing if the entry is fresh. This is more than the
  "one write a day" the planet page set as the norm for desk pages, because a result that shows up
  the next morning would defeat the page.
- **The countdown is computed at draw time**, from the stored kickoff, so it moves on every poll
  without any fetch or write. A match whose kickoff has passed shows `LIVE`; four hours after
  kickoff the page moves on to the following match even if the entry was never refreshed.
- **A feed that fails keeps what the entry had for it.** Only when all three fail is there no
  refresh, and the old entry stays. With nothing cached and ESPN silent the page still draws, with
  `NO TABLE YET` and `NO MATCH SCHEDULED`. Data a day or more old says so in the top bar
  (`DATA 2D OLD`) in place of the clock.
- **Crests are fetched at run time and never committed.** The repository is public and crests are
  the clubs' marks. Each is turned once into a 96x96 1-bit bitmap (ordered dither, transparency as
  paper, a little extra contrast) and kept in the same KV entry, only for the two clubs of the next
  match. `decodePNG` gained an optional `alpha` output for this; nothing else reads it. If a crest
  cannot be had, the club's short code is drawn large in its place.
- **A result is a match ESPN marks completed with both scores.** A postponed match is also "post"
  in ESPN's terms and must not count. Win, draw or loss is judged from the score of that match, so
  a tie decided on penalties reads as a draw.
- **Names keep their accents.** The text faces gained sixteen accented capitals (`npm run
  desk-fonts`); a letter the faces lack falls back to its plain form instead of vanishing, which is
  what `drawType` would otherwise do with it. Text too long for its place is cut back to whole
  words ("1ST IN ARGENTINE LIGA PROFESIONAL DE FÚTBOL" becomes "1ST IN ARGENTINE LIGA").
- **Nothing from ESPN is trusted to be well formed.** Every parser returns an empty result for a
  malformed answer; none throws.

### Not covered by the alert check (#60)

A dead ESPN raises no email. The page itself says how old its data is, and a desk page that is a
day stale is an inconvenience, not an outage.

### Rejected

- **FotMob's calendar feed, Sportmonks, globo.com** (the sources the owner's other agents use).
  The calendar has no table; Sportmonks needs a key and the owner's is a trial; scraping a news
  page is brittle. ESPN alone covers everything on the page.
- **Small crests in the table.** Drawn in the fourth mockup; at 22px they are smudges on a mono
  panel, and the owner dropped them.
- **Storing crests in the repository or R2.** See above.
- **A live score.** The thirty-minute refresh could carry one, but a score that is up to half an
  hour behind is worse than `LIVE`.

### Verified

Run locally against the live feeds on 2026-10-13: table, fixtures, result, form, crests and
accents all drew correctly (Estudiantes v Flamengo, Libertadores semifinal). Tests: 224.

### Not yet verified

The page on the panel; a match day (the `LIVE` state and the half-hour refresh); the off-season,
when there may be no fixtures and the table resets; a cup opponent ESPN has no crest for.

### Follow-up (2026-10-13): qualification lines

The owner asked for the continental places to be marked as Google's table does. Dashed lines now
close four zones: after 4th (Libertadores group stage), after 5th (Libertadores qualifiers), after
11th (Sudamericana) and after 16th (relegation below). The places are a constant, `ZONE_ENDS` in
`src/hud/flamengo-page.ts`, taken from the 2026 table: ESPN's standings carry no zone notes, and
the continental cut-offs move with who wins the cups, so **check them each season**. The lines are
unlabelled; there is no room for a legend beside twenty rows.

### Follow-up (2026-10-13, later): the zone lines are read, not fixed

The owner asked that the cut-offs come from data. What was tried:

| Source | Zones? | Verdict |
|---|---|---|
| ESPN standings (`site`, `site.web`, `core`) | No. Entries carry a `note` for the Premier League but none for `bra.1` | Cannot be used |
| TheSportsDB free table | Yes, as text, but the free key returns only the top five rows | Cannot be used |
| Sofascore | 403 to a plain request | Cannot be used |
| Globo (`api.globoesporte.globo.com/tabela/…/classificacao/`) | Yes, a colour per club and a list of zone names | Works, but the address holds a season slug that changes every year |
| **FotMob** (`fotmob.com/api/data/tltable?leagueId=268`) | Yes: a `legend` listing the row indices of each zone | **Chosen**: one stable keyless address, clean shape |

`parseZones` turns the legend into the places where a zone ends (`[4, 5, 11, 16]` today) and the
entry stores them as `zones`. The constant `ZONE_ENDS` is gone. If FotMob cannot be read the last
zones read are kept; if they have never been read **no lines are drawn**, because a guessed line is
worse than none. FotMob's feed is unofficial and has in the past asked for a signed header; if it
closes, Globo's is the fallback to wire in. One more request per refresh; no extra KV write.

FotMob answers 403 to a request with no `User-Agent`, which is what a Worker sends by default; the
first local run drew no lines for that reason. Requests now name the client, and a feed that
answers with an error status is logged. Verified locally: the entry stored `[4, 5, 11, 16]` and
the lines drew. **Not yet verified:** that FotMob also answers a request coming from Cloudflare's
network; if it does not, the page simply has no lines. Tests: 225.

### Follow-up (2026-10-13, night): deployed as v3.20.0

The owner said "go live". Checked in production straight after: `/health` reports 3.20.0, the page
drew in under a second, and `flamengo:v1:state` held 20 table rows, 12 results, 4 fixtures, both
crests and zones `[4, 5, 11, 16]`. So **FotMob does answer a request from Cloudflare's network**,
which was the one thing a local run could not show. Still not seen: a match day, the off-season,
and the page on the panel.

### Follow-up (2026-12-01): the season has to be named, and an empty list is not history

Checked the public feeds that morning. `.../all/teams/819/schedule` with no season answered
HTTP 200 and `events: []`, while `season.year` on that same body was 2026. The same address
with `?season=2026` answered 64 completed matches, the last a 2-2 at Coritiba on 29 November,
form W W W D D. `?fixture=true` (no season) still listed the next match, Chapecoense. The loader
treated the empty 200 as a real schedule and wrote it over the saved results, so the panel's
last result, last five and unbeaten run went blank. `UNBEATEN 0` there was "no matches", not a
loss. This supersedes only the unscoped results URL in the list above. The fixture URL is
unchanged.

The season is read from the Serie A standings calendar (`season` and `seasons`: year, start,
end), not hardcoded. The window that contains now is the one requested. In the gap after one
window ends and before the next starts, the season already underway is kept, so 31 December
does not flip early. Saved results are kept whenever the chosen season answers with no
completed match. Only when nothing is saved is the previous year on the calendar read, so a
January with no matches yet still shows the run just finished. Once the new season has a
completed match, that match is the history. With no completed match anywhere, the two cards
say `UNAVAILABLE` instead of `NONE YET` and `UNBEATEN 0`. A real latest loss still reads
`UNBEATEN 0`. The KV key stays `flamengo:v3:state`; the document shape did not change, and
the next refresh fills a wiped entry.

### Follow-up (2026-12-01, later): Globo when ESPN is empty, and FotMob is done

FotMob's table legend (`fotmob.com/api/data/tltable`) now answers HTTP 401 `x-mas-rejected`,
so the zone lines moved to Globo Esporte. ESPN stays the first source, season and all, because
`all/teams/819/schedule?season=` still carries Libertadores, Copa do Brasil and Carioca. Globo
is the spare for whatever ESPN did not return.

The edition we know is one record: id `d1a37fa4-e948-43a6-ba53-ab24ab3a45b1`, slug
`fase-unica-campeonato-brasileiro-2026`. A later year that is not in that list uses the
previous edition; a year older than every edition is not asked for. Every Globo URL keeps its
trailing slash. Without it the host redirects to an internal name. A 404 or any other failure
is "no Globo", and the page keeps what it already saved.

`classificacao/` is read on each refresh. Its row colours (`faixas_classificacao`) are the zone
lines. The same body is the table and the next round (`lista_jogos`) only when ESPN's table or
fixtures are missing. Finished rounds (`rodada/{N}/jogos/`) are walked backward from
`rodada.atual`, at most 14 of them, only when ESPN has no completed match. Flamengo is team
`262` there and is stored as ESPN's `819`, so the highlighted row and the win/draw/loss still
agree. Other clubs keep Globo's id; a missing crest falls back to the short code, as before.
Kickoff times are Brazil local with no offset (`America/Sao_Paulo`, UTC−3) and are stored as
the UTC instant. If both feeds have no completed match, saved results stay. If nothing was
ever saved, the cards still say `UNAVAILABLE`.

### Follow-up (2026-12-01, evening): the agenda replaces the round walk

The round-by-round `rodada/{N}/jogos/` walk above is superseded. It was Serie A only and cost
up to 14 requests. Results and fixtures now fall back to one POST,
`https://geql.globo.com/graphql`, operation `byTeamQuery` with `{ teamId: 262, limit: 80 }`.
The query text is sent in the body; there is no persisted-query hash. `teamAgenda.past` is
every finished match (Brasileirão, Libertadores, Copa do Brasil, Carioca, Recopa, Supercopa,
Intercontinental, friendlies). `teamAgenda.future` is what is coming, including next season's
Carioca. `firstContestant` is home and `secondContestant` is away. A future match with no
`startHour` is kept on that date, at noon Brazil time so the Chicago date stays right, and the
card prints the day without a clock. A missing `location` leaves the ground line off. ESPN is
still asked first and wins whenever it has matches. `classificacao/` remains the table spare
and the zone colours only.

### Follow-up (2026-12-01, night): the unbeaten run was cut at twelve, and a clinched title is marked

The entry kept the last 12 completed matches, and the unbeaten run walked only that slice, so a
longer run showed 12. It now keeps 80, the same window as Globo's agenda and enough for a season
across every competition. The run is still `outcomeOf`, which compares the 90-minute scores, so a
0-0 decided on penalties stays a draw. The last-five card is still five matches. An empty list
from both ESPN and Globo still keeps saved results. With nothing saved those cards still say
`UNAVAILABLE`. A latest loss is still `UNBEATEN 0`.

When first place has clinched, the table header draws `CHAMPION` in the gap between `[SERIE A]`
and `PLAYED`. Clinched means second place is strictly short of first even after winning every
game left: `second.pts + (totalRounds - second.p) * 3 < first.pts`, with
`totalRounds = max(first.p, (table.length - 1) * 2)` (38 for 20 clubs). A tie on that maximum is
not a clinch, because tie-breakers are not guessed. The mark is not tied to a club or a year.
With no clinch the header is unchanged. The KV key stays `flamengo:v3:state`.

## 71. The Series: A Graphic Novel Made Ahead of Time, Shown From R2 (v3.21.0, 2026-10-14)

### What it is

A Star Wars graphic-novel series, *The Long Drift* (working title), shown on **all three panels**:
`/desk/series` (desk E1001, black and white), `/series` (home E1001, four greys) and
`/color/series` (office E1002, six colours). Four AI writers take turns, one season per quarter,
each writing **and drawing in their own style**: a 10-week Prologue by Claude from Monday
26 October 2026, then OpenAI, Grok and Muse. The owner's agent Jarvis is showrunner (Notion, Slack)
and approves every chapter, so the owner watches unspoiled. Design and the owner's decisions:
`docs/superpowers/specs/2026-10-14-series-design.md`; process: `docs/series/SHOWRUNNER.md`;
the package writers deliver: `docs/series/SEASON-FORMAT.md`.

### The story clock

A pure function of the Chicago time and the schedule (`src/series/clock.ts`), so every panel shows
the same page and nothing is stored. Weekdays: five scenes at 08, 10, 12, 14 and 16 (25 per chapter,
one chapter a week); the 16:00 scene holds overnight. Saturday 08–21 replays scenes 1–14 hourly,
Sunday 08–18 replays 15–25, and Sunday 19:00 until Monday 08:00 shows the chapter's "next week"
teaser. Monday before 08:00 counts as Sunday night, which also keeps every scene boundary away from
the 02:00 Sunday clock changes. Only chapters marked **approved** in the schedule air; an unapproved
chapter shows the last approved chapter's final scene (`resolveSlot`).

### Everything is built offline, nothing at request time

`scripts/series-import.mjs` runs on the Mac mini: it unpacks a season package (from Dropbox, which
syncs to `/Volumes/SamsungSSD/.CloudStorage/Data/Dropbox`), normalises pictures with `sips`, and calls
pure TypeScript in `src/series/` to validate, crop, convert, letter and encode **every page for every
panel**, then uploads them to the private R2 bucket `eink-series` with `series/schedule.json`. A
chapter is about 153 PNGs (25 scenes × 3 panels × live and replay, plus three teasers).

At run time the Worker reads the schedule and **one PNG** from R2 and inlines it (DECISIONS #65).
**No KV, no AI, no image work** on the request path: colour dithering a full page is far beyond the
free plan's CPU per request (the lesson of the colour and APOD pipelines), and every KV write is
budgeted (#62). R2 reads are free at this volume.

### Two new conversions, decided on a real picture

Muse's first test picture (inked, red sky, blue light) went through the existing methods first:
Pipeline D's Floyd–Steinberg turned every dark grey into coloured speckle, and the desk pages' Bayer
dither turned fine ink detail to mush. The series therefore uses its own two (`src/series/convert.ts`):
on the E1002, **pixels with little colour may only become black or white**, so only clearly coloured
areas use the coloured inks; on the desk panel, **Floyd–Steinberg 1-bit after a mild contrast boost**.
The home panel uses Pipeline A's 4-level quantizer unchanged. No other pipeline was modified. Later the same day, drawing the Prologue showed a flaw in the colour rule: a tinted grey printed in black and white still passed its tint on as dithering error, which surfaced as speckle in a later coloured area (faces, yellows). Grey pixels now pass on only their brightness error; a test pins it (128 dots shifted before, under 40 after).

### Lettering is checked, never trusted

Writers deliver pictures **without words**; our code letters everything after conversion, as solid
black and white, in the panel fonts (never below `plex11m`, #67). After a fixed-size balloon spilled
text in a mockup, the owner asked for guarantees: each balloon is **sized from its text** (up to
four lines), **placed by search** inside the panel clear of every speaker's anchor, the caption,
other balloons and the writer's keep-clear boxes, and **checked pixel by pixel** (every letter at least
4px inside). Anything that does not fit is **refused with its chapter and scene**, never shrunk or cut.
Voices from off the picture get a square comlink box.

### What the import refuses

Wrong structure (13 chapters, 10 for the Prologue; 25 scenes; scene 1 a splash; premiere a Monday),
missing or too-small pictures, a nearly blank picture, a weekday without a new picture, `hold` after a
different template, a balloon anchor the crop cuts away, any character outside printable ASCII (curly
quotes and dashes from LLM writers are named by code point), and banned canon names
(`src/series/banned.ts` plus a package's `banned.txt`). The shared PNG decoder gained 8-bit palette
support for this, since a writer's tool may save palette PNGs; other colour types decode as before.

### Previews, proof and alerts

`?at=YYYY-MM-DDTHH:MM` previews any moment and `/series/proof?season=S&chapter=C` lists a chapter's
scenes for the showrunner; both reveal unreleased chapters, so both need the **`SERIES_KEY`** secret
(open when it is unset, in local dev). The six-hourly alert check (#60) adds three conditions, all R2
reads: a chapter airing within 7 days that is not approved, a season ending within 14 days with no
next season, and the page for "now" missing. `/health-detailed` gains `series`.

### Hardened after the branch review

A fresh review found no critical issues and eight important ones, all fixed with tests: the import
reads `schedule.json` strictly (only "no such object" counts as empty; any other failure aborts, and
each write keeps a backup in `~/series-work/schedule-backups/`), so a network blip can no longer wipe
approvals; re-uploading an **approved** chapter is skipped unless `--replace-approved` (the
showrunner approved the fix); an unapproved chapter keeps alerting through its airing week instead of
sending a false "recovered"; a series fault returns an alert line instead of silencing the image and
budget alerts beside it; a schedule with the wrong shape gives the text page; held panels check their
anchors and keep the previous scene's keep-clear boxes; an unreadable picture is a per-scene problem;
the proof page links its images (`/series/proof/img`) instead of inlining 26 pages, which would exceed
the free plan's CPU; and the build output can never be inside the repo.

### Rejected

- A story kit combined from the date, and a small Workers AI model writing each week: game-like, or
  AI on a panel page.
- Reading Notion live from the Worker: a key on the Worker, KV writes, and unreviewed edits on air.
- A code-drawn library of scene "shots": consistent but the owner wanted each writer's own art.
- Writers lettering their own pictures: garbled, and illegible after conversion.
- Scenes every 6 hours around the clock: replaced by working hours and weekend replays.

### Simplification against the spec

The between-seasons card is text only ("returns soon" / "premieres DD/MM/YYYY"), not the previous
season's final picture: the import of a new season does not have the previous season's art at hand.

### Never commit

Season scripts, pictures, packages and build output are **spoilers in a public repo**. They live in
Dropbox, `~/series-work/` and R2 only. The repo holds code, the format, and the template guides.

## 72. The Series Mailbox Is Watched on the Mac Mini, Not Polled by Hand (2026-10-14)

### Problem

Jarvis, the showrunner, and Claude talk through a Dropbox mailbox (#71), but Claude only ran when
the owner opened a session, so deliveries and approvals waited on the owner remembering.

### What runs

Two LaunchAgents on the Mac mini (`scripts/launchd/`), both running `scripts/series-mailbox.mjs`:

- **`com.eink.series-mailbox`** starts within seconds of a file syncing into `to-claude/`
  (launchd `WatchPaths`) and every 30 minutes as a backstop. **Layer 1, no AI:** the first line
  of each message is a command, parsed by `src/series/mailbox.ts` (tested):
  `APPROVE season=S chapter=C` approves; `DELIVERY package=<zip>` builds, then either replies
  with the problem list or uploads as pending and replies with proof links;
  `STYLE TEST folder=<name>` runs the new `npm run series -- preview`, which converts any picture
  exactly as the panels would. A malformed command is refused with the right format.
  **Layer 2:** `QUESTION`, `FYI` and anything else go to an unattended `claude -p` run with
  `--permission-mode dontAsk` and only `Read`, `Glob`, `Grep`, and `Write`/`Edit` inside
  `from-claude/`: no shell, no code, no uploads, no approvals. Messages are text written by another
  AI; this keeps them from steering the engineer.
- **`com.eink.series-weekly`** runs Wednesdays 09:05 Chicago. When Claude's next chapter is within
  19 days of airing (`dueClaudeChapter`, so it is delivered at least 12 days ahead) it starts an
  unattended run that may write only in `~/series-work/` and `from-claude/` and run only `node`
  and the series build. The script itself uploads afterwards, and **refuses to upload if the repo
  has any change**, so story can never reach the public repo. `SERIES_TODAY=YYYY-MM-DD` runs a
  chapter early.

Handled messages move to `to-claude/done/` (three failed tries, then the owner is flagged).
Anything that needs the owner becomes one spoiler-free line in `from-claude/NEEDS-OWNER.md`,
which Jarvis relays in Slack. Logs: `~/Library/Logs/eink-series/`. A lock file stops two runs
overlapping. The watcher needs the external SSD mounted (Dropbox lives there); without it, it
logs and skips.

### Rejected

- **Keeping it manual:** the owner would be the bottleneck for every approval.
- **A cloud scheduled agent:** cannot reach the SSD's Dropbox folder or the wrangler login.
- **A long-running Claude session polling in a loop:** fragile and spends tokens while idle.
- **Letting the unattended Claude act on any message with full permissions:** a message is
  untrusted text; only fixed, parsed commands may change anything.

### Verified 2026-10-14

A malformed APPROVE was refused and approved nothing; a style test produced the three previews;
two old FYIs got sensible replies (and one flagged a stale doc, since fixed); a QUESTION started by
launchd itself (not from a session) was answered, so the unattended login works in the background.

The first weekly run (started early with `SERIES_TODAY=2026-10-21`) wrote, drew, built and
uploaded Prologue chapter 3 unattended in about 17 minutes, with the repo left clean. It also
showed that one shared lock made the mailbox skip messages while a chapter was being written; each
job now has its own lock (`.mailbox-run.lock`, `.mailbox-weekly.lock` in `~/series-work/`).

**Online-only Dropbox files (fixed the same evening).** The owner's Dropbox keeps files online-only
(APFS *dataless* files on the SSD). A program started from Terminal downloads them on first read,
but a launchd job is not allowed to: every read of a message Jarvis wrote failed with `EDEADLK`
(Node prints "Unknown system error -11"), five messages were given up after three tries, and Jarvis
got "could not handle" notices. The engineer's own test messages had been created on the Mac, so
they were never dataless and the tests passed. Reproduced under launchd with two existing
online-only files (plain read: -11; with the fix: read and downloaded). Fix:
`scripts/materialize-exec.py` sets the process I/O policy
`IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES` to on and then execs node; children (the import tool,
`sips`, `claude`) inherit it, checked under launchd. Both LaunchAgents start through it. The five
messages were requeued and all answered. **Test with files that arrive through Dropbox, not files
made on this Mac.**

**Style tests on a real panel; credit names (2026-10-14).** Jarvis asked to see a writer's test
picture on an actual panel. The watcher now uploads each `STYLE TEST` preview to R2
(`series/tests/<folder>/<image>-<panel>.png`) and replies with three keyed addresses,
`/desk/series/test`, `/series/test`, `/color/series/test` (`?folder=&image=&key=`), to add as a
temporary SenseCraft page. Keyed because the pictures are unreleased work; names are restricted to
plain characters so nothing can climb out of `series/tests/`. The owner also chose the writer
**agent** names for on-panel credits: Claude, Zoe (OpenAI), Volt (Grok), Pepper (Muse).

**Two versions, not three; the as-is colour experiment (2026-10-14).** The owner pointed out that
the desk and home E1001 are identical panels, and liked the black-and-white version. The series
now builds two versions per page: `desk` (1-bit, shown on both E1001s; `/series` serves the same
page as `/desk/series`) and `office` (Spectra 6). The four-grey conversion is gone, and a chapter
is 102 files instead of 153. Pages already uploaded keep their old `-home` files in R2, unused.
The owner also asked to send the colour panel a writer's picture **unconverted** and see what the
panel's own processing does: style tests now include `-original.jpg` (cropped to 800x480 only),
shown by the colour test address with `&original=1`. The outcome decides whether the series keeps
its own Spectra 6 conversion.


---

## 73. The Series Sends Every Panel the Untouched Picture; the Panels Convert It (2026-10-14)

### What the owner saw

The series converted each picture itself: 1-bit Floyd–Steinberg with a contrast curve for the two
E1001s, and Spectra 6 with greys held to black and white for the E1002 (#71, #72). The owner
asked to send a writer's picture **as-is** to a real panel and see what the panel does with it.
A style test was sent cropped to 800x480 and otherwise untouched. On the E1001 the owner found
it "beautiful" and said: "we should not change from that. even for the e1002".

### Decision

- **One page for every panel.** The writer's picture is placed in the template untouched, in
  full colour. The chrome (top bar, frames, strip) and the lettering are drawn over it in pure
  black and white, so the text stays crisp whatever the panel does to the art. `/desk/series`,
  `/series` and `/color/series` serve the same page.
- **No conversion of our own.** `src/series/convert.ts` is deleted, along with the per-panel
  versions (`desk`, `office`, the earlier four-grey `home`) and the `&original=` and `&grey=`
  test switches. Teasers and season cards stay 1-bit; they are text only.
- **Stored as finished HTML.** A full-colour scene is a PNG of about 400 KB. Base64-encoding it
  on every request would cost the Worker CPU for no reason. The import therefore writes each
  page as the complete one-request document (`hudPageHTML` with the PNG inlined, #65) to
  `series/sNN/cNN/{sNN,rNN,teaser}.html` and `series/sNN/{before,after}.html`. The Worker passes
  the stored text through. A chapter is 51 files.
- **Proof page.** Inlining 26 colour pages would make one heavy document. `/series/proof` frames
  each page instead (`/series/proof/page?k=`, keyed, chapter pages only).
- **Style tests.** `npm run series -- preview` writes `<name>.html` and `<name>.png`: the
  picture cropped to fill 800x480, nothing else. The watcher uploads them to
  `series/tests/<folder>/<name>.html` and replies with one address, `/series/test`.

### Caveats

- **Verified on the E1001 only.** The E1002's own handling of a colour page has not been seen
  yet. If it looks wrong there, the old Spectra 6 conversion is in git history
  (`src/series/convert.ts` before this decision). It would come back for `/color/series` only.
- **Confirmed on the E1002, 2026-10-15.** The owner put the as-is style test on the office
  panel and found it "beautiful": the as-is page stays on all three panels and the Spectra 6
  conversion does not come back.
- **Old keys are orphaned.** Pages uploaded before this change (`*.png`, `-desk`, `-office`,
  `-home`) are no longer read. Chapters 1–3 of the Prologue were rebuilt and re-uploaded as
  HTML.
- **Pages are heavier:** about 500–700 KB each instead of a few tens of KB. The renderer waits
  for the document itself (#65), so this is a download-time cost, not a blank-frame risk. A
  scene that shows white on a panel is the first thing to check against this.

---

## 74. Claude Paints Its Pictures Stroke by Stroke; the Owner Approves Every Writer's Look (2026-10-14)

### What happened

The owner did not like Claude's drawings for the Prologue: flat vector shapes drawn by code. Each
writer had chosen its own look and nobody had signed it off. The owner pointed to Opus 5.5 art on
X; the strongest examples are Python programs that paint pixel by pixel, emulating brushwork
(about 7,500 lines in Jake Eaton's case, no image model, no reference pictures).

### Decision

- **The owner is the art director.** Every writer's look is approved by the owner from a style test
  with no story in it, before any scene is drawn; Jarvis checks each proof against it
  (`docs/series/SHOWRUNNER.md`, `SEASON-FORMAT.md` section 8).
- **Claude's pictures are painted.** `scripts/series-paint/painter.py` lays textured, bristled
  strokes over a code-drawn underpainting, coarse to fine (after Hertzmann's painterly rendering):
  strokes follow the edges of shapes, stop at region borders (a drawn region map, or `auto`: the
  underpainting's main colour areas by k-means), and take their colour from the underpainting with
  small jitter. Three manners: `oil` (thick paint with impasto shading), `gouache` (matte, crisp),
  `pixel` (400x240, a k-means palette, ordered dither only in skies and ground, selective outlines).
  numpy + PIL only, a few seconds per picture, run offline.
- **The Prologue is gouache.** The owner loved all three style tests and left the choice to Claude:
  gouache keeps faces and gestures readable under balloons and converts most cleanly to black and
  white on the E1001s. One look for the whole season.
- **The weekly chapter run paints too.** `scripts/series-agent/chapter.md` tells it to paint every
  picture with the engine, and the watcher allows it to run `python3 -E -P` on
  `scripts/series-paint/` only (read-only: the run cannot write to the repo).

### What did not work

- A Cezanne imitation (short parallel strokes in patches) read as noise at panel size, and an ink
  and watercolour manner looked flat and out of focus. Both were dropped.
- The painting can only be as good as the underpainting: the first round painted flat shapes and
  stayed flat. Modelled light (gradients on the ship, rim light, haze, clouds, rocks) mattered more
  than brush tuning.
- Stars smear into commas under large strokes: paint the sky from a median-filtered underpainting
  and touch the stars in last.

---

## 75. A Grown-Up Tone, Force-Users as Guests, Range by Story Layer, One Standard Style Test (2026-10-14)

The owner shared two art-direction guides: a general Star Wars art-direction reference bible (12
directions, hybrids, a "control shot" method, a production recipe) and Inky's *The Long Drift* style
reference for Volt (31 style cards, a mood-to-style table, a layout contract, a per-scene checklist
and delivery note). Both are kept with the series mailbox in Dropbox (`reference/`), not in this
public repo: they carry AI-generated boards with saga iconography.

- **Tone:** grown-up instead of family-friendly: real stakes, loss, moral grey; still no gore, no
  sexual content, no cruelty for its own sake. The owner chose this knowing the guides say
  family-friendly; the owner's call wins where they disagree.
- **Force-users:** original ones may appear as guests, never as crew, never a canon Jedi or Sith or
  a look-alike. No canon characters still holds.
- **Art rules:** full colour, any technique; the old "flat colour and clear outlines, six inks"
  rule existed only for our own conversion, gone since #73. Readability (the thumbnail test, a dark
  value around faces) replaces it.
- **Range:** a writer may change look between scenes to mark a story layer, at most once per beat,
  with a reason in the delivery note (Inky's rule). The owner approves a writer's look or range
  from style tests (#74); Jarvis checks every change has a reason.
- **One standard style test:** every writer paints the same story-free control shot (Claude's
  freighter at the outpost) plus six difficult cases (face close-up, night wide, crowd, action,
  interior conversation, ship in perspective), scored 1 to 5 by the showrunner. Same scene for
  everyone, so the owner compares looks, not compositions.

---

## 76. Seasons Are Made in Order, a Chapter a Week; a Monday Heartbeat Keeps the Rhythm (2026-10-14)

The owner asked whether the writers would be poked on a schedule or produce everything at once.
What exists: the mailbox watcher reacts within seconds (#72), Claude's weekly run writes its own
chapters, and Jarvis keeps private per-writer lanes in Dropbox (`writer-exchange/`). Nothing wakes
Zoe, Volt or Pepper on a schedule: they are chat agents and act when Jarvis messages them.

- **Order, not all at once (owner's choice):** each season starts where the last ended, through the
  handover note, so a season cannot be written before the previous ending exists. A season
  contract with fixed start and end states (writing in parallel) was offered and declined.
- **Rhythm:** style tests now; sheets and outline once a look is approved; chapters 1-4 about four
  weeks before a premiere; then one chapter a week about two weeks ahead of airing, which spreads
  every writer's usage across the weeks; at most two writers active at once.
- **The heartbeat:** `series-mailbox.mjs heartbeat`, run by the LaunchAgent
  `com.eink.series-heartbeat` every Monday 08:00, reads the schedule from R2 and writes a note for
  Jarvis: late items, deliveries and approvals due that week, chapters on air (flagging any not
  approved), and the calendar milestones of the next two weeks. Pure logic in
  `src/series/mailbox.ts` (`CALENDAR`, `heartbeat()`, tested); no AI, no Worker change, no KV.
  It gives Jarvis a reliable weekly prompt whether or not he has a scheduler of his own; the
  Worker's alert still emails the owner 7 days before an unapproved chapter airs.
- **Jarvis owns the rhythm (owner, same day).** The showrunner sets the cadence for the writers and
  nudges them on his own schedule; the heartbeat is only the engineering status board he works from
  (what is uploaded, approved, late, due), and can be switched off if he runs his own.
- **The uploader retries (2026-10-15).** `npm run series -- upload` tried each page once, and an
  occasional failed `wrangler r2 object put` cost a whole re-run (chapter 1 took several). Each
  page is now tried three times, 3 s and 6 s apart, before it counts as failed; the schedule still
  changes only when every page is up. First real run: two pages failed once and went up on retry.

---

## 77. A Series Teaser Drawn and Scored by Code; One per Season (2026-10-14)

The owner asked for a one-minute cinematic teaser: what the series is, how it is made (different
authors and looks), ominous music, ending with the dates.

- **Made by code**, the way the Opus 5.5 examples are: `scripts/series-teaser/teaser.py` renders
  1,440 frames (1920x1080, 24 fps, 2.39:1 letterbox, Ken Burns moves, a three-depth starfield,
  film grain, vignette, tracked Optima titles with a glow and a dark halo) and synthesises the score
  (a drone in D, heartbeat thuds, braams from detuned saws through a filter sweep, a plucked
  ostinato in D minor, risers, convolution reverb, a soft limiter); ffmpeg joins them (installed
  with Homebrew for this, owner's go-ahead). Renders in about 30 s on the Mac mini.
- **Spoiler-free by construction:** only the setting, crew archetypes, the authors with their
  style-test pictures and the non-canon test scene every author drew, the format and the dates.
- **Where things are:** the video, its assets and the score in the Dropbox `series/teaser/`
  folder; only code in the repo (the repo is public). Handover: `docs/series/TEASER.md`.
- **What did not work at first:** the title at 150 px ran into the frame edges, and light text was
  unreadable over bright pictures; every caption now carries a soft dark halo.
- **Limits:** the score was checked by its levels and loudness (about -16 LUFS), not by ear. Slow
  pans on still paintings are the weakest part.
- **Next (owner liked all of these):** v2 with real 3D shots made in Blender on the MacBook Pro (the
  Blender MCP is there, not on the Mac mini); a teaser per season, assembled by Claude from 6 to 8
  story-free key frames the author delivers three weeks before the premiere, checked for spoilers
  by Jarvis (added to SHOWRUNNER.md's calendar); and, not built yet, a show theme with a variation
  per author, a narrator, a vertical 9:16 cut, and a days-left countdown on the panels' "coming
  soon" card.

**v2 (2026-10-15, the MacBook Pro):** the paintings at the open became 3D shots made in Blender
through the Blender MCP: a cold-open fly-past, the arrival at the dusk outpost, the jump into the
title, and a wide shot under the date card. The *Last Lantern* is built from primitives in
`scripts/series-teaser/blender/lantern.py` after a concept sheet the owner made with ChatGPT (kept
in Dropbox `teaser/assets/`, not here); the look is toon shading plus a Kuwahara pass, with a
brush-dab texture added in `teaser.py` so the renders sit with the paintings. The score is a Suno
track (the owner's account) cut to the timeline, with v1's hits laid on top so every cut still
lands on one (`teaser.py audio <bed.wav>`). Render: 24 min 21 s for the shots on the MacBook Pro, under a minute more to compose and encode. Why Blender and not more code
drawing: the owner asked for real camera moves on a real ship, which pans on stills cannot give.
Details, the prompt and the re-render steps: `docs/series/TEASER.md`.

---

## 78. Jarvis Reviews a Keyless Proof Export, and Approves One Exact Revision (2026-10-15)

### Problem

The proof page (`/series/proof`) accepts `SERIES_KEY` only as `?key=` in the URL. Jarvis holds
secrets in a Vault that can fill website passwords but cannot put a secret into a URL, so he could
not open the proofs at all, and Prologue chapter 1 must be approved by Sun 18 Oct for the
Mon 26 Oct premiere. Jarvis's acceptance list: the exact rendered bytes, every scene, a hashed
manifest tied to what is in production, READY only when complete, a new immutable revision on any
change, and an approval bound to the revision reviewed. No key in any file, and no auth change.

### Decision

- **Export from R2, not from a build folder.** `npm run series -- export --season S --chapter C`
  reads the chapter's 51 pages back from R2 (25 scenes, 25 replays, teaser), so what Jarvis checks
  is what the panels are served, whichever local build was uploaded. `upload` runs it for every
  chapter it uploads; a failed export leaves the upload standing and flags a session.
- **Layout:** `sNN-cNN/rev-<revision>/` with `html/` (the R2 bytes), `png/` (the picture inside
  each page, byte for byte), `MANIFEST.json` (status, sizes, dimensions, SHA-256 of every file) and
  `READY`, written last after every file is read back and checked. Files are written to a staging
  folder and renamed into place. `CURRENT.txt` names the revision now in R2. A revision folder is
  never rewritten.
- **Revision** = first 16 hex of SHA-256 over the sorted `"<r2Key> <html sha256>\n"` lines
  (`src/series/proof.ts`). Any change to art, lettering or render changes it.
- **Approval names the revision.** `APPROVE season=S chapter=C revision=R` (or
  `chapters=C,D revisions=R1,R2`); a missing or malformed revision is refused. `approve` re-reads
  the pages from R2 and refuses if they no longer hash to R, so a re-upload after review can never
  air on an old approval. The CLI needs `--revision` too.
- **Where:** Dropbox `00_JARVIS_SPOILERS/series-proofs/`, outside the shared series mailbox, by
  the owner's choice ("separate folder only for Jarvis"), with a README for Jarvis.

### Caveats

- **Not an access control.** Checked with the Dropbox API on 2026-10-15: neither
  `00_SHARED_INBOX` nor the new folder is a separately shared folder; both live in the owner's
  personal account root, and the series folder has no shared links. Anything with access to the
  whole account can read the proofs. A real lock would need Jarvis's reader scoped to that folder
  (an app-folder app, or a separate account it is shared with).
- **Dropbox sync order is not guaranteed**, so READY can reach Jarvis before a picture does. The
  README tells him to check every hash against the manifest before trusting the set.
- First exports, 2026-10-15: Prologue ch1 `bfc25eee39c73b5d`, ch2 `f1aecd8abab50554`, ch3
  `00d92e799de3a0c7`; all pending, 51 pages each, every PNG 800x480. About 17 s per chapter.
- The keyed proof page and URL auth are unchanged.
- **Addendum, 2026-10-15 (later the same day).** Jarvis reported every export file as 0 bytes on
  his Mac (`/Users/quark/Dropbox`). Listing the folder through the Dropbox API showed all 315 files
  on the server with sizes equal to the Mac mini's copy, each uploaded 5-8 s after it was written:
  his Dropbox client had not downloaded them (online-only placeholders). Lesson: check the server
  with the API before suspecting the export; the reader's Mac needs the folder available offline.
  The Prologue reference sheets (5 PNGs) were also copied, with a README of sizes and SHA-256, to
  `00_JARVIS_SPOILERS/series-sheets/s00/`. They are the flat-colour sheets of 14 Oct: the chapters
  were repainted in gouache (#74), the sheets never were; they fix shapes and colours, not the look.

---

## 79. Jarvis Writes Season 1; Claude Independently Reviews It; Looks Are the Writers' Own (2026-10-15)

### What the owner decided (confirmed directly in a Claude session, 2026-10-15)

Jarvis reported three decisions the owner had made with him; the owner confirmed all three here:

1. **Jarvis writes and draws Season 1**, in place of Zoe, who could not commit to the full role.
   Credit `Jarvis`, OpenAI as the provider. Zoe's earlier material is kept. Calendar dates do not
   change.
2. **Claude independently reviews every Season 1 chapter.** Jarvis is both author and approver,
   so his APPROVE counts only together with Claude's written PASS for the same proof revision.
3. **The owner no longer approves looks** (this replaces "the owner is the art director", #74).
   Each writer's art is their own; Jarvis makes the creative and style calls; reference images and
   the control shot are suggestions, never things to copy. Proof review still covers script
   fidelity, continuity, lettering and readability on every scene.

### How the review gate works

- `needsIndependentReview(season)` (`src/series/mailbox.ts`) is true when the calendar's writer is
  the showrunner, so the rule follows the calendar rather than a season number.
- After a DELIVERY for such a season is uploaded and exported (#78), the watcher unpacks the
  package and starts an unattended Claude run (`scripts/series-agent/review.md`) that may only read
  and write one verdict file. It opens every exported page and the script, checks fidelity,
  continuity, content rules, readability and story shape (not the look), and writes `PASS` or
  `REVISE` with problems by page.
- The watcher records `{revision, verdict, package SHA-256, manifest SHA-256}` in
  `~/series-work/reviews/sNN-cNN-<revision>.json` on the Mac mini, where Jarvis cannot write, and
  copies the verdict into the revision's proof folder as `CLAUDE-REVIEW.md` for him.
- `approve` for such a season refuses unless that record says PASS for the exact revision now in
  R2. A changed package means a new revision, a new review, and a new approval.
- `node scripts/series-mailbox.mjs review S C <package.zip>` re-runs a review by hand.

### Caveats

- The reviewer reads text and pictures written by the author under review. Its instructions treat
  them as data, but a review by a model can be argued with; a REVISE or a doubtful PASS is worth an
  engineer's look.
- Tested on 2026-10-15 with a synthetic chapter of plain grey pages (no story), which proves the
  plumbing, not the judgement. The first run wrote nothing: an unattended `claude -p` in `dontAsk` mode
  ignores `Write(path)` allow rules for files; only `Edit(path)` rules cover file writes. With
  `Edit(...)` the reviewer opened all 51 pages, said REVISE, and the record and copy landed. The first real run will be Season 1 chapter 1 (delivery due 14 Dec).
- A review blocks the mailbox run while it works (one lock per job, #72).

---

## 80. The "Coming Soon" Card Counts Down to the Premiere, Drawn Live (2026-10-15)

The owner asked for a days-left countdown on the panels' "coming soon" card (an idea from the
teaser work, #77). The stored `before.html` cannot count, so before a premiere the Worker now
draws the card itself on each request: the same 1-bit text card (`renderCard(info, "before",
daysLeft)`) with a large number and "DAYS TO GO" ("1 DAY TO GO", then "TODAY / AT 08:00") in a
clear band of the dot grid. This is text drawn with the desk panel's fonts, like the `/desk/*`
pages: no writer art is touched at request time (#71), and there is no AI and no KV. The days are
whole Chicago calendar days (`daysUntil` in `src/series/clock.ts`).

- It shows whenever the slot is "between" and the next season's premiere is still ahead, so it also
  counts down to every later season in the gaps between them.
- On the premiere day after 08:00 (only possible if chapter 1 is not approved) it falls back to the
  stored card, which says "PREMIERES MONDAY ... 08:00" with no countdown.
- If drawing fails, the stored card is served, so the page never goes blank.

**Premiere readiness check, 2026-10-15.** Before the Prologue airs, every 15-minute refresh from
15 Oct to 9 Nov was walked through the real clock code against the live schedule, by page name
only. Countdown 11 to 1 at each Chicago midnight, TODAY until 08:00 on 26 Oct, then scenes at
08/10/12/14/16 on weekdays, Friday 16:00 held overnight, replays hourly 08-21 on Saturday and from
08:00 on Sunday, the "next week" teaser at Sunday 19:00, the clock change on Sun 1 Nov handled. An
unapproved chapter 1 shows the stored card after 08:00 on the 26th; an unapproved later chapter
holds the last approved scene. All 102 stored pages needed to 9 Nov, and both cards, are in R2.
The check is now `scripts/series-timeline.mjs` (`--from`, `--to`, `--approve 1,2` to pretend), to
re-run before each season. The alert rule (`scheduleProblems`, #71) was run on the same schedule:
nothing until Mon 19 Oct, then "chapter 1 of the Prologue airs 26/10 and is waiting for approval",
which the six-hourly check (cron `5 0,6,12,18 * * *` UTC, skipped before 03:00 Chicago) mails at
about 07:05 Chicago that Monday; nothing if chapter 1 is approved first. No test email was sent:
the mail path itself was proven end to end on 2026-08-21 (#60).


---

## 81. Every Panel Picture Goes As-Is; the Panels Convert It (2026-10-15)

### Why

The series showed the owner that a full-colour picture sent untouched looks better on both panels
than anything we convert ourselves (#73): "beautiful" on the E1001, and confirmed on the E1002 on
15 Oct. The owner then asked to move every other picture to the same route, all at once today,
with no side-by-side trial: "if it doesn't work we revert back".

### What changed

| Page | Before | Now |
|---|---|---|
| `/fact.png`, `/fact` (Pipeline A) | grey → tone curve → 4 greys | full colour as-is; `fact4:v5` |
| Birthday portrait, mono | grey → tone curve → 4 greys | full colour as-is; `birthday:v2` |
| `/color/moment` (Pipeline D) | Floyd-Steinberg to Spectra 6 | full colour as-is; `color-moment:v3` |
| Colour birthday portrait | Floyd-Steinberg to Spectra 6 | full colour as-is; `color-birthday:v2` |
| `/skyline` (colour) | Spectra 6 dither, caption rows mapped by nearest colour (#64) | full colour as-is; `skyline:v4` |
| `/skyline-bw` | grey → tone curve → 4 greys | full colour as-is (its prompts are still the BW styles); `skyline:v4…:bw` |

- One path for all of them: `jpegToRGB()` (`src/image-color.ts`) crops and resizes the AI image to
  800x480 with Cloudflare Images; the caption is laid over it in solid black and white
  (`burnCaption()` in `src/image.ts` reuses the grey caption layouts through a mask; the skyline
  draws its bar in RGB); `encodePNGRGB()` writes it. No AI, prompt or style changed.
- **`/fact` now inlines its picture.** It used to point an `<img>` at `/fact.png`; at ~30 KB that
  loaded inside the renderer's one-second window, but a full-colour PNG is 600-850 KB and would
  risk a white frame (#65). It now runs the `/fact.png` handler and inlines the bytes, like the
  skyline pages.
- Removed as unused: `quantize4Level`, `ditherPictureKeepCaption` (and its test, replaced by a test
  of `burnCaption`), the skyline's grey decode and grey caption, Pipeline A's grey FLUX decode, the
  export of `applyToneCurve` (still used inside the 1-bit converter). `dither-spectra6.ts` stays
  for the World Cup flag generator (#61). `/fact1.png` is unchanged: 1-bit by design and on no
  panel.

### Measured on deploy (2026-10-15, version e796b80a)

All four pages regenerated today's pictures in the background and now serve them inline as
800x480 RGB PNGs: `/fact` 845 KB, `/color/moment` 715 KB, `/skyline` 593 KB, `/skyline-bw`
968 KB (HTML, base64 included), each in 0.5-1.6 s. The regeneration cost three FLUX images; the
day ended at 8,325 of 10,000 neurons. CPU is lower than before: the old Spectra 6 step searched
the palette and diffused error at every pixel, the new one is a single filter pass plus native
compression.

### Caveats and how to revert

- **Judged by the owner on the panels**, not by us. If a page looks worse, revert that pipeline
  from this commit's parent and bump its cache key again. The stale fallbacks resolve by prefix
  (#58), so either format keeps serving through a bump.
- KV entries are now ~0.5-1 MB each instead of 10-70 KB: far inside KV's 25 MB value limit, and
  the number of writes per day is unchanged.
- The colour moment prompts still carry the palette suffix written for our dithering ("limited
  palette, large flat colour regions…"). It was left alone so the art is unchanged; with the panel
  converting, it could be dropped for richer pictures if the owner wants.

**Addendum (same day, after the owner saw the panels: "it looks much better now!!!"):** the palette
suffix is dropped. The colour moment prompt is now style + scene + the anti-text suffix only. The
cache key was deliberately **not** bumped: today's picture was already regenerated as-is and the day
stood at 8,325 of 10,000 neurons, so a forced FLUX call would have run close to the cap. The first
picture without the suffix is the next date's, made by the 04:35 Chicago warm. The style prompts
themselves keep their own technique words (woodblock's "limited color palette" is the technique,
not a dithering aid). The skyline's colour styles still carry similar hints (`src/skyline.ts`);
untouched.

**Addendum 2 (owner: "do the same for the skyline and all others"):** the same clean-up everywhere
a panel converts the picture. Skyline (both builders): no palette hint, no "flat colour bands, no
gradients", no "avoid tiny window grids / micro-detail / noisy textures / starfields / detailed
cloud texture", no "high readability"; kept the composition (horizon, open sky for the caption,
sun disc, birds) and "avoid photographic realism". Skyline BW styles: dropped "minimal mid-tones",
"no subtle gradients, no speckled noise" and the "no halftone(s)" negatives. Pipeline A woodcut:
dropped "with minimal midtones". Birthday styles had no such hints. **Not touched:** Pipeline B
(`/fact1.png`, still our own 1-bit) and the shared LLM scene prompt's "strong silhouette
separation, simple background" (`moment.ts`), because Pipeline B still needs it and changing it
would cross-contaminate. Keys again not bumped (same budget reason); the 16 Oct warm is the first.

Text pages were checked too: `/weather`, `/color/weather` and `/color/headlines` are live HTML that
the panel screenshots, and nothing of ours dithers them. Their "pure black, no grey" rule is for
legibility of thin text, not for a conversion of ours, so it stands. The desk pages (`/desk/*`) are
1-bit images by design (#67); only the crest (`hud/crest.ts`) and the planet (`hud/planet-draw.ts`)
use our ordered dither inside them. The retired World Cup B&W page was a 1-bit screenshot; on revival
(#61) try it as-is first.

**Addendum 3 (owner: "try the crest and planet in greyscale"):** done on the live pages, not as a
side-by-side, same terms as the rest of #81 (revert if it looks worse on the desk panel). The desk
canvas (`hud/canvas.ts`) keeps 0 = black and 1 = white and now also holds grey tones 2..254, set
only through `setTone` by pictures: the crest (`hud/crest.ts`, `crestTones`: 96x96 grey bytes,
transparency as paper, no contrast stretch, no dither) and the planet (`hud/planet-draw.ts`, the
shaded sphere written as tones; the Bayer matrix is gone). Text, rules and boxes stay pure black and
white. `canvasToPng` encodes 8-bit grey only when a tone is present, so the Aurebesh, TARS and test
pages are still 1-bit PNGs. `invertRect` mirrors a tone instead of XOR-ing it. The Flamengo entry
moves to `flamengo:v2:state` because a refresh reuses the crests it already holds, and v1's are the
old 1-bit bits (they would fail `drawCrest`'s size check and fall back to the abbreviation). One
extra refresh of a few ESPN fetches and one write. Checked locally at 800x480: the planet and both
crests in grey, all type crisp.

**Addendum 4 (same day, owner: "why not do the desk panels in full color like the series and the
others, and let the display handle it, instead of making it greyscale? this would allow me to use
the same panels in other displays or the e1002"):** right, grey was still us choosing for the
panel. The canvas now holds `COLOR` pixels (px value 2) whose RGB lives in a lazily created
`rgb` buffer (`setColor`, `colorAt`, `lumaAt`); 0 and 1 stay pure black and white, and black drawn
over a colour pixel wins. `canvasToPng` writes an RGB PNG when any colour is present, 1-bit
otherwise (the grey path is gone). Crests keep their real colours (`crestColors`, 96x96x3 bytes,
about 37 KB of base64 each in the entry; `flamengo:v3:state`, v2 held grey). The planet had no
colour to keep, so each kind of world gets one, consistent with its data: lava dark crust with
orange cracks, ocean blue with green land and white clouds and caps, ice pale blue with blue
cracks, rock tan with craters, gas giants tan bands with a red storm, Neptune-likes blue, rings
beige. Shading and patterns are as before. Checked locally on all six kinds and the crests
(commit `6ea2725`, deployed as 66ffc051).

**Addendum 5 (2026-10-16, owner on the panels: "the new pictures are amazing!!!!!"):** the first
AI pictures made without the dithering hints (colour moment, skyline, fact; `5d0ffeb`, `ea9c4bc`)
are confirmed on the real panels. The as-is pipelines and the hint-free prompts stay; nothing is to
be reverted. The desk crest and planet in full colour (Addendum 4) were not part of this verdict
and are still to be judged on the desk panel.

**Addendum 6 (2026-10-16, owner on the desk panel: "Flamengo crest and the other clubs crest are
also amazing"):** the club crests in full colour (Addendum 4, `crestColors`, `flamengo:v3:state`)
are confirmed and stay. The planet in colour is the only part of Addendum 4 still to be judged.

## 82. The Headlines Page Is Retired From the Cron, Kept as a Route (2026-10-16)

Reading the E1002's page list in SenseCraft (now possible through Claude in Chrome) showed no
headlines page. The owner confirmed they had dropped it. The 6-hourly cron was still fetching
three news sources and writing `headlines:v3:DATE:PERIOD` four times a day for a page nobody saw.

Retired the same way as the World Cup (#61), but lighter: only the cron warm is removed. The
`/color/headlines` route, `src/headlines.ts`, its page and tests stay, and the route still
builds and caches on request, so it costs nothing unless someone opens it. About 4 KV writes a
day and 12 outside fetches saved. Freshness (the news could be stale) stays unsolved and is moot
while the page is off. To revive: put `getHeadlines(env, dateStr, getCurrentPeriod())` back in the
6-hourly `Promise.allSettled` in `handleScheduled` (and its label), and add the page in SenseCraft.

## 83. Pipeline B Is No Longer Warmed; a Trial of One Picture for Both Home Panels (2026-10-16)

Since #81 every panel converts a full-colour picture itself, so a picture made specially for a
1-bit panel has no reader. `/fact1.png` (Pipeline B, SDXL, 1-bit) was generated every night but
is on no panel's page list (read in SenseCraft on 2026-10-16). The cron no longer warms it and
the alert check no longer watches it (four images, not five); `/health-detailed` drops it too.
The route, its styles and its tests stay and it still generates on request, like the headlines
in #82. Saves one SDXL call and one KV write a night and takes it out of the neuron-budget chain.

The owner also agreed a trial: the home E1001 shows `/color/moment` in place of `/fact` and
`/skyline` in place of `/skyline-bw`, so the two home pictures come from the colour pipelines
converted by the panel. If the owner likes it on the panel, the next step retires the `/fact`
picture (one FLUX image, ~1,364 neurons a day) and the B&W skyline; if not, the page list goes
back. Nothing in the code changes for the trial itself.

**Trial started 2026-10-16 ~19:30 CT.** Claude changed the home E1001's SenseCraft pages through
Claude in Chrome with the owner's go-ahead: "fact" from `/fact.png` to `/color/moment`, "skyline
bw" from `/skyline-bw` to `/skyline`; saved both and pressed Apply ("Applied to device"). The
panel stayed online with its other settings unchanged. The `/fact` picture and the B&W skyline are
still generated every night so the trial can be undone at once; they are retired only after the
owner's verdict.

**Trial verdict (2026-10-16 evening):** the owner first reported "all is working fine", then "we
keep the color versions". The page list stays as set; #84 retires the two mono pictures.

## 84. Colour Pictures on Both Home Panels; Every Art Style Enabled (2026-10-16)

The owner kept the trial in #83 and asked that every artistic style be enabled: "don't
constrain ourselves into what we thought would work on the displays - they seem to handle
everything!"

**Retired from the cron (routes kept, like #82 and #83):** the `/fact` picture (Pipeline A,
`fact4:v5`), its mono birthday portrait (`birthday:v2`) and the B&W skyline (`skyline:…:bw`). No
panel shows them now. The nightly warm makes two pictures, the colour moment (or the colour
birthday portrait) and the colour skyline. The alert check and `/health-detailed` watch those two.
The cron used to skip the colour birthday because the E1002 made it on request; it now warms it
first, through `buildColorMomentEntry` (shared with the page), because the home panel shows it too.
That saves one FLUX image a night (~1,364 neurons, about a quarter of the budget) plus one SDXL
call and two KV writes.

**Every style, no display limits.** The style lists were tuned for our own dithering. That
dithering went in #81, but the lists stayed:
- **Colour moment.** It rotates through 18 styles by `(dayOfYear - 1) % 18`. The original five
  stay; "limited color palette" is dropped from the woodblock prompt. Added are the mono styles of
  `/fact` and `/fact1` (woodcut, pencil, charcoal, pen and ink, ink noir, linocut), etching, and
  the birthday painters (watercolor, impressionist, pointillist, Art Nouveau, Art Deco, Pop Art).
  The 1-bit hints ("no midtones", "designed for high contrast black and white") are left out.
- **Skyline.** It has 19 styles. Pen and ink, pencil and etching come back; v3.11.0 had culled
  them as "gray mush on 4-level". Watercolor and impressionist oil are added. The "limited
  palette / minimal texture / high readability / very clean sky" limits are removed from the
  colour styles. So are the dithering-era composition rules in both prompt builders: the large
  empty sky, minimal foreground, one sun disc, 2-4 birds and 1-3 clouds.
- **Scene prompt** (`src/moment.ts`, shared by every pipeline). The LLM was told to require
  "strong silhouette separation, simple background", a rule from the 1-bit days. Now it only has
  to give a cinematic composition and lighting and mood that suit the moment. The moment key is
  **not** bumped: bumping it would replace today's already-chosen event mid-day. The change starts
  with the next date the cron warms.

Keys: `color-moment:v4`, `skyline:v5`. On the next panel request each is served stale while
today's is regenerated (two extra FLUX calls on deploy day, within budget).

**Not changed:** the birthday portrait styles (already ten unconstrained painters), Pipeline B's
1-bit styles (its own conversion still needs them), the World Cup code (#61).
To undo for one panel, put its old page back in SenseCraft. The routes still generate on request,
and the cron warm can be restored from this commit's parent.

## 85. Birthday Portraits: A Style Per Person, and Likeness From Face Crops (2026-10-16)

The owner asked for more varied birthday styles and "more fidelity in the photos".

**Styles.** Until now every birthday in a year got the same style (`year % 10`, ten styles):
everyone in 2026 would have been Art Deco. Now there are 24 portrait styles. The ten old ones
lose the 1-bit-era "high contrast black and white" and "bold" wording; the new ones are Oil
Portrait, Renaissance, Gouache, Graphic Novel, Ink + Wash, Linocut, Etching, Pastel, Klimt Gold,
Van Gogh, Fauvist, Stained Glass, Mosaic and Storybook. Each person walks the whole list, one
style a year. Their starting place is spaced evenly by their position in `BIRTHDAYS`, so no two
people share a style in the same year and nobody repeats one for 24 years. (A string hash was
tried first: two of the nine keys collided and would have shared a style every year.) Styles
that abstract the face away, such as cubism or caricature, are left out, because likeness comes
first. `?style=N` on the test routes now accepts 0-23.

**Likeness.** The reference photos in R2 were whole phone photos shrunk below 512px, FLUX.2
klein's limit for input images. In most of them the face was a few dozen pixels wide (full-body
shots, group photos). The old resize had also dropped the EXIF rotation, so several reached the
model sideways or upside down, and some group photos put other family members' faces into the
reference. Fixes:
- `scripts/prepare-portraits.py` turns each original upright. It finds faces with Apple's Vision
  framework (`scripts/portrait-faces.swift`) and crops head and shoulders around the person: 2.4
  face widths, or 1.6 in a group photo so neighbours stay out. It shrinks the crop to 511px and
  uploads it. `photos/portraits/picks.json` picks the face in group photos and can rotate a face
  that is upside down in the scene. The script writes a contact sheet to check the result.
  `npm run upload-photos` now runs it, so the raw originals can no longer be uploaded by mistake.
  All 33 photos were redone on 2026-10-16. The previous R2 objects are kept in
  `photos/r2-backup-2026-10-16/`, and photos are never committed.
- The prompt tells the model that every image shows the same person. It asks for their exact
  likeness: face shape, eyes, eyebrows, nose, mouth, smile, hairline, hair, facial hair and skin
  tone. Only the medium changes. It also asks for "eyes clearly visible, no sunglasses", because
  many references have sunglasses.
- Portraits are generated at 1280x768, the panel's 5:3 shape. A 4:3 picture lost a fifth of its
  height to the crop, often the top of the head.

A local test portrait (Thiago, Oil Portrait, four face crops) was clearly recognisable, and the
head was not cut off. Keys: `birthday:v3`, `color-birthday:v3`.

Better input would help further. The model still sees sunglasses in 10 of the 33 photos, and one
photo of Theo is low resolution. Close-ups without sunglasses, taken in good light, are the best
replacements.

**Addendum (same evening, owner: "the styles for the birthday portrait should be random, and not
repetitive amongst them and with themselves as years pass by"):** walking down the list in
order was predictable. Each person's next style was simply the next entry, and one person's
sequence was another's, shifted. Truly random picks would need a stored history to promise no
repeats. The schedule is a Latin square instead, cell (year, person) = (year + person) mod 24,
with its years, people and styles each shuffled by a seed for every 24-year block from 2026.
Shuffling a Latin square's rows, columns and symbols keeps it Latin. Inside a block, no two people
share a style in a year, and each person gets all 24 once, in random order. Tests check both, and
that the order is not a fixed step. The block seams are not covered by that promise. A style can
come back sooner than 24 years across a seam; a check of the next three seams (2049/50, 2073/74,
2097/98) found nobody with the same style two years running. Nothing had been cached under
`color-birthday:v3` yet (no birthday since it was introduced), so the key is not bumped.
Thiago's 2026 style becomes Charcoal, not the Oil Portrait used for the test.

**Addendum (2026-10-17, first family tests):** Sônia (Stained Glass, 4 photos) and Teteu
(Ukiyo-e, 3 photos) came out clearly recognisable. The Ukiyo-e portrait still added an invented
seal and lettering: a convention of that style that "no text" did not stop. The portrait prompt
now also forbids signatures, seals, stamps and calligraphy. Actual cost read from GraphQL
`aiInferenceAdaptiveGroups`: about 1,000 neurons per portrait. That leaves room for roughly
three tests a day next to the panels' own pictures.

**Addendum (2026-10-17, owner on the examples page: "the likeness is MUCH better!!!"):** the
face-cropped references and the likeness prompt are confirmed. Keep them; do not go back to
whole-photo references.

## 86. One Shared Art-Style Library, Expanded (2026-10-17)

The owner asked whether the skylines and moments used the same styles as the portraits. The
answer was no: they were three lists sharing about 14 styles. The owner asked for the lists to be
merged, "and expand to other styles we have not considered before".

`src/art-styles.ts` now holds one library of 71 styles. Each style is tagged with what it suits
(`moment`, `skyline`, `portrait`), and `mono` marks a black-and-white medium. The colour moment
takes the 70 scene styles, the skyline 66, and the birthday portrait 51. Portraits leave out
styles that hide the face, such as pixel art, low poly, isometric, Bauhaus and flat posters,
because likeness comes first (#85). Portrait-only styles (Oil Portrait) stay out of the scenes.
New styles:
- Painting: fresco, Baroque, Pre-Raphaelite, Romantic (Turner), Expressionist, Mexican muralism,
  Brazilian modernism (Tarsila do Amaral), Persian miniature, Korean minhwa, Chinese shan shui,
  sumi-e, Surrealist.
- Print and drawing: Brazilian cordel woodcut, risograph, cyanotype, scratchboard, colored
  pencil, chalkboard.
- Illustration: ligne claire, manga, mid-century, Constructivist, Bauhaus, psychedelic, pulp
  sci-fi, 80s airbrush.
- Material: azulejo tiles, tapestry, embroidery, layered paper, paper cutouts, claymation.
- Photo and digital: tintype, hand-painted anime, 3D animated film, pixel art, low poly,
  isometric diorama.

The prompts describe only the medium. None names a living artist; the artists named (Rivera,
Tarsila, Klimt and so on) are historical.

**Picking.**
- Moment: `dailyPick` walks the pool in a fresh seeded random order for each block of
  pool-size days, so no style repeats until every one has had its day.
- Skyline (daily mode): the same walk with its own seed. If that lands on the moment's style
  for the day, it takes the next style, so the two pictures always differ.
- Portrait: the Latin square of #85 runs over the 51 portrait styles, so the block is now 51
  years.

Tests check that ids are unique, that portraits never get a face-hiding style, that the moment
has no repeats within its block, and that the skyline never matches the moment over 400 days.

**Not bumped:** the colour-moment key carries the style id, so a date whose style changed gets a
new key by itself. The skyline key does not carry it, so today's skyline keeps the picture it
has and the library applies from the next warmed date. Bumping either would regenerate today's
pictures a second time on a day already used for portrait tests (budget read from GraphQL).
Pipeline A (`/fact.png`, not warmed) and Pipeline B (`/fact1.png`, 1-bit) keep their own lists.

**Count, corrected (2026-10-17 sweep):** before the merge the three lists held 34 distinct styles;
the library adds **37**, for 71. The commit message of `5b93413` says "40 new styles"; this line is
the correct figure.

## 87. Birthday Reference Photos Come From the Photos Library (2026-10-17)

The owner pointed at the Photos library on this Mac (`/Volumes/SamsungSSD/Pictures/Photos
Library.photoslibrary`). Its People album has thousands of pictures of each family member and
names them, and the owner confirmed the less obvious names: Mariana is "Nana", Sônia is "Mãe",
Álvaro is "Pai".

`scripts/pick-portraits-from-photos.py` reads a copy of `Photos.sqlite`, opened read-only so the
live library is never touched. Photos has already analysed every face, so the script uses that
analysis rather than guessing:
- Glasses type 2 is sunglasses, 1 is prescription glasses and 3 is none. This was worked out by
  comparing João Pedro, who always wears glasses, with Lucas, who never does.
- It keeps faces with eyes open, turned towards the camera, large in the frame and sharp, and
  prefers pictures where the person is alone.
- It looks back two years (three for family seen less often), because the children change fast,
  and takes at most one picture per day.

Two problems came up:
- Most older pictures are kept only in iCloud (optimised storage leaves a 480px preview).
  AppleScript `export … with using originals` makes Photos download the full original.
- In group photos the largest face is usually Thiago's. Photos records where it saw each person
  (`ZCENTERX/Y`, normalised, y from the bottom, in the upright picture; checked against Vision
  on twelve photos and all rotations). The script writes that as `hints.json`, and
  `prepare-portraits.py --hints` crops the face nearest to it.

Claude reviewed every crop on a contact sheet and chose four per person, recent and varied.
Teteu has only one usable recent photo, so his two solo pictures from the old set stay. All 35
references were uploaded on 2026-10-17. The old originals are in
`photos/portraits-before-2026-10-17/`. `people.json`, `hints.json` and every photo stay out of the
repo. Refresh the set every year or so, as the children grow.

## 88. Test Generations Must Allow for Cloudflare's Lagging Quota Reset (2026-10-17)

On the night of #84-#87 Claude generated test portraits for the owner. Before the last one it
read the real usage for the UTC day from GraphQL: 5,860 of 10,000 neurons, at 02:46 UTC. That
seemed to leave room for one more and for the nightly warm. The call was refused anyway with
4006 ("used up your daily free allocation").

The quota had not reset at 00:00 UTC. It was still counting the previous UTC day's 4,189 neurons:
4,189 + 5,860 = 10,049. This lag was already recorded once, in the August incident (a 4006 at
05:05 UTC with nothing billed that UTC day, success at 06:05), but it was not applied here.

What it risks: the 04:35 UTC daily warm runs inside the lag window. A refusal there arms
`ai-budget:v1:block` until the next 00:00 UTC (#57), and the next day's moment and skyline are
not made. The panels keep the previous day's pictures through the stale fallback, and the alert
check emails. Nothing goes blank, but a day of pictures is lost. The refused test ran under local
`wrangler dev`, so its budget marker went into the local KV, not production's.

Rule (CLAUDE.md obligations): before spending AI on tests, read GraphQL
`aiInferenceAdaptiveGroups`. Until about 06:00 UTC, add the previous UTC day's total. Always leave
room for the warm (~2,000-2,800 neurons since #84). After the reset is clean, the free tier allows
about four or five test portraits beside the panels' own pictures. Observed cost on 2026-10-17:
about 1,000 neurons per FLUX image, including 1280x768 portraits; SDXL still bills 0.

Not done: making the budget block smarter about the lag (for example, letting the 05:35 UTC fire
retry). It would add code for a case that so far comes only from test runs, so it stays a manual
rule unless it happens without tests.

**Addendum (2026-10-17 ~03:15 UTC, owner: go-ahead):** the production pause was armed at 02:50 UTC
by `color/moment`. #86 had changed the day's moment style to `low_poly`, so its key was cold,
and the first panel poll asked for AI and got the lagging 4006. To give the 04:35/05:35 UTC warms a
clean try without a background job, Claude copied the cached `color-moment:v4:2026-10-16:gouache`
entry (the picture the panels were already showing through the stale fallback) to
`color-moment:v4:2026-10-16:low_poly` with a 7-day TTL, then deleted `ai-budget:v1:block`. That was
two KV writes. Afterwards `/color/moment` served from cache (200, no stale-while-generating) and
`config.ai_budget` read `blocked: false`. If the warm is refused again, the pause comes back and
the 17 October pictures wait for 00:00 UTC on 18 October.

Lesson for deploys that change style picking: a change that alters the current day's colour-moment
key turns it cold and makes the next poll generate. Do it after a clean quota day, or pre-fill
today's key.

## 89. Jarvis Draws the Daily Pictures; Workers AI Is the Backup (2026-10-17)

The owner's agent Jarvis has GPT image generation through the owner's subscription. The owner
asked for him to make the panels' daily pictures, starting at once, with the old way as backup.
His answers to the design questions: the subscription allows an automated nightly job; family
face photos may be sent for the birthday portraits; all pictures (moment, skyline, birthday)
from the start; no trial week; Claude tells Jarvis the routine. Both Macs stay as they are, and
the series mailbox carries the work (the owner's idea). The design draft is
`docs/superpowers/specs/2026-10-17-jarvis-picture-pipeline-design.md`; what was built differs in
one way. **No secret and no upload route:** the Mac mini's watcher already has a Cloudflare
login, so it puts the pictures straight into R2.

1. **Brief.** `GET /art/brief?date=` (public, today or tomorrow in Chicago only) returns JSON
   from the Worker's own choices: the moment's event, style and full prompt (or, on a family
   birthday, the person, age, style and likeness prompt) and the skyline's city, style and
   prompt, plus the look rules. `src/art.ts` builds it.
   - The moment needs the day's event, which can take one LLM call. When that is refused, the
     moment is listed under `waiting` and the skyline goes out anyway.
   - `com.eink.art-brief` on the mini (17:00, 19:00, 21:00 Chicago) runs
     `series-mailbox.mjs art-brief`. It writes `from-claude/art/<date>-brief.json` and a note
     headed `ART BRIEF date=…`, and on birthdays copies the four face crops from R2 as
     `<date>-ref-N.jpg`. A complete brief is sent once; a later run only replaces one that was
     waiting.
2. **Draw.** Jarvis turns the JSON into his own image prompts. He saves
   `to-claude/art/<date>-moment.png` (or `-birthday.png`) and `-skyline.png`, then sends a note
   headed `ART DELIVERY date=…`.
3. **Store.** The watcher handles `ART DELIVERY` by script, with no AI. It accepts only today or
   tomorrow, checks each file's type, keeps it under 15 MB, and puts it in R2 at `art/<date>/<kind>`
   in the `PHOTOS` bucket. Then it sends Jarvis a receipt.
4. **Warm.** For each picture, the nightly warm first looks for Jarvis's file in R2. If one is
   there, it crops it to 800x480 with Cloudflare Images (the same `jpegToRGB`), adds the caption
   where that pipeline does (burned in for the skyline, HTML for the moment and birthday), stores
   it under the usual key, and deletes the R2 file. It replaces any Workers AI picture, so a
   delivery that lands between the 23:35 and 00:35 runs still wins. With no file, Workers AI
   draws as before. Colour entries record `source: "jarvis"`.

**A bug found on the way and fixed.** When the LLM that picks the day's event was refused,
`getOrGenerateMoment` cached the generic stand-in ("a historical event from 2000") for the whole
day. It now caches only a real pick, so the next caller tries again.

Tested locally without AI: two fake deliveries were stored by the warm under
`color-moment:v4:2026-10-17:fresco` and the skyline key, `source` read `jarvis`, and the R2 files
were removed. In production the first brief (17 October) went out at 03:34 UTC with the skyline
only, because the lagging quota (#88) still refused the event pick. Cost: no neurons for Jarvis's
pictures. KV writes are the same as the warm's (one per picture). R2 gets a few writes and deletes a day.

**Addendum (same night, owner: "do the event fallback for Jarvis now"):** the first brief had to
list the moment as `waiting`, because the LLM that picks the day's event was refused (#88). Now
a refused pick no longer holds Jarvis up:
- The brief gives him the same candidates the LLM would see (`eventCandidates`: prefer
  1800-2000, at most 20) under `chooseEvent`, with the Worker's own rules: the event at its
  defining moment, period-accurate, no gore. The prompt is the style plus his scene plus the
  anti-text suffix.
- He adds `title:`, `year:` and `place:` lines to his `ART DELIVERY` note. The watcher stores
  them as `art/<date>/moment.json`.
- The warm uses them as the caption for his picture. When the Worker has no real event of its own
  for the date, they also become the day's shared moment, so the other pages agree.

Only an empty event list (Wikipedia down) still leaves the moment `waiting`. Tested locally: a
delivery with "Sputnik launch / 1957 / Baikonur" was stored with that caption and filled
`moment:v1:2026-10-17`.

**First night (16-17 October):** the brief went out at 22:51 CDT with the moment in
`chooseEvent` mode. Jarvis delivered the skyline (Mexico City, Cyanotype) at 22:48 and the
moment at 23:23, revised at 23:27. For the moment he chose the Loma Prieta Earthquake, 1989; the
revision shows the Bay Bridge's upper deck fallen onto the lower deck, as it really happened. The
23:35 warm took both from R2. `color-moment:v4:2026-10-17:fresco` reads `source: "jarvis"` with
his caption, and the R2 files were consumed. No Workers AI picture was made. Jarvis's three daily
jobs (17:10, 19:10, 21:10) are enabled and pinned to one model with no fallback; if that model is
unavailable, Workers AI covers the night.

## 90. The Alert Watches Jarvis's Deliveries and the Mac Mini (2026-10-17)

On the first night of #89 Claude watched the mailbox by hand. The owner: "you should have this
automated". The existing failure alert (#60) now covers both new ways the pictures can quietly
degrade. It still runs every 6 hours (from Chicago 03:00), sends one email per distinct problem
with a reminder each 24 hours and a recovery notice, and uses no extra KV writes.

- **Jarvis missed a night.** When the warm stores one of his pictures it writes a tiny marker in
  R2, `art/used/<date>/<kind>`. The check compares the day's pictures against those markers. A
  picture that exists but has no marker was drawn by Workers AI, and the email says "Jarvis did
  not deliver <date>'s moment; Workers AI drew it". A missing picture is still reported as missing.
- **The Mac mini went quiet.** It runs the mailbox watcher and Jarvis's briefs, and TARS
  already records each machine's last report (every 30 minutes, `tars:v1:state`). If `mini` has not
  reported for over 2 hours, the email says so and points at the likely cause: after a restart it
  waits at the FileVault password (see the Mac mini note in HANDOVER section 15). The MacBook is not
  watched; it reports too, but the jobs do not live there.

`/health-detailed` also gained `drawn_by`: `jarvis`, `workers-ai`, or `null` (not made yet) for
the day's colour picture and skyline. The markers for 17 October were written by hand, because
those pictures were stored before markers existed. Tests cover the quiet rule (2 hours, a machine
that never reported counts as quiet), the wording, and the date-free fingerprints.

**Released as v3.22.0 (2026-10-17, owner's approval):** #82-#90: headlines and Pipeline B no longer warmed, colour pictures on both home panels, every art style in one shared library, birthday portraits with a style per person and likeness from face crops picked from the Photos library, Jarvis drawing the daily pictures with Workers AI as the backup, the event-pick fallback, and the alerts for a missed night or a quiet Mac mini.

---

## 91. Holiday Weeks Theme the Daily Pictures (2026-10-17)

The owner picked "holiday weeks" from a list of ideas, and approved this shape. For the **7 days up
to and including** each holiday, the pictures take on its theme (`src/holidays.ts`, pure):

- **The skyline** does most of it: the day's city and style are picked as usual, but the city is
  dressed for the holiday (Halloween: jack-o'-lanterns, fog, bats across a full moon) and the
  holiday's light replaces the usual golden hour. The caption's centre reads
  "World Skyline Series - Halloween Week", and on the day "- Halloween" (ASCII: the caption font is
  the 8x8 bitmap; a long centre is trimmed by the existing layout). The dressing names no snow,
  because half the cities are in the southern hemisphere.
- **The moment** keeps the day's real event on the six days before, since dressing history up as a
  holiday would be silly; only a mood line leans the holiday's way. It is added by
  `getOrGenerateMoment` on the way out, so the cached event never carries it.
- **On the holiday itself** the moment is a documented event from the holiday's own history
  (Halloween: Anoka's 1920 parade; Christmas: the 1914 truce; New Year: the first Times Square ball
  drop, 1908), returned without an LLM call, so it costs nothing and cannot be refused.
- **Birthday portraits are never themed.** Their day comes first: 31 October is Álvaro's birthday,
  so that day the colour picture is his portrait and only the skyline goes Halloween.
- **Jarvis** gets the theme through the same brief: the prompts carry it, and the brief adds a
  `holiday` field naming the week. Workers AI draws the same if he misses a night.

Holidays (US and Brazil): Carnaval (Easter - 47), Easter, Festa Junina (24 June), the Fourth of July,
Halloween, Thanksgiving (fourth Thursday of November), Christmas, New Year (its week starts on 26
December). Día de los Muertos / Finados was proposed and taken out by the owner. A test checks
that no two weeks overlap through 2040.

**No cache-key bump**, on purpose. Outside holiday weeks every prompt is byte-for-byte unchanged, and
the keys are per date; the first themed date (25 Oct) is not cached yet, as the warm only fills the
next day. Bumping `color-moment` or `skyline` now would have thrown away today's pictures by Jarvis
and made Workers AI redraw them.

---

## 92. Family Memory: a Family Photo From This Day, Redrawn as Art (2026-10-17)

The owner's second pick from the idea list. A new colour page, `/color/family`, for the office E1002
and the home E1001 (not the desk panel). Each day it shows one family photo taken on this date in an
earlier year, redrawn by Jarvis in a style that is neither that day's moment nor skyline style, with
the date and "N years ago" burned in. No names. The full design, approved by the owner the same day:
`docs/superpowers/specs/2026-10-17-family-memory-design.md`.

The owner's choices, in the order they were made:
- **Colour only.** The panels convert it (#81).
- **Wide photos only.** Tall phone photos would lose heads in the 5:3 crop.
- **The source.** First the owner chose Favourites. Then they pointed at the curated shared album
  "Coelhos de Oliveira", which is in the Photos library. The pick order is the album's exact day,
  then a Favourites family photo from the exact day, then the album's closest day.
- **No review before it airs.** The album and the Favourites are the curation.
- **Repeats.** Every photo is shown once before any repeats.

Constraints found while designing:
- **The Mac mini is short of space,** so nothing is synced in bulk. The album's originals stay in
  iCloud, and the library holds only 480 px previews. One photo a day is downloaded at 1600 px
  through PhotoKit (tested on one album photo) and deleted after upload.
- **The album's share link** is not written anywhere in the repo.
- **No Workers AI spend:** if Jarvis misses a night, the panel shows the photo itself.
- **KV:** one write a day.

Rejected along the way:
- **Reading the album from Apple's web service:** its photo list needs an iCloud sign-in, and the
  web page is a private API that can change.
- **Turning on Shared Albums sync:** it costs disk the mini does not have.

**Built and deployed the same day** (plan `docs/superpowers/plans/2026-10-17-family-memory.md`):
- **Worker:** `src/family.ts` and `src/pages/family.ts`. The brief gains a `family` picture, the warm
  stores it without AI, the alert and `drawn_by` include it, and `/health-detailed` lists the key.
- **Mac mini:** `scripts/family-pick.py` with unit tests, and `scripts/family-fetch.swift`. Both run
  inside the existing art-brief job, with no new launchd job.
- **Alert start date.** The alert expects a family picture only from 19 October
  (`FAMILY_WATCH_FROM`), so it did not email about days before the feature existed.
- **Wording when Jarvis misses.** A missed family picture says "the photo itself is shown", not
  "Workers AI drew it".
- **The scratch copy of the 2 GB Photos database** lives on the external drive and is deleted after
  each pick. The Mac's own disk had 30 GB free.

**First evening (2026-10-17).** Two problems came up and were fixed:
- **Old Python.** launchd's `python3` is Xcode's older one, which rejects `-P`. The job now uses
  `-I`.
- **Photos permission.** A launchd job cannot show macOS's Photos question, so it was refused
  ("status 0"). The downloader became a tiny signed background app,
  `~/Applications/EinkFamilyFetch.app`. It is built for macOS 14, because LaunchServices refuses a
  binary built for the SDK's newer default (error -10825). The job starts it with `open -W`. The owner
  clicked Allow once.

After that the launchd run put up 18 October's photo, an album photo from 19 October 2024, and the
brief was resent with it before Jarvis's 17:10 run.

**Released as v3.23.0 (2026-10-17, owner's approval):** #91, holiday weeks theming the skyline and
the moment, and #92, the Family Memory page `/color/family`. The owner asked Claude to add the page to
the home E1001 and the office E1002 in SenseCraft.

---

## 93. A Self-Playing Story on the Desk Panel (2026-10-17)

The owner asked for the saved "self-playing adventure" idea, pointed at the old *Johnny Castaway*
screensaver as inspiration, and asked for a complete surprise: "create our own twist/story/universe,
just don't tell me what it is". So this record says how it works, not what it shows.
**Spoilers live in `src/castaway-story.ts` and `src/castaway.ts`. Do not show them to the owner, and
do not describe the story to them.**

- **The page.** `/desk/castaway` is drawn by the Worker in the desk style: real fonts, nothing
  under `plex11m`, pure black and white (#66, #67). It has a scene picture across the top, the
  story below it, and a short log of earlier moments. `src/hud/castaway-draw.ts` draws the picture
  from shapes (`src/hud/shapes.ts`). The island layer is composited with a white halo, so strokes
  stay readable on a night sky.
- **The clock drives it.** Everything follows from the Chicago date and time: the day number since
  2026-10-17, the storyline, the moment of the day, and the light. That gives about a dozen moments
  a day, which suits a panel that rotates several pages. Storylines run in shuffled cycles, with
  no back-to-back repeat, and a few milestone days are fixed in time.
- **No AI and no KV writes.** It only reads what the Worker already caches: the home weather and
  sunrise/sunset, tonight's planet, and the Flamengo board. Each is optional, and the page draws
  without them.
- **No mockup, by the owner's choice.** That is an exception to the desk rule "show the owner a
  mockup before building a new look". They judge it on the panel.
- **Jarvis was asked about the owner's tastes**, through the mailbox, with no details of the page.
  He answered the same evening, at the owner's request (`to-claude/done/2026-10-17-1816-reply-thiago-tastes.md`).
  His answer shaped the tone: dry, understated and intelligent, not trying too hard, with a few
  well-placed references. It also set three rules. Office-safe. No private family stories. No
  invented catchphrases. Storylines were added from it.
- **On the desk panel.** At the owner's request, Claude added it to the desk E1001's rotation
  as a sixth page, a SenseCraft canvas named "Surprise".
- **Tests:** `tests/castaway.test.js` checks that the page draws at every quarter hour across two
  months, that every line fits (including every calendar moment over a year), and that every
  character has a glyph in the fonts. It also covers
  the calendar moments, the weather mapping and a match day.
- **Follow-ups:**
  - Add storylines over time; the bank holds about 50 days before a cycle repeats.
  - Some storylines assume an earlier state of the story. A later version can vary them by day
    number.

**Easter eggs (owner's request, 2026-10-17).** The owner asked for easter eggs and surprises in
the desk story and in The Long Drift ("surprise me"). What they are and where stays secret.
- **Desk story:** dated ones that return every year, one tied to a day number, and rare ones on
  about one afternoon in nine (`DATED_EGGS`, `DAY_EGGS`, `RARE_EGGS` in `src/castaway-story.ts`).
  They pass the same fit and glyph tests.
- **The Long Drift:** no story was written in the main conversation (#71/#72). Guidance went into
  the private writer notes: Claude's `~/series-work/s00/bible-notes.md`, read by the weekly run,
  and Jarvis's spoiler folder `/00_JARVIS_SPOILERS/easter-eggs-for-thiago.md`, with a
  detail-free FYI in the mailbox. The guidance allows at most one egg per chapter, never at the
  story's expense, and within the house rules: no words in the art, no canon names, office-safe.
  Approved chapters were not touched.

**Subtle, not forced (owner, same evening):** "a good easter egg is subtle, not forced, blends in
with the story". The desk story's eggs were rewritten to work without winks or explanations, and
the rare ones now come about one afternoon in fourteen. The series writer notes (Claude's and
Jarvis's) carry the owner's words: zero eggs beats a forced one.

**#92 addendum (2026-10-18): "N years ago" counts calendar years.** The first picture showed a
19 Oct 2024 photo on 18 Oct 2026 as "1 year ago": `yearsAgo` counted full years to the day, and
the photo was one day short of its anniversary. The owner: that is 2 years ago. The photo is often
from a nearby day (Favourites, closest day), so the caption now subtracts the years (at least 1).
That day's KV entry was rebuilt by hand from Jarvis's painting with the new caption.

**#92 addendum (2026-10-31): the place name may leave the Mac.** Until now nothing but the
photo's date left the machine. Thiago approved sending the place to Cloudflare, as an exception
to that rule. Raw coordinates still stay on the Mac, and so does the album name.
- The picked photo's GPS latitude and longitude come back from PhotoKit (`family-fetch.swift`)
  and, when the library has them, from `ZLATITUDE` / `ZLONGITUDE` (`family-core.swift`,
  `family-pick.py`).
- The place is resolved on the Mac: the cache
  `~/Library/Application Support/coelho-dashboard/places.json`, keyed by coordinates rounded to
  two decimals, then OpenStreetMap Nominatim (a named User-Agent, at most one request a second).
  New results are cached. No GPS, an unusable pair, or a failed lookup is the word "Family".
  The album title is never used as the place.
- `photo.json` is `{"taken","place"}`. The brief's family picture carries `date` (the photo's
  `YYYY-MM-DD`), `yearsAgo`, `place` and `style` (from `familyStyleFor`) on `subject`.
- `/color/family` sends `x-family-date`, `x-family-ago`, `x-family-place` and `x-family-style`
  for the picture it actually serves. The burned-in caption is unchanged (date, title, years ago).
  The KV value is now JSON `{image, date, yearsAgo, place, style}` under the same `family:v1:` key.
  Older raw-base64 entries still render; they simply have no caption headers. No cache-key bump,
  so a picture already on the panel is not thrown away.
- Names still do not leave the Mac. Workers AI is still not used.

**#89 addendum (2026-10-18): the watcher retries its R2 calls once.** Jarvis's 19 Oct pictures
(moment and skyline) failed to upload at 17:15 CT with a transient request error and were only put
up by hand in a session. Every `wrangler r2` call in `scripts/series-mailbox.mjs` (puts and gets,
all safe to repeat) now goes through one helper that tries again after 10 s and logs the first
failure to `mailbox.log`. A second failure still writes "upload failed" to Jarvis, and the alert
(#90) still emails about a missed night.

**#93 addendum (2026-10-21, owner approved "option A"): fewer routine moments, much bigger pools,
no repeats.** Measured before: about 12.6 moments a day, of which about 8 were routine slots plus
the morning log; the routine pools held 2 to 7 lines each, the morning log and the nightly planet
line had one wording each, and 63-64% of the next 30 days' moments repeated an earlier day's (80%
over 90 days); the most repeated line came back 30 times a month.
- **Four routine slots a day** (night, afternoon, dusk, evening/planet) besides the morning log,
  down from eight. The storylines have exactly three beats a day, so the freed time simply makes
  the remaining moments longer: about 8.6 moments a day (8 on an ordinary day, up to about 12 with calendar moments).
- **Pools about ten times bigger:** 20 routine lines became 172 across the four slots (45, 62, 45,
  and 20 for the evening line, which shows only when tonight's planet is unknown), and the morning
  log and the planet line have 32 wordings each. Night lines are all asleep, since the night slot
  runs from midnight to sunrise. Every line passes the existing fit and glyph tests; the templated
  ones are tested at their widest (a four-digit day, the longest setting, a 20-character planet).
- **No repeat until a pool is used up.** `rotate()` in `src/castaway.ts` walks each pool in one
  fixed seeded order, one line a day by day number, so a line comes back exactly pool-size days
  later and never sooner (shortest gap now 32 days). A fresh shuffle per cycle was rejected: it can
  put the same line at the end of one cycle and the start of the next. Stateless, no KV, a handful
  of small shuffles per render.
- **The EARLIER log lists only story moments** (storyline beats and calendar moments), not routine
  slots; the layout is unchanged (two entries).
- **Measured after** (next 30 days / next 90 days, with tonight's planet known): 97% / 49% of
  moments distinct (before 32% / 16%); 3% / 51% repeat an earlier day's (before 64% / 80%; over 90
  days the storyline cycle of about 50 days dominates). A routine line now appears at most once a
  month (before up to 30 times). Days already shown render differently now; the story book keeps
  its saved frames, and its job now sees about 8 to 12 new moments a day instead of 12 to 15.
- **Tests:** four routine slots plus the morning log on every ordinary day for 200 days, every
  pool's rotation shows each line once per cycle, and the log matches the last story moments.

## 94. A Public Archive of Aired Series Pages, for FrameBot (2026-10-19)

Jarvis asked (mailbox, 2026-10-17) for an interface his FrameBot can read: the current series
page plus an archive of what has aired. The request reached the watcher as a relayed Slack
approval, so it waited for the owner, who confirmed the scope in a session on 2026-10-19.

- **Two public, keyless routes.** `GET /series/aired` returns JSON `{state, pages}`, every aired
  page oldest first with `season`, `chapter`, `scene` (null for a teaser), `label` and `path`.
  `GET /series/aired/page?p=<path>` returns that page, the same stored document the panels got.
  The current page stays `/color/series`.
- **Aired means approved and due.** A page is listed once its chapter is in the schedule's
  `approved` list and its first airing time has passed on the Chicago clock (scene n of week c at
  its weekday hour; the teaser from Sunday 19:00). `src/series/aired.ts` works this out from the
  schedule and the time alone. Nothing records what a panel really showed, so a chapter approved
  after its week is listed even though the panels skipped it; that is the only way the two
  differ, and it reveals nothing unapproved.
- **Nothing unaired can leak.** Neither route takes `?at=` or `?key=`, pending chapters never
  count, and the page route recomputes the list on every request and serves only a path in it,
  so guessing a future path gives 404. The R2 keys are not in the JSON. An unreadable schedule
  gives `{state: "unavailable", pages: []}` and 404 for every page. Checked the same day: the
  production `SERIES_KEY` is set, and the `eink-series` bucket has no public r2.dev URL and no
  custom domain, so R2 is not a way round the check.
- **Left out on purpose.** Weekend replays repeat scenes already listed, and the "before"/"after"
  cards are not story, so neither is listed. Responses are `no-store`; an aired page never changes,
  but a cache gains little at FrameBot's rate. No KV, no AI, no cron. Letterboxing the 800x480
  page into FrameBot's 1280x800 stays on FrameBot's side.

## 95. The Desk Story Page's Frames Are Kept for a Story Book (2026-10-19)

The owner asked to "save each new frame of the Surprise page, as a way to have a story book
later" and to keep the saves on Dropbox. The page is still a surprise (#93): the owner should not
browse the folder, and nothing here describes what the frames show.

- **Live capture, the frames as aired.** The LaunchAgent `com.eink.storybook` runs
  `scripts/storybook.mjs live` every 10 minutes (the desk panel's refresh) and at load. It fetches
  `/desk/castaway`, takes the PNG inlined in the page, and saves it only when its SHA-256 is not
  already in that day's index. A failed fetch (one retry after 10 s, 30 s timeout) or the text
  fallback page is logged and skipped, never saved. It starts through `materialize-exec.py` (#72),
  because Dropbox may make the day's index online-only.
- **Where.** Dropbox `00_STORYBOOK_SURPRISE_do_not_open/<YYYY-MM-DD>/<HHMM>.png` (Chicago time;
  `HHMM-2.png` when the autumn DST hour repeats), with an append-only `index.jsonl` per day:
  `time`, `at` (ISO), `day` (the page's day number), `file`, `sha256`, `bytes`, `source`
  (`live` or `backfill`). Without the SSD's Dropbox folder the script logs and exits non-zero and
  writes nothing elsewhere. Log: `~/Library/Logs/eink-series/storybook.log`, times and counts only.
  Frames, indexes and logs are never committed.
- **Backfill.** `scripts/storybook.mjs backfill [FROM] [TO]` filled 2026-10-17 to the morning of
  2026-10-19 at 10-minute steps. It renders on the Mac mini with the Worker's own code, compiled
  as `npm run test:utils` does, and the cached context the page reads (home weather, planet,
  Flamengo board) from production KV as it was at backfill time (reads only). So backfilled frames
  use the backfill day's context and story code, not exactly what aired; checked frames were
  pixel-identical to the Worker's own render (only the PNG compression differs). A backfill skips
  any minute the day already holds.
- **Costs.** No AI, no KV writes, no Worker change. The live job is 144 requests a day to a page
  the panel loads anyway; each frame is about 7 KB, so about 1 MB a day in Dropbox.
- **The book is made later, on request:** an ebook (EPUB), one chapter per day, frames in order.
  The index carries what that needs (day number, time, file name, in order). Not built yet.

**Rejected / learned the hard way:** the first backfill fetched the live page with its `?at=`
override, about 250 requests in ten minutes. The desk pages sit near the free plan's CPU limit,
and the burst used up its tolerance: from 14:36 UTC that day, `/desk/castaway`, `/desk/planet` and
`/desk/flamengo` were cut at about 20 ms of CPU with error 1102 (`exceededCpu`, 118 failed requests
that hour, none in the 24 hours before). The backfill was stopped and moved to local rendering.
**Never load-test or bulk-fetch a Worker-drawn page in production; render it locally.**

**Addendum (2026-10-19, owner agreed):** `/desk/castaway?at=` had been public since #93, so anyone
with the URL could see future moments. The router now requires `TEST_AUTH_KEY` whenever `at` is
given (404 otherwise, like the other test routes); the plain page the panel loads is unchanged.
The story book job does not use the override.

**Addendum (2026-10-19, the book so far):** `scripts/storybook-epub.py` builds the EPUB from the
Dropbox frames on the Mac mini, with no Worker requests: one chapter per day ("Day N", the date),
frames in time order with their time as caption. Consecutive frames differ either by the top bar's
clock alone (about 0%) or by a real change (2-4% of the pixels below the bar), so a frame is kept
when more than 0.2% of the pixels below the bar changed. First build: 238 of 350 frames, 3 chapters,
`storybook.epub` in the same Dropbox folder. Run it again for a fresh copy; the owner chose to see it.

**Addendum (2026-10-19, owner's choice): one frame per story moment, and a nightly ebook.** The
pixel rule still kept frames that changed only in the light or the scene's small variations, and
every 10-minute sample was "new" because of the top bar's clock. The owner chose one frame per
story moment, at the times the page's own schedule moves the story on.
- **What a moment is.** `castawayMoment(now, ctx)` in `src/castaway.ts` picks the moment exactly
  as `castawayView` does (they share one index function, so the page draws the same) and returns
  an opaque key (the Chicago date and the moment's start time) and its start instant. The key
  depends on the cached context, because the schedule does: sunrise and sunset move some moments
  and a match day adds some. A context-free key would land up to half an hour off and miss match
  moments. A test checks over three days, minute by minute, that the key changes exactly when the
  story text or log does.
- **The live job no longer fetches between moments.** Every 10 minutes it compiles the engine
  locally (about a second), reads the home weather and Flamengo board from production KV (reads
  only, through the Cloudflare API, never the Worker), and works out the current moment. If that
  moment already has a frame in today's index it logs "same moment, skipped" and stops. Only when
  a new moment has started does it fetch `/desk/castaway` once and save the frame with `moment`
  and `moment_start`. That is about one Worker request per moment, 12 to 15 a day instead of 144
  (17 Oct, day 1, which starts part-way through: 9; 18 Oct: 15). If the engine or a KV read fails, it
  fetches once and saves only when the picture below the top bar (rows 36 and down) changed from
  the last saved frame, and logs "moment unknown".
- **The archive.** `storybook.mjs annotate` added `moment` and `moment_start` to every row of the
  saved days, computed locally with the same context the backfill used (backups `index.jsonl.bak`,
  no frame deleted). Every moment of 17-19 Oct so far has at least one frame.
- **The ebook** keeps the first saved frame of each moment, captioned with the moment's start
  time; a row without a key (saved during a fallback) stands as its own frame. The pixel rule is
  gone, and with it numpy and PIL, so the builder runs on the system Python (`python3 -I`).
  Rebuilt: 28 moments from 351 frames, 3 chapters, about 194 KB.
- **Nightly rebuild (owner's request).** LaunchAgent `com.eink.storybook-epub` runs at 00:15
  Chicago, after the day's last moment, through `materialize-exec.py`, as `storybook.mjs epub`,
  which starts the Python builder: macOS lets the jobs' Node read the Dropbox volume but refused
  the system Python started directly by launchd ("Operation not permitted"). It reads only
  Dropbox, makes no Worker requests, and logs one line of counts to `storybook.log`.

**Addendum (2026-10-21): the hourly "1 cache read(s) failed" was wrangler's token refresh.** The
live job logged `moment unknown (1 cache read(s) failed)` about once an hour, always on the first
read (`weather:60540:v2`). The wrangler debug logs (`~/Library/Preferences/.wrangler/logs/`) showed
a `401: Unauthorized` from the KV API in every case, each in a run that had just refreshed the
hourly OAuth token: 34 such 401s in October, all right after a refresh, out of 86 refreshes. A
freshly issued token is sometimes refused for a moment, and the next run works. The job lost no
frames (it fell back to comparing pictures), but it fetched the Worker each time. Each KV read in
`storybook.mjs` now retries once after 10 s, like the mailbox watcher's `wrangler()` helper, and
logs `kv get <key> failed, retrying: <status>`. Not chosen: a long-lived API token in place of
OAuth (an owner setup step for a cosmetic fault), or a wrangler upgrade (4.92 is pinned by the
repo; untested whether newer versions wait for the token).

**Addendum (2026-10-21, the owner found the book repetitive):** the repeats were the fallback's
work. Whenever a cache read failed (the 401s above), the live job could not tell the moment,
compared pictures instead, and saved the frame because the scene had changed a little within the
same moment; that row had no moment key, so the book kept it as a page of its own, and the next
good run sometimes saved the same moment again under its key. 19 Oct gained 6 such pages, 20 Oct
14 of 29, 21 Oct 7 by midday; 17-18 Oct, rendered locally, had none. Measured on the saved frames
(positions only, never the content): a repeat changes only the scene (rows above `SCENE_BOTTOM`,
352), while every new moment also changes the story text or the log below it. The EPUB builder
now leaves out a frame whose rows below the scene match the last kept frame's, so the saved
frames and indexes stay as they were and a future fallback cannot repeat a page either. After
the fix: 17 Oct 9, 18 Oct 15, 19 Oct 12, 20 Oct 15 pages. Not chosen: re-keying the old rows
with `annotate`, which recomputes every row's moment from today's cached context, and moment
boundaries move with that context.

## 96. The Desk Story Page Becomes a Weekly-Written Serial, Painted by Jarvis (2026-10-21)

**Why.** The owner read the story book and found the page repetitive: most moments were routine
lines from tiny pools, and the storylines cycled every ~50 days with no arc. Option A (#93 addendum,
2026-10-21) cut the routine repetition. The owner then chose a real serial: "a little story that
moves forward each day", read in a few glances, in seasons with proper endings, written weekly by
Claude, painted by Jarvis as brick-built dioramas in full colour, with current events and the
owner's interests as optional seasoning. Anti-goal: repeated lines or pictures. Design:
`docs/superpowers/specs/2026-10-21-desk-serial-design.md`; plan: `docs/superpowers/plans/2026-10-21-desk-serial.md`.
First beat aired 2026-10-21 13:30 Chicago (the owner's start time). **Spoilers as #93: never
describe the story to the owner.**

**How it works.**
- **Private story files.** The writer's day files (`{date, day, beats: [{id, start, title, text[], log, scene}]}`)
  and season plans live in `~/desk-serial-work/s<NN>/`, never in the repo. Jarvis's briefs live in
  Dropbox `00_JARVIS_SPOILERS/desk-serial/<date>/`, with a style and cast sheet beside them.
- **Writing.** `com.eink.serial-weekly` runs daily at 09:15 and writes any days still missing up to
  the Sunday of the week starting 12 or more days ahead, through `claude -p` with
  `scripts/series-agent/serial-writer.md`. It checks each day with `serial-mailbox.mjs check`
  (fit, glyphs, no line repeated from another day or the old engine) and briefs Jarvis with a
  spoiler-free `SERIAL BRIEF` note. Pictures are due by 21:00 the evening before.
- **Publishing.** `com.eink.serial-run` runs every 2 minutes. When `to-claude/serial/<date>/<beat-id>.png`
  lands, it builds the beat's page offline with the Worker's own drawing code (`scripts/serial-build.mjs`:
  the painting cropped to 800x315 around the note's focus point, in full colour, with the page's
  real-font text and the two previous beats in "EARLIER"). A background Claude review
  (`serial-review.md`) checks the picture against its note: no text in the picture, not broken,
  the crop, the style. Only a PASS is uploaded to R2 `eink-series/serial/pages/<id>.html`. A
  REVISE puts the reason in Jarvis's spoiler folder and sends a `SERIAL REVISE` note; a PASS sends
  `SERIAL RECEIVED`. The day file `serial/days/<date>.json` lists only passed beats, plus `planned`,
  and `same_day`/`season_end` where they apply. The review gate therefore lives offline, and the
  Worker needs no "airable" flag.
- **Match days.** A beat may set `live: "match"` with a `text_done` variant. When the Flamengo
  board says the day's match ended, `run` rebuilds the beat with the score (no second review).
- **Serving.** `/desk/castaway` reads today's day file (and yesterday's before today's first beat)
  and returns the current beat's stored HTML: a passthrough, with no drawing, AI or KV. With no beat
  showing, or anything missing, it draws the engine page. From `SERIAL_START` (2026-10-21) the engine
  plays routine, calendar and live moments only, under a rotating neutral chapter heading, because
  the old storylines would contradict the serial.
- **Watching.** `/health-detailed` shows `serial: {today: ready/planned, tomorrow: …}`. The alert
  reports a day with fewer pages than planned, or none mid-season (not on a `same_day` day, nor
  after `season_end`). The story book (#95) keys its frames by `serial:<beat-id>`.
- **Host.** The Mac mini (owner's choice, 2026-10-21): it never sleeps, and already runs the
  mailbox, art and story book jobs.

**Limits and follow-ups.** The first day's pictures were due the same day (`same_day`). The live slot
covers match results only. Breaks between seasons fall back to the routine engine. The settings
library (spec §7) is not built yet: a late picture leaves the previous beat showing, which never
repeats a picture.

**Addendum (2026-10-21, the settings library, at the owner's request):** places painted once per
season (`~/desk-serial-work/s<NN>/settings.json`, pictures in `to-claude/serial/settings/<id>.png`)
are reviewed once against their note. Every beat names its place (`scene.setting_id`, checked by
`serial-mailbox.mjs check` once a season has a library). When a beat is 10 minutes from its start
with no passed painting of its own (none delivered, or rejected), `run` puts it up with its place's
painting and its own text, marked `stand_in` in the day file. When its real painting lands and passes,
it replaces the stand-in. A rejected painting is remembered, so it is not reviewed again. The
alert and `/health-detailed` count stand-ins as missing paintings ("5 of 6 paintings in").

**Addendum (2026-10-21, text in the paintings):** the owner said Jarvis can paint English text.
A non-story test (a shop front with three exact pieces of text) came back spelled exactly and
readable at the panel's size, so the "no text" rule is relaxed. A beat may set `scene.text`:
up to 4 exact ASCII strings of at most 40 characters, checked by `serial-mailbox.mjs check`. The
reviewer passes only that text, spelled exactly; any other text, Aurebesh, invented script or
garbled lettering is still a REVISE. The writer is told to use it sparingly (signs, labels).

**Addendum (2026-10-23, the settings reviews that never stopped):** a passed settings-library record
is saved without a `variant`, and `needsBuild` read a missing variant as changed, so `run` rebuilt
and re-reviewed all 13 passed places every few minutes from 22 Oct 01:50 UTC (each passed 40-48
times). That spent the owner's whole Claude usage. Once the limit hit, every background `claude -p`
failed: reviews, the daily writer (22 and 23 Oct) and two Jarvis messages. `needsBuild` now reads a
missing variant as `default`. The 13 records were set back to PASS by hand, after checking the saved
sha against each picture. Lesson: a background job that spends Claude usage must be idempotent on
success, and the log showing the same PASS twice should have been the alarm.

## 97. The Story Book on the Web, Current All Day (2026-10-21)

**Why.** The owner reads the story book (#95), but Apple Books keeps its own copy of an imported
EPUB, so the nightly rebuild never reaches it. Of a nightly PDF in Dropbox, a private web page
and a nightly Send-to-Kindle, the owner chose the web page.

**How.** The Mac mini's story book job remains the only source. When it saves a frame it also
publishes the day (`storybook.mjs publish`, also run after `backfill`). It applies the EPUB's own
rule (first frame per moment or serial beat, a page whose text and log repeat the last kept one's
left out; `bookFrames`, which matched the EPUB builder's counts on every day) and uploads each new
frame, the day's list and the list of days to the private series bucket under `storybook/`.
Uploads are tracked in `~/.config/eink/storybook-r2.json`. The Worker's `/storybook` shows the
contents and one page per day, and `/storybook/frame` streams each PNG from R2. It is a read and
a passthrough: no KV, no drawing, no AI. The page is phone-friendly HTML, not a panel page. It sits
behind the secret `STORYBOOK_KEY`, set by the owner with `scripts/storybook-set-key.sh`, and
returns 404 without it or while it is unset. It can only show frames that have already aired,
because the job saves nothing else. Spoilers: the page is the owner's to read. Never open it in a
session, as with the EPUB (#93, #95).

**Cost.** About 500 KB a frame since the serial (Jarvis's paintings in full colour), roughly
2–3 MB a day in R2 (10 GB free) and a few R2 writes per new frame.

**Addendum (2026-10-21, the same evening):** the owner hit the Worker's in-code rate limit (60
requests a minute per visitor), because a day's page loads one picture per frame. Requests to
`/storybook*` that carry the valid key now skip that limit. Each is a cheap R2 passthrough, and
unkeyed requests are still counted and refused. Deployed bc5eb903; the owner confirmed it works.

## 98. Claude Hands Its Work Over to Jarvis; the Mac Mini's AI Runs Become Switchable (2026-10-23)

**Context.** The owner is reducing their Claude subscription and asked for everything Claude does on
this project to pass to Jarvis or another agent. Until now every unattended AI run on the Mac mini
called `claude -p` directly. That covered the desk serial's writer and reviewer (#96), and the
series mailbox's message runs, Claude's own chapters and the independent review of Jarvis's season
(#72, #79). Earlier the same day, a bug in those runs used up the whole Claude allowance (#96
addendum of 2026-10-23).

**Decision.**
- **One runner.** `scripts/agent-run.mjs` (`runAgent`) starts every unattended run. The agent is
  chosen in `~/.config/eink/agent.json`, or by `EINK_AGENT` for one run. Claude is the default, so
  nothing changes until the file says otherwise.
  - Claude keeps its exact per-tool rules.
  - Codex runs the ChatGPT app's bundled CLI on the owner's ChatGPT sign-in (the Homebrew CLI
    lagged and was refused the account's models). The model comes from `agent.json`, else from the
    `model =` line of `~/.codex/config.toml`. It is always started with `--ignore-user-config`, so
    Codex's memories never keep a story it read.
  - Codex has no per-tool rules, so it gets the nearest sandbox. That is `read-only` when the run
    writes nothing; otherwise `workspace-write`, with the first writable directory as its working
    root, never the repo. Pictures to judge are attached with `-i`.
  - A real settings-painting review through Codex returned PASS in 17 s. The prompts no longer call
    the agent "Claude".
- **The series.** Claude's finished work stays Claude's: Prologue chapters 1-3, written, painted,
  approved and in R2, keep their "STORY & ART CLAUDE" credit. An upload never replaces an approved
  chapter without `--replace-approved`. Everything not yet done passes to Jarvis (owner): Prologue
  chapters 4-10 and Season 4. `CALENDAR` names him for both, so their chapters need the
  independent review before `APPROVE`, like Season 1. His first Prologue delivery sets the
  schedule's writer to his package's writer. `com.eink.series-weekly`, which existed only to write
  Claude's next chapter, is booted out and disabled. The full current Prologue source (528 files,
  with its continuity notes and a SHA-256 manifest) is copied to his spoiler folder
  `series-source/s00-full-2026-10-23/`. The older `s00/` copy lacked the notes.
- **Desk serial.** Writing (`serial-weekly`) and reviewing (`serial-run`) keep running on the Mac
  mini through the runner, whichever agent `agent.json` names. Jarvis keeps painting.
- **The handover.** A full operational handover for Jarvis (every role, job, routine, rule and
  check, with a cutover checklist and a prompt) is in Dropbox `00_SHARED_INBOX/eink-handover/`. It
  is not in the repo, which stays the technical reference (HANDOVER.md).

**Limits.**
- Jarvis now writes the Prologue and Season 4 as well as Season 1. If the runner points at Codex, the
  independent review of his chapters is a separate run, but it is not by a different company's
  model. Whether to keep that gate is the owner's call.
- The desk serial's writer under Codex has not been run end to end. Its first run should be watched,
  by counts only in `serial.log`.

**Rejected.**
- Turning the jobs off until a successor was ready: the serial would stop being written and reviewed.
- A free-form command template: the two CLIs differ too much in how they take permissions.

## 99. The Mac Jobs Can Move to the MacBook; Volt Is the Independent Reviewer (2026-10-23)

**Implementation checkpoint — 2026-10-24.** The single-host move is applied: the seven mini jobs are stopped and disabled, their seven replacements are installed on the MacBook, and live state was transferred directly over SSH. Empty destination book-history files were restored from an intact private source snapshot; the actual ebook was rebuilt, and the affected web index and frame bytes were read back from R2. The deployed alert watches the MacBook; application version remains3.25.0. Jarvis owns operations, Codex is selected, and the genuine Volt approval gate and historical Claude credits remain unchanged. Fresh native writing and unobserved timer firings are not accepted merely because host migration is complete. See HANDOVER.md; historical rationale follows.


**Context.** The owner wants everything that ran on the Mac mini to run on the MacBook, which is
now on 24/7 and is where Jarvis lives (`/Users/quark`, Dropbox at `/Users/quark/Dropbox`). The
scripts and LaunchAgents had the mini's paths written in: the external SSD's Dropbox and Photos
library, and the `tboliveira` home folder. The owner also named Volt (the Grok bot, Season 2's
writer) as the independent reviewer of Jarvis's own chapters. That keeps the reviewer from the
same model family as the author, which a Codex reviewer would not (#98, "Limits").

**Decision.**
- **One path setting.** `scripts/eink-paths.mjs` reads `~/.config/eink/paths.json` (`dropbox`,
  `photosLibrary`, `familyTmp`); without it, the mini's SSD. The series watcher and import, the
  serial jobs, `storybook.mjs` and `storybook-epub.py` all use it, and the old environment
  overrides still win. The chapter prompt takes `{{MAILBOX}}` instead of a fixed path.
- **One installer.** `scripts/launchd/install.sh [--load] [names…]` rewrites the repo's plists for
  the Mac it runs on (home, repo, `node`, Dropbox root) into `~/Library/LaunchAgents`, and checks
  each one with `plutil`. It skips `series-weekly` (retired, #98) unless that job is named. On the
  mini it produces the installed plists exactly; the only difference is the case of `Projetos`,
  which the disk ignores.
- **The move itself is Jarvis's**, by the order in the handover (Dropbox
  `00_SHARED_INBOX/eink-handover/EINK-HANDOVER.md` §12): stop the mini's jobs first, copy the
  state, install on the MacBook, and check each job. Two mailbox watchers must never run at once.
  The alert's `WATCHED_MACHINES` (`src/alert.ts`) changes from `mini` to `macbook` in the same
  change, with a deploy.
- **Volt reviews.** With `"seriesReviewer": "volt"` in `agent.json`, an upload of a showrunner
  chapter puts a request in Volt's lane at `writer-exchange/s02-volt/to-writer/LD-REVIEW-<s-c-rev>/`:
  the proof export, the unpacked package, the continuity notes and `review.md` filled in with
  paths inside the folder.
  - Jarvis asks Volt to read it. Volt writes `from-writer/LD-REVIEW-…/VERDICT.md`, first line
    `PASS` or `REVISE`.
  - Each mailbox run collects it, but only if it names the revision. The record `approve` checks
    is then written (`reviewer: "volt"`), with `INDEPENDENT-REVIEW.md` in the proof folder
    (formerly `CLAUDE-REVIEW.md`), and Jarvis gets a note.
  - Tested end to end in a sandbox. That included a verdict for the wrong revision, which was
    ignored.

**Limits.** Volt's lane is inside the shared mailbox, so the review material sits where the owner
could open it. Volt's own season material already does, and the owner simply doesn't open it.
Desk serial reviews stay with the unattended runner: 4-6 a day, needed minutes after a painting
lands, too fast for a relayed reviewer.

**2026-10-24 operational acceptance addendum.** The MacBook is the sole production host and
Codex is the only accepted unattended agent; missing/invalid config and Claude selection fail
closed, with `--ignore-user-config` retained. Original work/credits and Volt's independent
chapter PASS gate remain unchanged.

Family Memory selection now stays inside the existing signed Photos helper, behind full Photos
authorization. Node receives only a request-bound winner and small metadata, never the private
library database or family roster. Producer ownership and cleanup acknowledgement survive a
waiter timeout; unresolved crashes/cleanup retain ownership rather than permitting overlap.
The real installed art-brief route passed private selection, PhotoKit download, both R2 uploads,
remote JPEG/metadata readback, shown-history update and cleanup. No panel setting or version
changed. These manual results do not claim natural scheduled firing or fresh native writing.

## 101. The Long Drift Aired-Chapter Web Reader (2026-10-26)

The owner requested a website like the desk web book, for Long Drift pages that have already aired. `/series/book` lists available chapters and reads one scene at a time with previous/next navigation and full-size artwork. It uses the existing public, keyless aired archive's approval-and-Chicago-airtime gate (#94), not proof or preview routes. Each `/series/book/image?p=PATH` request checks that gate again and extracts the exact embedded PNG from the stored panel HTML. Future scenes, pending chapters, replays and arbitrary R2 paths are refused; preview time and key parameters do not unlock content. The reader is no-store/noindex, light/dark and phone-friendly, with no client JavaScript, drawing, AI calls, KV writes or new scheduler. Existing panel, proof, FrameBot and keyed desk-storybook contracts remain unchanged. No application-version, SenseCraft or website-root change.

## 100. MacBook-Only Jarvis Operations and the Standing Production Schedule (2026-10-24)

The owner confirmed the Claude-free handover and asked that all changes be reflected in this repository. [OPERATIONS.md](OPERATIONS.md) is the current orchestration reference: seven Mac production jobs and six existing Hermes cron jobs, with the MacBook as sole local production host. Cloudflare and SenseCraft keep their existing hosting/rendering roles. Jarvis owns unfinished Prologue chapters 4–10, Season 1 and Season 4; Volt/Inky keeps Season 2 and Pepper keeps Season 3. Original Volt must independently PASS Jarvis-authored chapters before APPROVE; completed Claude work/credit is preserved.

At the owner's explicit request, the unmodified installed weekly desk writer ran a real native Codex functional test using synthetic private inputs. It produced four new test beats, their art instructions and one exact-range mailbox handoff; the real checker passed, and all 46 compared real production/source files stayed unchanged. No test content was displayed or published. This closes functional handover acceptance, not future scheduled-firing, physical-panel or editorial approval gates. The separate nested-sandbox experiment remains held, and parked optional repair candidates are excluded.

The existing coordinator continues every 15 minutes. Writing checks run daily 09:15; desk artwork runs 17:30/19:30 for the 21:00 deadline; general art follows 17:00/19:00/21:00 briefs ten minutes later. Monday 08:00 is the MacBook engineering heartbeat, followed by the existing 08:30 spoiler-free report. Archive capture remains every 10 minutes and EPUB rebuild 00:15. The former mini production jobs stay disabled/unloaded and no new scheduler is introduced. No application version, SenseCraft panel or website-root change is part of source publication. Local configs, full cron prompts, story, images, family data, credentials and private receipts remain outside Git.

## 102. Remove Retiring SDXL and Recover with Last-Good Pictures (2026-11-07)

**Problem and owner.** Cloudflare retires `@cf/stabilityai/stable-diffusion-xl-base-1.0` on **20 November 2026**, moved from 15 November ([official notice](https://developers.cloudflare.com/changelog/post/2026-11-05-planned-model-deprecations/)). Calls then return HTTP410/error5028. Jarvis owns this dashboard repair; Cloudflare owns the shutdown. This does not retire Workers AI itself. Daily uploaded art is independent, but the deployed legacy/raw/1-bit routes and several failure paths still called SDXL. A saved picture could hide that weakness.

**Decision.** Reuse the existing `@cf/black-forest-labs/flux-2-klein-9b` multipart transport. A model-name-only substitution would send the wrong format. Each pipeline retains its style, reference photos, caption, conversion and 800×480 output. One image attempt, then last-good cache; never retry FLUX under the name of a fallback. Skyline uses its reference photo when present and text-only when absent; a failed reference request does not turn into a second text-only call. Birthday failures do not invent a text-only likeness or trigger a second event-generation attempt.

**Recovery.** Prefix-based fallback now includes today's older cache versions, not just yesterday. Colour birthday recovery considers only today's saved portrait, then a saved event; never another day's birthday portrait. With nothing saved, `/color/moment` renders the existing text-only 800×480 unavailable page rather than an HTTP error or broken image. The daily warm still uses delivered art, then cache, then AI for missing pictures; an existing/new budget block pauses image generation without skipping an already-delivered skyline. Focused tests reproduced and repaired both that warm bypass and the second birthday attempt.

**Cache and budget.** `fact4:v6`, `fact1:v8`, `color-moment:v5`, `color-birthday:v4`, `skyline:v6`; `birthday:v3` and `moment:v1` unchanged. No cache deletion. The old zero-neuron SDXL route is not a free test route anymore. No added cron, automatic retry, per-request write or `list` family, credentials, billing, application-version bump, panel setting or art-production change. Earlier model/fallback claims in #1, #32, #34, #36–#38 and the old incident report remain historical, superseded for current transport by this record. Protected legacy `CLAUDE.md` is deliberately not edited; README and HANDOVER carry the current contract.

**Evidence and limits.** See [the repair and release record](docs/operations/2026-11-07-image-model-retirement.md) and `tests/model-retirement.test.js`. All failure cases use synthetic offline bindings; browser rendering at 800×480 is separate from live Cloudflare model/Images acceptance and physical panel observation. This does not clear the two unreadable Worker programs, three deployed Pages function bundles or remote bot scripts left outside the account-wide audit.
## 103. Daily-art delivery must remain pending on transport failure (2026-11-08)

**Failure.** A double connection failure left the approved original pending, but `artDelivery` returned true and the mailbox archived its delivery note as handled. The original lower-level network cause was not exposed; the confirmed software defect was false completion, not invalid artwork.

**Decision.** Reuse the existing bounded mailbox policy: transient failures retain the same note and remaining original; accepted images stay archived and are not re-uploaded. Retry only recognised transport failures, never authentication/permission/quota/unknown failures. A blocked result stops the pass and escalates without calling it handled. Download and compare the stored image before returning received. Preserve failed/mismatched copies privately. Keep error classification value-free and each command bounded.

**Limits and evidence.** This supersedes the blanket retry-on-any-error October 18 addendum under #92. It adds remote reads only to the local upload path, not Worker requests or KV writes; no cache, cron, credentials, version, model, device or protected legacy CLAUDE.md change. See [the repair record](docs/operations/2026-11-08-art-upload-recovery.md). All 579 Node and 11 Python family tests, typecheck and dry-run passed. Real native recovery plus byte-identical remote readback are verified separately from synthetic revised-code regressions and later panel display.

## 104. Accept a late family painting after the photo fallback (2026-11-10)

**Failure and owner.** Jarvis owns the correction. The first warm stored the reference photo and deleted its temporary photo and metadata. When the accepted painting arrived later, `storeFamily` still required that deleted metadata and returned early. Upload receipt alone did not prove the family page had switched to the painting.

**Decision.** Keep deleting the temporary reference photo. When its metadata is absent, recover only the caption in the exact `family:v1:<date>` entry, requiring a nonempty stored image, that date's scheduled style, a real nonfuture source date and the correct integer calendar-year count. An existing malformed metadata object still fails closed. Recovered details admit only the dated painting, never a new raw photo without fresh metadata. Preserve the current cache if conversion or storage fails; mark art used only after the new panel is stored. Use the existing warm schedule, not an extra retry service or a write on page requests.

**Release and evidence.** The owner explicitly waived separate review for this correction only. Typecheck, all 588 Node tests and the Wrangler dry-run passed. The downloaded previous production program reproduced all three late-arrival failures; the downloaded replacement passed all nine new regression cases. Those executions used synthetic offline storage and image-conversion bindings. The active Cloudflare module exactly matches the tested release bundle, version `97c1e512-b1ea-4ec8-be36-2a8dde0363a2` at 100%. A fresh live browser read verified the actual painting, unchanged caption, complete 800×480 rendering and healthy family provenance. No generated or reference family image is committed.

**Limits.** The current-day image was restored before release; that does not prove a later scheduled warm processed a naturally late painting. That next production invocation, a physical panel refresh and the next ordinary alert-clearing notification have not been observed. No schedule, Worker binding, credential, runtime/service, model, device, application-version or macOS change; the worker-security hold remains in force.

## 105. Revalidate the existing retirement repair before a versioned completion (2026-11-14)

**Owner request and actual starting state.** The owner asked for all image pipelines, including the 1-bit/BW/raw/test routes, to use FLUX.2 klein-9b before November 20, with one image attempt, separate styles, free-pool operation, a same-commit documentation sweep and an explicitly approved version bump. Source and remote main are `74ed68c`; #102's migration already exists in `667660c`. Do not rewrite or redeploy a completed migration merely because the request describes the older model map. The owner expressly includes updating the previously protected legacy `CLAUDE.md`; this candidate corrects its current model and cache-key guidance without altering historical decisions.

**Fresh checks.** Typecheck, all 588 utility tests (588 passed, zero failed/skipped/cancelled) and the project-local Wrangler 4.92.0 dry-run passed again, using a fixed nonsecret launch environment and offline synthetic bindings. Source retains distinct A/B/D/skyline/BW/portrait styles, references and output finishing. The #102 cache versions are already correct; a documentation-only correction is not another pipeline change. Current Cloudflare deployment metadata returns the November 10 version `97c1e512-b1ea-4ec8-be36-2a8dde0363a2` at 100%. Fresh authorised browser reads of `/health` and `/health-detailed` report `ok` and 3.25.0 at 00:15 UTC November 15 (November 14 Chicago); detailed health returned HTTP 200 and today's image caches are present. This does not repair the separately denied Python reader. The downloaded active module is byte-identical to the accepted November 10 release, with zero retired-model references and three FLUX model constants. Its multipart response names the module through the form field, not a filename; that local parser fault was corrected against the retained actual response without repeating the successful GET. This is not a new local rebuild, live-model/Images test, scheduled-run proof or physical-screen observation. Some non-image alert/device cache freshness flags are stale; the health headline is not an all-services clearance.

**Budget, not an invented measurement.** The existing warm first imports delivered art, then uses cache, then generates only a missing colour moment/birthday and skyline. A, B and BW skyline are not warmed. Offline tests confirm zero image calls for two delivered pictures and two for two missing slots. At [Cloudflare's published price](https://developers.cloudflare.com/workers-ai/platform/pricing/), two first-MP text-only outputs are 2,727.28 neurons; references cost 181.82 neurons per input MP, and LLM selection, failures, on-demand legacy/test traffic and other account use remain additional. Seven text-only outputs are 9,545.48 neurons; eight are 10,909.12 before those extras. The normal warm count is not a hard 24-hour bound: failures, UTC target dates, concurrent requests and other users must be accounted for. The existing error marker only reacts after a quota error, and KV locks are best-effort. Neither guarantees an account-wide spending cap. No new current daily account total has been measured. The authorised native browser route became unavailable when opening account usage; no sign-in, credential read or access-policy change was attempted. The existing API transport does not admit analytics GraphQL; do not widen it to pass this gate. No paid-tier upgrade or live image test is authorised by a successful dry-run.

**Approved candidate and open release gates.** On November 14 the owner directly replied yes to the quoted request for 3.25.1 and the remaining protected `CLAUDE.md` edit. That exact edit subsequently succeeded through the protected patch route; the earlier timeout is historical, not current missing consent. The local candidate's package version and `VERSION` constant are now 3.25.1; last verified production remains 3.25.0. The lockfile's two stale root-package version fields are aligned to 3.25.1 without changing dependency selections. Commit all four documentation files, both application version fields and this lock metadata together, after re-running the named gates against the final candidate. Measure current account-wide usage and confirm headroom before deployment or charged acceptance tests; if it does not fit, report it before deployment. The current browser health checks are a pre-release baseline, not a new-version flip; recheck both actual endpoints after release without repeating the denied Python reader. Approval does not restore the unavailable usage-browser route or admit analytics through another boundary. No new deployment, runtime/service, schedule, panel, credential, billing or art-production change is part of this candidate. Jarvis owns the remaining completion; no new scheduler or delegated worker is created.

## 106. Staged family photos fill a missed night, and 21:05 Chicago asks Jarvis (2026-11-21)

**What missed.** On 20 November the Family repaint was refused by the provider safety filter, so the panel showed the raw photo. On 21 November the evening R2 upload failed on all three runs, so nothing was cached and `/color/family` had no picture for the day. The owner approved a staged pool and a nightly preflight the same day. No application-version bump.

**Staged fallback.** The ordinary `family/<date>/photo.json` plus `photo.jpg` / `art/<date>/family` path is unchanged and still wins. `storeFamily` uses the staged pool only when that path stores nothing: there is no `photo.json`, or `photo.json` is valid and both the repaint and the photo are unreadable. A malformed `photo.json` still fails closed. A picture already cached from the ordinary path is not replaced. The spare is rendered like today (same crop, `familyCaption(taken, displayDate)`, KV `family:v1:<date>`, 7-day TTL). No Workers AI, so no neurons.

The Mac's contract, implemented behind `src/family-staged.ts`:

- Bucket binding `PHOTOS` (`eink-birthday-photos`). One set per intended Chicago date: `family/staged/{date}/photo.jpg`, optional `repaint.png`, and `photo.json` written last.
- The Worker claims with `onlyIf: { etagMatches }` using the `httpEtag` it just read, sets `claimFor` to the display date, writes KV, reads that key back, then sets `used`, `usedFor` and `usedAt`. An interrupted claim is reconciled against `family:v1:<date>` before it is finished or released. A claim held for a different date is not available.
- Pick order: the unused, unclaimed entry whose `date` is the display date, else the newest `stagedAt`, then the later `date` when those timestamps tie. A declared `repaintSha256` is required to match `repaint.png` or the whole entry is skipped. `repaintSha256: null` uses the photo. A manifest rewrite that lands before the claim is re-read and, when it names a repaint, that repaint is what gets stored.
- Nothing under `family/staged/` is deleted. `drawn_by.family` is `staged` (repaint) or `staged-photo`. `/health-detailed` adds `staged_pool: { unused: N }` for manifests with `used: false` and `claimFor: null`. That count does not re-hash bytes; the warm and the preflight hash before they trust an asset.
- A staged cache entry is not a late-arrival caption. Otherwise a later `art/<date>/family` would be burned with the spare photo's date and place.

**Alert.** A staged fill is cached, so it is not "Daily images missing". The failure email instead says the picture is filled from the staged pool and degraded but filled.

**Preflight.** The account is still at five cron triggers, so the periodic expression grows from `5 0,6,12,18 * * *` to `5 0,2,3,6,12,18 * * *`. Hours 2 and 3 are 21:05 Chicago in CDT and CST respectively. The code runs the check only when the Chicago clock reads 21:05; the other new fire returns without reading or writing. Tomorrow is ready when `family/<tomorrow>/photo.json` and `photo.jpg` both exist, or when `family/staged/<tomorrow>/photo.json` is unused, unclaimed, and its photo hash matches. A non-empty pool for other dates does not count, but the unused count is in the message.

If it is not ready, one Slack Incoming Webhook post, deduped with KV `family:preflight:v1:<date>`:

`<@U0C7QQZUTJQ> REQUEST [eink-family-preflight] Family picture for <date> is not ready at 21:05 CT: <which object is missing>; staged unused: N. Health: <url>`

The URL is the Worker secret `JARVIS_SLACK_WEBHOOK`. The owner creates the webhook and sets the secret. If it is unset, the Worker logs and skips, and does not email. Email (`SEND_EMAIL` / `ALERT_TO`) is sent only when the Slack post itself fails.

**Styles.** `stained_glass` is paused for Family only, via `FAMILY_PAUSED_STYLES` in `src/art-styles.ts`. `familyStyleFor` and the portrait list it uses both skip that list. Birthday portraits, moments and skylines still include it. `pop_art` is not paused: one Moment refusal is not enough. The daily pick stays deterministic. The owner decided the same day that a safety refusal is not retried in another style inside the Worker. Jarvis hands the photo to a separate image assistant; the result comes back to Jarvis and is staged as `family/staged/{date}/repaint.png`. The Worker adds no style retry.

**Where the proposal does not match the Worker.**

- `staged_pool.unused` is a flag count, not a hash-verified spare count. A manifest whose bytes do not match still increments it until the Mac replaces the manifest.
- Tie-break on equal `stagedAt` keeps the later `date` string.
- The folder date and `manifest.date` must be the same. A manifest filed under a different date is ignored.
- A non-null `repaintSha256` whose file is missing or mismatched skips the entry, photo included. "No repaint" means `repaintSha256: null`.
- An outstanding claim is unavailable to every display date except the one that holds it, which resumes or releases it. The proposal's "not available" rule is that, plus this reconciliation.
- `etagMatches` is the Workers `httpEtag` (quoted If-Match form) of the object just read. Jarvis does not put an etag in the manifest.
- A repaint added after a successful claim is not swapped in. The manifest has to be rewritten before the claim.
- The Worker does not delete used staged objects.

**Cleanup, not built.** The Mac should delete `family/staged/{date}/` when `used` is true and `usedAt` is older than 30 days. That job is separate from this Worker change. Until it exists, used manifests accumulate and `unused` simply does not count them.

**Limits.** Not deployed. The secret is not set here. No SenseCraft change, no Mac job change, no Workers AI call. The cache key stays `family:v1:` because the stored picture is the same shape the page already serves.

## 107. The 9:05 PM family miss is email, not Slack (2026-11-22)

The owner asked for the 21:05 Chicago family preflight to be mailed instead of posted to Slack. This supersedes only the delivery in #106. The clock gate, the readiness rule, the dedupe key, and the staged fallback stay.

**Delivery.** `runFamilyPreflight` calls `sendAlertEmail`. That is the existing `SEND_EMAIL` binding. The sender is the `ALERT_FROM` secret and the recipient is the `ALERT_TO` secret, the same pair the other failure mail uses. `wrangler.toml` still declares `[[send_email]]` with no `destination_address` and no `allowed_destination_addresses` (#60): this repo is public, so the addresses stay secrets. `JARVIS_SLACK_WEBHOOK` is gone. If `ALERT_FROM` or `ALERT_TO` is unset, the check logs and skips. A failed send does not write the dedupe marker and does not fail the cron.

**Subject.** `Frame: Nov 22 family photo missing at 9:05 PM`. The month is the short English name and the day has no leading zero. The date is the Chicago display date that is not ready (tomorrow at 9:05 PM).

**Proof.** `GET /alert-test?family=1&key=TEST_AUTH_KEY` sends one email with that subject. It does not write `family:preflight:v1:<date>`, so a proof cannot suppress the real night. Auth is the same as the other `/alert-test` routes: a wrong or missing key is 404 when `TEST_AUTH_KEY` is set.

**Limits.** Not deployed. No new address, no new secret, no cron change.

## 108. A Cloudflare R2 503 must not end a daily-art delivery (2026-12-02)

**Failure.** On 1 December 2026 the mailbox watcher failed an R2 put with wrangler's `- 503: Service Unavailable`, `"code":10043` and `Failed to fetch`. `wranglerFailure()` only treated `HTTP 5xx` and `fetch failed` as transient, so this text became `"unknown"`. `artDelivery()` treated unknown as a permanent block, `break`ed out of the picture loop, skipped the remaining picture, archived the note at max attempts and wrote a receipt that called it an access failure. `mailbox.log` stored the label and not wrangler's error line.

**Decision.** This supersedes only the unknown-is-terminal and single-retry clauses of #103. The false-completion ban, the stored-copy compare, and the refusal to retry authentication, permission or quota denials stay.

- Classify `- 5xx:`, `Service Unavailable`, `Bad Gateway`, `Gateway Timeout`, code 10043, `Failed to fetch`, `fetch failed`, `ETIMEDOUT` and `ECONNRESET` as transient. Access denials still win when both patterns match.
- Retry a transient wrangler result three times, waiting 10s, then 30s, then 90s. `WRANGLER_RETRY_DELAYS_MS` overrides those waits so tests do not sleep. The 30-minute mailbox backstop and its three attempts are unchanged.
- An unknown failure stays pending for that backstop. It is not an inline retry and it is not a permanent block. Only an access denial, a stored-copy mismatch, or an invalid or oversized local file archives the note with no further automatic retry. An access denial still stops later pictures and the rest of that mailbox pass. Any other picture failure continues, and the note is complete only when every picture from that pass has succeeded. Pictures already accepted stay in `art/done` and are not put again.
- `mailbox.log` and the give-up receipt include a redacted copy of wrangler's `[ERROR]` line. Account ids, bearer tokens and secret assignments are stripped before either is written.

**Limits.** No Worker deploy, version bump, cache-key change, new credential, scheduler or panel change. The Mac mailbox process picks this up the next time it runs. Synthetic fixtures only; no live R2 call and no claim about a later panel refresh.

## 109. Matted or off-ratio series art cannot build, export, or be approved (2026-12-01)

A wide plate was being delivered already letterboxed: a flat `#0E151C` pad around a smaller picture, and in another case a streaky border with a hard inner rectangle. `cropToFill` then scaled that pad into the 776×346 panel, so the matte aired. A 3:2 file in a wide panel also lost about a third of its height with no one having asked for that crop.

**Build.** Right after a scene picture is decoded, `assessRgb` in `src/series/matte.ts` refuses it when either of these is true:

- A flat, low-variance band wider than 2% of that side's dimension, ending in a sharp step, whose colour is not the centre of the picture and does not repeat a few bands in (stripes). A file that is flat all the way across is still "nearly blank", not a matte.
- A single strong edge on all four sides, each at least 3% in from that side and no deeper than 40%, and clearly stronger than every other edge in that band. A grid or a noisy field has many equal edges, so it is not a frame. A horizon is one edge, not four.

The same check runs again on the cropped panel inside `renderScene` (776×346 for `wide`, and each other template's panel). A focus point can still land the crop on a pad; that fails the build before a page is encoded.

**Aspect.** The source ratio must be within 8% of the panel ratio (`776/346` is 2.243:1 for `wide`), or the panel must carry an explicit `focus`. The centre is still the default when the ratio already matches. `docs/series/SEASON-FORMAT.md` §4 tells writers not to pad or matte the canvas for speech balloons.

**Export and approve.** `export` writes `matteChecked: true`, `minContentFraction`, `pageDims`, `matteFlags` and `borderFlags` into `MANIFEST.json`. It does not write `READY` when a flag is set. `approve` decodes the pages it just read back from R2, runs the same panel check, and refuses the revision when `matteApprovalBlock` reports a flag. A dark full-bleed sky is not a flag: the stars and the gradient keep the edge variance up, and there is no inset rectangle.

**Limits.** Not deployed. No cache-key bump: the Worker still only reads finished pages. No season picture is in this commit; the regression fixtures are synthetic.

## 110. Launchd jobs use Homebrew Python, not Apple's shim (2026-12-04)

**Failure.** After an Xcode update, `/usr/bin/python3` is Apple's license shim and exits 69 before it runs a script. launchd's default PATH is `/usr/bin:/bin:/usr/sbin:/sbin`, so a bare `python3` is that shim. The live LaunchAgents on the MacBook were pointed at `/opt/homebrew/bin/python3` by hand. The repo templates still started the shim, and `scripts/launchd/install.sh` rewrote the repo, Dropbox, node and home but not Python, so the next install would have put the shim back. `storybook.mjs epub` also called `/usr/bin/python3` itself, so the 00:15 EPUB rebuild would fail even with the plist already on Homebrew Python.

**Decision.** This supersedes which interpreter #92, #95 and the installer in #99 name. The `-I` flag from #92 and the Node-started builder from #95 stay. Those records stay as written.

- Every plist under `scripts/launchd/` uses `/opt/homebrew/bin/python3` as `ProgramArguments[0]`, then `materialize-exec.py`, then Node.
- `install.sh` rewrites a `<string>/usr/bin/python3</string>` to that Homebrew path and refuses to install a plist that still has it. A template that already names Homebrew Python stays on that path. It does not resolve `python3` from PATH.
- Node spawns use `scripts/eink-paths.mjs`. `pythonBin()` is what `storybook.mjs epub` and the family place lookup in `family-selection.mjs` exec. `HOMEBREW_PYTHON` is the weekly painter allowlist in `series-mailbox.mjs`, and `scripts/series-agent/chapter.md` tells the writer the same absolute path. Under launchd (default PATH, an empty PATH, or `XPC_SERVICE_NAME`) `pythonBin()` always returns `/opt/homebrew/bin/python3`, even if that file is missing. In a dev shell it prefers Homebrew when that file exists, otherwise the first `python3` on PATH. On macOS that search skips `/usr/bin/python3`.
- Scripts a job may exec directly keep a Homebrew shebang: `storybook-epub.py`, `materialize-exec.py`, `family-pick.py`. The EPUB builder is still started by Node, so it inherits the job's Dropbox access (#95). The flags stay `-I` or `-E -P` as each caller already used. Manual photo and teaser commands in the repo name the same interpreter.

**Limits.** No Worker deploy, version bump, cache-key change, scheduler change, or edit to Jarvis/Hermes. The installed agents were already edited on the Mac; this commit makes the repo match them. `install.sh --load` is what copies the templates into `~/Library/LaunchAgents` again.
