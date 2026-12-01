/**
 * Desk panel Flamengo board: the league table, the next match, the last result
 * and recent form, read from ESPN's public keyless feeds (DECISIONS #70).
 *
 * Everything the page shows lives in one KV entry, `flamengo:v3:state`. A panel
 * request always draws from that entry and refreshes it in the background when
 * it has aged: every six hours on a quiet day, every half hour from kickoff
 * until four hours after, so a result lands soon after the whistle. That is at
 * most about a dozen writes a day (DECISIONS #62).
 *
 * The results request names the season taken from ESPN's Serie A calendar.
 * Without `?season=` the schedule answers 200 with no matches. Zone lines come
 * from Globo's `faixas_classificacao` (FotMob's legend now answers 401). When
 * ESPN has no completed matches or no fixtures, Globo's all-competitions
 * agenda fills that piece. An empty list from both must not wipe a saved run.
 *
 * Club crests are fetched at refresh time and kept in the same entry as RGB
 * (hud/crest.ts). They are never committed to the repository.
 */

import type { Env } from "./types";
import { flamengoCacheKey } from "./cache-keys";
import { fetchWithTimeout } from "./fetch-timeout";
import { crestColors } from "./hud/crest";
import { withBudget } from "./with-budget";

export const FLAMENGO_ID = "819";

const ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer";
const RESULTS_URL = `${ESPN}/all/teams/${FLAMENGO_ID}/schedule`;
const FIXTURES_URL = `${RESULTS_URL}?fixture=true`;
const resultsUrl = (season: number) => `${RESULTS_URL}?season=${season}`;
const TABLE_URL = "https://site.api.espn.com/apis/v2/sports/soccer/bra.1/standings";
/** Flamengo on Globo. ESPN's id stays 819 everywhere the page compares clubs. */
const GLOBO_FLAMENGO_ID = "262";
/**
 * Serie A editions Globo will answer. A year that is not listed is not guessed
 * into a slug: the previous edition is used, and a 404 from that leaves the
 * saved entry alone.
 */
export interface GloboEdition { year: number; id: string; slug: string }
export const GLOBO_EDITIONS: readonly GloboEdition[] = [
  {
    year: 2026,
    id: "d1a37fa4-e948-43a6-ba53-ab24ab3a45b1",
    slug: "fase-unica-campeonato-brasileiro-2026",
  },
];
const GEQL_URL = "https://geql.globo.com/graphql";
/** How many matches the agenda returns. Enough for the kept results and the cups. */
const GEQL_LIMIT = 80;
const teamUrl = (id: string) => `${ESPN}/all/teams/${encodeURIComponent(id)}`;
const crestUrl = (id: string) =>
  `https://a.espncdn.com/combiner/i?img=/i/teamlogos/soccer/500/${encodeURIComponent(id)}.png&w=96&h=96`;

const USER_AGENT = "eink-dashboard (personal project)";
const KV_TTL_SECONDS = 604800;
const HOUR = 3_600_000;
/** America/Sao_Paulo has been UTC−3 all year since 2019. Globo sends that clock with no offset. */
const SAO_PAULO_OFFSET_MS = 3 * HOUR;
/** How old the entry may get on a quiet day. */
const QUIET_TTL_MS = 6 * HOUR;
/** How old it may get while a match is on or has just ended. */
const MATCH_TTL_MS = HOUR / 2;
/** From kickoff, how long a match keeps the short refresh and counts as the one being played. */
const MATCH_WINDOW_MS = 4 * HOUR;
const COLD_BUDGET_MS = 6000;
/**
 * Completed matches kept, oldest dropped first. A season across every
 * competition fits in this window, which is also how many matches Globo's
 * agenda returns. The unbeaten run is counted over all of them. The card
 * still shows five.
 */
const KEPT_RESULTS = 80;
const KEPT_FIXTURES = 4;

export interface FlaTeam { id: string; name: string; abbr: string }

export interface FlaMatch {
  id: string;
  /** Kickoff, milliseconds since the epoch. */
  at: number;
  league: string;
  /** Round of a knockout tournament, such as "Semifinals". */
  stage?: string;
  home: FlaTeam;
  away: FlaTeam;
  /** Both set once the match is over. */
  homeScore: number | null;
  awayScore: number | null;
  done: boolean;
  venue?: string;
  /** The date is known and the kickoff time is not. `at` is noon in Brazil, for ordering. */
  untimed?: boolean;
}

export interface FlaRow {
  pos: number; id: string; name: string;
  p: number; w: number; d: number; l: number; gd: string; pts: number;
}

export interface FlaState {
  fetchedAt: number;
  table: FlaRow[];
  /** Finished matches, oldest first. */
  results: FlaMatch[];
  /** Matches still to come, soonest first. */
  fixtures: FlaMatch[];
  /** Places after which one zone of the table ends and another begins, e.g. [4, 5, 11, 16]. */
  zones: number[];
  /** A club's place in its own league, as ESPN words it, by team id. */
  standing: Record<string, string>;
  /** 96x96 RGB crests by team id (see hud/crest.ts). */
  crests: Record<string, string>;
}

// --- Reading ESPN's answers ---------------------------------------------------

type Obj = Record<string, unknown>;
const obj = (v: unknown): Obj => (v && typeof v === "object" ? (v as Obj) : {});
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const str = (v: unknown): string => (typeof v === "string" ? v.trim() : typeof v === "number" ? String(v) : "");

/** A score arrives as a number, a string, or an object holding either. */
function score(v: unknown): number | null {
  const raw = v && typeof v === "object" ? obj(v).value ?? obj(v).displayValue : v;
  if (raw === null || raw === undefined || raw === "") return null;
  const n = Number(raw);
  return Number.isFinite(n) && n >= 0 ? Math.round(n) : null;
}

function team(v: unknown): FlaTeam | null {
  const t = obj(obj(v).team);
  const id = str(t.id);
  const name = str(t.shortDisplayName) || str(t.displayName);
  if (!id || !name) return null;
  return { id, name, abbr: str(t.abbreviation) || name.slice(0, 3) };
}

/** Matches out of a team schedule answer. Anything malformed is left out. */
export function parseSchedule(json: unknown): FlaMatch[] {
  const out: FlaMatch[] = [];
  for (const raw of list(obj(json).events)) {
    const e = obj(raw);
    const comp = obj(list(e.competitions)[0]);
    const sides = list(comp.competitors);
    const homeSide = sides.find((s) => str(obj(s).homeAway) === "home");
    const awaySide = sides.find((s) => str(obj(s).homeAway) === "away");
    const home = team(homeSide);
    const away = team(awaySide);
    const at = Date.parse(str(e.date));
    const id = str(e.id);
    if (!id || !home || !away || !Number.isFinite(at)) continue;

    const league = obj(e.league);
    const status = obj(obj(comp.status).type);
    const homeScore = score(obj(homeSide).score);
    const awayScore = score(obj(awaySide).score);
    // A postponed match is also "post"; only a completed one with a score is a result.
    const done = status.completed === true && homeScore !== null && awayScore !== null;
    const stage = league.isTournament === true ? str(obj(e.seasonType).name) : "";
    const venue = str(obj(comp.venue).fullName).replace(/\s*\(.*?\)\s*/g, " ").trim();
    out.push({
      id, at, league: str(league.name), home, away,
      homeScore: done ? homeScore : null, awayScore: done ? awayScore : null, done,
      ...(stage ? { stage } : {}), ...(venue ? { venue } : {}),
    });
  }
  return out.sort((a, b) => a.at - b.at);
}

/** The league table, top to bottom. */
export function parseTable(json: unknown): FlaRow[] {
  const entries = list(obj(obj(list(obj(json).children)[0]).standings).entries);
  const rows: FlaRow[] = [];
  for (const raw of entries) {
    const e = obj(raw);
    const t = obj(e.team);
    const stats = new Map(list(e.stats).map((s) => [str(obj(s).name), obj(s)]));
    const n = (k: string) => Number(stats.get(k)?.value ?? stats.get(k)?.displayValue);
    const id = str(t.id);
    const name = str(t.shortDisplayName) || str(t.displayName);
    const row = { pos: n("rank"), p: n("gamesPlayed"), w: n("wins"), d: n("ties"), l: n("losses"), pts: n("points") };
    if (!id || !name || Object.values(row).some((v) => !Number.isFinite(v))) continue;
    const diff = n("pointDifferential");
    const gd = Number.isFinite(diff) ? (diff > 0 ? `+${diff}` : String(diff)) : str(stats.get("pointDifferential")?.displayValue);
    rows.push({ ...row, id, name, gd });
  }
  return rows.sort((a, b) => a.pos - b.pos);
}

/** "1st in Argentine Liga Profesional de Fútbol", from a team answer. */
export function parseStanding(json: unknown): string | null {
  return str(obj(obj(json).team).standingSummary) || null;
}

/**
 * Where the table's zones change, from FotMob's legend: each entry lists the
 * row indices that share a fate (Libertadores, relegation and so on). Returns
 * the places a zone ends at, or null when the legend is missing or malformed.
 */
export function parseZones(json: unknown, clubs: number): number[] | null {
  const legend = list(obj(obj(list(json)[0]).data).legend);
  if (legend.length === 0 || clubs < 2) return null;
  const zoneOf = new Array<number>(clubs).fill(-1);
  for (let z = 0; z < legend.length; z++) {
    for (const i of list(obj(legend[z]).indices)) {
      if (typeof i !== "number" || !Number.isInteger(i) || i < 0 || i >= clubs) return null;
      zoneOf[i] = z;
    }
  }
  const ends: number[] = [];
  for (let i = 0; i < clubs - 1; i++) if (zoneOf[i] !== zoneOf[i + 1]) ends.push(i + 1);
  return ends.length ? ends : null;
}

/**
 * The edition to ask Globo for. The requested year when we know its slug;
 * otherwise the latest older edition. A future year with no slug does not
 * invent a URL. No year at all uses the latest edition we do know.
 */
export function globoEditionFor(year: number | null): GloboEdition | null {
  const editions = [...GLOBO_EDITIONS].sort((a, b) => a.year - b.year);
  if (editions.length === 0) return null;
  if (year === null) return editions[editions.length - 1];
  return editions.find((e) => e.year === year) ?? [...editions].reverse().find((e) => e.year < year) ?? null;
}

const globoBase = (edition: GloboEdition) =>
  `https://api.globoesporte.globo.com/tabela/${edition.id}/fase/${edition.slug}`;

/** Trailing slash is required: without it Globo redirects to an internal host. */
export function globoClassificacaoUrl(edition: GloboEdition): string {
  return `${globoBase(edition)}/classificacao/`;
}

/**
 * A Brazil-local clock with no offset (`2026-11-29T16:00`). Returns epoch
 * milliseconds, or NaN when it is not a clock. A value that already carries Z
 * or an offset is parsed as that instant.
 */
export function globoInstant(value: unknown): number {
  const s = str(value);
  if (/[zZ]$|[+-]\d{2}:\d{2}$/.test(s)) {
    const t = Date.parse(s);
    return Number.isFinite(t) ? t : NaN;
  }
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?$/.exec(s);
  if (!m) return NaN;
  const asUtc = Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), Number(m[6] ?? 0));
  return Number.isFinite(asUtc) ? asUtc + SAO_PAULO_OFFSET_MS : NaN;
}

/** The agenda query, sent in full. Globo does not need a persisted-query hash. */
const GEQL_QUERY = `query byTeamQuery($teamId: Int!, $limit: TeamChampionshipMatchesLimit = 80) {
  teamAgenda(teamId: $teamId, limit: $limit) {
    past: items(filter: { moment: PAST }) { ...soccerEvent }
    future: items(filter: { moment: FUTURE }) { ...soccerEvent }
  }
}
fragment soccerEvent on SoccerEvent {
  match {
    id
    startDate
    startHour
    round
    moment
    result
    scoreboard { home away penalty { home away } }
    firstContestant { ... on Team { id popularName name } }
    secondContestant { ... on Team { id popularName name } }
    phase { name championshipEdition { championship { name } } }
    location { popularName }
  }
}`;

export function globoAgendaBody(): string {
  return JSON.stringify({
    operationName: "byTeamQuery",
    query: GEQL_QUERY,
    variables: { teamId: Number(GLOBO_FLAMENGO_ID), limit: GEQL_LIMIT },
  });
}

function agendaSide(v: unknown): FlaTeam | null {
  const t = obj(v);
  const raw = str(t.id);
  const name = str(t.popularName) || str(t.name);
  if (!raw || !name) return null;
  return { id: raw === GLOBO_FLAMENGO_ID ? FLAMENGO_ID : raw, name, abbr: name.slice(0, 3).toUpperCase() };
}

/** A phase such as "Final". "Fase única" is the league itself and is not a round. */
function agendaStage(name: string): string {
  return /^fase única$/i.test(name) ? "" : name;
}

function agendaMatch(raw: unknown, done: boolean): FlaMatch | null {
  const m = obj(obj(raw).match);
  const home = agendaSide(m.firstContestant);
  const away = agendaSide(m.secondContestant);
  const id = str(m.id);
  const date = str(m.startDate);
  if (!id || !home || !away || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return null;
  const hour = str(m.startHour);
  const clock = /^(\d{2}):(\d{2})/.exec(hour);
  const untimed = !clock;
  const at = globoInstant(clock ? `${date}T${clock[1]}:${clock[2]}:00` : `${date}T12:00:00`);
  if (!Number.isFinite(at)) return null;
  const board = obj(m.scoreboard);
  const homeScore = score(board.home);
  const awayScore = score(board.away);
  const finished = done && homeScore !== null && awayScore !== null;
  const phase = obj(m.phase);
  const league = str(obj(obj(phase.championshipEdition).championship).name);
  const stage = agendaStage(str(phase.name));
  const venue = str(obj(m.location).popularName);
  return {
    id, at, league, home, away,
    homeScore: finished ? homeScore : null, awayScore: finished ? awayScore : null, done: finished,
    ...(stage ? { stage } : {}), ...(venue ? { venue } : {}), ...(untimed ? { untimed: true } : {}),
  };
}

/** Completed and upcoming matches from Globo's all-competitions agenda. */
export function parseGloboAgenda(json: unknown): { past: FlaMatch[]; future: FlaMatch[] } {
  const agenda = obj(obj(json).data).teamAgenda ?? obj(json).teamAgenda;
  const past = list(obj(agenda).past).map((item) => agendaMatch(item, true)).filter((m): m is FlaMatch => !!m && m.done);
  const future = list(obj(agenda).future).map((item) => agendaMatch(item, false)).filter((m): m is FlaMatch => !!m && !m.done);
  return {
    past: past.sort((a, b) => a.at - b.at),
    future: future.sort((a, b) => a.at - b.at),
  };
}

/** The Serie A table from `classificacao`. Flamengo's id is rewritten to ESPN's. */
export function parseGloboTable(json: unknown): FlaRow[] {
  const rows: FlaRow[] = [];
  for (const raw of list(obj(json).classificacao)) {
    const e = obj(raw);
    const globoId = str(e.equipe_id);
    const id = globoId === GLOBO_FLAMENGO_ID ? FLAMENGO_ID : globoId;
    const name = str(e.nome_popular);
    const nums = {
      pos: Number(e.ordem), p: Number(e.jogos), w: Number(e.vitorias),
      d: Number(e.empates), l: Number(e.derrotas), pts: Number(e.pontos), diff: Number(e.saldo_gols),
    };
    if (!id || !name || Object.values(nums).some((v) => !Number.isFinite(v))) continue;
    const gd = nums.diff > 0 ? `+${nums.diff}` : String(nums.diff);
    rows.push({ pos: nums.pos, id, name, p: nums.p, w: nums.w, d: nums.d, l: nums.l, gd, pts: nums.pts });
  }
  return rows.sort((a, b) => a.pos - b.pos);
}

/**
 * Where the table's colours change, from each row's `faixa_classificacao_cor`
 * (Libertadores, Pré-Libertadores, Sul-Americana, none, relegation). Places are
 * 1-based, matching the table. Null when the colours are missing.
 */
export function parseGloboZones(json: unknown, clubs: number): number[] | null {
  const rows = list(obj(json).classificacao)
    .map((r) => obj(r))
    .filter((r) => Number.isInteger(Number(r.ordem)))
    .sort((a, b) => Number(a.ordem) - Number(b.ordem));
  if (rows.length < 2 || clubs < 2) return null;
  const color = (r: Obj) => str(r.faixa_classificacao_cor);
  const ends: number[] = [];
  const n = Math.min(clubs, rows.length);
  for (let i = 0; i < n - 1; i++) if (color(rows[i]) !== color(rows[i + 1])) ends.push(Number(rows[i].ordem));
  return ends.length ? ends : null;
}

/** One season on Serie A's calendar, as the standings feed dates it. */
export interface FlaSeason { year: number; start: number; end: number }

/**
 * Seasons from the standings answer: the `seasons` list, plus the current
 * `season` when that year is not already listed. Entries without a year and a
 * real window are left out.
 */
export function parseSeasons(json: unknown): FlaSeason[] {
  const root = obj(json);
  const raw = [...list(root.seasons)];
  if (root.season && typeof root.season === "object") raw.push(root.season);
  const byYear = new Map<number, FlaSeason>();
  for (const item of raw) {
    const s = obj(item);
    const year = Number(s.year);
    const start = Date.parse(str(s.startDate));
    const end = Date.parse(str(s.endDate));
    if (!Number.isInteger(year) || year < 1900 || year > 2200) continue;
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
    if (!byYear.has(year)) byYear.set(year, { year, start, end });
  }
  return [...byYear.values()].sort((a, b) => a.year - b.year);
}

/**
 * The season `now` falls in. In the gap after one window ends and before the
 * next opens (the December–January break) this stays on the season that has
 * already started, so the year does not flip early.
 */
export function seasonYearAt(seasons: readonly FlaSeason[], now: number): number | null {
  if (seasons.length === 0) return null;
  const ordered = [...seasons].sort((a, b) => a.start - b.start || a.year - b.year);
  const open = ordered.filter((s) => now >= s.start && now < s.end);
  if (open.length) return open[open.length - 1].year;
  const started = ordered.filter((s) => s.start <= now);
  if (started.length) return started[started.length - 1].year;
  return ordered[0].year;
}

function earlierYear(seasons: readonly FlaSeason[], year: number): number | null {
  let best: number | null = null;
  for (const s of seasons) if (s.year < year && (best === null || s.year > best)) best = s.year;
  return best;
}

// --- Loading ------------------------------------------------------------------

export interface FlaSources {
  /** Parsed JSON, or null when the feed could not be read. `body` is a POST. */
  json: (url: string, body?: string) => Promise<unknown>;
  /** A club's crest as RGB, or null. */
  crest: (teamId: string) => Promise<string | null>;
}

const live: FlaSources = {
  async json(url, body) {
    try {
      // A feed that names no client is often refused. Globo and the old zone host both do this.
      const headers: Record<string, string> = { Accept: "application/json", "User-Agent": USER_AGENT };
      if (body) headers["Content-Type"] = "application/json";
      const res = await fetchWithTimeout(url, { method: body ? "POST" : "GET", headers, ...(body ? { body } : {}) }, 8000);
      if (!res.ok) console.error(`Flamengo: ${url} answered ${res.status}`);
      return res.ok ? await res.json() : null;
    } catch (err) {
      console.error(`Flamengo: ${url} failed:`, err);
      return null;
    }
  },
  async crest(teamId) {
    try {
      const res = await fetchWithTimeout(crestUrl(teamId), undefined, 8000);
      return res.ok ? await crestColors(new Uint8Array(await res.arrayBuffer())) : null;
    } catch (err) {
      console.error(`Flamengo: crest ${teamId} failed:`, err);
      return null;
    }
  },
};

/**
 * Read everything afresh. ESPN stays first, so a working season still carries
 * every competition. Globo's classification is the zone colours, and the spare
 * table. Its agenda is the spare results and fixtures, across every competition,
 * only when ESPN's copy is missing. An empty list from both keeps saved results.
 * With nothing saved, the previous ESPN season is tried. Returns null only when
 * there is nothing at all to show. Never throws.
 */
export async function loadFlamengo(
  now: number, previous: FlaState | null, src: FlaSources = live,
): Promise<FlaState | null> {
  try {
    const [fixturesJson, tableJson] = await Promise.all([
      src.json(FIXTURES_URL), src.json(TABLE_URL),
    ]);
    const seasons = parseSeasons(tableJson);
    const fromCalendar = seasonYearAt(seasons, now);
    const edition = globoEditionFor(fromCalendar);
    // A dead standings feed still names a season: the Globo edition we know.
    const year = fromCalendar ?? edition?.year ?? null;
    // The season has to be known before the results request. The classification
    // feed is the zone legend, and the spare table and fixture list.
    const [resultsJson, classJson] = await Promise.all([
      year === null ? Promise.resolve(null) : src.json(resultsUrl(year)),
      edition ? src.json(globoClassificacaoUrl(edition)) : Promise.resolve(null),
    ]);
    const feedsDown = !resultsJson && !fixturesJson && !tableJson && !classJson;
    const saved = (previous?.results ?? []).filter((m) => m.done);
    let doneMatches = resultsJson ? parseSchedule(resultsJson).filter((m) => m.done) : [];
    const espnFixtures = fixturesJson ? parseSchedule(fixturesJson) : null;
    const needAgenda = doneMatches.length === 0 || !(espnFixtures && espnFixtures.some((m) => !m.done));
    const agenda = needAgenda ? parseGloboAgenda(await src.json(GEQL_URL, globoAgendaBody())) : { past: [], future: [] };
    // Nothing answered anywhere: do not write a new entry over the saved one.
    if (feedsDown && agenda.past.length === 0 && agenda.future.length === 0) return null;
    if (doneMatches.length === 0 && agenda.past.length) doneMatches = agenda.past;
    if (doneMatches.length === 0 && saved.length > 0) {
      if (resultsJson || classJson) {
        const window = seasons.find((s) => s.year === year);
        const savedThisSeason = window ? saved.some((m) => m.at >= window.start && m.at < window.end) : true;
        if (savedThisSeason) console.error(`Flamengo: season ${year ?? "unknown"} had no completed matches; keeping saved results`);
      }
      doneMatches = saved;
    } else if (doneMatches.length === 0 && resultsJson && year !== null) {
      const prevYear = earlierYear(seasons, year);
      const earlierJson = prevYear === null ? null : await src.json(resultsUrl(prevYear));
      const older = earlierJson ? parseSchedule(earlierJson).filter((m) => m.done) : [];
      if (older.length) doneMatches = older;
    }

    const fixtureMatches = espnFixtures && espnFixtures.some((m) => !m.done)
      ? espnFixtures
      : agenda.future.length ? agenda.future : previous?.fixtures ?? [];

    // Completed matches come from the season schedule, or from Globo's agenda
    // when that schedule is empty. Upcoming matches stay on ESPN's fixture feed
    // while it has any, so the agenda cannot change a next match ESPN already
    // named. A match that has just finished is the done copy.
    const byId = new Map<string, FlaMatch>();
    const pooled = [...doneMatches, ...fixtureMatches];
    for (const m of pooled) if (!byId.get(m.id)?.done) byId.set(m.id, m);
    const all = [...byId.values()].sort((a, b) => a.at - b.at);
    // The whole kept window, not a short tail: the unbeaten run walks every one.
    const results = all.filter((m) => m.done).slice(-KEPT_RESULTS);
    const fixtures = all.filter((m) => !m.done && m.at > now - MATCH_WINDOW_MS).slice(0, KEPT_FIXTURES);

    const parsedTable = tableJson ? parseTable(tableJson) : [];
    const globoTable = classJson ? parseGloboTable(classJson) : [];
    const table = parsedTable.length ? parsedTable : globoTable.length ? globoTable : previous?.table ?? [];
    // Unknown zones draw no lines; they are never guessed. Globo's colours
    // replace FotMob, which now answers 401.
    const zones = (classJson ? parseGloboZones(classJson, table.length) : null) ?? previous?.zones ?? [];

    // Only the two clubs of the next match need a crest and a league position.
    const next = fixtures[0];
    const standing: Record<string, string> = {};
    const crests: Record<string, string> = {};
    if (next) {
      await Promise.all([next.home, next.away].map(async (t) => {
        const crest = previous?.crests[t.id] ?? (await src.crest(t.id));
        if (crest) crests[t.id] = crest;
        if (table.some((r) => r.id === t.id)) return;
        const summary = parseStanding(await src.json(teamUrl(t.id))) ?? previous?.standing[t.id];
        if (summary) standing[t.id] = summary;
      }));
    }
    return { fetchedAt: now, table, zones, results, fixtures, standing, crests };
  } catch (err) {
    console.error("Flamengo: load failed:", err);
    return null;
  }
}

// --- Cache --------------------------------------------------------------------

async function readCached(env: Env): Promise<FlaState | null> {
  try {
    const raw = await env.CACHE.get(flamengoCacheKey());
    if (!raw) return null;
    const s = JSON.parse(raw) as FlaState;
    const ok = Number.isFinite(s?.fetchedAt) && [s.table, s.zones, s.results, s.fixtures].every(Array.isArray)
      && s.standing && s.crests;
    return ok ? s : null;
  } catch {
    return null;
  }
}

/** True when the entry should be read again: sooner around a match than on a quiet day. */
export function needsRefresh(s: FlaState, now: number): boolean {
  const playing = s.fixtures.some((m) => now >= m.at && now < m.at + MATCH_WINDOW_MS);
  return now - s.fetchedAt >= (playing ? MATCH_TTL_MS : QUIET_TTL_MS);
}

export interface FlaOptions {
  ctx?: ExecutionContext;
  now?: number;
  /** Replaces ESPN, for tests. */
  sources?: FlaSources;
  /** How long to wait when nothing is cached. The cron can afford longer than a panel. */
  budgetMs?: number;
}

/**
 * What the page should show now: the cached entry, refreshed in the background
 * when it has aged. Null only when nothing has ever been cached and ESPN did
 * not answer in time.
 */
export async function getFlamengo(env: Env, opts: FlaOptions = {}): Promise<FlaState | null> {
  const now = opts.now ?? Date.now();
  const cached = await readCached(env);
  if (cached && !needsRefresh(cached, now)) return cached;

  const refresh = async (): Promise<FlaState | null> => {
    const fresh = await loadFlamengo(now, cached, opts.sources);
    if (fresh) {
      try {
        await env.CACHE.put(flamengoCacheKey(), JSON.stringify(fresh), { expirationTtl: KV_TTL_SECONDS });
      } catch (err) {
        console.error("Flamengo: cache write failed:", err);
      }
    }
    return fresh;
  };

  if (cached && opts.ctx) {
    opts.ctx.waitUntil(refresh());
    return cached;
  }
  const pending = refresh();
  opts.ctx?.waitUntil(pending);
  return (await withBudget(pending, opts.budgetMs ?? COLD_BUDGET_MS)) ?? cached;
}

// --- What the page shows --------------------------------------------------------

export type Outcome = "W" | "D" | "L";

export interface FlaSide { id: string; name: string; abbr: string; rank: string; crest?: string }

export interface FlaView {
  /** Flamengo's league place and points, for the top bar. */
  pill: string;
  table: FlaRow[];
  /** Places with a zone line under them. */
  zones: number[];
  /** League matches played and in a season. */
  played: { done: number; of: number } | null;
  next: {
    home: FlaSide; away: FlaSide; at: number; venue: string;
    league: string; stage: string; where: "HOME" | "AWAY"; live: boolean;
    /** The date is known and the kickoff clock is not. */
    untimed?: boolean;
  } | null;
  /** "1D 22H", "5H 12M", "45M" or "LIVE"; empty with no next match. */
  countdown: string;
  then: { opponent: string; where: "HOME" | "AWAY"; at: number; untimed?: boolean } | null;
  /** `score` reads home-away, as scores are printed. */
  last: { score: string; outcome: Outcome; opponent: string; where: "HOME" | "AWAY"; league: string; at: number } | null;
  /** Up to five, oldest first. */
  form: { outcome: Outcome; opponent: string }[];
  /** Matches in a row without losing, counting back from the latest. Null when no completed match is known. */
  unbeaten: number | null;
  /** First place cannot be caught on points. A tie at the maximum is not a clinch. */
  champion: boolean;
  /** Whole days since the data was read, when that is a day or more. */
  staleDays: number;
}

const LEAGUE_NAMES: Record<string, string> = {
  "Brazilian Serie A": "SERIE A",
  "Campeonato Brasileiro": "SERIE A",
  "CONMEBOL Libertadores": "COPA LIBERTADORES",
  "Taça Conmebol Libertadores": "COPA LIBERTADORES",
  "CONMEBOL Sudamericana": "COPA SUDAMERICANA",
  "Copa do Brasil": "COPA DO BRASIL",
  "Campeonato Carioca": "CARIOCA",
  "Recopa Sul-Americana": "RECOPA",
  "Supercopa do Brasil": "SUPERCOPA",
  "Copa Intercontinental": "COPA INTERCONTINENTAL",
  "Amistosos": "AMISTOSOS",
};

export function leagueName(name: string): string {
  return LEAGUE_NAMES[name] ?? name.toUpperCase();
}

export function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "TH" : ["TH", "ST", "ND", "RD"][n % 10] ?? "TH";
  return `${n}${suffix}`;
}

function countdown(ms: number): string {
  const minutes = Math.max(1, Math.round(ms / 60_000));
  const d = Math.floor(minutes / 1440);
  const h = Math.floor((minutes % 1440) / 60);
  const m = minutes % 60;
  return d > 0 ? `${d}D ${h}H` : h > 0 ? `${h}H ${m}M` : `${m}M`;
}

function outcomeOf(m: FlaMatch): Outcome {
  const ours = m.home.id === FLAMENGO_ID ? m.homeScore! : m.awayScore!;
  const theirs = m.home.id === FLAMENGO_ID ? m.awayScore! : m.homeScore!;
  return ours > theirs ? "W" : ours < theirs ? "L" : "D";
}

const opponentOf = (m: FlaMatch): FlaTeam => (m.home.id === FLAMENGO_ID ? m.away : m.home);
const whereOf = (m: FlaMatch): "HOME" | "AWAY" => (m.home.id === FLAMENGO_ID ? "HOME" : "AWAY");

/**
 * First place has finished the season on points alone. `totalRounds` is the
 * leader's games played, or a full home-and-away season when that is longer
 * (38 for 20 clubs). Second place must be strictly short of first even after
 * winning every game left. Equal points are not a clinch: tie-breakers are
 * not guessed. Any club can lead. The year is not part of it.
 */
export function titleClinched(table: readonly FlaRow[]): boolean {
  if (table.length < 2) return false;
  const ranked = [...table].sort((a, b) => a.pos - b.pos);
  const first = ranked[0];
  const second = ranked[1];
  const totalRounds = Math.max(first.p, (table.length - 1) * 2);
  return second.pts + (totalRounds - second.p) * 3 < first.pts;
}

export function flamengoView(s: FlaState | null, now: number): FlaView {
  const table = s?.table ?? [];
  const us = table.find((r) => r.id === FLAMENGO_ID);
  const upcoming = (s?.fixtures ?? []).filter((m) => m.at > now - MATCH_WINDOW_MS);
  const results = s?.results ?? [];
  const nextMatch = upcoming[0];
  const thenMatch = upcoming[1];
  const lastMatch = results[results.length - 1];

  const side = (t: FlaTeam): FlaSide => {
    const row = table.find((r) => r.id === t.id);
    const rank = row ? `${ordinal(row.pos)} IN SERIE A` : (s?.standing[t.id] ?? "").toUpperCase();
    const crest = s?.crests[t.id];
    return { ...t, rank, ...(crest ? { crest } : {}) };
  };

  let unbeaten: number | null = null;
  if (results.length) {
    unbeaten = 0;
    for (let i = results.length - 1; i >= 0 && outcomeOf(results[i]) !== "L"; i--) unbeaten++;
  }

  return {
    pill: us ? `${ordinal(us.pos)}  /  ${us.pts} PTS` : "FLAMENGO",
    table,
    zones: s?.zones ?? [],
    played: us ? { done: us.p, of: Math.max(us.p, (table.length - 1) * 2) } : null,
    next: nextMatch ? {
      home: side(nextMatch.home), away: side(nextMatch.away), at: nextMatch.at, venue: nextMatch.venue ?? "",
      league: leagueName(nextMatch.league), stage: (nextMatch.stage ?? "").toUpperCase(),
      where: whereOf(nextMatch), live: !nextMatch.untimed && now >= nextMatch.at,
      ...(nextMatch.untimed ? { untimed: true } : {}),
    } : null,
    countdown: !nextMatch ? "" : nextMatch.untimed ? "" : now >= nextMatch.at ? "LIVE" : countdown(nextMatch.at - now),
    then: thenMatch ? {
      opponent: opponentOf(thenMatch).name, where: whereOf(thenMatch), at: thenMatch.at,
      ...(thenMatch.untimed ? { untimed: true } : {}),
    } : null,
    last: lastMatch ? {
      score: `${lastMatch.homeScore}-${lastMatch.awayScore}`, outcome: outcomeOf(lastMatch),
      opponent: opponentOf(lastMatch).name, where: whereOf(lastMatch), league: leagueName(lastMatch.league), at: lastMatch.at,
    } : null,
    form: results.slice(-5).map((m) => ({ outcome: outcomeOf(m), opponent: opponentOf(m).abbr })),
    unbeaten,
    champion: titleClinched(table),
    staleDays: s ? Math.floor((now - s.fetchedAt) / (24 * HOUR)) : 0,
  };
}
