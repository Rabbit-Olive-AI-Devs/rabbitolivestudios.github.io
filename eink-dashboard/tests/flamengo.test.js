const assert = require("node:assert/strict");
const path = require("node:path");
const test = require("node:test");
const zlib = require("node:zlib");

const buildDir = process.env.EINK_TEST_BUILD_DIR || "/tmp/eink-dashboard-tests";
const fromBuild = (p) => require(path.join(buildDir, p));

const fla = fromBuild("src/flamengo.js");
const page = fromBuild("src/hud/flamengo-page.js");
const crest = fromBuild("src/hud/crest.js");
const cv = fromBuild("src/hud/canvas.js");
const type = fromBuild("src/hud/type.js");
const fonts = fromBuild("src/hud/fonts-data.js");
const desk = fromBuild("src/pages/desk.js");

const HOUR = 3_600_000;
const NOW = Date.parse("2026-10-14T02:00:00Z"); // 13/10 21:00 in Chicago

const FLA = { id: "819", abbreviation: "FLA", displayName: "Flamengo", shortDisplayName: "Flamengo" };
const club = (id, abbr, name) => ({ id, abbreviation: abbr, displayName: name, shortDisplayName: name });
const SERIE_A = { name: "Brazilian Serie A", isTournament: false };
const LIBERTADORES = { name: "CONMEBOL Libertadores", isTournament: true };

/** One event in the shape ESPN's team schedule uses. `score` null means not played. */
function event(id, date, league, home, away, score, extra = {}) {
  const side = (team, homeAway, goals) => ({
    homeAway, team,
    ...(goals === null ? {} : { score: { value: goals, displayValue: String(goals) }, winner: false }),
  });
  return {
    id, date, league, seasonType: { name: extra.stage ?? "2026 Brasileiro Serie A " },
    competitions: [{
      status: { type: { state: score ? "post" : "pre", completed: Boolean(score), ...(extra.status ?? {}) } },
      venue: extra.venue === undefined ? { fullName: "Estadio do Maracana" } : extra.venue,
      competitors: [side(home, "home", score ? score[0] : null), side(away, "away", score ? score[1] : null)],
    }],
  };
}

const REMO = club("4936", "REMO", "Remo");
const IDV = club("17086", "IDV", "Ind. del Valle");
const SANTOS = club("2674", "SAN", "Santos");
const FLU = club("3445", "FLU", "Fluminense");
const EST = club("8", "EST", "Estudiantes");
const BAHIA = club("9967", "BAH", "Bahia");

const RESULTS = {
  events: [
    // newest first, as ESPN sends them
    event("r5", "2026-10-11T20:30Z", SERIE_A, FLA, FLU, [1, 0]),
    event("r4", "2026-10-08T22:30Z", SERIE_A, SANTOS, FLA, [2, 2], { venue: { fullName: "Estádio Vila Belmiro (Urbano Caldeira)" } }),
    event("r3", "2026-09-18T00:30Z", LIBERTADORES, FLA, IDV, [1, 1], { stage: "Quarterfinals" }),
    event("r2", "2026-09-11T00:30Z", LIBERTADORES, IDV, FLA, [0, 2], { stage: "Quarterfinals" }),
    event("r1", "2026-09-06T19:00Z", SERIE_A, REMO, FLA, [1, 0]),
    event("r0", "2026-09-02T22:30Z", SERIE_A, FLA, club("9169", "MIR", "Mirassol"), [2, 0]),
  ],
};
const FIXTURES = {
  events: [
    event("f1", "2026-10-16T00:30Z", LIBERTADORES, EST, FLA, null, { stage: "Semifinals", venue: { fullName: "Estadio Jorge Luis Hirschi" } }),
    event("f2", "2026-10-18T21:30Z", SERIE_A, BAHIA, FLA, null, { venue: null }),
  ],
};

function tableOf(names) {
  const entries = names.map(([id, name], i) => ({
    team: { id, shortDisplayName: name },
    stats: [
      ["rank", i + 1], ["gamesPlayed", 30], ["wins", 19 - i], ["ties", 7], ["losses", 4 + i],
      ["pointDifferential", 33 - i * 4], ["points", 64 - i * 2],
    ].map(([name, value]) => ({ name, value, displayValue: String(value) })),
  }));
  return { children: [{ standings: { entries: entries.reverse() } }] };
}
const TWENTY = [["819", "Flamengo"], ["2029", "Palmeiras"], ["3458", "Athletico-PR"], ["9967", "Bahia"],
  ["7632", "Atlético-MG"], ["2026", "São Paulo"], ["6273", "Grêmio"],
  ...Array.from({ length: 13 }, (_, i) => [`9${i}`, `Club ${i}`])];
/** A competition season window in the shape ESPN's standings calendar uses. */
function seasonWindow(year) {
  return { year, startDate: `${year}-01-01T05:05:00Z`, endDate: `${year}-12-31T04:59:00Z` };
}
function withCalendar(table, years, current = years[years.length - 1]) {
  return { ...table, season: seasonWindow(current), seasons: years.map(seasonWindow) };
}
const TABLE = withCalendar(tableOf(TWENTY), [2025, 2026]);

/** FotMob's old legend, in its real shape: row indices that share a fate. The live feed no longer uses it. */
const ZONES = [{ data: { legend: [
  { title: "Copa Libertadores", indices: [0, 1, 2, 3] },
  { title: "Copa Libertadores qualification", indices: [4] },
  { title: "Copa Sudamericana", indices: [5, 6, 7, 8, 9, 10] },
  { title: "Relegation", indices: [16, 17, 18, 19] },
] } }];

/** Globo zone colours that close after places 4, 5, 11 and 16, matching the lines the page already draws. */
function defaultGlobo() {
  const cor = (i) => (i <= 4 ? "#0000ff" : i === 5 ? "#00ffff" : i <= 11 ? "#008040" : i <= 16 ? "" : "#ff0000");
  return {
    faixas_classificacao: [
      { nome: "Libertadores", cor: "#0000ff" }, { nome: "Pré-Libertadores", cor: "#00ffff" },
      { nome: "Sul-Americana", cor: "#008040" }, { nome: "Rebaixados", cor: "#ff0000" },
    ],
    classificacao: Array.from({ length: 20 }, (_, n) => ({
      ordem: n + 1, equipe_id: n === 0 ? 262 : 3000 + n, nome_popular: n === 0 ? "Flamengo" : `Club ${n}`,
      sigla: n === 0 ? "FLA" : `C${n}`, jogos: 30, vitorias: 10, empates: 10, derrotas: 10, pontos: 40,
      saldo_gols: 4 - n, faixa_classificacao_cor: cor(n + 1) || null,
    })),
    lista_jogos: [],
  };
}

/** Stand-ins for ESPN and Globo that count what was asked for. */
function sources(over = {}) {
  const asked = [];
  return {
    asked,
    async json(url) {
      asked.push(url);
      if (/standings/.test(url)) return "table" in over ? over.table : TABLE;
      if (/fotmob/.test(url)) return "zones" in over ? over.zones : ZONES;
      if (/globoesporte/.test(url)) {
        if ("globo" in over && over.globo === null) return null;
        if ("globo" in over) return over.globo;
        if ("zones" in over && over.zones === null) return { classificacao: [], lista_jogos: [] };
        return defaultGlobo();
      }
      if (/geql\.globo\.com/.test(url)) return "agenda" in over ? over.agenda : null;
      if (/fixture=true/.test(url)) return "fixtures" in over ? over.fixtures : FIXTURES;
      if (/schedule/.test(url)) {
        const season = new URL(url).searchParams.get("season");
        if (over.bySeason && season && Object.prototype.hasOwnProperty.call(over.bySeason, season)) return over.bySeason[season];
        return "results" in over ? over.results : RESULTS;
      }
      if (/teams\/8$/.test(url)) return { team: { standingSummary: "1st in Argentine Liga Profesional de Fútbol" } };
      return null;
    },
    async crest(id) {
      asked.push(`crest:${id}`);
      return "crest" in over ? over.crest : `bits-${id}`;
    },
  };
}

function kv(initial = {}) {
  const store = new Map(Object.entries(initial));
  const puts = [];
  return {
    store, puts,
    async get(k) { return store.has(k) ? store.get(k) : null; },
    async put(k, v, o) { puts.push([k, o]); store.set(k, v); },
  };
}

function ctx() {
  const pending = [];
  return { pending, waitUntil(p) { pending.push(p); } };
}

const KEY = "flamengo:v3:state";

// --- Reading ESPN ---------------------------------------------------------------

test("a schedule becomes matches in date order, with scores, stage and a tidy venue", () => {
  const m = fla.parseSchedule(RESULTS);
  assert.deepEqual(m.map((x) => x.id), ["r0", "r1", "r2", "r3", "r4", "r5"]);
  const santos = m[4];
  assert.deepEqual([santos.home.name, santos.away.name, santos.homeScore, santos.awayScore, santos.done], ["Santos", "Flamengo", 2, 2, true]);
  assert.equal(santos.venue, "Estádio Vila Belmiro", "the bracketed second name is dropped");
  assert.equal(santos.stage, undefined, "a league match has no round");
  assert.equal(m[2].stage, "Quarterfinals");
  assert.equal(m[2].league, "CONMEBOL Libertadores");
});

test("fixtures have no score and are not results; a postponed match is not a result either", () => {
  const f = fla.parseSchedule(FIXTURES);
  assert.deepEqual([f[0].done, f[0].homeScore, f[0].awayScore], [false, null, null]);
  assert.equal(f[1].venue, undefined);
  const postponed = event("p", "2026-08-01T20:00Z", SERIE_A, FLA, FLU, null, { status: { state: "post", completed: false } });
  assert.equal(fla.parseSchedule({ events: [postponed] })[0].done, false);
});

test("scores are read whether they come as objects, strings or numbers", () => {
  const e = event("x", "2026-10-11T20:30Z", SERIE_A, FLA, FLU, [3, 1]);
  e.competitions[0].competitors[0].score = "3";
  e.competitions[0].competitors[1].score = 1;
  const [m] = fla.parseSchedule({ events: [e] });
  assert.deepEqual([m.homeScore, m.awayScore, m.done], [3, 1, true]);
});

test("malformed answers give nothing rather than throwing", () => {
  for (const junk of [null, undefined, 42, "x", {}, { events: "no" }, { events: [null, {}, { id: "a" }] }]) {
    assert.deepEqual(fla.parseSchedule(junk), []);
    assert.deepEqual(fla.parseTable(junk), []);
    assert.equal(fla.parseStanding(junk), null);
  }
});

test("the table comes out top to bottom with a signed goal difference", () => {
  const t = fla.parseTable(TABLE);
  assert.equal(t.length, 20);
  assert.deepEqual(t[0], { pos: 1, id: "819", name: "Flamengo", p: 30, w: 19, d: 7, l: 4, gd: "+33", pts: 64 });
  assert.equal(t[19].pos, 20);
  assert.equal(t[19].gd, "-43");
  const level = tableOf([["1", "A"]]);
  level.children[0].standings.entries[0].stats.find((s) => s.name === "pointDifferential").value = 0;
  assert.equal(fla.parseTable(level)[0].gd, "0");
});

test("zone lines come from the legend, wherever it puts them, and a bad legend gives none", () => {
  assert.deepEqual(fla.parseZones(ZONES, 20), [4, 5, 11, 16]);
  const shifted = [{ data: { legend: [{ indices: [0, 1, 2, 3, 4, 5] }, { indices: [6, 7] }, { indices: [17, 18, 19] }] } }];
  assert.deepEqual(fla.parseZones(shifted, 20), [6, 8, 17], "a cup winner moving the cut-offs is followed");
  for (const junk of [null, {}, [], [{}], [{ data: { legend: [] } }], [{ data: { legend: [{ indices: [0, 25] }] } }],
    [{ data: { legend: [{ indices: ["0"] }] } }], [{ data: { legend: [{ indices: [] }] } }]]) {
    assert.equal(fla.parseZones(junk, 20), null);
  }
  assert.equal(fla.parseZones(ZONES, 0), null, "no table, no zones");
});

// --- Loading and the cache ------------------------------------------------------

test("a load gathers the table, results, fixtures, and crest and league place for the next match only", async () => {
  const src = sources();
  const s = await fla.loadFlamengo(NOW, null, src);
  assert.equal(s.fetchedAt, NOW);
  assert.equal(s.table.length, 20);
  assert.deepEqual(s.zones, [4, 5, 11, 16]);
  assert.deepEqual(s.results.map((m) => m.id), ["r0", "r1", "r2", "r3", "r4", "r5"]);
  assert.deepEqual(s.fixtures.map((m) => m.id), ["f1", "f2"]);
  assert.deepEqual(s.crests, { 8: "bits-8", 819: "bits-819" });
  assert.deepEqual(s.standing, { 8: "1st in Argentine Liga Profesional de Fútbol" }, "Flamengo's place comes from the table");
  assert.ok(!src.asked.some((u) => /teams\/819$/.test(u)));
  assert.ok(!src.asked.includes("crest:9967"), "the match after next needs no crest yet");
  assert.ok(!src.asked.some((u) => /fotmob|rodada|geql/.test(u)), "a full ESPN answer does not call Globo's agenda or FotMob");
  assert.ok(src.asked.some((u) => u.endsWith("/classificacao/")));
});

test("a later load reuses crests it already has", async () => {
  const first = await fla.loadFlamengo(NOW, null, sources());
  const src = sources();
  await fla.loadFlamengo(NOW + HOUR, first, src);
  assert.ok(!src.asked.some((u) => u.startsWith("crest:")));
});

test("a feed that fails keeps what was known; all three failing gives null", async () => {
  const first = await fla.loadFlamengo(NOW, null, sources());
  const s = await fla.loadFlamengo(NOW + HOUR, first, sources({ table: null, results: null, zones: null }));
  assert.equal(s.table.length, 20);
  assert.deepEqual(s.zones, [4, 5, 11, 16], "the zones last read are kept");
  assert.deepEqual((await fla.loadFlamengo(NOW, null, sources({ zones: null }))).zones, [], "never read means no lines, not a guess");
  assert.equal(s.results.length, 6);
  assert.equal(await fla.loadFlamengo(NOW, first, sources({ table: null, results: null, fixtures: null, globo: null })), null);
  const thrower = { json: async () => { throw new Error("boom"); }, crest: async () => null };
  assert.equal(await fla.loadFlamengo(NOW, null, thrower), null, "never throws");
});

test("a match that shows up finished in the results is no longer a fixture", async () => {
  const played = { events: [...RESULTS.events, event("f1", "2026-10-16T00:30Z", LIBERTADORES, EST, FLA, [0, 1], { stage: "Semifinals" })] };
  const s = await fla.loadFlamengo(Date.parse("2026-10-16T03:00:00Z"), null, sources({ results: played }));
  assert.deepEqual(s.fixtures.map((m) => m.id), ["f2"]);
  assert.equal(s.results[s.results.length - 1].id, "f1");
});

test("the entry is reread every six hours, and every half hour around a match", async () => {
  const s = await fla.loadFlamengo(NOW, null, sources());
  assert.equal(fla.needsRefresh(s, NOW + 5 * HOUR), false);
  assert.equal(fla.needsRefresh(s, NOW + 6 * HOUR), true);
  const kickoff = Date.parse("2026-10-16T00:30Z");
  const duringMatch = { ...s, fetchedAt: kickoff + 10 * 60_000 };
  assert.equal(fla.needsRefresh(duringMatch, kickoff + 30 * 60_000), false);
  assert.equal(fla.needsRefresh(duringMatch, kickoff + 41 * 60_000), true);
  const beforeMatch = { ...s, fetchedAt: kickoff - 2 * HOUR };
  assert.equal(fla.needsRefresh(beforeMatch, kickoff - HOUR), false, "the short refresh starts at kickoff, not before");
});

test("a fresh entry is served with no fetch and no write", async () => {
  const state = await fla.loadFlamengo(NOW, null, sources());
  const env = { CACHE: kv({ [KEY]: JSON.stringify(state) }) };
  const src = sources();
  const got = await fla.getFlamengo(env, { now: NOW + HOUR, sources: src });
  assert.equal(got.fetchedAt, NOW);
  assert.equal(src.asked.length, 0);
  assert.equal(env.CACHE.puts.length, 0);
});

test("an aged entry is served at once and refreshed behind the response, with one write", async () => {
  const state = await fla.loadFlamengo(NOW, null, sources());
  const env = { CACHE: kv({ [KEY]: JSON.stringify(state) }) };
  const c = ctx();
  const got = await fla.getFlamengo(env, { now: NOW + 7 * HOUR, sources: sources(), ctx: c });
  assert.equal(got.fetchedAt, NOW, "the panel is not kept waiting");
  await Promise.all(c.pending);
  assert.equal(env.CACHE.puts.length, 1);
  assert.deepEqual(env.CACHE.puts[0], [KEY, { expirationTtl: 604800 }]);
  assert.equal(JSON.parse(env.CACHE.store.get(KEY)).fetchedAt, NOW + 7 * HOUR);
});

test("with nothing cached it waits for ESPN; if ESPN is silent it gives null and writes nothing", async () => {
  const env = { CACHE: kv() };
  const got = await fla.getFlamengo(env, { now: NOW, sources: sources() });
  assert.equal(got.table.length, 20);
  assert.equal(env.CACHE.puts.length, 1);

  const empty = { CACHE: kv() };
  const dead = sources({ table: null, results: null, fixtures: null, globo: null });
  assert.equal(await fla.getFlamengo(empty, { now: NOW, sources: dead }), null);
  assert.equal(empty.CACHE.puts.length, 0);
});

test("an aged entry outlives a dead ESPN, and a corrupt entry is treated as none", async () => {
  const state = await fla.loadFlamengo(NOW, null, sources());
  const env = { CACHE: kv({ [KEY]: JSON.stringify(state) }) };
  const dead = sources({ table: null, results: null, fixtures: null, globo: null });
  const got = await fla.getFlamengo(env, { now: NOW + 30 * HOUR, sources: dead });
  assert.equal(got.fetchedAt, NOW);
  assert.equal(env.CACHE.puts.length, 0);

  const corrupt = { CACHE: kv({ [KEY]: "{not json" }) };
  assert.equal((await fla.getFlamengo(corrupt, { now: NOW, sources: sources() })).table.length, 20);
});

test("the season is the one the competition calendar is in, including the December–January gap", () => {
  const seasons = fla.parseSeasons({
    season: { year: 2026, startDate: "2026-01-01T05:05Z", endDate: "2026-12-31T04:59Z" },
    seasons: [
      { year: 2026, startDate: "2026-01-01T05:05Z", endDate: "2026-12-31T04:59Z" },
      { year: 2027, startDate: "2027-01-01T05:05Z", endDate: "2027-12-31T04:59Z" },
      { year: "nope", startDate: "2024-01-01T00:00Z", endDate: "2025-01-01T00:00Z" },
      { year: 2024 },
    ],
  });
  assert.deepEqual(seasons.map((s) => s.year), [2026, 2027]);
  assert.equal(fla.parseSeasons(null).length, 0);
  assert.equal(fla.seasonYearAt([], NOW), null);
  // 1 Dec 2026, 07:50 in Chicago.
  assert.equal(fla.seasonYearAt(seasons, Date.parse("2026-12-01T13:50:00Z")), 2026);
  assert.equal(fla.seasonYearAt(seasons, Date.parse("2026-12-31T04:58:00Z")), 2026);
  assert.equal(fla.seasonYearAt(seasons, Date.parse("2026-12-31T18:00:00Z")), 2026, "after one window ends, stay on it until the next opens");
  assert.equal(fla.seasonYearAt(seasons, Date.parse("2027-01-01T05:05:00Z")), 2027);
  assert.equal(fla.seasonYearAt(seasons, Date.parse("2027-01-05T18:00:00Z")), 2027);
});

test("results are requested for the calendar season, and fixtures are not", async () => {
  const src = sources();
  await fla.loadFlamengo(NOW, null, src);
  const schedules = src.asked.filter((u) => /\/schedule/.test(u));
  assert.deepEqual(schedules, [
    "https://site.api.espn.com/apis/site/v2/sports/soccer/all/teams/819/schedule?fixture=true",
    "https://site.api.espn.com/apis/site/v2/sports/soccer/all/teams/819/schedule?season=2026",
  ]);
});

test("completed matches are read into the last result, the form and the unbeaten run", async () => {
  const north = club("41", "NOR", "Northside");
  const south = club("42", "SOU", "Southside");
  const coroa = club("43", "COR", "Coroa");
  // Newest first, as the feed sends them. The loss is older than the five.
  const made = { events: [
    event("e", "2026-11-29T19:00Z", SERIE_A, coroa, FLA, [2, 2]),
    event("d", "2026-11-22T19:00Z", SERIE_A, south, FLA, [1, 1]),
    event("c", "2026-11-15T19:00Z", SERIE_A, FLA, north, [3, 1]),
    event("b", "2026-11-08T19:00Z", SERIE_A, FLA, south, [2, 0]),
    event("a", "2026-11-01T19:00Z", SERIE_A, north, FLA, [0, 1]),
    event("z", "2026-10-25T19:00Z", SERIE_A, FLA, coroa, [0, 1]),
  ] };
  const dec = Date.parse("2026-12-01T13:50:00Z");
  const s = await fla.loadFlamengo(dec, null, sources({ results: made }));
  assert.deepEqual(s.results.map((m) => m.id), ["z", "a", "b", "c", "d", "e"]);
  const v = fla.flamengoView(s, dec);
  assert.deepEqual(v.form, [
    { outcome: "W", opponent: "NOR" }, { outcome: "W", opponent: "SOU" }, { outcome: "W", opponent: "NOR" },
    { outcome: "D", opponent: "SOU" }, { outcome: "D", opponent: "COR" },
  ]);
  assert.equal(v.unbeaten, 5);
  assert.deepEqual([v.last.score, v.last.outcome, v.last.opponent, v.last.where], ["2-2", "D", "Coroa", "AWAY"]);
});

test("a latest loss is an unbeaten run of 0, which is not the unavailable state", async () => {
  const made = { events: [event("loss", "2026-11-02T19:00Z", SERIE_A, FLA, club("41", "NOR", "Northside"), [0, 2])] };
  const dec = Date.parse("2026-12-01T13:50:00Z");
  const v = fla.flamengoView(await fla.loadFlamengo(dec, null, sources({ results: made })), dec);
  assert.equal(v.last.outcome, "L");
  assert.equal(v.unbeaten, 0);
});

test("an unbeaten run longer than twelve is kept, including a 0-0 that went to penalties", async () => {
  const events = [];
  for (let i = 0; i < 18; i++) {
    const at = new Date(Date.UTC(2026, 9, 30 - i, 19, 0, 0)).toISOString();
    const opp = club(String(5000 + i), "OPP", `Opponent ${i}`);
    const ours = i === 7 ? [0, 0] : [2, 0];
    const home = i % 2 === 0;
    const score = home ? ours : [ours[1], ours[0]];
    const league = i % 3 === 0 ? LIBERTADORES : SERIE_A;
    events.push(event(`u${i}`, at, league, home ? FLA : opp, home ? opp : FLA, score));
  }
  events.push(event("loss", "2026-10-12T19:00:00Z", SERIE_A, FLA, club("5099", "OLD", "Oldtown"), [0, 1]));
  const dec = Date.parse("2026-12-01T13:50:00Z");
  const s = await fla.loadFlamengo(dec, null, sources({ results: { events } }));
  assert.equal(s.results.length, 19, "the loss and all eighteen are saved, not only the last twelve");
  assert.equal(s.results[0].id, "loss");
  const draw = s.results.find((m) => m.homeScore === 0 && m.awayScore === 0);
  assert.ok(draw, "the regulation 0-0 is kept with those scores");
  const v = fla.flamengoView(s, dec);
  assert.equal(v.unbeaten, 18);
  assert.equal(v.form.length, 5);
  assert.ok(v.form.every((f) => f.outcome === "W"), "the last five are the five newest, and the 0-0 sits further back");

  const shootout = agendaMatch(
    880, "2026-11-29", "16:00:00",
    { id: 262, name: "Flamengo" }, { id: 401, name: "Northside" },
    [0, 0], "Copa do Brasil", "Final", "Maracana",
  );
  shootout.match.scoreboard.penalty = { home: 3, away: 4 };
  const parsed = fla.parseGloboAgenda({ data: { teamAgenda: { past: [shootout], future: [] } } });
  assert.deepEqual([parsed.past[0].homeScore, parsed.past[0].awayScore], [0, 0], "penalties are not the result");
  const again = fla.flamengoView({ ...s, results: [...s.results.slice(0, -1), parsed.past[0]] }, dec);
  assert.equal(again.last.score, "0-0");
  assert.equal(again.last.outcome, "D");
  assert.equal(again.unbeaten, 18);
  assert.equal(again.form.length, 5);
});

test("completed history is capped at a season window, so an older loss beyond it drops off", async () => {
  const events = [];
  for (let i = 0; i < 81; i++) {
    const at = new Date(Date.UTC(2026, 0, 1 + i, 19, 0, 0)).toISOString();
    const opp = club(String(6000 + i), "OPP", `Opponent ${i}`);
    events.push(event(`w${i}`, at, SERIE_A, FLA, opp, i === 0 ? [0, 1] : [1, 0]));
  }
  const dec = Date.parse("2026-12-01T13:50:00Z");
  const s = await fla.loadFlamengo(dec, null, sources({ results: { events } }));
  assert.equal(s.results.length, 80);
  assert.equal(s.results[0].id, "w1", "the oldest loss is the one match past the window");
  const v = fla.flamengoView(s, dec);
  assert.equal(v.unbeaten, 80);
  assert.equal(v.form.length, 5);
});

test("an empty schedule keeps saved results and does not touch fixtures or the table", async () => {
  const first = await fla.loadFlamengo(NOW, null, sources());
  const older = { events: [event("old", "2025-11-01T19:00Z", SERIE_A, FLA, club("9", "OLD", "Oldtown"), [1, 0])] };
  const src = sources({ bySeason: { 2026: { events: [] }, 2025: older } });
  const s = await fla.loadFlamengo(NOW + HOUR, first, src);
  assert.deepEqual(s.results.map((m) => m.id), first.results.map((m) => m.id));
  assert.deepEqual(s.fixtures.map((m) => m.id), ["f1", "f2"]);
  assert.equal(s.table.length, 20);
  assert.ok(!src.asked.some((u) => u.includes("season=2025")), "saved results are not replaced by an older season");
  const v = fla.flamengoView(s, NOW + HOUR);
  assert.equal(v.unbeaten, 4);
  assert.equal(v.last.opponent, "Fluminense");
  assert.equal(v.next.home.name, "Estudiantes");

  const env = { CACHE: kv({ [KEY]: JSON.stringify(first) }) };
  const got = await fla.getFlamengo(env, { now: NOW + 7 * HOUR, sources: sources({ results: { events: [] } }) });
  assert.equal(got.results.length, first.results.length);
  assert.equal(JSON.parse(env.CACHE.store.get(KEY)).results.length, first.results.length);
});

test("an empty schedule with nothing saved is unavailable, not a streak of 0", async () => {
  const src = sources({ results: { events: [] } });
  const s = await fla.loadFlamengo(NOW, null, src);
  assert.deepEqual(s.results, []);
  assert.equal(s.table.length, 20);
  assert.deepEqual(s.fixtures.map((m) => m.id), ["f1", "f2"]);
  const v = fla.flamengoView(s, NOW);
  assert.equal(v.last, null);
  assert.deepEqual(v.form, []);
  assert.equal(v.unbeaten, null);
  assert.equal(v.pill, "1ST  /  64 PTS");
  assert.equal(v.next.home.name, "Estudiantes");
  assert.deepEqual(
    src.asked.filter((u) => /schedule\?season=/.test(u)).map((u) => new URL(u).searchParams.get("season")),
    ["2026", "2025"],
  );
});

test("a new season with no completed matches keeps the previous season until one is played", async () => {
  const jan = Date.parse("2027-01-05T18:00:00Z");
  const table = withCalendar(tableOf(TWENTY), [2026, 2027], 2027);
  const gap = Date.parse("2026-12-31T18:00:00Z");
  const gapSrc = sources({
    table: withCalendar(tableOf(TWENTY), [2026, 2027], 2026),
    bySeason: { 2026: RESULTS, 2027: { events: [] } },
  });
  const duringGap = await fla.loadFlamengo(gap, null, gapSrc);
  assert.deepEqual(duringGap.results.map((m) => m.id), ["r0", "r1", "r2", "r3", "r4", "r5"]);
  assert.ok(!gapSrc.asked.some((u) => u.includes("season=2027")));

  const upcoming = { events: [
    event("f9", "2027-01-08T00:30Z", SERIE_A, FLA, club("77", "CHA", "Chapecoense"), null),
    event("f8", "2027-01-13T20:00Z", SERIE_A, club("78", "BOA", "Boavista"), FLA, null),
  ] };
  const src = sources({ table, fixtures: upcoming, bySeason: { 2027: { events: [] }, 2026: RESULTS } });
  const s = await fla.loadFlamengo(jan, null, src);
  assert.deepEqual(s.results.map((m) => m.id), ["r0", "r1", "r2", "r3", "r4", "r5"]);
  assert.deepEqual(s.fixtures.map((m) => m.id), ["f9", "f8"], "the next match still comes from the fixture feed");
  assert.equal(s.table[0].name, "Flamengo");
  const v = fla.flamengoView(s, jan);
  assert.equal(v.unbeaten, 4);
  assert.equal(v.last.opponent, "Fluminense");
  assert.equal(v.next.away.name, "Chapecoense");
  assert.deepEqual(
    src.asked.filter((u) => /schedule\?season=/.test(u)).map((u) => new URL(u).searchParams.get("season")),
    ["2027", "2026"],
  );

  const played = { events: [event("n1", "2027-01-20T22:00:00Z", SERIE_A, FLA, club("41", "NOR", "Northside"), [1, 0])] };
  const nextSrc = sources({ table, bySeason: { 2027: played, 2026: RESULTS } });
  const next = await fla.loadFlamengo(Date.parse("2027-01-21T18:00:00Z"), s, nextSrc);
  assert.deepEqual(next.results.map((m) => m.id), ["n1"], "the new season's own result replaces the old run");
  assert.ok(!nextSrc.asked.some((u) => u.includes("season=2026")));
  assert.equal(fla.flamengoView(next, Date.parse("2027-01-21T18:00:00Z")).unbeaten, 1);
});

test("a Globo clock with no offset is Brazil local time, three hours behind UTC", () => {
  assert.equal(fla.globoInstant("2026-11-29T16:00"), Date.parse("2026-11-29T19:00:00Z"));
  assert.equal(fla.globoInstant("2026-01-10T21:30:00"), Date.parse("2026-01-11T00:30:00Z"));
  assert.equal(fla.globoInstant("2026-11-29T19:00:00Z"), Date.parse("2026-11-29T19:00:00Z"));
  for (const bad of ["2026-11-29", "16:00", "", "not-a-time"]) assert.ok(!Number.isFinite(fla.globoInstant(bad)));
});

test("Globo zone colours close where the faixa changes, and a future year does not invent a slug", () => {
  const cor = (i) => (i <= 5 ? "#0000ff" : i <= 7 ? "#00ffff" : i <= 13 ? "#008040" : i <= 16 ? "" : "#ff0000");
  const classificacao = Array.from({ length: 20 }, (_, n) => ({
    ordem: n + 1, faixa_classificacao_cor: cor(n + 1) || null,
  }));
  assert.deepEqual(fla.parseGloboZones({ classificacao, faixas_classificacao: [
    { nome: "Libertadores", cor: "#0000ff" }, { nome: "Pré-Libertadores", cor: "#00ffff" },
    { nome: "Sul-Americana", cor: "#008040" }, { nome: "Rebaixados", cor: "#ff0000" },
  ] }, 20), [5, 7, 13, 16]);
  assert.equal(fla.parseGloboZones({ classificacao: [] }, 20), null);
  assert.equal(fla.globoEditionFor(2026).slug, "fase-unica-campeonato-brasileiro-2026");
  assert.equal(fla.globoEditionFor(2027).year, 2026, "an unlisted new year stays on the edition we know");
  assert.equal(fla.globoEditionFor(2020), null);
  assert.ok(fla.globoClassificacaoUrl(fla.globoEditionFor(2026)).endsWith("/classificacao/"));
  assert.ok(!fla.globoClassificacaoUrl(fla.globoEditionFor(2027)).includes("2027"));
  const body = JSON.parse(fla.globoAgendaBody());
  assert.equal(body.operationName, "byTeamQuery");
  assert.deepEqual(body.variables, { teamId: 262, limit: 80 });
  assert.match(body.query, /moment: PAST/);
  assert.match(body.query, /moment: FUTURE/);
  assert.doesNotMatch(body.query, /persistedQuery/);
});

function agendaMatch(id, date, hour, home, away, score, champ, phase, venue) {
  return { match: {
    id, startDate: date, startHour: hour, result: score ? (score[0] === score[1] ? "DRAW" : "FIRST_TEAM") : null,
    scoreboard: score ? { home: score[0], away: score[1], penalty: null } : null,
    firstContestant: { id: home.id, popularName: home.name },
    secondContestant: { id: away.id, popularName: away.name },
    phase: { name: phase, championshipEdition: { championship: { name: champ } } },
    location: venue ? { popularName: venue } : null,
  } };
}

test("the Globo agenda covers every competition, including a fixture with no time or ground", () => {
  const flaSide = { id: 262, name: "Flamengo" };
  const coroa = { id: 403, name: "Coroa" };
  const north = { id: 401, name: "Northside" };
  const south = { id: 402, name: "Southside" };
  const agenda = { data: { teamAgenda: {
    past: [
      agendaMatch(900, "2026-10-20", "16:00:00", flaSide, coroa, [0, 1], "Campeonato Brasileiro", "Fase única", "Maracanã"),
      agendaMatch(901, "2026-10-27", "19:00:00", north, flaSide, [0, 1], "Taça Conmebol Libertadores", "Final", "Casa Norte"),
      agendaMatch(902, "2026-11-03", "16:00:00", flaSide, south, [2, 0], "Copa do Brasil", "Semifinal", "Maracanã"),
      agendaMatch(903, "2026-11-10", "16:00:00", flaSide, north, [3, 1], "Campeonato Brasileiro", "Fase única", "Maracanã"),
      agendaMatch(904, "2026-11-17", "16:00:00", south, flaSide, [1, 1], "Campeonato Brasileiro", "Fase única", "Casa Sul"),
      agendaMatch(905, "2026-11-29", "16:00:00", coroa, flaSide, [2, 2], "Campeonato Brasileiro", "Fase única", "Couto Pereira"),
    ],
    future: [
      agendaMatch(906, "2026-12-02", "21:30:00", flaSide, { id: 404, name: "Chapecoense" }, null, "Campeonato Brasileiro", "Fase única", "Maracanã"),
      agendaMatch(907, "2027-01-13", null, flaSide, { id: 405, name: "Boavista" }, null, "Campeonato Carioca", "Taça Guanabara", null),
    ],
  } } };
  const parsed = fla.parseGloboAgenda(agenda);
  assert.equal(parsed.past[0].home.id, "819");
  assert.equal(parsed.past[1].stage, "Final");
  assert.equal(parsed.past[1].league, "Taça Conmebol Libertadores");
  assert.equal(fla.leagueName(parsed.past[1].league), "COPA LIBERTADORES");
  assert.equal(parsed.past[2].stage, "Semifinal");
  assert.equal(fla.leagueName(parsed.past[2].league), "COPA DO BRASIL");
  assert.equal(parsed.past[5].stage, undefined, "a league phase is not printed as a round");
  assert.equal(parsed.past[5].at, Date.parse("2026-11-29T19:00:00Z"));
  assert.equal(parsed.future[0].at, Date.parse("2026-12-03T00:30:00Z"));
  assert.equal(parsed.future[0].venue, "Maracanã");
  assert.equal(parsed.future[1].untimed, true);
  assert.equal(parsed.future[1].venue, undefined);
  assert.equal(parsed.future[1].stage, "Taça Guanabara");
  assert.equal(fla.leagueName(parsed.future[1].league), "CARIOCA");
  assert.equal(parsed.future[1].at, fla.globoInstant("2027-01-13T12:00:00"));
  const dec = Date.parse("2026-12-01T13:50:00Z");
  const view = fla.flamengoView({
    fetchedAt: dec, table: [], zones: [], results: parsed.past, fixtures: parsed.future, standing: {}, crests: {},
  }, dec);
  assert.deepEqual(view.form.map((f) => f.outcome), ["W", "W", "W", "D", "D"]);
  assert.equal(view.unbeaten, 5);
  assert.deepEqual([view.last.score, view.last.outcome, view.last.opponent, view.last.where, view.last.league], ["2-2", "D", "Coroa", "AWAY", "SERIE A"]);
  assert.equal(view.next.away.name, "Chapecoense");
  assert.equal(view.next.untimed, undefined);
  assert.equal(view.then.untimed, true);
  assert.equal(view.then.opponent, "Boavista");
});

test("Globo's agenda fills results and fixtures when ESPN's schedule is empty, and the table stays Globo's", async () => {
  const flaSide = { id: 262, name: "Flamengo" };
  const coroa = { id: 403, name: "Coroa" };
  const agenda = { data: { teamAgenda: {
    past: [agendaMatch(905, "2026-11-29", "16:00:00", coroa, flaSide, [2, 2], "Campeonato Brasileiro", "Fase única", "Couto Pereira")],
    future: [agendaMatch(906, "2026-12-02", "21:30:00", flaSide, { id: 404, name: "Chapecoense" }, null, "Campeonato Brasileiro", "Fase única", "Maracanã")],
  } } };
  const globo = {
    classificacao: [
      { ordem: 1, equipe_id: 262, nome_popular: "Flamengo", jogos: 37, vitorias: 24, empates: 9, derrotas: 4, pontos: 81, saldo_gols: 43, faixa_classificacao_cor: "#0000ff" },
      { ordem: 2, equipe_id: 404, nome_popular: "Chapecoense", jogos: 37, vitorias: 5, empates: 5, derrotas: 27, pontos: 20, saldo_gols: -30, faixa_classificacao_cor: "#ff0000" },
    ],
  };
  const dec = Date.parse("2026-12-01T13:50:00Z");
  const src = sources({
    table: null, fixtures: null, results: { events: [] },
    bySeason: { 2026: { events: [] }, 2025: { events: [] } },
    globo, agenda,
  });
  const s = await fla.loadFlamengo(dec, null, src);
  assert.equal(s.table[0].id, "819");
  assert.equal(s.table[0].pts, 81);
  assert.deepEqual(s.zones, [1]);
  assert.equal(s.results[0].id, "905");
  assert.equal(s.fixtures[0].away.name, "Chapecoense");
  assert.equal(fla.flamengoView(s, dec).last.league, "SERIE A");
  assert.ok(src.asked.some((u) => /geql\.globo\.com/.test(u)));
  assert.ok(!src.asked.some((u) => /rodada\//.test(u)));
  assert.ok(!src.asked.some((u) => /season=2025/.test(u)));
});

test("when ESPN and Globo both come back empty, saved results stay and a cold page stays unavailable", async () => {
  const first = await fla.loadFlamengo(NOW, null, sources());
  const env = { CACHE: kv({ [KEY]: JSON.stringify(first) }) };
  const dead = sources({ table: null, results: null, fixtures: null, globo: null });
  const got = await fla.getFlamengo(env, { now: NOW + 30 * HOUR, sources: dead });
  assert.equal(got.fetchedAt, NOW);
  assert.equal(env.CACHE.puts.length, 0);
  assert.equal(got.results.length, first.results.length);
  assert.equal(fla.flamengoView(got, NOW + 30 * HOUR).unbeaten, 4);

  const cold = await fla.loadFlamengo(NOW, null, sources({ table: null, results: null, fixtures: null, globo: null }));
  assert.equal(cold, null);
  assert.equal(fla.flamengoView(cold, NOW).unbeaten, null);
});

// --- The view ---------------------------------------------------------------------

test("the view names the next match, the one after, the last result and the form", async () => {
  const v = fla.flamengoView(await fla.loadFlamengo(NOW, null, sources()), NOW);
  assert.equal(v.pill, "1ST  /  64 PTS");
  assert.deepEqual(v.played, { done: 30, of: 38 });
  assert.deepEqual(
    [v.next.home.name, v.next.away.name, v.next.where, v.next.league, v.next.stage, v.next.venue, v.next.live],
    ["Estudiantes", "Flamengo", "AWAY", "COPA LIBERTADORES", "SEMIFINALS", "Estadio Jorge Luis Hirschi", false],
  );
  assert.equal(v.next.home.rank, "1ST IN ARGENTINE LIGA PROFESIONAL DE FÚTBOL");
  assert.equal(v.next.away.rank, "1ST IN SERIE A");
  assert.equal(v.next.home.crest, "bits-8");
  assert.equal(v.countdown, "1D 22H");
  assert.deepEqual([v.then.opponent, v.then.where], ["Bahia", "AWAY"]);
  assert.deepEqual([v.last.score, v.last.outcome, v.last.opponent, v.last.where, v.last.league], ["1-0", "W", "Fluminense", "HOME", "SERIE A"]);
  assert.deepEqual(v.form, [
    { outcome: "L", opponent: "REMO" }, { outcome: "W", opponent: "IDV" }, { outcome: "D", opponent: "IDV" },
    { outcome: "D", opponent: "SAN" }, { outcome: "W", opponent: "FLU" },
  ]);
  assert.equal(v.unbeaten, 4, "counted back to the loss at Remo");
  assert.equal(v.staleDays, 0);
});

test("an away win reads as a win although the score is printed home first", async () => {
  const s = await fla.loadFlamengo(NOW, null, sources({ results: { events: [event("a", "2026-09-06T19:00Z", SERIE_A, REMO, FLA, [0, 1])] } }));
  const v = fla.flamengoView(s, NOW);
  assert.deepEqual([v.last.score, v.last.outcome, v.last.where], ["0-1", "W", "AWAY"]);
});

test("the countdown shortens as kickoff nears, then the match is live, then it moves on", async () => {
  const s = await fla.loadFlamengo(NOW, null, sources());
  const kickoff = Date.parse("2026-10-16T00:30Z");
  assert.equal(fla.flamengoView(s, kickoff - 5 * HOUR - 12 * 60_000).countdown, "5H 12M");
  assert.equal(fla.flamengoView(s, kickoff - 45 * 60_000).countdown, "45M");
  const during = fla.flamengoView(s, kickoff + HOUR);
  assert.deepEqual([during.countdown, during.next.live], ["LIVE", true]);
  const after = fla.flamengoView(s, kickoff + 5 * HOUR);
  assert.equal(after.next.home.name, "Bahia", "an unrefreshed entry still stops showing a match long over");
  assert.equal(after.then, null);
});

test("nothing known gives an empty but whole view, and old data says how old", async () => {
  const v = fla.flamengoView(null, NOW);
  assert.deepEqual([v.pill, v.next, v.last, v.then, v.played, v.countdown, v.unbeaten], ["FLAMENGO", null, null, null, null, "", null]);
  assert.deepEqual([v.table, v.form], [[], []]);
  const s = await fla.loadFlamengo(NOW, null, sources());
  assert.equal(fla.flamengoView(s, NOW + 50 * HOUR).staleDays, 2);
});

test("ordinals and league names", () => {
  assert.deepEqual([1, 2, 3, 4, 11, 12, 13, 20, 21, 22].map(fla.ordinal),
    ["1ST", "2ND", "3RD", "4TH", "11TH", "12TH", "13TH", "20TH", "21ST", "22ND"]);
  assert.equal(fla.leagueName("Brazilian Serie A"), "SERIE A");
  assert.equal(fla.leagueName("Copa do Brasil"), "COPA DO BRASIL");
});

/** A 20-club table. Places are stored out of order so the clinch uses rank, not array order. */
function leagueTable(first, second) {
  const row = (pos, id, name, p, pts) => ({ pos, id, name, p, w: 0, d: 0, l: 0, gd: "0", pts });
  const rows = [row(2, "102", "Southside", second.p, second.pts)];
  for (let pos = 3; pos <= 20; pos++) rows.push(row(pos, String(100 + pos), `Club ${pos}`, 30, 10));
  rows.push(row(1, "101", "Northside", first.p, first.pts));
  return rows;
}

test("first place has clinched only when second cannot catch them, and a tie is not enough", () => {
  const clinched = leagueTable({ p: 37, pts: 80 }, { p: 37, pts: 70 });
  assert.equal(fla.titleClinched(clinched), true, "70 plus one win is 73, short of 80");
  assert.equal(fla.flamengoView({
    fetchedAt: NOW, table: clinched, zones: [], results: [], fixtures: [], standing: {}, crests: {},
  }, NOW).champion, true);

  const catchable = leagueTable({ p: 37, pts: 70 }, { p: 36, pts: 68 });
  assert.equal(fla.titleClinched(catchable), false, "68 plus two wins is 74, past 70");
  assert.equal(fla.flamengoView({
    fetchedAt: NOW, table: catchable, zones: [], results: [], fixtures: [], standing: {}, crests: {},
  }, NOW).champion, false);

  const level = leagueTable({ p: 37, pts: 70 }, { p: 37, pts: 67 });
  assert.equal(fla.titleClinched(level), false, "67 plus one win ties 70, and tie-breakers are not guessed");
  assert.equal(fla.titleClinched(clinched.slice(0, 1)), false);
  assert.equal(fla.titleClinched([]), false);
  assert.equal(fla.flamengoView(null, NOW).champion, false);
});

// --- Crests ---------------------------------------------------------------------

/** A 96x96 RGBA PNG: an opaque black square in the middle of full transparency. */
function crestPng(size = 96) {
  const raw = Buffer.alloc(size * (size * 4 + 1));
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const inside = x >= 32 && x < 64 && y >= 32 && y < 64;
      // transparent pixels are black underneath, as real crests often are
      raw.writeUInt32BE(inside ? 0x000000ff : 0x00000000, y * (size * 4 + 1) + 1 + x * 4);
    }
  }
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
    const out = Buffer.alloc(body.length + 8);
    out.writeUInt32BE(data.length, 0);
    body.copy(out, 4);
    out.writeUInt32BE(zlib.crc32(body) >>> 0, body.length + 4);
    return out;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0); ihdr.writeUInt32BE(size, 4); ihdr[8] = 8; ihdr[9] = 6;
  return new Uint8Array(Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", zlib.deflateSync(raw)), chunk("IEND", Buffer.alloc(0)),
  ]));
}

test("a crest stays in colour: transparent is paper, however dark it is underneath", async () => {
  const tones = await crest.crestColors(crestPng());
  const c = cv.createCanvas();
  assert.equal(crest.drawCrest(c, tones, 100, 100), true);
  assert.equal(cv.countBlack(c), 32 * 32, "only the opaque square is inked");
  assert.equal(c.px[(100 + 40) * c.w + 100 + 40], 0);
  assert.equal(c.px[(100 + 5) * c.w + 100 + 5], 1);
});

test("anything that is not a usable crest is refused, and drawing nothing draws nothing", async () => {
  assert.equal(await crest.crestColors(crestPng(64)), null, "wrong size");
  assert.equal(await crest.crestColors(new Uint8Array([1, 2, 3])), null);
  const c = cv.createCanvas();
  for (const bad of [undefined, "", "bits-8", "!!!", btoa("short")]) assert.equal(crest.drawCrest(c, bad, 10, 10), false);
  assert.equal(cv.countBlack(c), 0);
});

// --- The page -------------------------------------------------------------------

test("names keep their accents, and a letter the faces lack falls back instead of vanishing", () => {
  assert.equal(page.printable("Atlético-MG"), "ATLÉTICO-MG");
  assert.equal(page.printable("São Paulo"), "SÃO PAULO");
  assert.equal(page.printable("Grêmio"), "GRÊMIO");
  assert.equal(page.printable("Fenerbahçe  Şk"), "FENERBAHÇE SK");
  assert.ok(type.measureType("plex12m", "É") > 0, "the text faces carry accented capitals");
});

test("text too long for its place is cut back to whole words, never mid-word or on a joiner", () => {
  const rank = page.fitWords("plex11m", "1st in Argentine Liga Profesional de Fútbol", 201);
  assert.equal(rank, "1ST IN ARGENTINE LIGA");
  assert.equal(page.fitWords("plex11m", "Short", 201), "SHORT");
  const one = page.fitWords("plex12m", "Supercalifragilistic", 70);
  assert.ok(one.length > 0 && type.measureType("plex12m", one) <= 70);
});

test("the page draws all twenty clubs and both crests, and survives having nothing to show", async () => {
  const state = await fla.loadFlamengo(NOW, null, sources({ crest: await crest.crestColors(crestPng()) }));
  const full = page.drawFlamengoPage(fla.flamengoView(state, NOW), new Date(NOW));
  const row = (i) => { let n = 0; for (let x = 12; x < 330; x++) for (let y = 91 + i * 19; y < 108 + i * 19; y++) n += full.px[y * full.w + x] === 0; return n; };
  for (let i = 0; i < 20; i++) assert.ok(row(i) > 40, `row ${i + 1} is drawn`);
  assert.ok(row(0) > row(1) * 2, "Flamengo's row is the inverted one");
  let last = 0;
  for (let y = 0; y < full.h; y++) for (let x = 0; x < 330; x++) if (full.px[y * full.w + x] === 0) last = y;
  assert.ok(last < 478, `the table ends inside the panel (deepest ink at ${last})`);

  // Dashed lines close the Libertadores, qualifier and Sudamericana zones and open the relegation one.
  const lineUnder = (canvas, pos) => canvas.px[(103 + (pos - 1) * 19 + 5) * canvas.w + 13] === 0;
  for (let pos = 1; pos < 20; pos++) assert.equal(lineUnder(full, pos), [4, 5, 11, 16].includes(pos), `line under place ${pos}`);
  const unzoned = page.drawFlamengoPage(fla.flamengoView({ ...state, zones: [] }, NOW), new Date(NOW));
  for (let pos = 1; pos < 20; pos++) assert.equal(lineUnder(unzoned, pos), false, "unknown zones draw no lines");

  const empty = page.drawFlamengoPage(fla.flamengoView(null, NOW), new Date(NOW));
  assert.ok(cv.countBlack(empty) > 500);
  assert.ok(cv.countBlack(full) > cv.countBlack(empty) * 2);

  const noCrest = await fla.loadFlamengo(NOW, null, sources({ crest: null }));
  assert.ok(cv.countBlack(page.drawFlamengoPage(fla.flamengoView(noCrest, NOW), new Date(NOW))) > 500);
});

/** True when `text` is drawn somewhere in the band, in the same face and spacing as the page. */
function paints(canvas, face, text, spacing, y0 = 0) {
  const info = fonts.FACES[face];
  const probe = cv.createCanvas();
  const baseline = info.baseline + 2;
  const width = type.drawType(probe, face, 0, baseline, text, { spacing });
  const top = baseline - info.baseline;
  const ink = [];
  for (let y = 0; y < info.height; y++) {
    for (let x = 0; x < width; x++) if (probe.px[(top + y) * probe.w + x] === 0) ink.push([x, y]);
  }
  assert.ok(ink.length > 8, `${text} has glyphs`);
  for (let y = y0; y <= canvas.h - info.height; y++) {
    for (let x = 0; x <= canvas.w - width; x++) {
      let ok = true;
      for (const [dx, dy] of ink) {
        if (canvas.px[(y + dy) * canvas.w + (x + dx)] !== 0) { ok = false; break; }
      }
      if (ok) return true;
    }
  }
  return false;
}

/** True when `text` is white on a black field, so a blank gap does not count as the word. */
function paintsChip(canvas, face, text, y0 = 0) {
  const info = fonts.FACES[face];
  const probe = cv.createCanvas();
  const baseline = info.baseline + 2;
  const width = type.drawType(probe, face, 0, baseline, text);
  const top = baseline - info.baseline;
  const cells = [];
  for (let y = 0; y < info.height; y++) {
    for (let x = 0; x < width; x++) cells.push([x, y, probe.px[(top + y) * probe.w + x] === 0]);
  }
  assert.ok(cells.some((cell) => cell[2]), `${text} has glyphs`);
  for (let y = y0; y <= canvas.h - info.height; y++) {
    for (let x = 0; x <= canvas.w - width; x++) {
      let ok = true;
      for (const [dx, dy, on] of cells) {
        if (canvas.px[(y + dy) * canvas.w + (x + dx)] !== (on ? 1 : 0)) { ok = false; break; }
      }
      if (ok) return true;
    }
  }
  return false;
}

test("missing history says unavailable, and a known run still says unbeaten", async () => {
  assert.ok(type.measureType("plex11m", "UNAVAILABLE", 1) <= 140, "the word fits the card");
  const known = await fla.loadFlamengo(NOW, null, sources());
  const full = page.drawFlamengoPage(fla.flamengoView(known, NOW), new Date(NOW));
  assert.equal(paints(full, "plex11m", "UNBEATEN", 1, 330), true);
  assert.equal(paints(full, "plex11m", "UNAVAILABLE", 1, 330), false);
  assert.equal(paints(full, "plex11m", "NONE YET", 1, 330), false);
  assert.equal(paints(full, "plex11m", "KICKOFF IN", 1, 330), true);

  const missing = await fla.loadFlamengo(NOW, null, sources({ results: { events: [] } }));
  const bare = page.drawFlamengoPage(fla.flamengoView(missing, NOW), new Date(NOW));
  assert.equal(paints(bare, "plex11m", "UNAVAILABLE", 1, 330), true);
  assert.equal(paints(bare, "plex11m", "UNBEATEN", 1, 330), false);
  assert.equal(paints(bare, "plex11m", "NONE YET", 1, 330), false);
  assert.equal(paints(bare, "plex11m", "KICKOFF IN", 1, 330), true);
  assert.equal(paints(bare, "plex15m", "[SERIE A]", 0), true);

  const lost = { events: [event("loss", "2026-11-02T19:00Z", SERIE_A, FLA, club("41", "NOR", "Northside"), [0, 2])] };
  const loss = page.drawFlamengoPage(
    fla.flamengoView(await fla.loadFlamengo(NOW, null, sources({ results: lost })), NOW), new Date(NOW),
  );
  assert.equal(paints(loss, "plex11m", "UNBEATEN", 1, 330), true);
  assert.equal(paints(loss, "plex11m", "UNAVAILABLE", 1, 330), false);
});

test("CHAMPION is drawn in the table header only when first place has clinched", async () => {
  const state = await fla.loadFlamengo(NOW, null, sources());
  const view = fla.flamengoView(state, NOW);
  assert.equal(view.champion, false, "the ordinary table can still be caught");
  const quiet = page.drawFlamengoPage(view, new Date(NOW));
  const marked = page.drawFlamengoPage({ ...view, champion: true }, new Date(NOW));

  // The chip measured for plex12s "CHAMPION": 12px after [SERIE A], 8px of pad each side.
  const box = { x: 109, y: 46, w: 72, h: 19 };
  for (let y = box.y; y < box.y + box.h; y++) {
    for (let x = box.x; x < box.x + box.w; x++) assert.equal(quiet.px[y * quiet.w + x], 1, `gap pixel ${x},${y} stays paper`);
  }
  assert.equal(paintsChip(quiet, "plex12s", "CHAMPION", 40), false);
  assert.equal(paintsChip(marked, "plex12s", "CHAMPION", 40), true);
  assert.equal(paints(marked, "plex15m", "[SERIE A]", 0), true);
  assert.equal(paints(marked, "plex11m", "PLAYED 30 OF 38", 1), true);

  const changed = [];
  for (let y = 0; y < quiet.h; y++) {
    for (let x = 0; x < quiet.w; x++) {
      if (quiet.px[y * quiet.w + x] !== marked.px[y * marked.w + x]) changed.push([x, y]);
    }
  }
  assert.ok(changed.length > 40);
  for (const [x, y] of changed) {
    assert.ok(x >= box.x && x < box.x + box.w && y >= box.y && y < box.y + box.h, `pixel ${x},${y} moved outside the chip`);
  }

  const open = fla.flamengoView({
    fetchedAt: NOW, table: leagueTable({ p: 37, pts: 70 }, { p: 36, pts: 68 }),
    zones: [], results: [], fixtures: [], standing: {}, crests: {},
  }, NOW);
  const closed = fla.flamengoView({
    fetchedAt: NOW, table: leagueTable({ p: 37, pts: 80 }, { p: 37, pts: 70 }),
    zones: [], results: [], fixtures: [], standing: {}, crests: {},
  }, NOW);
  const openPage = page.drawFlamengoPage(open, new Date(NOW));
  const closedPage = page.drawFlamengoPage(closed, new Date(NOW));
  assert.equal(paintsChip(openPage, "plex12s", "CHAMPION", 40), false);
  assert.equal(paintsChip(closedPage, "plex12s", "CHAMPION", 40), true);
  assert.equal(paints(openPage, "plex15m", "[SERIE A]", 0), true);
  assert.equal(paints(closedPage, "plex15m", "[SERIE A]", 0), true);
});

test("/desk/flamengo answers with one self-contained page, even when ESPN is silent", async () => {
  const ok = await desk.handleDeskFlamengo({ CACHE: kv() }, undefined, sources());
  assert.equal(ok.status, 200);
  assert.match(await ok.text(), /src="data:image\/png;base64,/);
  const dead = sources({ table: null, results: null, fixtures: null });
  const silent = await desk.handleDeskFlamengo({ CACHE: kv() }, undefined, dead);
  assert.equal(silent.status, 200);
  assert.match(await silent.text(), /src="data:image\/png;base64,/);
});
