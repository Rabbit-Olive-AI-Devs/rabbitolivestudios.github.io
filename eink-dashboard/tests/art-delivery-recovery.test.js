const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { spawnSync } = require('node:child_process');
const test = require('node:test');
const script = path.resolve(__dirname, '../scripts/series-mailbox.mjs');

const ACCOUNT = '0123456789abcdef0123456789abcdef';
const TOKEN = 'synthetic-token-0123456789';
const R2_503 = `✘ [ERROR] Failed to fetch /accounts/${ACCOUNT}/r2/buckets/eink-birthday-photos/objects/art/2026-12-02/moment - 503: Service Unavailable; {"code":10043,"message":"Please look at https://www.cloudflarestatus.com"} Authorization: Bearer ${TOKEN}`;
const UNKNOWN_ERROR = '✘ [ERROR] wrangler returned an unrecognized diagnostic XYZZY-7';

function fixture(t, mode, kinds = ['family'], delays = '0,0,0') {
  const root = fs.mkdtempSync(path.join(process.env.TMPDIR || os.tmpdir(), 'eink-delivery-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const home = path.join(root, 'home'), mailbox = path.join(root, 'mailbox'), bin = path.join(root, 'bin');
  const inbox = path.join(mailbox, 'to-claude'), art = path.join(inbox, 'art');
  for (const dir of [art, path.join(mailbox, 'from-claude'), bin]) fs.mkdirSync(dir, { recursive: true });
  const date = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/Chicago', year:'numeric', month:'2-digit', day:'2-digit' }).format(new Date());
  const note = 'test-art-delivery.md', bytes = Buffer.from([137,80,78,71,13,10,26,10,1,2,3,4]);
  fs.writeFileSync(path.join(inbox, note), `ART DELIVERY date=${date}\n`);
  fs.utimesSync(path.join(inbox, note), new Date(0), new Date(0));
  for (const kind of kinds) fs.writeFileSync(path.join(art, `${date}-${kind}.png`), bytes);
  const calls = path.join(root, 'calls.jsonl');
  const waits = path.join(root, 'waits.log');
  const loader = path.join(root, 'loader.cjs');
  fs.writeFileSync(loader, `const fs=require('node:fs');Atomics.wait=(a,b,c,ms)=>{fs.appendFileSync(${JSON.stringify(waits)}, String(ms ?? '')+'\\n');return 'timed-out';};`);
  fs.writeFileSync(path.join(bin, 'npx'), `#!${process.execPath}
const fs=require('node:fs'),path=require('node:path');const a=process.argv.slice(2);
if(a[0]==='tsc'){const d=a[a.indexOf('--outDir')+1];fs.mkdirSync(path.join(d,'src/series'),{recursive:true});fs.writeFileSync(path.join(d,'src/series/mailbox.js'),${JSON.stringify(`exports.parseMessage = () => ({kind:'ART DELIVERY',date:${JSON.stringify(date)}});`)});process.exit(0);}
fs.appendFileSync(${JSON.stringify(calls)},JSON.stringify(a)+'\\n');
const puts=fs.readFileSync(${JSON.stringify(calls)},'utf8').trim().split('\\n').filter(x=>JSON.parse(x)[3]==='put').length;
const mode=${JSON.stringify(mode)};
if(a[3]==='put' && (mode==='transient' || (mode==='once' && puts===1))){console.error('TypeError: fetch failed');process.exit(1);}
if(a[3]==='put' && (mode==='denied' || mode.startsWith('stop-'))){console.log(mode==='denied' ? 'Authentication error [code: 10000] HTTP 403' : mode.slice(5));process.exit(1);}
if(a[3]==='put' && mode==='isolate' && String(a[4]).endsWith('/moment')){console.error(${JSON.stringify(R2_503)});process.exit(1);}
if(a[3]==='put' && mode.startsWith('stderr:')){console.error(mode.slice(7));process.exit(1);}
if(a[3]==='put' && mode==='unknown'){console.error(${JSON.stringify(UNKNOWN_ERROR)});process.exit(1);}
if(a[3]==='get' && mode==='get-failure'){console.error('TypeError: fetch failed');process.exit(1);}
if(a[3]==='get'){fs.writeFileSync(a[a.indexOf('--file')+1],Buffer.from(${JSON.stringify([...bytes])}));if(mode==='mismatch')fs.appendFileSync(a[a.indexOf('--file')+1],'different');}
`, { mode: 0o700 });
  const run = () => spawnSync(process.execPath, ['--require', loader, script, 'run'], {
    encoding:'utf8', timeout:15000,
    env:{ HOME:home, PATH:`${bin}:${path.dirname(process.execPath)}:/usr/bin:/bin`, SERIES_MAILBOX:mailbox, TMPDIR:root, NODE_NO_WARNINGS:'1', ...(delays == null ? {} : { WRANGLER_RETRY_DELAYS_MS: delays }) },
  });
  const outbox = path.join(mailbox, 'from-claude');
  return {
    run, inbox, art, date, note, bytes, root, home, outbox,
    calls: () => fs.existsSync(calls) ? fs.readFileSync(calls,'utf8').trim().split('\n').filter(Boolean).map(JSON.parse) : [],
    waits: () => fs.existsSync(waits) ? fs.readFileSync(waits,'utf8').trim().split('\n').filter(Boolean).map(Number) : [],
    log: () => {
      const p = path.join(home, 'Library/Logs/eink-series/mailbox.log');
      return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : '';
    },
    receipts: () => fs.readdirSync(outbox).filter((n) => n.endsWith('.md')).map((n) => fs.readFileSync(path.join(outbox, n), 'utf8')).join('\n'),
    attempts: () => {
      const p = path.join(home, 'series-work/.mailbox-attempts.json');
      return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, 'utf8')) : {};
    },
  };
}

function assertRedacted(text) {
  assert.equal(text.includes(ACCOUNT), false, 'account id must be redacted');
  assert.equal(text.includes(TOKEN), false, 'bearer token must be redacted');
}

test('exhausted network retry leaves the note and original pending, not falsely handled', t => {
  const f=fixture(t,'transient'); const r=f.run(); assert.equal(r.status,0,r.stderr);
  assert.ok(fs.existsSync(path.join(f.inbox,f.note)), 'failed ART DELIVERY must remain queued');
  assert.equal(f.calls().filter(a=>a[3]==='put').length,4);
  assert.deepEqual(f.waits(), [], 'injected zero delays must not sleep');
  assert.deepEqual(fs.readFileSync(path.join(f.art,`${f.date}-family.png`)),f.bytes);
  assert.equal(f.attempts()[f.note], 1);
});

test('access denial in stdout is never retried and stops later pictures', t => {
  const f=fixture(t,'denied',['moment','family']);f.run();
  assert.equal(f.calls().length,1,'do not retry a denial or upload the next kind');
  assert.ok(fs.existsSync(path.join(f.art,`${f.date}-moment.png`)));
  assert.ok(fs.existsSync(path.join(f.art,`${f.date}-family.png`)));
  assert.ok(fs.existsSync(path.join(f.inbox,'done',f.note)), 'blocked note must not be automatically replayed');
});

test('transient retry can succeed but requires exact stored-copy verification before archiving', t => {
  const f=fixture(t,'once');const r=f.run();assert.equal(r.status,0,r.stderr);
  assert.equal(f.calls().filter(a=>a[3]==='put').length,2);
  assert.equal(f.calls().filter(a=>a[3]==='get').length,1,'successful command is not stored-copy proof');
  assert.ok(fs.existsSync(path.join(f.inbox,'done',f.note)));
  assert.deepEqual(fs.readFileSync(path.join(f.art,'done',`${f.date}-family.png`)),f.bytes);
});

test('stored-copy mismatch preserves the original and does not claim received', t => {
  const f=fixture(t,'mismatch');f.run();
  assert.ok(fs.existsSync(path.join(f.art,`${f.date}-family.png`)),'keep the original on mismatched readback');
  assert.doesNotMatch(f.receipts(),/: received/);
  assert.ok(fs.existsSync(path.join(f.inbox,'done',f.note)), 'a byte mismatch stays a hard stop');
});

for (const message of ['HTTP 401', 'HTTP 403', 'HTTP 429', 'quota exceeded']) {
  test(`terminal ${message} stops immediately without a repeated native attempt`, t => {
    const f=fixture(t,`stop-${message}`);f.run();assert.equal(f.calls().length,1);
    f.run();assert.equal(f.calls().length,1,'archived blocked note must not replay');
    assert.ok(fs.existsSync(path.join(f.art,`${f.date}-family.png`)));
  });
}

test('readback connection failure leaves original and note pending despite successful put', t => {
  const f=fixture(t,'get-failure');f.run();
  assert.equal(f.calls().filter(a=>a[3]==='put').length,1);
  assert.equal(f.calls().filter(a=>a[3]==='get').length,4);
  assert.ok(fs.existsSync(path.join(f.inbox,f.note)));
  assert.ok(fs.existsSync(path.join(f.art,`${f.date}-family.png`)));
});

test('ordinary repeat uploads nothing already archived', t => {
  const f=fixture(t,'success');const r=f.run();assert.equal(r.status,0,r.stderr);
  assert.equal(f.calls().filter(a=>a[3]==='put').length,1);
  const count=f.calls().length;const again=f.run();assert.equal(again.status,0,again.stderr);
  assert.equal(f.calls().length,count,'do not resend completed pictures');
});

test('default transient backoff is 10s, 30s, then 90s and the test double does not sleep', t => {
  const f = fixture(t, 'transient', ['family'], null);
  const r = f.run();
  assert.equal(r.status, 0, r.stderr);
  assert.deepEqual(f.waits(), [10000, 30000, 90000]);
  assert.equal(f.calls().filter(a => a[3] === 'put').length, 4);
  assert.ok(fs.existsSync(path.join(f.inbox, f.note)));
});

test('Cloudflare R2 503 / code 10043 / Failed to fetch is transient, retried, and logged redacted', t => {
  const f = fixture(t, `stderr:${R2_503}`);
  const r = f.run();
  assert.equal(r.status, 0, r.stderr);
  assert.equal(f.calls().filter(a => a[3] === 'put').length, 4);
  assert.deepEqual(f.waits(), []);
  assert.ok(fs.existsSync(path.join(f.inbox, f.note)));
  assert.equal(f.attempts()[f.note], 1);
  assert.ok(!fs.existsSync(path.join(f.inbox, 'done', f.note)));
  const log = f.log();
  const receipts = f.receipts();
  assert.match(log, /503: Service Unavailable/);
  assert.match(log, /code":10043/);
  assert.match(log, /Failed to fetch/);
  assert.match(log, /transient transport failure; retrying in 0ms \(1\/3\)/);
  assert.match(log, /transient transport failure; retrying in 0ms \(3\/3\)/);
  assert.match(receipts, /transient:/);
  assert.match(receipts, /delivery remains pending/);
  assert.doesNotMatch(receipts, /no automatic retry/);
  assert.doesNotMatch(receipts, /was stopped by an access/);
  assertRedacted(log);
  assertRedacted(receipts);
  assertRedacted(`${r.stdout ?? ''}\n${r.stderr ?? ''}`);
  assert.match(log, /\/accounts\/\[redacted\]/);
  assert.match(log, /Bearer \[redacted\]/);
});

for (const message of [
  '✘ [ERROR] - 502: Bad Gateway',
  '✘ [ERROR] - 504: Gateway Timeout',
  '✘ [ERROR] connect ETIMEDOUT 203.0.113.10:443',
  '✘ [ERROR] read ECONNRESET',
  'TypeError: fetch failed',
  '✘ [ERROR] Failed to fetch https://example.invalid/r2',
]) {
  test(`transient diagnostic stays pending and is retried: ${message}`, t => {
    const f = fixture(t, `stderr:${message}`);
    f.run();
    assert.equal(f.calls().filter(a => a[3] === 'put').length, 4, message);
    assert.ok(fs.existsSync(path.join(f.inbox, f.note)));
    assert.equal(f.attempts()[f.note], 1);
    assert.match(f.receipts(), /delivery remains pending/);
    assert.doesNotMatch(f.receipts(), /no automatic retry/);
  });
}

test('a failed moment does not skip skyline, and only the failed picture is retried', t => {
  const f = fixture(t, 'isolate', ['moment', 'skyline']);
  const r = f.run();
  assert.equal(r.status, 0, r.stderr);
  const puts = f.calls().filter(a => a[3] === 'put');
  assert.equal(puts.filter(a => String(a[4]).endsWith('/moment')).length, 4);
  assert.equal(puts.filter(a => String(a[4]).endsWith('/skyline')).length, 1);
  assert.ok(fs.existsSync(path.join(f.art, `${f.date}-moment.png`)));
  assert.deepEqual(fs.readFileSync(path.join(f.art, 'done', `${f.date}-skyline.png`)), f.bytes);
  assert.ok(fs.existsSync(path.join(f.inbox, f.note)), 'partial delivery stays pending');
  assert.ok(!fs.existsSync(path.join(f.inbox, 'done', f.note)));
  const receipts = f.receipts();
  assert.match(receipts, new RegExp(`${f.date}-skyline.png: received`));
  assert.match(receipts, new RegExp(`${f.date}-moment.png: upload failed \\(transient:`));
  assert.match(receipts, /delivery remains pending/);
  assertRedacted(f.log() + receipts);
  const before = f.calls().length;
  f.run();
  const extra = f.calls().slice(before);
  assert.ok(extra.some(a => a[3] === 'put' && String(a[4]).endsWith('/moment')));
  assert.ok(!extra.some(a => String(a[4] || '').endsWith('/skyline')));
  assert.equal(f.attempts()[f.note], 2);
});

test('an invalid moment does not skip a valid skyline', t => {
  const f = fixture(t, 'success', ['moment', 'skyline']);
  fs.writeFileSync(path.join(f.art, `${f.date}-moment.png`), Buffer.from('not-an-image'));
  f.run();
  assert.equal(f.calls().filter(a => a[3] === 'put' && String(a[4]).endsWith('/moment')).length, 0);
  assert.equal(f.calls().filter(a => a[3] === 'put' && String(a[4]).endsWith('/skyline')).length, 1);
  assert.ok(fs.existsSync(path.join(f.art, `${f.date}-moment.png`)));
  assert.ok(fs.existsSync(path.join(f.art, 'done', `${f.date}-skyline.png`)));
  assert.ok(fs.existsSync(path.join(f.inbox, 'done', f.note)), 'an invalid local file is not retried automatically');
  assert.match(f.receipts(), /not a png image/);
  assert.match(f.receipts(), new RegExp(`${f.date}-skyline.png: received`));
});

test('an unknown failure stays retryable and the give-up receipt states that reason', t => {
  const f = fixture(t, 'unknown');
  f.run();
  assert.equal(f.calls().filter(a => a[3] === 'put').length, 1, 'unknown is not an inline transport retry');
  assert.ok(fs.existsSync(path.join(f.inbox, f.note)));
  assert.equal(f.attempts()[f.note], 1);
  assert.match(f.log(), /XYZZY-7/);
  assert.match(f.log(), /unknown failure/);
  assert.match(f.receipts(), /delivery remains pending/);
  assert.doesNotMatch(f.receipts(), /no automatic retry/);
  f.run();
  assert.equal(f.attempts()[f.note], 2);
  assert.equal(f.calls().filter(a => a[3] === 'put').length, 2);
  f.run();
  assert.ok(fs.existsSync(path.join(f.inbox, 'done', f.note)));
  assert.deepEqual(f.attempts(), {});
  const gaveUp = fs.readdirSync(f.outbox).filter(n => n.includes('could-not-handle')).map(n => fs.readFileSync(path.join(f.outbox, n), 'utf8')).join('\n');
  assert.match(gaveUp, /after 3 tries/);
  assert.match(gaveUp, /XYZZY-7/);
  assert.match(gaveUp, /unknown:/);
  assert.doesNotMatch(gaveUp, /was stopped by an access or verification failure/);
  assert.ok(fs.existsSync(path.join(f.art, `${f.date}-family.png`)));
});
