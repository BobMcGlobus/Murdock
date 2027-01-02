// Murdock Web UI — no framework, just DOM.

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

// A short message above the navigation. Errors stay longer.
let toastTimer = null;
function setStatus(msg, kind = "") {
    // Signed out, the sign-in card says all there is to say.
    if (document.body.classList.contains("auth-required")) return;
    const toast = $("#toast");
    toast.textContent = msg;
    toast.className = "toast " + kind;
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.hidden = true; }, kind === "err" ? 8000 : 4000);
}

// API base URL — normally empty (direct access). Home Assistant ingress
// sets this to the rewritten prefix so that absolute /api/... paths
// resolve through the ingress reverse-proxy instead of hitting HA itself.
// The value is injected by the server into index.html via
// <script>window.API_BASE="..."</script>.
const API_BASE = (typeof window !== "undefined" && window.API_BASE) || "";

// Resolve an absolute /api/... path against API_BASE. Leaves non-/api
// paths and already-prefixed URLs untouched.
function apiUrl(path) {
    if (!path) return path;
    if (!API_BASE) return path;
    // Don't double-prefix if caller already passed a full ingress URL.
    if (path.startsWith(API_BASE)) return path;
    if (path.startsWith("/api/") || path === "/api") {
        return API_BASE.replace(/\/+$/, "") + path;
    }
    return path;
}

// Required for state-changing requests authenticated by the session cookie.
const UI_HEADERS = { "X-Murdock-UI": "1" };

async function api(path, options = {}) {
    const headers = { ...UI_HEADERS, ...(options.headers || {}) };
    let res;
    try {
        res = await fetch(apiUrl(path), { ...options, headers });
    } catch {
        // Every browser words this differently, and always in English.
        throw new Error(t("generic.unreachable"));
    }
    if (res.status === 401 && !path.startsWith("/api/auth/")) showLogin();
    if (!res.ok) {
        // Without a word from Murdock itself, 502 to 504 are the proxy in
        // front of it, which got no answer either.
        let detail = [502, 503, 504].includes(res.status)
            ? t("generic.unreachable") : res.statusText;
        try {
            const body = await res.json();
            if (Array.isArray(body.detail)) detail = t("msg.invalid");
            else if (body.detail) detail = I18N.serverText(body.detail);
        } catch {}
        throw Object.assign(new Error(detail), { status: res.status });
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res;
}

// --- Language ---------------------------------------------------------------

const langSelector = $("#lang-selector");
langSelector.value = I18N.preference();
langSelector.addEventListener("change", () => {
    I18N.setLocale(langSelector.value);
    // What scripts have drawn is still in the old language.
    rolesPromise = null;
    loadRoles();
    updateEnrollStyleHint();
    initMicAvailability();
    showPage();
});
I18N.translatePage();

const themeSelector = $("#theme-selector");
themeSelector.value = THEME.preference();
themeSelector.addEventListener("change", () => THEME.set(themeSelector.value));

// --- Small parts shared by the pages ----------------------------------------

function icon(name) {
    return `<svg class="icon" aria-hidden="true"><use href="#i-${name}"></use></svg>`;
}

// A row that leads somewhere: symbol, title, a line below it. `sub` is HTML,
// `state` the dot on the symbol: "ok", "warn" or "off".
function linkRow({ href, lead, title, sub = "", state = "", wraps = false }) {
    return `<a class="entry${wraps ? " wraps" : ""}" href="${href}">
        <span class="entry-lead">${icon(lead)}${state ? `<span class="state ${state}"></span>` : ""}</span>
        <span class="entry-main">
            <span class="entry-title">${escapeHtml(title)}</span>
            <span class="entry-sub">${sub}</span>
        </span>
        <span class="entry-trail">${icon("next")}</span>
    </a>`;
}

// One colour per person, in the log, the people list and the voice map. No
// red among them: red means blocked.
const PERSON_COLORS = [
    "#3d70d8", "#2b8455", "#a0660f", "#8453d8", "#1d8093",
    "#bf4387", "#6b7d1f", "#5f63d2", "#b5542a",
];

function personColor(id) {
    return PERSON_COLORS[(id - 1) % PERSON_COLORS.length];
}

function personAvatar(name, cls = "") {
    const person = CACHED_SPEAKERS.find((s) => s.name === name);
    const color = person ? ` style="--person:${personColor(person.id)}"` : "";
    return `<span class="avatar ${cls}"${color} aria-hidden="true">${escapeHtml(name.trim().charAt(0).toUpperCase())}</span>`;
}

// The room a satellite stands in, as Home Assistant calls it.
let SATELLITE_NAMES = {};

async function loadSatelliteNames() {
    try {
        SATELLITE_NAMES = await api("/api/satellites/names");
    } catch { /* the entity ids have to do */ }
}

// Without a name the entity id is made readable. German installations end
// in "_assist_satellit".
function roomName(id) {
    if (SATELLITE_NAMES[id]) return SATELLITE_NAMES[id];
    const room = String(id || "").replace(/^assist_satellite\./, "")
        .replace(/_assist_satellite?$/, "").replace(/_/g, " ").trim();
    return room.charAt(0).toUpperCase() + room.slice(1);
}

function samplesText(n) {
    if (!n) return t("speakers.sample_none");
    return n === 1 ? t("speakers.sample_one") : t("speakers.sample_count", { n });
}

function formatNumber(value, digits = 0) {
    return value.toLocaleString(I18N.locale(), {
        minimumFractionDigits: digits, maximumFractionDigits: digits,
    });
}

function formatPercent(share) {
    return share.toLocaleString(I18N.locale(), { style: "percent", maximumFractionDigits: 0 });
}

// Below a second in ms, longer in seconds.
function formatMs(ms, digits = 2) {
    if (ms === null || ms === undefined) return "";
    return ms >= 1000 ? `${formatNumber(ms / 1000, digits)}\u00a0s` : `${Math.round(ms)}\u00a0ms`;
}

function formatClock(unixSec) {
    return new Date(unixSec * 1000).toLocaleTimeString(I18N.locale(), {
        hour: "2-digit", minute: "2-digit", hourCycle: "h23",
    });
}

function formatDateTime(unixSec) {
    return new Date(unixSec * 1000).toLocaleString(I18N.locale(), {
        dateStyle: "medium", timeStyle: "medium", hourCycle: "h23",
    });
}

function formatDay(unixSec) {
    const midnight = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    const day = new Date(unixSec * 1000);
    const ago = Math.round((midnight(new Date()) - midnight(day)) / 86400000);
    if (ago === 0) return t("day.today");
    if (ago === 1) return t("day.yesterday");
    return day.toLocaleDateString(I18N.locale(), { weekday: "long", day: "numeric", month: "long" });
}

function formatAgo(unixSec) {
    const minutes = Math.round((Date.now() / 1000 - unixSec) / 60);
    if (minutes < 1) return t("day.just_now");
    const words = new Intl.RelativeTimeFormat(I18N.locale(), { numeric: "auto", style: "short" });
    if (minutes < 60) return words.format(-minutes, "minute");
    if (minutes < 60 * 24) return words.format(-Math.round(minutes / 60), "hour");
    return formatDay(unixSec);
}

// --- Pages ------------------------------------------------------------------
//
// #home, #history, #review, #people and #more. What follows the slash says
// what the page should show: #history/unknown a filter, #history/63 an entry,
// #more/system a settings page. Links do the navigating, so the back gesture
// of a phone works too.

const PAGES = {
    home: loadHome,
    history: loadHistory,
    review: loadReview,
    people: () => { loadSpeakers(); loadCoach(); loadVoices(); },
    more: loadMore,
};
const wideScreen = window.matchMedia("(min-width: 900px)");
const scrolledTo = {};
let route = { hash: "", page: "", parts: [] };
let cameFrom = "";
let followedLink = false;
let lastSub = "wake";

function showPage() {
    const hash = location.hash.slice(1);
    const [name, ...rest] = hash.split("/").map(decodeURIComponent);
    const page = Object.keys(PAGES).includes(name) ? name : "home";
    if (hash !== route.hash) cameFrom = route.hash;
    route = { hash, page, parts: rest };
    $$(".page").forEach((el) => el.classList.toggle("active", el.id === "page-" + page));
    $$(".nav-item").forEach((el) => markCurrent(el, el.dataset.page === page));
    reviewPlayer.pause();
    voicePlayer.pause();
    PAGES[page](...rest);
    window.scrollTo(0, followedLink ? 0 : scrolledTo[hash] || 0);
    followedLink = false;
}

function markCurrent(el, current) {
    if (current) el.setAttribute("aria-current", "page");
    else el.removeAttribute("aria-current");
}

function loadMore(part = "") {
    const subs = $$("#page-more .sub");
    const chosen = subs.some((el) => el.dataset.sub === part);
    if (chosen) lastSub = part;
    $("#page-more").classList.toggle("has-sub", chosen);
    subs.forEach((el) => el.classList.toggle("active", el.dataset.sub === lastSub));
    $$("[data-menu]").forEach((el) => markCurrent(el, el.dataset.menu === lastSub));
    // On a phone the menu is on its own; next to it, a page is always open.
    if (!chosen && !wideScreen.matches) return;
    loadSettings();
    if (lastSub === "wake") loadWake();
    if (lastSub === "log") loadRecStats();
    if (lastSub === "memory") loadMemory();
    if (lastSub === "ai") loadAi();
    if (lastSub === "checkup") loadCheckup();
    if (lastSub === "board") loadBoard();
    if (lastSub === "briefing") loadBriefing();
    if (lastSub === "transcription") loadHearing();
}

document.addEventListener("click", (ev) => {
    const link = ev.target.closest('a[href^="#"]');
    if (!link) return;
    if (link.classList.contains("back") && cameFrom === "more") {
        // Back to the menu is a step back, not one more step forward.
        ev.preventDefault();
        history.back();
        return;
    }
    followedLink = true;
    // Tapped where you already are: load it again, from the top.
    if (link.getAttribute("href") === (location.hash || "#home")) showPage();
});

history.scrollRestoration = "manual";
window.addEventListener("hashchange", showPage);
window.addEventListener("scroll", () => { scrolledTo[route.hash] = window.scrollY; }, { passive: true });
// Turning a tablet must not throw away a half-filled form: only the menu, which
// has a page next to it from now on, needs loading.
wideScreen.addEventListener("change", () => {
    if (route.page === "more" && !route.parts.length) showPage();
});

// Back in the app after a while: show what happened meanwhile, unless
// somebody is in the middle of an entry.
document.addEventListener("visibilitychange", () => {
    if (document.visibilityState !== "visible") {
        reviewPlayer.pause();
        return;
    }
    if (route.page === "home") loadHome();
    if (route.page === "history" && !$(".rec[open]")) loadRecognition();
    if (route.page === "review" && !reviewQueue.length) loadReview();
});

// --- Home -------------------------------------------------------------------

// In the order they depend on each other: whoever follows the list from the
// top never meets a step that cannot succeed yet.
const SETUP_STEPS = [
    { key: "stt", href: "#more/transcription", lead: "text" },
    { key: "speakers", href: "#people", lead: "people" },
    { key: "samples", href: "#people", lead: "voice" },
    { key: "delivery", href: "#more/homeassistant", lead: "house" },
    { key: "first_recognition", href: "#history", lead: "wave" },
];

function renderSetup(status) {
    const done = {};
    (status.setup || []).forEach((s) => { done[s.key] = s; });
    const steps = SETUP_STEPS.filter((s) => done[s.key]);
    const open = steps.filter((s) => !done[s.key].done);
    $("#setup-card").hidden = !open.length;
    $("#setup-progress").textContent = t("home.setup_progress", {
        done: steps.length - open.length, all: steps.length });
    $("#setup-steps").innerHTML = open.map((s) => {
        const thin = s.key === "samples" && done.samples.detail;
        return linkRow({
            href: s.href, lead: s.lead, wraps: true,
            title: t("home.step_" + s.key),
            sub: escapeHtml(thin
                ? t("home.step_samples_thin", { names: thin })
                : t(`home.step_${s.key}_hint`)),
        });
    }).join("");
}

function renderLast(events) {
    const card = $("#home-last");
    const e = events.find((x) => x.transcript) || events[0];
    card.href = e ? "#history/" + e.id : "#history";
    card.innerHTML = e
        ? `<span class="last-head"><span>${escapeHtml(t("home.last"))}</span><span>${escapeHtml(formatAgo(e.created_at))}</span></span>
           <span class="last-text${e.transcript ? "" : " muted"}">${escapeHtml(e.transcript ? t("rec.quote", { text: e.transcript }) : recLabel(e))}</span>
           <span class="last-foot">${recAvatar(e, "small")}<span>${recSubline(e)}</span></span>`
        : `<span class="last-head">${escapeHtml(t("home.last"))}</span>
           <span class="last-text muted">${escapeHtml(t("home.no_events"))}</span>`;
}

function renderTiles(status, review) {
    const tile = (href, value, label, sub, cls = "") => `<a class="tile ${cls}" href="${href}">
        <span class="tile-value">${value}</span>
        <span class="tile-label">${escapeHtml(label)}</span>
        <span class="meta">${escapeHtml(sub)}</span></a>`;
    const of = `<small> ${escapeHtml(t("home.of", { n: status.events_24h }))}</small>`;
    $("#home-tiles").innerHTML = [
        review && tile("#review", review.open, t("home.tile_review"), t("home.tile_review_sub"), review.open ? "todo" : ""),
        tile("#history/match", status.matches_24h + of, t("outcome.match"), t("home.last_day")),
        tile("#history/unknown", status.unknown_24h, t("rec.group_unknown"), t("home.last_day")),
        tile("#people", status.speakers, t("nav.people"), samplesText(status.samples)),
    ].filter(Boolean).join("");
}

// What each service last said about itself. Grey where nobody can tell yet.
function renderServices(status, stt, stats, wake, checkup) {
    const rows = Object.entries({ memory: "#more/memory", hearing: "#more/transcription" })
        .filter(([where]) => (status.suggestions || {})[where])
        .map(([where, href]) => ({
            href, lead: "spark", state: "warn", title: t("home.suggest_" + where),
            sub: t(status.suggestions[where] > 1 ? "home.suggest_some" : "home.suggest_one",
                { n: status.suggestions[where] }),
        }));
    const main = stt && stt.services.find((s) => s.id === stt.roles.main);
    const seen = main && stats && stats[main.name];
    const failed = seen && seen.n ? Math.round((100 * seen.errors) / seen.n) : 0;
    rows.push({
        href: "#more/transcription", lead: "text", title: t("more.transcription"),
        ...(!main ? { state: "warn", sub: t("home.stt_missing") }
            : failed >= 10 ? { state: "warn", sub: t("home.stt_failing", { name: main.name, pct: failed }) }
            : seen && seen.p50_ms != null
                ? { state: "ok", sub: t("home.stt_ok", { name: main.name, time: formatMs(seen.p50_ms, 1) }) }
                : { state: "off", sub: t("home.stt_unmeasured", { name: main.name }) }),
    });
    rows.push({
        href: "#more/homeassistant", lead: "house", title: "Home Assistant",
        ...(status.delivery === "mqtt" ? { state: "ok", sub: t("home.ha_mqtt") }
            : status.delivery === "rest" ? { state: "off", sub: t("home.ha_rest") }
            : { state: "warn", sub: t("home.ha_none") }),
    });
    const names = (test) => wake.words.filter(test).map((w) => w.phrase || w.id).join(", ");
    const unreachable = wake && Object.values(wake.remote || {}).some((r) => r.url && !r.reachable);
    const checked = wake && names((w) => w.checked);
    const collected = wake && names((w) => w.collect && !w.checked);
    rows.push({
        href: "#more/wake", lead: "wave", title: t("more.wake"),
        ...(!wake ? { state: "off", sub: t("home.wake_off") }
            : unreachable ? { state: "warn", sub: t("home.wake_unreachable") }
            : checked ? { state: "ok", sub: t("home.wake_ok", { words: checked }) }
            : collected ? { state: "off", sub: t("home.wake_collects", { words: collected }) }
            : { state: "warn", sub: t("home.wake_none") }),
    });
    const report = checkup && checkup.reports[0];
    const n = report ? report.findings.length : 0;
    rows.push({
        href: "#more/checkup", lead: "pulse", title: t("more.checkup"),
        ...(checkup && checkup.mode === "off" ? { state: "off", sub: t("check.home_off") }
            : !report ? { state: "off", sub: t("check.home_none") }
            : { state: report.findings.some((f) => f.level === "warn") ? "warn" : "ok",
                sub: n > 1 ? t("check.home_some", { n }) : t(n ? "check.home_one" : "check.home_ok") }),
    });
    $("#home-services").innerHTML = rows
        .map((r) => linkRow({ ...r, sub: escapeHtml(r.sub), wraps: r.state === "warn" })).join("");
}

async function loadHome() {
    const optional = (path) => api(path).catch(() => null);
    try {
        const [log, status, review, stt, stats, wake, checkup] = await Promise.all([
            api("/api/recognition?limit=20"), api("/api/status"), loadReviewCount(),
            optional("/api/stt-services"), optional("/api/stt-services/stats?days=7"),
            optional("/api/wake/cascade"), optional("/api/checkup"),
        ]);
        renderLast(log.events);
        renderTiles(status, review);
        renderSetup(status);
        renderServices(status, stt, stats, wake, checkup);
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
}

// --- Review -----------------------------------------------------------------
//
// One wake word at a time: listen, say whether it was meant, and the next one
// plays. The recordings to come are loaded meanwhile, so each takes one tap
// and about three seconds.

const REVIEW_AHEAD = 3;
const REVIEW_BARS = 56;
const REVIEW_LEAD = 2.5;            // seconds to hear before it went off
const reviewPlayer = new Audio();
const reviewSounds = new Map();     // by recording, the one used last at the end
let reviewQueue = [];
let reviewLater = [];
let reviewJudged = [];              // what was said here, to take it back
let reviewAutoplay = false;         // from the first time somebody presses play
let reviewSaving = Promise.resolve();
let reviewJudgedAt = 0;
let reviewFrame = 0;

function showReviewCount(open) {
    const count = $("#review-count");
    count.hidden = !open;
    count.textContent = open > 99 ? "99+" : open || "";
}

// Null when Murdock does not check wake words at all.
async function loadReviewCount() {
    const review = await api("/api/wake/review").catch(() => null);
    showReviewCount(review && review.open);
    return review;
}

async function loadReview() {
    try {
        await reviewSaving;
        const { open, runs } = await api("/api/wake/review?limit=300");
        const later = new Set(reviewLater.map((run) => run.clip));
        reviewLater = runs.filter((run) => later.has(run.clip));
        reviewQueue = runs.filter((run) => !later.has(run.clip));
        showReviewCount(open);
        showReview();
        loadReviewQuiet();
        loadReviewKept();
    } catch (err) {
        reviewQueue = [];
        showReviewNote(`<p>${escapeHtml(err.status === 404 ? t("review.off") : t("generic.error", { err: err.message }))}</p>
            <div class="entries">${linkRow({ href: "#more/wake", lead: "wave", title: t("more.wake") })}</div>`);
    }
}

// Played on a phone, a wake word sets off every satellite in earshot.
function showReviewQuiet(now) {
    const bar = $("#review-quiet"), button = $("#review-quiet-toggle");
    bar.hidden = !now || !(now.on || now.hearing.length);
    if (bar.hidden) return;
    const hearing = now.hearing.join(", ");
    bar.classList.toggle("on", now.on);
    $("#review-quiet-text").textContent = !now.on ? t("review.quiet_off", { names: hearing })
        : `${t("review.quiet_on", { n: now.minutes })}${hearing ? ` ${t("review.quiet_left", { names: hearing })}` : ""}`;
    button.innerHTML = icon(now.on ? "undo" : "mute") + escapeHtml(t(now.on ? "review.quiet_stop" : "review.quiet_start"));
    button.dataset.on = now.on ? "" : "1";
    button.disabled = false;
}

// Without Home Assistant there is nothing to switch, and no button.
async function loadReviewQuiet() {
    showReviewQuiet(await api("/api/wake/quiet").catch(() => null));
}

async function switchReviewQuiet() {
    const button = $("#review-quiet-toggle");
    button.disabled = true;
    try {
        showReviewQuiet(await api("/api/wake/quiet", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ on: !!button.dataset.on }),
        }));
    } catch (err) {
        button.disabled = false;
        setStatus(t("review.quiet_failed", { err: err.message }), "err");
    }
}

async function loadReviewKept() {
    const kept = await api("/api/wake/dataset").catch(() => null);
    $("#review-kept").hidden = !kept || !kept.words.length;
    if ($("#review-kept").hidden) return;
    $("#review-kept-counts").innerHTML = kept.words.map((w) =>
        escapeHtml(t("review.kept_word", { word: wakeWordName(w.wake_word), wake: w.wake, false: w.false }))).join("<br>");
    $("#review-kept-download span").textContent = t("review.kept_download", { size: formatNumber(kept.bytes / 1048576, 1) });
}

// "okay_nabu" as a person writes it.
function wakeWordName(word) {
    return word.split("_").map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join(" ");
}

function reviewDoubt(run) {
    const key = "review.why_" + run.doubt;
    return ["disagree", "close"].includes(run.doubt) ? t(key + (run.accepted ? "_in" : "_out"))
        : t(key, { name: run.voice });
}

// What was said after it often settles the matter without listening.
function reviewCommand(e) {
    if (!e || !e.transcript) return "";
    const group = recGroup(e);
    const who = group === "match" ? e.matched_speaker : t("rec.group_" + group);
    return `<a class="entry" href="#history/${e.id}">${recAvatar(e)}
        <span class="entry-main">
            <span class="entry-title">${escapeHtml(t("rec.quote", { text: e.transcript }))}</span>
            <span class="entry-sub">${escapeHtml(`${t("review.then")} · ${who}`)}</span>
        </span>
        <span class="entry-trail">${icon("next")}</span></a>`;
}

function showReview() {
    const run = reviewQueue[0];
    reviewPlayer.pause();
    if (!run) {
        showReviewEnd();
        return;
    }
    $("#review-note").hidden = true;
    $("#review-card").hidden = false;
    showReviewProgress();
    $("#review-run").innerHTML = `<h2>${escapeHtml(t("review.question", { word: run.wake_word }))}</h2>
        <p class="meta">${escapeHtml(`${roomName(run.satellite_id)} · ${formatDay(run.created_at)}, ${formatClock(run.created_at)}`)}</p>
        <p>${escapeHtml(reviewDoubt(run))}</p>`;
    $("#review-after").innerHTML = reviewCommand(run.command);
    showReviewSound(run);
    reviewQueue.slice(1, 1 + REVIEW_AHEAD).forEach(reviewSound);
}

function showReviewProgress() {
    $("#review-left").textContent = t("review.left", { n: reviewQueue.length });
    $("#review-undo").disabled = !reviewJudged.length;
}

function showReviewNote(html) {
    $("#review-card").hidden = true;
    $("#review-left").textContent = "";
    $("#review-note").hidden = false;
    $("#review-note").innerHTML = html;
}

function showReviewEnd() {
    const said = (label) => reviewJudged.filter((j) => j.label === label).length;
    const judged = reviewJudged.length, later = reviewLater.length;
    if (!judged && !later) {
        showReviewNote(`<h2>${escapeHtml(t("review.none"))}</h2><p class="meta">${escapeHtml(t("review.none_hint"))}</p>`);
        return;
    }
    showReviewNote(`<h2>${escapeHtml(later ? t("review.postponed", { n: later }) : t("review.done"))}</h2>
        ${judged ? `<p>${escapeHtml(t("review.done_sum", { wake: said("wake"), false: said("false") }))}</p>` : ""}
        <div class="row">
            ${later ? `<button type="button" data-review-again>${escapeHtml(t("review.again"))}</button>` : ""}
            ${judged ? `<button type="button" class="secondary" data-review-undo>${icon("undo")}${escapeHtml(t("review.undo"))}</button>` : ""}
        </div>
        ${judged ? `<div class="entries">${linkRow({ href: "#more/wake", lead: "wave", title: t("more.wake"), sub: escapeHtml(t("review.done_next")), wraps: true })}</div>` : ""}`);
}

// The recording, and its loudness as bars.
function reviewSound(run) {
    const sound = reviewSounds.get(run.clip) || { url: "", bars: [], seconds: 0 };
    reviewSounds.delete(run.clip);
    reviewSounds.set(run.clip, sound);
    if (!sound.ready) {
        sound.ready = loadReviewSound(run, sound);
        // Tried again when its turn comes.
        sound.ready.catch(() => reviewSounds.delete(run.clip));
    }
    if (reviewSounds.size > 4 * REVIEW_AHEAD) {
        const [oldest, old] = reviewSounds.entries().next().value;
        URL.revokeObjectURL(old.url);
        reviewSounds.delete(oldest);
    }
    return sound;
}

async function loadReviewSound(run, sound) {
    const res = await api(`/api/wake/review/${encodeURIComponent(run.clip)}/audio`);
    const data = await res.arrayBuffer();
    // 16 kHz, 16 bit, mono, after a header of 44 bytes.
    const samples = new Int16Array(data, 44, (data.byteLength - 44) >> 1);
    const step = Math.max(1, Math.floor(samples.length / REVIEW_BARS));
    for (let i = 0; i < REVIEW_BARS; i++) {
        sound.bars.push(samples.subarray(i * step, (i + 1) * step).reduce((top, v) => Math.max(top, Math.abs(v)), 0));
    }
    sound.seconds = samples.length / 16000;
    sound.url = URL.createObjectURL(new Blob([data], { type: "audio/wav" }));
}

function drawReviewSound(run, { bars, seconds }) {
    const top = Math.max(...bars, 1);
    const path = bars.map((v, i) => {
        const half = Math.max(1, (28 * v) / top);
        return `M${i * 4 + 2} ${(32 - half).toFixed(1)}v${(2 * half).toFixed(1)}`;
    }).join("");
    const wave = (cls) => `<svg class="${cls}" viewBox="0 0 ${bars.length * 4} 64" preserveAspectRatio="none" aria-hidden="true"><path d="${path}"/></svg>`;
    const mark = run.wake_word_ms ? Math.min(100, run.wake_word_ms / (10 * seconds)) : 0;
    $("#review-wave").innerHTML = wave("") + wave("played")
        + (mark ? `<span class="wave-mark" style="left:${mark.toFixed(1)}%"><small>${escapeHtml(t("review.mark"))}</small></span>` : "");
}

async function showReviewSound(run) {
    const sound = reviewSound(run);
    const button = $("#review-play"), wave = $("#review-wave");
    button.disabled = false;
    if (!sound.url) {
        // Play can be tapped already: it starts as soon as the sound is here.
        showReviewPlaying();
        wave.innerHTML = `<span class="wave-note wave-wait">${escapeHtml(t("generic.loading"))}</span>`;
        let failed = null;
        await sound.ready.catch((err) => { failed = err; });
        if (reviewQueue[0] !== run) return;
        if (failed) {
            const why = failed.status === 404 ? t("review.gone") : t("review.no_sound", { err: failed.message });
            wave.innerHTML = `<span class="wave-note">${escapeHtml(why)}</span>`;
            button.disabled = true;
            return;
        }
    }
    // Loaded ahead, it gets here still within the tap, so the browser plays it.
    drawReviewSound(run, sound);
    showReviewPlaying();
    if (reviewAutoplay) playReview();
}

function playReview() {
    const run = reviewQueue[0], sound = run && reviewSounds.get(run.clip);
    if (!sound || !sound.url || route.page !== "review") return;
    if (reviewPlayer.src !== sound.url) {
        reviewPlayer.src = sound.url;
        reviewPlayer.currentTime = Math.max(0, (run.wake_word_ms || 0) / 1000 - REVIEW_LEAD);
    }
    // Refused by the browser, it simply waits for a tap on the button.
    reviewPlayer.play().catch(() => {});
}

function showReviewPlaying() {
    const playing = !reviewPlayer.paused;
    const button = $("#review-play"), wave = $("#review-wave");
    button.querySelector(".player-symbol").innerHTML = icon(playing ? "pause" : "play");
    button.setAttribute("aria-label", t(playing ? "review.pause" : "review.play"));
    const follow = () => {
        const run = reviewQueue[0], sound = run && reviewSounds.get(run.clip);
        const share = sound && reviewPlayer.src === sound.url ? reviewPlayer.currentTime / reviewPlayer.duration : 0;
        wave.style.setProperty("--played", `${(100 * share || 0).toFixed(1)}%`);
        if (!reviewPlayer.paused) reviewFrame = requestAnimationFrame(follow);
    };
    cancelAnimationFrame(reviewFrame);
    follow();
}

["play", "pause", "ended"].forEach((type) => reviewPlayer.addEventListener(type, showReviewPlaying));

function toggleReviewSound() {
    reviewAutoplay = true;
    if (reviewPlayer.paused) playReview();
    else reviewPlayer.pause();
}

function saveReview(run, label) {
    // One after the other: an answer and its undoing must not overtake each other.
    reviewSaving = reviewSaving.then(async () => {
        try {
            const { open } = await api(`/api/wake/review/${encodeURIComponent(run.clip)}`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ label }),
            });
            showReviewCount(open);
            loadReviewKept();
        } catch (err) {
            setStatus(t("review.not_saved", { err: err.message }), "err");
            reviewJudged = reviewJudged.filter((j) => j.run !== run);
            // It comes up again, unless it is gone for good.
            if (err.status !== 404 && !reviewQueue.includes(run)) reviewQueue.push(run);
            if ($("#review-card").hidden) showReview();
            else showReviewProgress();
        }
    });
}

function judgeReview(label) {
    // A finger that taps twice means one answer.
    if (!reviewQueue.length || Date.now() - reviewJudgedAt < 350) return;
    reviewJudgedAt = Date.now();
    const run = reviewQueue.shift();
    reviewJudged.push({ run, label });
    saveReview(run, label);
    showReview();
}

function undoReview() {
    const last = reviewJudged.pop();
    if (!last) return;
    saveReview(last.run, null);
    reviewQueue.unshift(last.run);
    showReview();
}

function postponeReview() {
    reviewLater.push(reviewQueue.shift());
    showReview();
}

function reviewPostponed() {
    reviewQueue = reviewLater;
    reviewLater = [];
    showReview();
}

$("#page-review").addEventListener("click", (ev) => {
    const button = ev.target.closest("button");
    if (!button) return;
    // Clicked with a mouse, it must not swallow the next press of the space bar.
    if (ev.detail) button.blur();
    if (button.dataset.judge) judgeReview(button.dataset.judge);
    else if (button.id === "review-quiet-toggle") switchReviewQuiet();
    else if (button.id === "review-kept-download") window.location.href = apiUrl("/api/wake/dataset/download");
    else if (button.id === "review-play") toggleReviewSound();
    else if (button.id === "review-later") postponeReview();
    else if (button.id === "review-undo" || button.matches("[data-review-undo]")) undoReview();
    else if (button.matches("[data-review-again]")) reviewPostponed();
});

document.addEventListener("keydown", (ev) => {
    if (route.page !== "review" || ev.repeat || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const act = {
        ArrowLeft: () => judgeReview("false"), ArrowRight: () => judgeReview("wake"),
        " ": toggleReviewSound, z: undoReview, Z: undoReview,
    }[ev.key];
    // On a focused button, the space bar presses that button.
    if (!act || ev.target.closest(ev.key === " " ? "button, a, input" : "input")) return;
    ev.preventDefault();
    act();
});

// --- Role / source vocab --------------------------------------------------

let ROLES = [];
let SOURCES = [];
let rolesPromise = null;

async function loadRoles() {
    if (rolesPromise) return rolesPromise;
    rolesPromise = (async () => {
        try {
            const data = await api("/api/speakers/roles");
            ROLES = data.roles || [];
            SOURCES = data.sources || [];
            for (const selId of ["#enroll-role", "#create-speaker-role"]) {
                const select = $(selId);
                if (!select) continue;
                select.innerHTML = `<option value="">${t("speakers.none")}</option>`;
                for (const r of ROLES) {
                    const opt = document.createElement("option");
                    opt.value = r;
                    opt.textContent = r;
                    select.appendChild(opt);
                }
            }
        } catch (err) {
            console.warn("Failed to load roles", err);
            rolesPromise = null;
        }
    })();
    return rolesPromise;
}

// --- Recorder -------------------------------------------------------------

let mediaRecorder = null;
let audioChunks = [];
let recordedBlob = null;

async function encodeWavFromBlob(blob) {
    const arrayBuffer = await blob.arrayBuffer();
    const ctx = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: 16000,
    });
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    const data = decoded.getChannelData(0);
    const numSamples = data.length;

    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);
    const writeStr = (off, str) => {
        for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 16000 * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, numSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i++, offset += 2) {
        const s = Math.max(-1, Math.min(1, data[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    ctx.close();
    return new Blob([view], { type: "audio/wav" });
}

const recordBtn = $("#record-btn");
const recordStatus = $("#record-status");
const recordPlayback = $("#record-playback");

// Browser microphone capture needs a secure context (HTTPS or localhost).
// Home Assistant's ingress serves this UI over plain HTTP, so
// navigator.mediaDevices is undefined there. Detect it up front and guide
// the user to file upload or voice-satellite training instead of throwing
// a cryptic "Cannot read properties of undefined" at click time.
function micAvailable() {
    return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

function initMicAvailability() {
    if (micAvailable()) return;
    if (recordBtn) {
        recordBtn.disabled = true;
        recordBtn.classList.add("disabled");
    }
    if (recordStatus) {
        recordStatus.textContent = t("speakers.mic_unavailable");
        recordStatus.className = "feedback";
    }
}

recordBtn.addEventListener("click", async () => {
    if (!micAvailable()) {
        recordStatus.textContent = t("speakers.mic_unavailable");
        return;
    }
    if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
        return;
    }
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        audioChunks = [];
        mediaRecorder = new MediaRecorder(stream);
        mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
        mediaRecorder.onstop = async () => {
            stream.getTracks().forEach((t) => t.stop());
            const raw = new Blob(audioChunks, {
                type: mediaRecorder.mimeType || "audio/webm",
            });
            try {
                recordedBlob = await encodeWavFromBlob(raw);
                recordPlayback.hidden = false;
                recordPlayback.src = URL.createObjectURL(recordedBlob);
                // 16 kHz, 16 bit, one channel, after a header of 44 bytes.
                const seconds = (recordedBlob.size - 44) / 32000;
                recordStatus.textContent =
                    t("speakers.recorded", { sec: formatNumber(seconds, 1) });
                recordBtn.textContent = t("speakers.start_recording");
            } catch (err) {
                recordStatus.textContent = t("speakers.encode_error", { err: err.message });
            }
        };
        mediaRecorder.start();
        recordBtn.textContent = t("speakers.stop_recording");
        recordStatus.textContent = t("speakers.recording");
    } catch (err) {
        recordStatus.textContent = t("speakers.mic_error", { err: err.message });
    }
});

// --- Enrollment -----------------------------------------------------------

$("#enroll-existing").addEventListener("change", (ev) => {
    const form = $("#enroll-form");
    const id = ev.target.value;
    if (!id) {
        form.name.readOnly = false;
        form.ha_user_id.readOnly = false;
        form.role.disabled = false;
        return;
    }
    const speaker = CACHED_SPEAKERS.find((s) => String(s.id) === id);
    if (!speaker) return;
    form.name.value = speaker.name;
    form.name.readOnly = true;
    form.ha_user_id.value = speaker.ha_user_id || "";
    form.ha_user_id.readOnly = true;
    form.role.value = speaker.role || "";
    form.role.disabled = true;
});

$("#enroll-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const name = form.name.value.trim();
    const haUserId = form.ha_user_id.value.trim();
    const role = form.role ? form.role.value : "";
    const feedback = $("#enroll-feedback");
    feedback.className = "feedback";
    feedback.textContent = t("speakers.uploading");

    let audioBlob = recordedBlob;
    let source = "recording";
    let filename = `recording-${Date.now()}.wav`;
    const uploadFile = $("#upload-file").files[0];
    if (uploadFile) {
        audioBlob = uploadFile;
        source = "upload";
        filename = uploadFile.name || filename;
    }
    if (!audioBlob) {
        feedback.className = "feedback err";
        feedback.textContent = t("speakers.no_sample");
        return;
    }

    const body = new FormData();
    body.append("name", name);
    if (haUserId) body.append("ha_user_id", haUserId);
    if (role) body.append("role", role);
    body.append("source", source);
    body.append("filename", filename);
    // Whispered samples train a separate profile and are kept out of the
    // normal voiceprint.
    const styleSel = $("#enroll-style");
    body.append("style", styleSel ? styleSel.value : "normal");
    body.append("audio", audioBlob, filename);

    try {
        const res = await api("/api/speakers/enroll", { method: "POST", body });
        let msg = t("speakers.enrolled_ok", { name: res.speaker_name, samples: samplesText(res.total_samples) });
        if (res.vad_speech_ratio != null) {
            msg +=
                ` (${t("speakers.speech_ratio", {
                    pct: formatNumber(res.vad_speech_ratio * 100),
                    sec: formatNumber(res.vad_speech_seconds, 1),
                })})`;
        }
        feedback.className =
            "feedback " + (res.warnings.length ? "warn" : "ok");
        feedback.textContent =
            [msg, ...res.warnings.map(I18N.serverText)].join(" · ");
        recordedBlob = null;
        recordPlayback.hidden = true;
        form.reset();
        form.name.readOnly = false;
        form.ha_user_id.readOnly = false;
        form.role.disabled = false;
        $("#enroll-existing").value = "";
        loadSpeakers();
    } catch (err) {
        feedback.className = "feedback err";
        feedback.textContent = t("generic.error", { err: err.message });
    }
});

$("#create-speaker-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const name = form.name.value.trim();
    const role = form.role ? form.role.value : "";
    const feedback = $("#create-speaker-feedback");
    feedback.className = "feedback";
    if (!name) {
        feedback.className = "feedback err";
        feedback.textContent = t("speakers.no_name");
        return;
    }
    const body = { name };
    if (role) body.role = role;
    try {
        const res = await api("/api/speakers", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        feedback.className = "feedback ok";
        feedback.textContent = t("speakers.created_ok", { name: res.name });
        form.reset();
        loadSpeakers();
    } catch (err) {
        feedback.className = "feedback err";
        feedback.textContent = t("generic.error", { err: err.message });
    }
});

// --- Voice map (embedding space) -------------------------------------------

function renderEmbeddingMap(data) {
    const out = $("#embedding-map-result");
    if (!data.points || data.points.length === 0) {
        out.innerHTML = `<p class="meta">${escapeHtml(t("map.not_enough"))}</p>`;
        return;
    }
    // Scale data coords into the SVG viewBox with padding.
    const W = 640, H = 420, PAD = 30;
    const xs = data.points.map((p) => p.x);
    const ys = data.points.map((p) => p.y);
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const yMin = Math.min(...ys), yMax = Math.max(...ys);
    const sx = (v) => PAD + ((v - xMin) / ((xMax - xMin) || 1)) * (W - 2 * PAD);
    const sy = (v) => PAD + ((v - yMin) / ((yMax - yMin) || 1)) * (H - 2 * PAD);

    const speakerIds = [...new Set(
        data.points.filter((p) => p.speaker_id != null).map((p) => p.speaker_id)
    )].sort((a, b) => a - b);

    let shapes = "";
    // Draw unknowns first (background), then samples, then centroids on top.
    const byKind = { unknown: [], sample: [], centroid: [] };
    for (const p of data.points) (byKind[p.kind] || byKind.sample).push(p);

    for (const p of byKind.unknown) {
        const x = sx(p.x), y = sy(p.y);
        const tip = [t("rec.unknown"),
            p.best_speaker && t("rec.nearest", { name: p.best_speaker })].filter(Boolean).join(" · ");
        shapes += `<g class="map-unknown map-clickable" data-map-kind="unknown"
            data-map-id="${p.sample_id}" data-map-nearest="${escapeHtml(p.best_speaker || "")}">
            <title>${escapeHtml(tip)}</title>
            <circle cx="${x}" cy="${y}" r="8" fill="transparent"/>
            <line x1="${x - 4}" y1="${y - 4}" x2="${x + 4}" y2="${y + 4}"/>
            <line x1="${x - 4}" y1="${y + 4}" x2="${x + 4}" y2="${y - 4}"/></g>`;
    }
    for (const p of byKind.sample) {
        const x = sx(p.x), y = sy(p.y);
        const tip = [p.speaker, sampleSource(p.source),
            p.quality != null && t("quality.sample", { pct: formatPercent(p.quality) })]
            .filter(Boolean).join(" · ");
        shapes += `<circle class="map-clickable" cx="${x}" cy="${y}" r="4"
            fill="${personColor(p.speaker_id)}" fill-opacity="0.75"
            data-map-kind="sample" data-map-id="${p.sample_id}"
            data-map-speaker="${escapeHtml(p.speaker)}">
            <title>${escapeHtml(tip)}</title></circle>`;
    }
    for (const p of byKind.centroid) {
        const x = sx(p.x), y = sy(p.y);
        shapes += `<circle cx="${x}" cy="${y}" r="9" fill="none"
            stroke="${personColor(p.speaker_id)}" stroke-width="2.5">
            <title>${escapeHtml(t("map.centroid", { name: p.speaker }))}</title></circle>`;
    }

    const legend = speakerIds.map((sid) => {
        const name = (byKind.centroid.find((c) => c.speaker_id === sid) ||
                      byKind.sample.find((s) => s.speaker_id === sid) || {}).speaker || sid;
        return `<span class="map-legend-item">
            <span class="map-dot" style="background:${personColor(sid)}"></span>${escapeHtml(name)}</span>`;
    }).join(" ");
    const unknownLegend = byKind.unknown.length
        ? `<span class="map-legend-item"><span class="map-cross">✕</span>${escapeHtml(t("map.unknown_legend", { n: byKind.unknown.length }))}</span>`
        : "";

    out.innerHTML = `
        <svg class="embedding-map" viewBox="0 0 ${W} ${H}" role="img">${shapes}</svg>
        <div class="map-legend">${legend} ${unknownLegend}</div>
        <div id="map-action"></div>
        <p class="meta">${escapeHtml(t("map.stats", {
            n: data.count,
            pct: Math.round(100 * ((data.explained?.[0] || 0) + (data.explained?.[1] || 0))),
        }))}</p>`;

    // Click a point → action panel (play / delete / assign).
    out.querySelector("svg").addEventListener("click", (ev) => {
        const el = ev.target.closest("[data-map-kind]");
        if (!el) return;
        showMapAction(el.dataset);
    });
}

function showMapAction(d) {
    const panel = $("#map-action");
    if (!panel) return;
    const id = d.mapId;
    if (d.mapKind === "sample") {
        panel.innerHTML = `
            <div class="row">
                <strong>${escapeHtml(d.mapSpeaker)}</strong>
                <audio controls src="${apiUrl(`/api/speakers/samples/${id}/audio`)}"></audio>
                <button type="button" class="danger small" data-map-del-sample="${escapeHtml(id)}">${escapeHtml(t("map.delete_sample"))}</button>
            </div>`;
        panel.querySelector("[data-map-del-sample]").addEventListener("click", async (ev) => {
            if (!confirm(t("map.confirm_delete_sample"))) return;
            ev.target.disabled = true;
            try {
                await api(`/api/speakers/samples/${id}`, { method: "DELETE" });
                setStatus(t("map.sample_deleted"), "ok");
                loadSpeakers();
                loadEmbeddingMap();
            } catch (err) {
                setStatus(err.message, "err");
                ev.target.disabled = false;
            }
        });
    } else if (d.mapKind === "unknown") {
        panel.innerHTML = `
            <div class="row">
                <strong>${escapeHtml(t("rec.unknown"))}</strong>
                <audio controls src="${apiUrl(`/api/unknown/${id}/audio`)}"></audio>
                <button type="button" class="secondary small" data-map-assign="${escapeHtml(id)}">${escapeHtml(t("rec.add_to_speaker"))}</button>
                <button type="button" class="danger small" data-map-del-unknown="${escapeHtml(id)}">${escapeHtml(t("map.delete_sample"))}</button>
            </div>`;
        panel.querySelector("[data-map-assign]").addEventListener("click", async (ev) => {
            const name = prompt(t("rec.assign_prompt"), d.mapNearest || "");
            if (!name || !name.trim()) return;
            ev.target.disabled = true;
            try {
                const res = await api(`/api/unknown/${id}/assign`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ speaker_name: name.trim(), create_if_missing: true }),
                });
                setStatus(t("rec.assigned_ok", { name: res.speaker_name, samples: samplesText(res.total_samples) }), "ok");
                loadSpeakers();
                loadEmbeddingMap();
            } catch (err) {
                setStatus(err.message, "err");
                ev.target.disabled = false;
            }
        });
        panel.querySelector("[data-map-del-unknown]").addEventListener("click", async (ev) => {
            ev.target.disabled = true;
            try {
                await api(`/api/unknown/${id}`, { method: "DELETE" });
                setStatus(t("map.sample_deleted"), "ok");
                loadEmbeddingMap();
            } catch (err) {
                setStatus(err.message, "err");
                ev.target.disabled = false;
            }
        });
    }
}

async function loadEmbeddingMap() {
    const out = $("#embedding-map-result");
    const btn = $("#embedding-map-btn");
    if (!out || !btn) return;
    btn.disabled = true;
    btn.textContent = t("map.rendering");
    out.innerHTML = `<p class="meta">${escapeHtml(t("map.computing"))}</p>`;
    try {
        const inc = $("#embedding-map-unknown").checked;
        const data = await api(`/api/speakers/embedding-map?include_unknown=${inc}`);
        renderEmbeddingMap(data);
    } catch (err) {
        out.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    } finally {
        btn.disabled = false;
        btn.textContent = t("map.render");
    }
}

const embeddingMapBtn = $("#embedding-map-btn");
if (embeddingMapBtn) {
    embeddingMapBtn.addEventListener("click", loadEmbeddingMap);
}

// --- Verify ---------------------------------------------------------------

$("#verify-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("#verify-file").files[0];
    const out = $("#verify-result");
    if (!file) {
        out.innerHTML = `<p class="feedback err">${escapeHtml(t("verify.pick_file"))}</p>`;
        return;
    }
    out.innerHTML = `<p class="meta">${escapeHtml(t("verify.scoring"))}</p>`;
    const body = new FormData();
    body.append("audio", file, file.name || "verify.wav");
    try {
        const res = await api("/api/speakers/verify", { method: "POST", body });
        const matchClass = res.is_match ? "ok" : "err";
        const matchText = res.is_match
            ? t("verify.match", { name: res.matched_speaker })
            : t("verify.no_match");
        let html = `
            <p class="feedback ${matchClass}">${escapeHtml(matchText)}</p>
            <p class="meta">
                ${escapeHtml(t("verify.best_distance", {
                    d: formatNumber(res.distance, 3),
                    t: formatNumber(res.threshold, 3),
                }))}
            </p>
        `;
        const entries = Object.entries(res.all_distances || {}).sort(
            (a, b) => a[1] - b[1]
        );
        if (entries.length) {
            html += `<table class="distances"><thead><tr><th>${escapeHtml(t("verify.col_speaker"))}</th><th>${escapeHtml(t("verify.col_distance"))}</th></tr></thead><tbody>`;
            for (const [name, dist] of entries) {
                const cls = dist <= res.threshold ? "ok" : "";
                html += `<tr class="${cls}"><td>${escapeHtml(name)}</td><td>${formatNumber(dist, 3)}</td></tr>`;
            }
            html += "</tbody></table>";
        } else {
            html += `<p class="meta">${escapeHtml(t("verify.no_speakers"))}</p>`;
        }
        out.innerHTML = html;
    } catch (err) {
        out.innerHTML = `<p class="feedback err">${escapeHtml(t("generic.error", { err: err.message }))}</p>`;
    }
});

// --- Speaker list ---------------------------------------------------------

let CACHED_SPEAKERS = [];

function populateExistingSpeakerDropdown(speakers) {
    const select = $("#enroll-existing");
    if (!select) return;
    const prev = select.value;
    select.innerHTML = `<option value="">${escapeHtml(t("speakers.new_speaker"))}</option>`;
    for (const s of speakers) {
        const opt = document.createElement("option");
        opt.value = String(s.id);
        opt.textContent = `${s.name} (${s.enrollment_count} ${t("speakers.samples")})`;
        select.appendChild(opt);
    }
    if (prev && speakers.some((s) => String(s.id) === prev)) {
        select.value = prev;
    }
}

// --- Quality helpers -----------------------------------------------------

function qualityClass(score) {
    if (score == null || isNaN(score)) return "unknown";
    if (score >= 0.75) return "good";
    if (score >= 0.50) return "medium";
    return "poor";
}

function qualityLabel(score) {
    if (score == null || isNaN(score)) return t("quality.unknown");
    return formatPercent(score);
}

// Where a voice sample came from, in words.
function sampleSource(source) {
    const key = "speakers.source_" + source;
    return t(key) === key ? source || "?" : t(key);
}

async function fetchSpeakerQuality(speakerId) {
    const slot = document.querySelector(`[data-quality-for="${speakerId}"]`);
    if (!slot) return;
    try {
        const q = await api("/api/speakers/" + speakerId + "/quality");
        const level = qualityClass(q.training_quality);
        slot.textContent = q.sample_count ? " · " + t("quality.level_" + level) : "";
        slot.className = level;
        slot.title = t("quality.training_tooltip", {
            pct: qualityLabel(q.training_quality),
            scored: q.scored_count,
            total: q.sample_count,
            avg: qualityLabel(q.avg_sample_score),
        });
    } catch {
        // The person is listed either way.
    }
}

async function loadSpeakers() {
    await loadRoles();
    const list = $("#speaker-list");
    if (!list.children.length) list.innerHTML = `<p class="empty">${escapeHtml(t("generic.loading"))}</p>`;
    try {
        const speakers = await api("/api/speakers");
        CACHED_SPEAKERS = speakers;
        populateExistingSpeakerDropdown(speakers);
        if (speakers.length === 0) {
            list.innerHTML = `<p class="empty">${escapeHtml(t("speakers.no_speakers"))}</p>`;
            return;
        }
        list.innerHTML = speakers.map(renderSpeaker).join("");
        speakers.forEach((s) => fetchSpeakerQuality(s.id));
        list.querySelectorAll("button[data-del]").forEach((btn) =>
            btn.addEventListener("click", async () => {
                if (!confirm(t("speakers.confirm_delete"))) return;
                await api("/api/speakers/" + btn.dataset.del, { method: "DELETE" });
                loadSpeakers();
            })
        );
        list.querySelectorAll("button[data-detail]").forEach((btn) =>
            btn.addEventListener("click", () => toggleDetail(btn))
        );
        list.querySelectorAll("button[data-view]").forEach((btn) =>
            btn.addEventListener("click", () => toggleSamples(btn))
        );
        list.querySelectorAll("button[data-rescore]").forEach((btn) =>
            btn.addEventListener("click", async () => {
                btn.disabled = true;
                btn.textContent = t("quality.rescoring");
                try {
                    const res = await api(
                        "/api/speakers/" + btn.dataset.rescore + "/rescore",
                        { method: "POST" }
                    );
                    setStatus(t("quality.rescored", { n: res.rescored }), "ok");
                    fetchSpeakerQuality(btn.dataset.rescore);
                    // Refresh samples panel if open
                    const item = btn.closest(".person");
                    if (!item.querySelector(".samples").hidden) loadSamples(item);
                } catch (err) {
                    setStatus(err.message, "err");
                } finally {
                    btn.disabled = false;
                    btn.textContent = t("quality.rescore_one");
                }
            })
        );
        list.querySelectorAll("button[data-teach]").forEach((btn) =>
            btn.addEventListener("click", () => openVoiceForm(btn.dataset.teach))
        );
        list.querySelectorAll("button[data-edit]").forEach((btn) =>
            btn.addEventListener("click", () =>
                toggleEdit(btn, speakers.find((x) => x.id == btn.dataset.edit))
            )
        );
        list.querySelectorAll("button[data-health]").forEach((btn) =>
            btn.addEventListener("click", () => toggleHealth(btn))
        );
    } catch (err) {
        list.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

// The row says who it is and how well Murdock knows the voice. Everything
// that can be done with a person is behind it.
function renderSpeaker(s) {
    const role = s.role ? `<span class="badge role">${escapeHtml(s.role)}</span>` : "";
    const whisper = s.whisper_samples
        ? `<span class="badge" title="${escapeHtml(t(s.has_whisper_profile
            ? "speakers.whisper_profile_tooltip" : "speakers.whisper_partial_tooltip"))}">${escapeHtml(s.has_whisper_profile
            ? t("speakers.whisper_profile_badge")
            : t("speakers.whisper_partial_badge", { n: s.whisper_samples }))}</span>` : "";
    const haUser = s.ha_user_id ? `<span class="meta">HA: ${escapeHtml(s.ha_user_id)}</span>` : "";
    return `<div class="person" data-speaker-id="${s.id}">
        <button type="button" class="entry" data-detail="${s.id}" aria-expanded="false">
            ${personAvatar(s.name)}
            <span class="entry-main">
                <span class="entry-title">${escapeHtml(s.name)}</span>
                <span class="entry-sub"><span data-sample-count>${escapeHtml(samplesText(s.enrollment_count))}</span><span
                    data-quality-for="${s.id}"></span></span>
            </span>
            <span class="entry-trail">${icon("down")}</span>
        </button>
        <div class="detail-panel" hidden>
            ${role || whisper || haUser ? `<div class="row">${role}${whisper}${haUser}</div>` : ""}
            <div class="row detail-tools">
                <button type="button" class="secondary small" data-teach="${s.id}">${escapeHtml(t("speakers.teach"))}</button>
                <button type="button" class="secondary small" data-view="${s.id}">${escapeHtml(t("speakers.view_samples"))}</button>
                <button type="button" class="secondary small" data-edit="${s.id}">${escapeHtml(t("speakers.edit"))}</button>
                <button type="button" class="secondary small" data-rescore="${s.id}">${escapeHtml(t("quality.rescore_one"))}</button>
                <button type="button" class="secondary small" data-health="${s.id}">${escapeHtml(t("health_panel.btn"))}</button>
                <button type="button" class="danger small" data-del="${s.id}">${escapeHtml(t("speakers.delete_speaker"))}</button>
            </div>
            <div class="edit-panel" hidden></div>
            <div class="health-panel" hidden></div>
            <div class="samples" hidden></div>
        </div>
    </div>`;
}

// Opening a person goes straight to the samples: it is what people come here
// for, and an empty panel with buttons would only move the decision one tap on.
function toggleDetail(btn) {
    const item = btn.closest(".person");
    const panel = item.querySelector(".detail-panel");
    panel.hidden = !panel.hidden;
    item.classList.toggle("open", !panel.hidden);
    btn.setAttribute("aria-expanded", String(!panel.hidden));
    if (!panel.hidden && item.querySelector(".samples").hidden) {
        toggleSamples(item.querySelector("button[data-view]"));
    }
}

async function toggleHealth(btn) {
    const item = btn.closest(".person");
    const panel = item.querySelector(".health-panel");
    if (!panel.hidden) {
        panel.hidden = true;
        return;
    }
    panel.hidden = false;
    panel.innerHTML = `<p class="meta">${escapeHtml(t("health_panel.loading"))}</p>`;
    try {
        const h = await api(`/api/speakers/${btn.dataset.health}/health`);
        if (!h.embedded_count) {
            panel.innerHTML = `<p class="meta">${escapeHtml(t("health_panel.no_samples"))}</p>`;
            return;
        }
        let trend = "";
        if (h.quality_trend != null) {
            const up = h.quality_trend >= 0;
            trend = ` · <span class="${up ? "ok" : "warn"}">${escapeHtml(
                t(up ? "health_panel.trend_up" : "health_panel.trend_down",
                  { d: formatNumber(Math.abs(h.quality_trend), 2) })
            )}</span>`;
        }
        // Flag samples sitting far outside the profile's typical spread.
        const flagAt = Math.max(h.spread_avg * 1.75, 0.12);
        const rows = [...h.samples]
            .sort((a, b) => b.centroid_distance - a.centroid_distance)
            .map((s) => {
                const flagged = s.centroid_distance >= flagAt && h.samples.length > 2;
                return `<div class="row health-row${flagged ? " flagged" : ""}">
                    <code>#${s.id}</code>
                    <span>${escapeHtml(sampleSource(s.source))}</span>
                    <span class="meta">${escapeHtml([
                        t("health_panel.age", { d: formatNumber(s.age_days) }),
                        s.quality_score != null && t("quality.sample", { pct: qualityLabel(s.quality_score) }),
                        t("health_panel.distance", { d: formatNumber(s.centroid_distance, 3) }),
                    ].filter(Boolean).join(" · "))}</span>
                    ${flagged ? `<span class="badge warn">${escapeHtml(t("health_panel.drifted"))}</span>` : ""}
                </div>`;
            }).join("");
        panel.innerHTML = `
            <p class="meta">${escapeHtml(t("health_panel.summary", {
                n: h.embedded_count,
                avg: formatNumber(h.spread_avg, 3),
                max: formatNumber(h.spread_max, 3),
            }))}${trend}</p>
            ${rows}
            <p class="meta">${escapeHtml(t("health_panel.hint"))}</p>`;
    } catch (err) {
        panel.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

function toggleEdit(btn, speaker) {
    const item = btn.closest(".person");
    const panel = item.querySelector(".edit-panel");
    if (!panel.hidden) {
        panel.hidden = true;
        return;
    }
    panel.hidden = false;
    const roleOptions = [`<option value="">${escapeHtml(t("speakers.none"))}</option>`]
        .concat(
            ROLES.map(
                (r) =>
                    `<option value="${escapeHtml(r)}"${
                        r === speaker.role ? " selected" : ""
                    }>${escapeHtml(r)}</option>`
            )
        )
        .join("");
    panel.innerHTML = `
        <form class="edit-form">
            <label>
                <span>${escapeHtml(t("speakers.name"))}</span>
                <input type="text" name="name" value="${escapeHtml(speaker.name)}" required>
            </label>
            <label>
                <span>${escapeHtml(t("speakers.ha_user_id_edit"))}</span>
                <input type="text" name="ha_user_id" value="${escapeHtml(speaker.ha_user_id || "")}" placeholder="${escapeHtml(t("speakers.ha_clear_hint"))}">
            </label>
            <label>
                <span>${escapeHtml(t("speakers.role").split(" (")[0])}</span>
                <select name="role">${roleOptions}</select>
            </label>
            <div class="row">
                <button type="submit">${escapeHtml(t("speakers.save"))}</button>
                <button type="button" class="secondary" data-cancel-edit>${escapeHtml(t("speakers.cancel"))}</button>
            </div>
            <div class="edit-feedback"></div>
        </form>
    `;
    const form = panel.querySelector("form");
    panel.querySelector("[data-cancel-edit]").addEventListener("click", () => {
        panel.hidden = true;
    });
    form.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const feedback = panel.querySelector(".edit-feedback");
        feedback.className = "edit-feedback feedback";
        feedback.textContent = t("speakers.saving");
        const newName = form.name.value.trim();
        const newHa = form.ha_user_id.value.trim();
        const newRole = form.role.value;
        const body = { name: newName };
        if (newHa === "") {
            body.clear_ha_user_id = true;
        } else if (newHa !== (speaker.ha_user_id || "")) {
            body.ha_user_id = newHa;
        }
        if (newRole === "") {
            body.clear_role = true;
        } else if (newRole !== (speaker.role || "")) {
            body.role = newRole;
        }
        try {
            await api("/api/speakers/" + speaker.id, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            loadSpeakers();
        } catch (err) {
            feedback.className = "edit-feedback feedback err";
            feedback.textContent = t("generic.error", { err: err.message });
        }
    });
}

function toggleSamples(btn) {
    const item = btn.closest(".person");
    const panel = item.querySelector(".samples");
    panel.hidden = !panel.hidden;
    if (!panel.hidden) loadSamples(item);
}

async function loadSamples(item) {
    const panel = item.querySelector(".samples");
    panel.innerHTML = `<p class="meta">${escapeHtml(t("speakers.loading_samples"))}</p>`;
    try {
        const samples = await api("/api/speakers/" + item.dataset.speakerId + "/samples");
        item.querySelector("[data-sample-count]").textContent = samplesText(samples.length);
        if (samples.length === 0) {
            panel.innerHTML = `<p class="meta">${escapeHtml(t("speakers.no_samples"))}</p>`;
            return;
        }
        panel.innerHTML = "";
        for (const s of samples) {
            const row = document.createElement("div");
            row.className = "sample-row";
            const satelliteBadge = s.satellite_id
                ? `<span class="badge satellite" title="${escapeHtml(t("speakers.satellite_tooltip"))}">${escapeHtml(roomName(s.satellite_id))}</span>`
                : "";
            const source = sampleSource(s.source);
            // The file name says something where somebody chose the file.
            const name = s.source === "unknown" ? source : s.filename || source;
            const facts = [
                name !== source && source,
                `${formatNumber(s.duration_sec, 1)}\u00a0s`,
                formatDateTime(s.created_at),
            ].filter(Boolean).join(" · ");
            // Which voiceprint this sample feeds. Whispered ones train a
            // separate profile, so the list has to say which is which.
            const styleBadge = (s.style === "whisper")
                ? `<span class="badge whisper">${escapeHtml(t("speakers.style_whisper_badge"))}</span>`
                : "";
            row.innerHTML = `
                <div class="row">
                    <span class="filename">${escapeHtml(name)}</span>
                    <span class="badge quality ${qualityClass(s.quality_score)}" title="${escapeHtml(t("quality.sample_tooltip"))}">${escapeHtml(t("quality.sample", { pct: qualityLabel(s.quality_score) }))}</span>
                    ${styleBadge}
                    ${satelliteBadge}
                </div>
                <p class="meta">${escapeHtml(facts)}</p>
                <div class="row">
                    <audio controls preload="none" src="${apiUrl(`/api/speakers/samples/${s.id}/audio`)}"></audio>
                    <button type="button" class="icon-btn" data-del-sample="${s.id}" title="${escapeHtml(t("speakers.delete_sample"))}" aria-label="${escapeHtml(t("speakers.delete_sample"))}">${icon("trash")}</button>
                </div>
            `;
            panel.appendChild(row);
        }
        panel.querySelectorAll("button[data-del-sample]").forEach((b) =>
            b.addEventListener("click", async () => {
                if (!confirm(t("map.confirm_delete_sample"))) return;
                await api("/api/speakers/samples/" + b.dataset.delSample, {
                    method: "DELETE",
                });
                await loadSamples(item);
                fetchSpeakerQuality(item.dataset.speakerId);
            })
        );
    } catch (err) {
        panel.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

// --- Unknown list ---------------------------------------------------------

function renderLangHint(s) {
    const hint = $("#lang-hint");
    if (!hint) return;
    const langs = (s.advertised_languages || []).join(", ");
    if (s.advertised_languages_source === "override") {
        hint.textContent = t("hint.lang_override", { langs: langs || t("hint.lang_empty") });
    } else if (langs) {
        hint.textContent = t("hint.lang_auto", { langs });
    } else {
        hint.textContent = t("hint.lang_none");
    }
}

async function loadSettings() {
    loadApiAccess();
    try {
        const s = await api("/api/settings");
        const form = $("#settings-form");
        form.verify_threshold.value = s.verify_threshold.toFixed(3);
        if (form.margin_gate) {
            form.margin_gate.value = (s.margin_gate ?? 0).toFixed(2);
        }
        form.skip_leading_seconds.value =
            (s.skip_leading_seconds ?? 1).toFixed(1);
        form.unknown_logging.checked = s.unknown_logging;
        form.require_speaker_match.checked = s.require_speaker_match;
        form.passthrough_when_no_speakers.checked =
            !!s.passthrough_when_no_speakers;
        // Min liveness score (new field — backwards-compatible)
        if (form.min_liveness_score) {
            form.min_liveness_score.value =
                (s.min_liveness_score ?? 0.35).toFixed(2);
        }
        // Auto-enroll (new field — backwards-compatible)
        if (form.auto_enroll) {
            form.auto_enroll.checked = !!s.auto_enroll;
        }
        // Speaker extraction (new fields — backwards-compatible)
        if (form.liveness_media_boost) {
            form.liveness_media_boost.value =
                (s.liveness_media_boost ?? 0.15).toFixed(2);
        }
        if (form.cancel_words) {
            form.cancel_words.value = s.cancel_words ?? "";
        }
        if (form.silence_abort_sec) {
            form.silence_abort_sec.value = (s.silence_abort_sec ?? 3).toFixed(1);
        }
        if (form.trimming) {
            form.trimming.value = s.trimming || "off";
        }
        if (form.enable_extraction) {
            form.enable_extraction.checked = !!s.enable_extraction;
        }
        if (form.extraction_threshold) {
            form.extraction_threshold.value =
                (s.extraction_threshold ?? 0.25).toFixed(2);
        }
        if (form.extraction_min_region_sec) {
            form.extraction_min_region_sec.value =
                (s.extraction_min_region_sec ?? 0.6).toFixed(1);
        }
        // Per-satellite voice profiles (new field — backwards-compatible)
        if (form.enable_lead_match) {
            form.enable_lead_match.checked = !!s.enable_lead_match;
        }
        if (form.enable_satellite_profiles) {
            form.enable_satellite_profiles.checked = !!s.enable_satellite_profiles;
        }
        // Early reject (new fields — backwards-compatible)
        if (form.enable_early_reject) {
            form.enable_early_reject.checked = !!s.enable_early_reject;
        }
        if (form.early_reject_margin) {
            form.early_reject_margin.value =
                (s.early_reject_margin ?? 0.25).toFixed(2);
        }
        // Confidence calibration (new section — backwards-compatible)
        const calForm = $("#calibration-form");
        if (calForm && calForm.enable_calibration) {
            calForm.enable_calibration.checked = !!s.enable_calibration;
            if (calForm.enable_adaptive_thresholds) {
                calForm.enable_adaptive_thresholds.checked =
                    !!s.enable_adaptive_thresholds;
            }
            renderCalibrationStatus(s);
            renderAdaptiveThresholds(s.adaptive_thresholds || {});
        }
        // Speaker context delivery (new section — backwards-compatible)
        const tplForm = $("#transcript-tpl-form");
        if (tplForm && tplForm.speaker_context_mode) {
            tplForm.speaker_context_mode.value = s.speaker_context_mode || "none";
            tplForm.transcript_template_known.value =
                s.transcript_template_known || "";
            tplForm.transcript_template_unknown.value =
                s.transcript_template_unknown || "";
            if (tplForm.transcript_hint_mode) {
                tplForm.transcript_hint_mode.value =
                    s.transcript_hint_mode || "inline";
                updateHintModeHelp(s);
            }
            updateSpeakerContextMode();
        }
        if (s.advertised_languages_source === "override") {
            form.advertised_languages.value =
                (s.advertised_languages || []).join(",");
        } else {
            form.advertised_languages.value = "";
        }
        renderLangHint(s);
        $("#settings-info").innerHTML = `
            <p class="meta">
                ${escapeHtml(t("settings.listen"))} <code>${escapeHtml(s.listen_uri)}</code><br>
                ${escapeHtml(t("settings.min_verify", { sec: formatNumber(s.min_verify_seconds, 1) }))}<br>
                ${escapeHtml(t("settings.ttl", { h: s.unknown_ttl_hours }))}<br>
                ${escapeHtml(s.ha_configured ? t("settings.ha_yes") : t("settings.ha_no"))}
            </p>
        `;
        // Populate HA settings form
        const haForm = $("#ha-settings-form");
        if (haForm) {
            haForm.ha_url.value = s.ha_url || "";
            haForm.ha_token.value = "";
            haForm.ha_input_text_entity.value = s.ha_input_text_entity || "input_text.current_speaker";
            haForm.ha_tv_entity.value = s.ha_tv_entity || "";
            haForm.ha_confidence_entity.value = s.ha_confidence_entity || "";
            haForm.ha_distance_entity.value = s.ha_distance_entity || "";
            haForm.ha_nearest_entity.value = s.ha_nearest_entity || "";
            haForm.ha_role_entity.value = s.ha_role_entity || "";
            updateHaTemplatePreview();
            const hint = $("#ha-token-hint");
            if (hint) {
                hint.textContent = s.ha_token_set ? t("ha.token_set") : t("ha.token_empty");
            }
        }
        // Populate MQTT settings form
        const mqttForm = $("#mqtt-settings-form");
        if (mqttForm) {
            mqttForm.mqtt_enabled.checked = !!s.mqtt_enabled;
            mqttForm.mqtt_host.value = s.mqtt_host || "";
            mqttForm.mqtt_port.value = s.mqtt_port || 1883;
            mqttForm.mqtt_username.value = s.mqtt_username || "";
            mqttForm.mqtt_password.value = "";
            mqttForm.mqtt_topic_prefix.value = s.mqtt_topic_prefix || "murdock";
            mqttForm.mqtt_discovery_prefix.value = s.mqtt_discovery_prefix || "homeassistant";
            const pwHint = $("#mqtt-password-hint");
            if (pwHint) {
                pwHint.textContent = s.mqtt_password_set
                    ? t("mqtt.password_set") : t("mqtt.password_empty");
            }
            renderMqttStatus(s);
            updateMqttContextSnippet(s);
            updateMqttSatelliteSnippet(s);
        }
        // Per-satellite thresholds + media restriction matrix
        loadSatelliteThresholds();
        loadMediaRestrictions();
        const recAudio = $("#rec-audio-form");
        if (recAudio) {
            recAudio.enable_event_audio.checked = s.enable_event_audio !== false;
            recAudio.event_audio_keep.value = s.event_audio_keep ?? 20;
        }
        // STT services and the settings shared by all of them
        loadSttServices();
        const sttGlobals = $("#stt-globals-form");
        if (sttGlobals) {
            sttGlobals.stt_language.value = s.stt_language ?? "";
            sttGlobals.stt_timeout_sec.value = s.stt_timeout_sec ?? 8;
            sttGlobals.stt_patience_sec.value = s.stt_patience_sec ?? 2.5;
            sttGlobals.enable_stt_prep.checked = !!s.enable_stt_prep;
        }
        const sttForm = $("#stt-form");
        if (sttForm) {
            if (sttForm.enable_stt_vocabulary) {
                sttForm.enable_stt_vocabulary.checked = !!s.enable_stt_vocabulary;
                sttForm.stt_vocabulary.value = s.stt_vocabulary || "";
                sttForm.enable_stt_dictionary.checked = !!s.enable_stt_dictionary;
                sttForm.stt_dictionary.value = s.stt_dictionary || "";
            }
            if (sttForm.enable_canonicalizer) {
                sttForm.enable_canonicalizer.checked = !!s.enable_canonicalizer;
                sttForm.canonicalizer_min_score.value =
                    (s.canonicalizer_min_score ?? 0.82).toFixed(2);
                sttForm.canonicalizer_min_margin.value =
                    (s.canonicalizer_min_margin ?? 0.1).toFixed(2);
            }
            loadVocabularyMirror();
            loadCanonicalizerHits();
        }
        const whisperForm = $("#whisper-form");
        if (whisperForm && whisperForm.enable_whisper_detection) {
            whisperForm.enable_whisper_detection.checked =
                !!s.enable_whisper_detection;
            whisperForm.whisper_threshold.value =
                (s.whisper_threshold ?? 0.62).toFixed(2);
        }
        // Populate quality weights form
        const qForm = $("#quality-form");
        if (qForm && s.quality_weights) {
            for (const k of ["speech_ratio", "snr", "liveness", "consistency", "centroid_distance"]) {
                if (qForm[k]) {
                    qForm[k].value = (s.quality_weights[k] ?? 0).toFixed(3);
                }
            }
            const info = $("#quality-weights-info");
            if (info) {
                info.textContent = s.quality_weights_source === "override"
                    ? t("quality.source_override")
                    : t("quality.source_default");
            }
        }
    } catch (err) {
        $("#settings-info").innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

// --- Per-satellite thresholds ---------------------------------------------

async function loadSatelliteThresholds() {
    const list = $("#sat-threshold-list");
    if (!list) return;
    list.innerHTML = t("generic.loading");
    try {
        const data = await api("/api/settings/satellite-thresholds");
        if (!data.entries || data.entries.length === 0) {
            list.innerHTML = `<p class="meta">${escapeHtml(t("sat_threshold.none"))}</p>`;
            return;
        }
        const defaultTh = formatNumber(data.default_threshold, 3);
        list.innerHTML = "";
        for (const e of data.entries) {
            const row = document.createElement("div");
            row.className = "list-item";
            const hasOverride = e.threshold != null;
            const thValue = hasOverride ? e.threshold.toFixed(3) : "";
            const seen = [t("sat_threshold.events", { n: e.seen_events }),
                e.last_seen && t("sat_threshold.last_seen", { when: formatAgo(e.last_seen) })];
            row.innerHTML = `
                <div class="row">
                    <span class="badge satellite" title="${escapeHtml(e.satellite_id)}">${escapeHtml(roomName(e.satellite_id))}</span>
                    <span class="meta">${escapeHtml(seen.filter(Boolean).join(" · "))}</span>
                </div>
                <div class="row">
                    <label>
                        <span>${escapeHtml(t("sat_threshold.override"))}</span>
                        <input type="number" step="0.01" min="0" max="2"
                               data-sat-th="${escapeHtml(e.satellite_id)}"
                               value="${thValue}"
                               placeholder="${defaultTh}">
                    </label>
                    <button class="secondary" data-sat-save="${escapeHtml(e.satellite_id)}">${escapeHtml(t("generic.save"))}</button>
                    ${hasOverride ? `<button class="danger" data-sat-clear="${escapeHtml(e.satellite_id)}">${escapeHtml(t("sat_threshold.clear"))}</button>` : ""}
                </div>
            `;
            list.appendChild(row);
        }
        list.querySelectorAll("button[data-sat-save]").forEach((b) =>
            b.addEventListener("click", async () => {
                const sid = b.dataset.satSave;
                const input = list.querySelector(`input[data-sat-th="${CSS.escape(sid)}"]`);
                const raw = input.value.trim();
                const body = {
                    satellite_id: sid,
                    threshold: raw === "" ? null : parseFloat(raw),
                };
                if (raw !== "" && Number.isNaN(body.threshold)) {
                    setSatFeedback(t("sat_threshold.invalid"), "err");
                    return;
                }
                try {
                    await api("/api/settings/satellite-thresholds", {
                        method: "PATCH",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(body),
                    });
                    setSatFeedback(t("sat_threshold.saved", { sid: roomName(sid) }), "ok");
                    loadSatelliteThresholds();
                } catch (err) {
                    setSatFeedback(err.message, "err");
                }
            })
        );
        list.querySelectorAll("button[data-sat-clear]").forEach((b) =>
            b.addEventListener("click", async () => {
                const sid = b.dataset.satClear;
                try {
                    await api("/api/settings/satellite-thresholds", {
                        method: "PATCH",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ satellite_id: sid, threshold: null }),
                    });
                    setSatFeedback(t("sat_threshold.cleared", { sid: roomName(sid) }), "ok");
                    loadSatelliteThresholds();
                } catch (err) {
                    setSatFeedback(err.message, "err");
                }
            })
        );
    } catch (err) {
        list.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

function setSatFeedback(msg, cls) {
    const el = $("#sat-threshold-feedback");
    if (!el) return;
    el.className = "feedback " + (cls || "");
    el.textContent = msg;
    setTimeout(() => {
        if (el.textContent === msg) {
            el.textContent = "";
            el.className = "feedback";
        }
    }, 4000);
}

const satRefreshBtn = $("#sat-threshold-refresh");
if (satRefreshBtn) {
    satRefreshBtn.addEventListener("click", loadSatelliteThresholds);
}

// --- Media restriction matrix --------------------------------------------

function setMediaRestrictFeedback(msg, cls) {
    const el = $("#media-restrict-feedback");
    if (!el) return;
    el.className = "feedback " + (cls || "");
    el.textContent = msg;
    setTimeout(() => {
        if (el.textContent === msg) {
            el.textContent = "";
            el.className = "feedback";
        }
    }, 4000);
}

function fillSelect(sel, values, placeholder, label = (v) => v) {
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";
    const ph = document.createElement("option");
    ph.value = "";
    ph.textContent = placeholder;
    sel.appendChild(ph);
    for (const v of values) {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = label(v);
        sel.appendChild(o);
    }
    if (values.includes(prev)) sel.value = prev;
}

async function loadMediaRestrictions() {
    const list = $("#media-restrict-list");
    if (!list) return;
    list.innerHTML = t("generic.loading");
    try {
        const data = await api("/api/settings/media-restrictions");
        const boost = formatNumber(data.default_boost ?? 0.05, 2);
        // Populate the add-row selects.
        fillSelect($("#media-restrict-sat"), data.satellites || [], t("media_restrict.choose"), roomName);
        fillSelect(
            $("#media-restrict-source"),
            (data.media || []).map((m) => m.entity_id),
            t("media_restrict.choose"),
        );
        // Currently-playing badge map.
        const playing = {};
        for (const m of data.media || []) playing[m.entity_id] = m.playing;

        if (!data.restrictions || data.restrictions.length === 0) {
            list.innerHTML =
                `<p class="meta">${escapeHtml(t("media_restrict.none", { boost }))}</p>`;
            return;
        }
        list.innerHTML = "";
        for (const r of data.restrictions) {
            const row = document.createElement("div");
            row.className = "list-item";
            const playBadge = playing[r.media_entity]
                ? `<span class="badge">${escapeHtml(t("media_restrict.playing"))}</span>`
                : "";
            row.innerHTML = `
                <div class="row">
                    <span class="badge satellite" title="${escapeHtml(r.satellite_id)}">${escapeHtml(roomName(r.satellite_id))}</span>
                    <span class="meta">←</span>
                    <code>${escapeHtml(r.media_entity)}</code>
                    ${playBadge}
                </div>
                <div class="row">
                    <label>
                        <span>${escapeHtml(t("media_restrict.delta"))}</span>
                        <input type="number" step="0.01" min="0" max="2"
                               data-mr-sat="${escapeHtml(r.satellite_id)}"
                               data-mr-src="${escapeHtml(r.media_entity)}"
                               value="${r.delta.toFixed(3)}">
                    </label>
                    <button class="secondary" data-mr-save>${escapeHtml(t("generic.save"))}</button>
                    <button class="danger" data-mr-clear>${escapeHtml(t("sat_threshold.clear"))}</button>
                </div>
            `;
            const save = row.querySelector("[data-mr-save]");
            const clear = row.querySelector("[data-mr-clear]");
            const input = row.querySelector("input");
            save.addEventListener("click", () =>
                patchMediaRestriction(r.satellite_id, r.media_entity, parseFloat(input.value)));
            clear.addEventListener("click", () =>
                patchMediaRestriction(r.satellite_id, r.media_entity, null));
            list.appendChild(row);
        }
    } catch (err) {
        list.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

async function patchMediaRestriction(sat, src, delta) {
    if (delta !== null && Number.isNaN(delta)) {
        setMediaRestrictFeedback(t("media_restrict.invalid"), "err");
        return;
    }
    try {
        await api("/api/settings/media-restrictions", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ satellite_id: sat, media_entity: src, delta }),
        });
        setMediaRestrictFeedback(t("media_restrict.saved"), "ok");
        loadMediaRestrictions();
    } catch (err) {
        setMediaRestrictFeedback(err.message, "err");
    }
}

const mediaRestrictForm = $("#media-restrict-form");
if (mediaRestrictForm) {
    mediaRestrictForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const sat = $("#media-restrict-sat").value;
        const src = $("#media-restrict-source").value;
        const raw = $("#media-restrict-delta").value.trim();
        if (!sat || !src) {
            setMediaRestrictFeedback(t("media_restrict.pick_both"), "err");
            return;
        }
        patchMediaRestriction(sat, src, raw === "" ? 0 : parseFloat(raw));
    });
}
const mediaRestrictRefresh = $("#media-restrict-refresh");
if (mediaRestrictRefresh) {
    mediaRestrictRefresh.addEventListener("click", loadMediaRestrictions);
}

// --- STT services ------------------------------------------------------------

let sttServicesState = {
    services: [],
    roles: { main: null, fallbacks: [], shadows: [], fallback_on_empty: true, fallback_same_language: true },
};
let sttServiceStats = {};

async function loadSttServices() {
    const list = $("#stt-services-list");
    if (!list) return;
    try {
        sttServicesState = await api("/api/stt-services");
        try {
            sttServiceStats = await api("/api/stt-services/stats?days=7");
        } catch {
            sttServiceStats = {};
        }
        renderSttServices();
    } catch (err) {
        list.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

function svcSummary(svc) {
    const c = svc.config || {};
    if (svc.kind === "wyoming") return c.uri || "";
    if (svc.kind === "openai") {
        return [c.base_url || "https://api.openai.com", c.model].filter(Boolean).join(" · ");
    }
    if (svc.kind === "voxtral") return c.model || "voxtral-mini-latest";
    if (svc.kind === "ha") return c.entity_id || "";
    return "";
}

function svcStatsLine(st) {
    // Measured on your own utterances over the last week — what the
    // choice of main should rest on.
    if (!st || !st.n) {
        return `<div class="meta">${escapeHtml(t("svc.stats_none"))}</div>`;
    }
    const parts = [];
    if (st.p50_ms != null) parts.push(t("svc.stats_typical", { time: formatMs(st.p50_ms, 1) }));
    if (st.p95_ms != null) parts.push(t("svc.stats_slow", { time: formatMs(st.p95_ms, 1) }));
    const errPct = Math.round((100 * st.errors) / st.n);
    parts.push(t("svc.stats_errors", { pct: errPct }));
    parts.push(t("svc.stats_count", { n: formatNumber(st.n) }));
    const slow = st.p95_ms != null && st.p95_ms > 3000;
    return `<div class="meta svc-stats${slow || errPct >= 10 ? " warn" : ""}">${escapeHtml(t("svc.stats_label"))}: ${escapeHtml(parts.join(" · "))}</div>`;
}

function svcFeedback(text, cls) {
    const fb = $("#stt-services-feedback");
    if (!fb) return;
    fb.className = "feedback" + (cls ? " " + cls : "");
    fb.textContent = text || "";
    if (cls === "ok") {
        setTimeout(() => {
            if (fb.textContent === text) {
                fb.textContent = "";
                fb.className = "feedback";
            }
        }, 2500);
    }
}

function renderSttServices() {
    const list = $("#stt-services-list");
    if (!list) return;
    const { services, roles } = sttServicesState;
    const globals = $("#stt-globals-form");
    if (globals) {
        globals.fallback_on_empty.checked = !!roles.fallback_on_empty;
        globals.fallback_same_language.checked = !!roles.fallback_same_language;
    }
    if (!services.length) {
        list.innerHTML = `<p class="meta">${escapeHtml(t("svc.none"))}</p>`;
        return;
    }
    // Main first, then the fallback chain in order, then everything else.
    const rank = (svc) => {
        if (svc.id === roles.main) return -1;
        const i = roles.fallbacks.indexOf(svc.id);
        return i >= 0 ? i : 1000 + svc.id;
    };
    const sorted = [...services].sort((a, b) => rank(a) - rank(b));
    list.innerHTML = sorted.map((svc) => {
        const isMain = svc.id === roles.main;
        const fb = roles.fallbacks.indexOf(svc.id);
        const isShadow = roles.shadows.includes(svc.id);
        const badges = [];
        if (isMain) badges.push(`<span class="badge ok">${escapeHtml(t("svc.role_main"))}</span>`);
        if (fb >= 0) badges.push(`<span class="badge warn">${escapeHtml(t("svc.role_fallback", { n: fb + 1 }))}</span>`);
        if (isShadow) badges.push(`<span class="badge role">${escapeHtml(t("svc.role_shadow"))}</span>`);
        badges.push(`<span class="badge">${escapeHtml(t("svc.kind_short_" + svc.kind))}</span>`);
        badges.push(`<span class="badge" title="${escapeHtml(t("svc.remote_hint"))}">${escapeHtml(t(svc.remote ? "svc.remote" : "svc.local"))}</span>`);
        if (!svc.complete) badges.push(`<span class="badge err">${escapeHtml(t("svc.incomplete"))}</span>`);
        const roleControls = isMain ? "" : `
            <button type="button" class="secondary small" data-svc-action="main">${escapeHtml(t("svc.make_main"))}</button>
            <label class="svc-toggle"><input type="checkbox" data-svc-action="fallback"${fb >= 0 ? " checked" : ""}> ${escapeHtml(t("svc.as_fallback"))}</label>
            ${fb > 0 ? `<button type="button" class="secondary small" data-svc-action="up" title="${escapeHtml(t("svc.earlier"))}">↑</button>` : ""}
            ${fb >= 0 && fb < roles.fallbacks.length - 1 ? `<button type="button" class="secondary small" data-svc-action="down" title="${escapeHtml(t("svc.later"))}">↓</button>` : ""}
            <label class="svc-toggle"><input type="checkbox" data-svc-action="shadow"${isShadow ? " checked" : ""}> ${escapeHtml(t("svc.as_shadow"))}</label>`;
        return `<div class="list-item svc-item" data-svc-id="${svc.id}">
            <div class="row"><h3>${escapeHtml(svc.name)}</h3> ${badges.join(" ")}</div>
            <div class="meta"><code>${escapeHtml(svcSummary(svc))}</code></div>
            ${svcStatsLine(sttServiceStats[svc.name])}
            <div class="row svc-roles">${roleControls}</div>
            <div class="row">
                <button type="button" class="secondary small" data-svc-action="test">${escapeHtml(t("svc.test"))}</button>
                <button type="button" class="secondary small" data-svc-action="edit">${escapeHtml(t("svc.edit"))}</button>
                <button type="button" class="secondary small danger" data-svc-action="delete"${isMain ? ` disabled title="${escapeHtml(t("svc.delete_main"))}"` : ""}>${escapeHtml(t("svc.delete"))}</button>
            </div>
            <div class="meta svc-test-result"></div>
        </div>`;
    }).join("");
}

async function putSttRoles(mutate) {
    const r = sttServicesState.roles;
    const roles = {
        main: r.main,
        fallbacks: [...r.fallbacks],
        shadows: [...r.shadows],
        fallback_on_empty: r.fallback_on_empty,
        fallback_same_language: r.fallback_same_language,
    };
    mutate(roles);
    try {
        sttServicesState = await api("/api/stt-services/roles", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(roles),
        });
        renderSttServices();
        svcFeedback(t("stt.saved"), "ok");
    } catch (err) {
        svcFeedback(err.message, "err");
        renderSttServices();
    }
}

function renderSvcTest(out, res, unsaved) {
    if (!res.ok) {
        out.innerHTML =
            `<span class="feedback err">${escapeHtml(t("svc.test_fail"))}</span> ` +
            escapeHtml(I18N.serverText(res.error));
        return;
    }
    const parts = [
        `<span class="feedback ok">${escapeHtml(t("svc.test_ok"))}</span>` +
        (res.latency_ms != null ? ` · ${formatMs(res.latency_ms)}` : ""),
    ];
    if (res.languages && res.languages.length) {
        const langs = res.languages.slice(0, 12).join(", ") +
            (res.languages.length > 12 ? " …" : "");
        parts.push(escapeHtml(t("svc.test_languages", { langs })));
    }
    if (res.language_ok === false) {
        parts.push(`<span class="feedback warn">${escapeHtml(
            t("svc.lang_missing", { lang: res.configured_language }))}</span>`);
    } else if (res.language_ok === true) {
        parts.push(escapeHtml(t("svc.lang_ok", { lang: res.configured_language })));
    }
    if (res.transcript !== null && res.transcript !== undefined) {
        parts.push(escapeHtml(t("svc.test_request_ok")));
    }
    if (unsaved) {
        parts.push(`<small class="meta">${escapeHtml(t("svc.test_unsaved"))}</small>`);
    }
    out.innerHTML = parts.join("<br>");
}

async function runSvcTest(body, out, unsaved) {
    out.textContent = t("svc.testing");
    try {
        const res = await api("/api/stt-services/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        renderSvcTest(out, res, unsaved);
    } catch (err) {
        out.innerHTML = `<span class="feedback err">${escapeHtml(err.message)}</span>`;
    }
}

const svcList = $("#stt-services-list");
if (svcList) {
    const handle = async (e) => {
        const el = e.target.closest("[data-svc-action]");
        if (!el) return;
        const item = el.closest(".svc-item");
        const id = parseInt(item.dataset.svcId, 10);
        const action = el.dataset.svcAction;
        // Checkboxes act on change, buttons on click — never both.
        if ((el.type === "checkbox") !== (e.type === "change")) return;
        const svc = sttServicesState.services.find((x) => x.id === id);
        if (action === "main") {
            await putSttRoles((r) => {
                r.main = id;
                r.fallbacks = r.fallbacks.filter((x) => x !== id);
                r.shadows = r.shadows.filter((x) => x !== id);
            });
        } else if (action === "fallback") {
            await putSttRoles((r) => {
                r.fallbacks = el.checked
                    ? [...r.fallbacks.filter((x) => x !== id), id]
                    : r.fallbacks.filter((x) => x !== id);
            });
        } else if (action === "shadow") {
            await putSttRoles((r) => {
                r.shadows = el.checked
                    ? [...r.shadows.filter((x) => x !== id), id]
                    : r.shadows.filter((x) => x !== id);
            });
        } else if (action === "up" || action === "down") {
            await putSttRoles((r) => {
                const i = r.fallbacks.indexOf(id);
                const j = action === "up" ? i - 1 : i + 1;
                if (i < 0 || j < 0 || j >= r.fallbacks.length) return;
                [r.fallbacks[i], r.fallbacks[j]] = [r.fallbacks[j], r.fallbacks[i]];
            });
        } else if (action === "test") {
            el.disabled = true;
            await runSvcTest({ id }, item.querySelector(".svc-test-result"), false);
            el.disabled = false;
        } else if (action === "edit") {
            openSvcForm(svc);
        } else if (action === "delete") {
            if (!confirm(t("svc.delete_confirm", { name: svc ? svc.name : id }))) return;
            try {
                sttServicesState = await api(`/api/stt-services/${id}`, { method: "DELETE" });
                renderSttServices();
                svcFeedback(t("svc.deleted"), "ok");
            } catch (err) {
                svcFeedback(err.message, "err");
            }
        }
    };
    svcList.addEventListener("click", handle);
    svcList.addEventListener("change", handle);
}

const SVC_MODEL_PLACEHOLDER = {
    openai: "gpt-4o-transcribe",
    voxtral: "voxtral-mini-latest",
};

function updateSvcFormKind() {
    const form = $("#stt-service-form");
    if (!form) return;
    const kind = form.kind.value;
    form.querySelectorAll("[data-kinds]").forEach((el) => {
        el.hidden = !el.dataset.kinds.split(" ").includes(kind);
    });
    if (SVC_MODEL_PLACEHOLDER[kind]) form.model.placeholder = SVC_MODEL_PLACEHOLDER[kind];
}

function openSvcForm(svc) {
    const form = $("#stt-service-form");
    if (!form) return;
    form.reset();
    const c = (svc && svc.config) || {};
    form.id.value = svc ? svc.id : "";
    form.kind.value = svc ? svc.kind : "wyoming";
    // A service keeps its type: the fields of one kind mean nothing to another.
    form.kind.disabled = !!svc;
    form.name.value = svc ? svc.name : "";
    form.uri.value = c.uri || "";
    form.base_url.value = c.base_url || "";
    form.api_key.value = "";
    form.model.value = c.model || "";
    form.entity_id.value = c.entity_id || "";
    form.timeout_sec.value = c.timeout_sec ?? "";
    form.tail_silence_sec.value = c.tail_silence_sec ?? "";
    const hint = $("#svc-key-hint");
    if (hint) {
        hint.textContent = svc && (svc.secrets_set || []).includes("api_key")
            ? t("stt.key_set") : "";
    }
    $("#svc-form-title").textContent = t(svc ? "svc.edit_title" : "svc.add");
    $("#svc-form-result").innerHTML = "";
    updateSvcFormKind();
    form.hidden = false;
    form.scrollIntoView({ block: "start", behavior: "smooth" });
}

function svcFormPayload(form) {
    const kind = form.kind.value;
    const config = {};
    form.querySelectorAll("[data-kinds] input").forEach((input) => {
        const label = input.closest("[data-kinds]");
        if (label.dataset.kinds.split(" ").includes(kind)) {
            config[input.name] = input.value.trim();
        }
    });
    config.timeout_sec = form.timeout_sec.value === "" ? "" : parseFloat(form.timeout_sec.value);
    return { kind, name: form.name.value.trim(), config };
}

const svcForm = $("#stt-service-form");
if (svcForm) {
    svcForm.kind.addEventListener("change", updateSvcFormKind);
    $("#svc-add-btn").addEventListener("click", () => openSvcForm(null));
    $("#svc-form-cancel").addEventListener("click", () => { svcForm.hidden = true; });
    $("#svc-form-test").addEventListener("click", async (e) => {
        const btn = e.currentTarget;
        const payload = svcFormPayload(svcForm);
        const id = svcForm.id.value ? parseInt(svcForm.id.value, 10) : null;
        btn.disabled = true;
        await runSvcTest({ id, kind: payload.kind, config: payload.config },
                         $("#svc-form-result"), true);
        btn.disabled = false;
    });
    svcForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const payload = svcFormPayload(svcForm);
        const id = svcForm.id.value;
        try {
            sttServicesState = id
                ? await api(`/api/stt-services/${id}`, {
                    method: "PATCH",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ name: payload.name, config: payload.config }),
                })
                : await api("/api/stt-services", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });
            svcForm.hidden = true;
            svcForm.api_key.value = "";
            renderSttServices();
            svcFeedback(t("stt.saved"), "ok");
        } catch (err) {
            $("#svc-form-result").innerHTML =
                `<span class="feedback err">${escapeHtml(err.message)}</span>`;
        }
    });
}

const sttGlobalsForm = $("#stt-globals-form");
if (sttGlobalsForm) {
    sttGlobalsForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const f = sttGlobalsForm;
        const fb = $("#stt-globals-feedback");
        const body = {
            stt_language: f.stt_language.value.trim(),
            enable_stt_prep: f.enable_stt_prep.checked,
        };
        if (f.stt_timeout_sec.value !== "") {
            body.stt_timeout_sec = parseFloat(f.stt_timeout_sec.value);
        }
        if (f.stt_patience_sec.value !== "") {
            body.stt_patience_sec = parseFloat(f.stt_patience_sec.value);
        }
        try {
            await api("/api/settings", {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            const chosen = {
                fallback_on_empty: f.fallback_on_empty.checked,
                fallback_same_language: f.fallback_same_language.checked,
            };
            if (Object.keys(chosen).some((k) => chosen[k] !== sttServicesState.roles[k])) {
                await putSttRoles((r) => Object.assign(r, chosen));
            }
            fb.className = "feedback ok";
            fb.textContent = t("stt.saved");
        } catch (err) {
            fb.className = "feedback err";
            fb.textContent = err.message;
        }
    });
}

// --- Transcript quality -----------------------------------------------------

const sttForm = $("#stt-form");
if (sttForm) {
    sttForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fb = $("#stt-feedback");
        const body = {};
        if (sttForm.enable_canonicalizer) {
            body.enable_canonicalizer = sttForm.enable_canonicalizer.checked;
            if (sttForm.canonicalizer_min_score.value !== "") {
                body.canonicalizer_min_score =
                    parseFloat(sttForm.canonicalizer_min_score.value);
            }
            if (sttForm.canonicalizer_min_margin.value !== "") {
                body.canonicalizer_min_margin =
                    parseFloat(sttForm.canonicalizer_min_margin.value);
            }
        }
        if (sttForm.enable_stt_vocabulary) {
            body.enable_stt_vocabulary = sttForm.enable_stt_vocabulary.checked;
            body.stt_vocabulary = sttForm.stt_vocabulary.value;
            body.enable_stt_dictionary = sttForm.enable_stt_dictionary.checked;
            body.stt_dictionary = sttForm.stt_dictionary.value;
        }
        try {
            await api("/api/settings", {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            if (fb) {
                fb.className = "feedback ok";
                fb.textContent = t("stt.saved");
                setTimeout(() => {
                    if (fb.textContent === t("stt.saved")) {
                        fb.textContent = "";
                        fb.className = "feedback";
                    }
                }, 2500);
            }
            loadSettings();
        } catch (err) {
            if (fb) {
                fb.className = "feedback err";
                fb.textContent = err.message;
            }
        }
    });
}


function parseLanguages(raw) {
    if (!raw) return [];
    return raw
        .split(/[\s,]+/)
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
}

$("#settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const body = {
        verify_threshold: parseFloat(form.verify_threshold.value),
        skip_leading_seconds: parseFloat(form.skip_leading_seconds.value),
        unknown_logging: form.unknown_logging.checked,
        require_speaker_match: form.require_speaker_match.checked,
        passthrough_when_no_speakers: form.passthrough_when_no_speakers.checked,
        advertised_languages: parseLanguages(form.advertised_languages.value),
    };
    // New fields (backwards-compatible)
    if (form.margin_gate && form.margin_gate.value !== "") {
        body.margin_gate = parseFloat(form.margin_gate.value);
    }
    if (form.min_liveness_score) {
        body.min_liveness_score = parseFloat(form.min_liveness_score.value);
    }
    if (form.auto_enroll) {
        body.auto_enroll = form.auto_enroll.checked;
    }
    if (form.liveness_media_boost && form.liveness_media_boost.value !== "") {
        body.liveness_media_boost = parseFloat(form.liveness_media_boost.value);
    }
    if (form.cancel_words) {
        body.cancel_words = form.cancel_words.value.trim();
    }
    if (form.silence_abort_sec && form.silence_abort_sec.value !== "") {
        body.silence_abort_sec = parseFloat(form.silence_abort_sec.value);
    }
    if (form.trimming) {
        body.trimming = form.trimming.value;
    }
    if (form.enable_extraction) {
        body.enable_extraction = form.enable_extraction.checked;
    }
    if (form.enable_lead_match) {
        body.enable_lead_match = form.enable_lead_match.checked;
    }
    if (form.enable_satellite_profiles) {
        body.enable_satellite_profiles = form.enable_satellite_profiles.checked;
    }
    if (form.enable_early_reject) {
        body.enable_early_reject = form.enable_early_reject.checked;
    }
    if (form.early_reject_margin && form.early_reject_margin.value !== "") {
        body.early_reject_margin = parseFloat(form.early_reject_margin.value);
    }
    if (form.extraction_threshold && form.extraction_threshold.value !== "") {
        body.extraction_threshold = parseFloat(form.extraction_threshold.value);
    }
    if (form.extraction_min_region_sec && form.extraction_min_region_sec.value !== "") {
        body.extraction_min_region_sec = parseFloat(form.extraction_min_region_sec.value);
    }
    try {
        const s = await api("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        renderLangHint(s);
        setStatus(t("settings.saved"), "ok");
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
});

// --- Threshold recommendation ----------------------------------------------

const thresholdSuggestBtn = $("#threshold-suggest-btn");
if (thresholdSuggestBtn) {
    thresholdSuggestBtn.addEventListener("click", async () => {
        const out = $("#threshold-suggest-result");
        thresholdSuggestBtn.disabled = true;
        out.textContent = t("thsuggest.computing");
        try {
            const r = await api("/api/settings/threshold-recommendation");
            if (r.status === "insufficient_data") {
                out.textContent = t("thsuggest.insufficient", {
                    g: r.genuine_count, i: r.impostor_count,
                });
                return;
            }
            const overlapNote = r.status === "overlap"
                ? ` ${t("thsuggest.overlap")}` : "";
            out.innerHTML = `${escapeHtml(t("thsuggest.result", {
                rec: formatNumber(r.recommended, 3),
                g95: formatNumber(r.genuine_p95, 3),
                i05: formatNumber(r.impostor_p05, 3),
                g: r.genuine_count,
                i: r.impostor_count,
            }))}${escapeHtml(overlapNote)}
                <button type="button" class="secondary small" id="threshold-apply-btn">${escapeHtml(t("thsuggest.apply"))}</button>`;
            $("#threshold-apply-btn").addEventListener("click", async () => {
                try {
                    await api("/api/settings", {
                        method: "PATCH",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ verify_threshold: r.recommended }),
                    });
                    $("#settings-form").verify_threshold.value = r.recommended.toFixed(3);
                    const done = t("thsuggest.applied", { rec: formatNumber(r.recommended, 3) });
                    out.textContent = done;
                    setStatus(done, "ok");
                } catch (err) {
                    setStatus(t("generic.error", { err: err.message }), "err");
                }
            });
        } catch (err) {
            out.textContent = err.message;
        } finally {
            thresholdSuggestBtn.disabled = false;
        }
    });
}

$("#refresh-langs-btn").addEventListener("click", async () => {
    const btn = $("#refresh-langs-btn");
    btn.disabled = true;
    btn.textContent = t("refresh.refreshing");
    try {
        const s = await api("/api/settings/refresh-languages", {
            method: "POST",
        });
        renderLangHint(s);
        setStatus(
            t("refresh.languages", {
                langs: (s.advertised_languages || []).join(", ") || t("hint.lang_empty"),
            }),
            "ok"
        );
    } catch (err) {
        setStatus(t("refresh.failed", { err: err.message }), "err");
    } finally {
        btn.disabled = false;
        btn.textContent = t("settings.refresh_langs");
    }
});

$("#restart-btn").addEventListener("click", async () => {
    if (!confirm(t("service.confirm"))) {
        return;
    }
    const feedback = $("#restart-feedback");
    feedback.textContent = t("service.sending");
    try {
        await api("/api/settings/restart", { method: "POST" });
        feedback.textContent = t("service.scheduled");
        setStatus(t("service.restarting"), "warn");
        setTimeout(() => window.location.reload(), 5000);
    } catch (err) {
        feedback.textContent = t("service.triggered");
        setStatus(t("service.restarting"), "warn");
        setTimeout(() => window.location.reload(), 5000);
    }
});

// --- Confidence calibration ----------------------------------------------

function renderCalibrationStatus(s) {
    const el = $("#calibration-status");
    if (!el) return;
    if (!s.enable_calibration) {
        el.textContent = t("calibration.status_disabled");
        el.className = "meta";
        return;
    }
    if (s.calibration_fitted) {
        el.textContent = t("calibration.status_fitted", {
            genuine: s.calibration_n_genuine,
            impostor: s.calibration_n_impostor,
        });
        el.className = "feedback ok";
    } else {
        el.textContent = t("calibration.status_unfitted");
        el.className = "meta";
    }
}

function renderAdaptiveThresholds(map) {
    const el = $("#adaptive-thresholds-list");
    if (!el) return;
    const names = Object.keys(map);
    if (names.length === 0) {
        el.textContent = t("calibration.adaptive_none");
        return;
    }
    el.innerHTML = names
        .sort()
        .map((n) =>
            `<span class="badge">${escapeHtml(n)}: ${formatNumber(map[n], 3)}</span>`)
        .join(" ");
}

$("#calibration-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const body = { enable_calibration: form.enable_calibration.checked };
    if (form.enable_adaptive_thresholds) {
        body.enable_adaptive_thresholds = form.enable_adaptive_thresholds.checked;
    }
    try {
        const s = await api("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        renderCalibrationStatus(s);
        renderAdaptiveThresholds(s.adaptive_thresholds || {});
        setStatus(t("calibration.saved"), "ok");
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
});

function updateSpeakerContextMode() {
    const sel = $("#speaker-context-mode");
    if (!sel) return;
    const mode = sel.value;
    const fields = $("#transcript-tpl-fields");
    if (fields) fields.hidden = mode !== "transcript";
    const help = $("#speaker-context-mode-help");
    if (help) help.textContent = t("transcript_tpl.help_" + mode);
}

// Ambiguity-marker delivery. "auto" resolves server-side against the
// configured sinks, so show what it currently resolves to.
function updateHintModeHelp(settings) {
    const sel = $("#transcript-hint-mode");
    const help = $("#hint-mode-help");
    if (!sel || !help) return;
    let text = t("hint_mode.hint");
    const effective = settings && settings.effective_transcript_hint_mode;
    if (sel.value === "auto" && effective) {
        text += " " + t("hint_mode.auto_now", { mode: t("hint_mode.now_" + effective) });
    }
    help.textContent = text;
}

const speakerModeSel = $("#speaker-context-mode");
if (speakerModeSel) {
    speakerModeSel.addEventListener("change", updateSpeakerContextMode);
}

const hintModeSel = $("#transcript-hint-mode");
if (hintModeSel) {
    hintModeSel.addEventListener("change", () => updateHintModeHelp(null));
}

$("#transcript-tpl-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const fb = $("#transcript-tpl-feedback");
    try {
        await api("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                speaker_context_mode: form.speaker_context_mode.value,
                transcript_hint_mode: form.transcript_hint_mode
                    ? form.transcript_hint_mode.value
                    : undefined,
                transcript_template_known: form.transcript_template_known.value,
                transcript_template_unknown: form.transcript_template_unknown.value,
            }),
        });
        fb.className = "feedback ok";
        fb.textContent = t("transcript_tpl.saved");
        setStatus(t("transcript_tpl.saved"), "ok");
    } catch (err) {
        fb.className = "feedback err";
        fb.textContent = err.message;
    }
});

$("#recalibrate-btn").addEventListener("click", async () => {
    const btn = $("#recalibrate-btn");
    const feedback = $("#calibration-feedback");
    btn.disabled = true;
    btn.textContent = t("calibration.recalibrating");
    feedback.innerHTML = "";
    try {
        const res = await api("/api/settings/recalibrate", { method: "POST" });
        if (res.fitted) {
            feedback.innerHTML = `<span class="feedback ok">${escapeHtml(
                t("calibration.fit_ok", { genuine: res.n_genuine, impostor: res.n_impostor })
            )}</span>`;
        } else {
            feedback.innerHTML = `<span class="feedback err">${escapeHtml(t("calibration.fit_insufficient"))}</span>`;
        }
        await loadSettings();
    } catch (err) {
        feedback.innerHTML = `<span class="feedback err">${escapeHtml(t("generic.error", { err: err.message }))}</span>`;
    } finally {
        btn.disabled = false;
        btn.textContent = t("calibration.recalibrate");
    }
});

// --- MQTT settings --------------------------------------------------------

function renderMqttStatus(s) {
    const el = $("#mqtt-status");
    if (!el) return;
    if (!s.mqtt_enabled) {
        el.textContent = t("mqtt.status_disabled");
        el.className = "meta";
        return;
    }
    if (s.mqtt_connected) {
        el.textContent = t("mqtt.status_connected");
        el.className = "feedback ok";
    } else {
        el.textContent = t("mqtt.status_disconnected");
        el.className = "feedback err";
    }
}

function updateMqttContextSnippet(s) {
    const el = $("#mqtt-context-code");
    if (!el) return;
    const prefix = (s.mqtt_topic_prefix || "murdock").trim() || "murdock";
    // A ready-to-paste HA automation that pushes TV state on a retained
    // context topic. <room> should match the satellite name Murdock sees.
    // One automation for every TV / radio / speaker at once. Each player
    // publishes its own playing-state + area; Murdock tightens the
    // threshold when any player in the active satellite's room is playing.
    const snippet = [
        "alias: Murdock — publish media players",
        "trigger:",
        "  - platform: state",
        "    entity_id:",
        "      - media_player.living_room_tv",
        "      - media_player.kitchen_radio",
        "      # ↑ list every TV / radio / speaker you want to gate on",
        "action:",
        "  - service: mqtt.publish",
        "    data:",
        `      topic: "${prefix}/context/media/{{ trigger.entity_id }}"`,
        "      retain: true",
        "      payload: >-",
        "        {{ {'playing': is_state(trigger.entity_id,'playing'),",
        "            'area': area_name(trigger.entity_id)} | to_json }}",
        "mode: queued",
        "max: 20",
    ].join("\n");
    el.textContent = snippet;
}

function updateMqttSatelliteSnippet(s) {
    const el = $("#mqtt-satellite-code");
    if (!el) return;
    const prefix = (s.mqtt_topic_prefix || "murdock").trim() || "murdock";
    // Publishes the active satellite's room when it starts listening, so
    // Murdock can attribute a recognition to a satellite even though HA's
    // pipeline never passes the device to the STT stage.
    const snippet = [
        "alias: Murdock — publish active satellite",
        "trigger:",
        "  - platform: state",
        "    entity_id:",
        "      - assist_satellite.living_room",
        "      - assist_satellite.kitchen",
        "    to: listening",
        "action:",
        "  - service: mqtt.publish",
        "    data:",
        `      topic: ${prefix}/active_satellite`,
        "      payload: >-",
        "        {{ {'id': trigger.entity_id,",
        "            'area': area_name(trigger.entity_id)} | to_json }}",
        "mode: queued",
        "max: 10",
    ].join("\n");
    el.textContent = snippet;
}

$("#mqtt-settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const body = {
        mqtt_enabled: form.mqtt_enabled.checked,
        mqtt_host: form.mqtt_host.value.trim(),
        mqtt_port: parseInt(form.mqtt_port.value, 10) || 1883,
        mqtt_username: form.mqtt_username.value.trim(),
        mqtt_topic_prefix: form.mqtt_topic_prefix.value.trim() || "murdock",
        mqtt_discovery_prefix: form.mqtt_discovery_prefix.value.trim() || "homeassistant",
    };
    // Only send password if the user actually typed something.
    const pwVal = form.mqtt_password.value;
    if (pwVal) {
        body.mqtt_password = pwVal;
    }
    try {
        const s = await api("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        form.mqtt_password.value = "";
        const pwHint = $("#mqtt-password-hint");
        if (pwHint) {
            pwHint.textContent = s.mqtt_password_set
                ? t("mqtt.password_set") : t("mqtt.password_empty");
        }
        renderMqttStatus(s);
        updateMqttContextSnippet(s);
        updateMqttSatelliteSnippet(s);
        setStatus(t("mqtt.saved"), "ok");
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
});

$("#mqtt-test-btn").addEventListener("click", async () => {
    const btn = $("#mqtt-test-btn");
    const feedback = $("#mqtt-feedback");
    btn.disabled = true;
    btn.textContent = t("mqtt.testing");
    feedback.innerHTML = "";
    try {
        const res = await api("/api/settings/test-mqtt", { method: "POST" });
        if (res.ok) {
            feedback.innerHTML = `<span class="feedback ok">${escapeHtml(t("mqtt.test_ok"))}</span>`;
            setStatus(t("mqtt.test_ok"), "ok");
        } else {
            const failed = t("mqtt.test_fail", { err: I18N.serverText(res.error) });
            feedback.innerHTML = `<span class="feedback err">${escapeHtml(failed)}</span>`;
            setStatus(failed, "err");
        }
    } catch (err) {
        feedback.innerHTML = `<span class="feedback err">${escapeHtml(t("mqtt.test_fail", { err: err.message }))}</span>`;
    } finally {
        btn.disabled = false;
        btn.textContent = t("mqtt.test");
    }
});

// Live-update the context snippet as the user edits the topic prefix.
const _mqttPrefixInput = document.querySelector("#mqtt-settings-form input[name='mqtt_topic_prefix']");
if (_mqttPrefixInput) {
    _mqttPrefixInput.addEventListener("input", () => {
        const v = { mqtt_topic_prefix: _mqttPrefixInput.value };
        updateMqttContextSnippet(v);
        updateMqttSatelliteSnippet(v);
    });
}

// --- HA settings ----------------------------------------------------------

$("#ha-settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const body = {
        ha_url: form.ha_url.value.trim(),
        ha_input_text_entity: form.ha_input_text_entity.value.trim(),
        ha_tv_entity: form.ha_tv_entity.value.trim(),
        ha_confidence_entity: form.ha_confidence_entity.value.trim(),
        ha_distance_entity: form.ha_distance_entity.value.trim(),
        ha_nearest_entity: form.ha_nearest_entity.value.trim(),
        ha_role_entity: form.ha_role_entity.value.trim(),
    };
    // Only send token if the user actually typed something.
    const tokenVal = form.ha_token.value;
    if (tokenVal) {
        body.ha_token = tokenVal;
    }
    try {
        const s = await api("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        form.ha_token.value = "";
        const hint = $("#ha-token-hint");
        if (hint) {
            hint.textContent = s.ha_token_set ? t("ha.token_set") : t("ha.token_empty");
        }
        updateHaTemplatePreview();
        setStatus(t("ha.saved"), "ok");
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
});

$("#ha-test-btn").addEventListener("click", async () => {
    const btn = $("#ha-test-btn");
    const feedback = $("#ha-feedback");
    btn.disabled = true;
    btn.textContent = t("ha.testing");
    feedback.innerHTML = "";
    try {
        const res = await api("/api/settings/test-ha", { method: "POST" });
        if (res.ok) {
            feedback.innerHTML = `<span class="feedback ok">${escapeHtml(t("ha.test_ok"))}</span>`;
            setStatus(t("ha.test_ok"), "ok");
        } else {
            const failed = t("ha.test_fail", { err: I18N.serverText(res.error) });
            feedback.innerHTML = `<span class="feedback err">${escapeHtml(failed)}</span>`;
            setStatus(failed, "err");
        }
    } catch (err) {
        feedback.innerHTML = `<span class="feedback err">${escapeHtml(t("ha.test_fail", { err: err.message }))}</span>`;
    } finally {
        btn.disabled = false;
        btn.textContent = t("ha.test");
    }
});

// --- HA template preview ---------------------------------------------------

// A Home Assistant template over the helpers entered above. The names in
// {{ }} belong to the template; only its sentences are translated.
function buildHaTemplate() {
    const form = $("#ha-settings-form");
    if (!form) return "";
    const entity = (field) => form[field].value.trim();
    const filled = (name) => `${name} and ${name} not in ['unknown', 'unavailable', '']`;
    // Reads one helper and says its sentence if it holds something.
    const part = (id, name, read, when, key, shown = name) => (id ? [
        `{% set ${name} = states('${id}')${read} %}`,
        `{% if ${when} %}`,
        t(key, { value: `{{ ${shown} }}` }),
        "{% endif %}",
    ] : []);
    const speaker = part(entity("ha_input_text_entity") || "input_text.current_speaker",
        "speaker", "", filled("speaker"), "ha.tpl_speaker");
    return [
        `{# Murdock – ${t("ha.tpl_where")} #}`,
        "",
        ...speaker.slice(0, -1),
        ...part(entity("ha_role_entity"), "role", "", filled("role"), "ha.tpl_role"),
        ...part(entity("ha_confidence_entity"), "conf", " | float(0)", "conf > 0",
            "ha.tpl_confidence", "(conf * 100) | round(1)"),
        "{% else %}",
        t("ha.tpl_unknown"),
        ...part(entity("ha_nearest_entity"), "nearest", "", filled("nearest"), "ha.tpl_nearest"),
        ...part(entity("ha_distance_entity"), "dist", " | float(-1)", "dist >= 0",
            "ha.tpl_distance", "dist | round(3)"),
        ...speaker.slice(-1),
    ].join("\n");
}

function updateHaTemplatePreview() {
    const code = $("#ha-template-code");
    if (!code) return;
    code.textContent = buildHaTemplate();
}

// Update preview when any HA entity field changes.
document.querySelectorAll("#ha-settings-form input[name^='ha_']").forEach((el) => {
    el.addEventListener("input", updateHaTemplatePreview);
});

async function copyText(text, feedback) {
    try {
        await navigator.clipboard.writeText(text);
    } catch {
        // The clipboard API is unavailable outside HTTPS.
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
    }
    feedback.textContent = t("generic.copied");
    feedback.className = "feedback ok";
    setTimeout(() => { feedback.textContent = ""; feedback.className = ""; }, 2000);
}

$("#ha-copy-template").addEventListener("click", () => {
    copyText(buildHaTemplate(), $("#ha-copy-feedback"));
});

// --- Sign-in & API access --------------------------------------------------

function showLogin() {
    if (document.body.classList.contains("auth-required")) return;
    document.body.classList.add("auth-required");
    $("#login-card").hidden = false;
    $("#login-token").focus();
}

$("#login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fb = $("#login-feedback");
    fb.innerHTML = "";
    try {
        await api("/api/auth/login", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ token: $("#login-token").value.trim() }),
        });
        window.location.reload();
    } catch {
        fb.innerHTML = `<span class="feedback err">${escapeHtml(t("auth.login_failed"))}</span>`;
    }
});

async function loadApiAccess() {
    try {
        const [tok, status] = await Promise.all([
            api("/api/auth/token"),
            api("/api/auth/status"),
        ]);
        $("#api-token-value").value = tok.token;
        $("#api-token-pinned").hidden = !tok.pinned;
        $("#api-token-rotate").hidden = !!tok.pinned;
        $("#api-logout").hidden = status.via !== "session";
    } catch (err) {
        $("#api-token-feedback").innerHTML =
            `<span class="feedback err">${escapeHtml(t("generic.error", { err: err.message }))}</span>`;
    }
}

$("#api-token-reveal").addEventListener("click", () => {
    const input = $("#api-token-value");
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    $("#api-token-reveal").textContent = t(show ? "auth.hide" : "auth.reveal");
});

$("#api-token-copy").addEventListener("click", () => {
    copyText($("#api-token-value").value, $("#api-token-feedback"));
});

$("#api-token-rotate").addEventListener("click", async () => {
    if (!confirm(t("auth.confirm_rotate"))) return;
    const fb = $("#api-token-feedback");
    try {
        const tok = await api("/api/auth/token/rotate", { method: "POST" });
        $("#api-token-value").value = tok.token;
        fb.innerHTML = `<span class="feedback ok">${escapeHtml(t("auth.rotated"))}</span>`;
    } catch (err) {
        fb.innerHTML = `<span class="feedback err">${escapeHtml(t("generic.error", { err: err.message }))}</span>`;
    }
});

$("#api-logout").addEventListener("click", async () => {
    await api("/api/auth/logout", { method: "POST" }).catch(() => {});
    window.location.reload();
});

// --- Backup & Restore -----------------------------------------------------

$("#backup-export-btn").addEventListener("click", () => {
    window.location.href = apiUrl("/api/backup");
});

$("#backup-pick-btn").addEventListener("click", () => {
    $("#backup-file").click();
});

$("#backup-file").addEventListener("change", () => {
    const file = $("#backup-file").files[0];
    const panel = $("#backup-restore-panel");
    if (file) {
        $("#backup-file-name").textContent = `${file.name} (${formatNumber(file.size / 1048576, 1)}\u00a0MB)`;
        panel.hidden = false;
    } else {
        panel.hidden = true;
    }
});

$("#backup-restore-btn").addEventListener("click", async () => {
    const file = $("#backup-file").files[0];
    if (!file) return;
    const mode = $("#backup-mode").value;
    if (mode === "replace" && !confirm(t("backup.confirm_replace"))) return;

    const btn = $("#backup-restore-btn");
    const feedback = $("#backup-feedback");
    btn.disabled = true;
    btn.textContent = t("backup.restoring");
    feedback.innerHTML = "";

    const form = new FormData();
    form.append("file", file);

    try {
        const res = await api(`/api/backup/restore?mode=${mode}`, {
            method: "POST",
            body: form,
        });
        const parts = [
            t("backup.result_created", { n: res.speakers_created }),
            t("backup.result_skipped", { n: res.speakers_skipped }),
            t("backup.result_samples", { n: res.samples_imported }),
        ];
        if (res.errors && res.errors.length) {
            parts.push(t("backup.result_errors", { n: res.errors.length }));
        }
        feedback.innerHTML = `<span class="feedback ok">${escapeHtml(parts.join(" · "))}</span>`;
        setStatus(t("backup.restored"), "ok");
        // Reset file input
        $("#backup-file").value = "";
        $("#backup-restore-panel").hidden = true;
        // Refresh speaker list if visible
        loadSpeakers();
    } catch (err) {
        feedback.innerHTML = `<span class="feedback err">${escapeHtml(t("generic.error", { err: err.message }))}</span>`;
    } finally {
        btn.disabled = false;
        btn.textContent = t("backup.restore");
    }
});

// --- History ----------------------------------------------------------------
//
// One line per command: what was said, by whom, where and when. What is
// behind it (recordings, other services, a correction, the figures) is only
// drawn when somebody opens it.

// What became of a command, as the filter offers it.
const REC_GROUPS = {
    match: ["match"],
    unsure: ["uncertain-forwarded"],
    unknown: ["unknown-forwarded"],
    blocked: ["blocked-no-match", "blocked-uncertain", "blocked-tv-noise",
        "blocked-early-reject", "blocked-no-speakers", "blocked-embed-failed"],
    other: ["passthrough-short", "passthrough-no-speakers", "cancelled",
        "no-speech", "false-wake", "training", "empty"],
};
const REC_PAGE = 100;
const REC_MAX = 1000;

let recEvents = new Map();
let recLimit = REC_PAGE;
let recAsked = 0;

function recGroup(e) {
    return Object.keys(REC_GROUPS).find((g) => REC_GROUPS[g].includes(e.outcome)) || "other";
}

function recLabel(e) {
    return (I18N.outcomeLabels()[e.outcome] || { label: e.outcome }).label;
}

function recAvatar(e, cls = "") {
    const group = recGroup(e);
    if (group === "match" && e.matched_speaker) return personAvatar(e.matched_speaker, cls);
    if (group === "blocked") return `<span class="avatar blocked ${cls}" aria-hidden="true">${icon("block")}</span>`;
    if (group === "unknown" || group === "unsure") return `<span class="avatar unknown ${cls}" aria-hidden="true">?</span>`;
    const quiet = { cancelled: icon("close"), "no-speech": icon("wave"), "false-wake": icon("wave"), training: icon("wave"), empty: icon("wave") };
    return `<span class="avatar quiet ${cls}" aria-hidden="true">${quiet[e.outcome] || "?"}</span>`;
}

// Who and where. Without a transcript the title already says what happened.
function recSubline(e) {
    const group = recGroup(e);
    const colour = { unknown: "warn", unsure: "warn", blocked: "err" }[group];
    let who = "";
    if (group === "match") who = escapeHtml(e.matched_speaker || t("outcome.match"));
    else if (e.transcript) {
        who = colour
            ? `<span class="${colour}">${escapeHtml(t("rec.group_" + group))}</span>`
            : escapeHtml(recLabel(e));
    }
    return [who, escapeHtml(roomName(e.satellite_id)),
        e.whisper ? escapeHtml(t("rec.whisper")) : ""].filter(Boolean).join(" · ");
}

function renderRecognitionRow(e) {
    return `<details class="rec" data-rec="${e.id}">
        <summary><span class="entry">
            ${recAvatar(e)}
            <span class="entry-title${e.transcript ? "" : " muted"}">${escapeHtml(e.transcript || recLabel(e))}</span>
            <span class="entry-sub">${recSubline(e)}</span>
            <span class="entry-time">${formatClock(e.created_at)}</span>
        </span></summary>
        <div class="rec-body"></div>
    </details>`;
}

// One sentence on why it went this way. The figures below are the evidence.
function recReason(e) {
    const known = e.distance != null && e.threshold != null;
    const reason = e.outcome === "match"
        // Over the threshold and still a match: the lead decided. Less than a
        // sixth of the allowed distance left: it could have failed.
        ? t(known && e.distance > e.threshold ? "rec.why_match_lead"
            : known && e.threshold - e.distance < e.threshold / 6 ? "rec.why_match_close" : "rec.why_match",
            { name: e.matched_speaker || "?" })
        : t("rec.why_" + e.outcome);
    const nearest = e.outcome !== "match" && e.matched_speaker
        ? t("rec.why_nearest", { name: e.matched_speaker }) : "";
    const answer = e.transcript_timing && e.transcript_timing.answer_ms != null
        ? t("rec.why_answer", { time: formatMs(e.transcript_timing.answer_ms, 1) }) : "";
    return [reason.startsWith("rec.why_") ? recLabel(e) : reason, nearest, answer].filter(Boolean).join(" ");
}

// Audio that arrived slower than it was spoken, and whether that was us.
function recLateAudio(tt) {
    if (tt.delivery_pct == null || tt.delivery_pct >= 80) return "";
    const ours = (tt.loop_lag_ms || 0) >= 250 || (tt.handler_max_ms || 0) >= 250;
    return `<p><span class="badge warn">${escapeHtml(t("rec.delivery_chip", { pct: Math.round(tt.delivery_pct) }))}</span>
        <span class="meta">${escapeHtml(t(ours ? "rec.delivery_ours" : "rec.delivery_theirs"))}</span></p>`;
}

function recPlayers(e) {
    if (!(e.audio || []).length) return `<p class="meta">${escapeHtml(t("rec.no_audio"))}</p>`;
    return e.audio.map((kind) => {
        const src = apiUrl(`/api/recognition/${e.id}/audio/${kind}`);
        const save = escapeHtml(t("rec.audio_download"));
        return `<div class="rec-audio">
            <span class="meta">${escapeHtml(t("rec.audio_" + kind))}</span>
            <audio controls preload="metadata" src="${src}"></audio>
            <a download href="${src}" title="${save}" aria-label="${save}">${icon("download")}</a>
        </div>`;
    }).join("");
}

// The shadow services' reading of the same recording, filled in after the
// answer went out. One that differs is marked: that is what they are for.
function recComparison(e, tt) {
    const discarded = tt.discarded || [];
    if (!(e.shadows || []).length && !discarded.length) return "";
    const line = (facts, text, differs) => `<div${differs ? ' class="differs"' : ""}>
        <div class="meta">${escapeHtml(facts.filter(Boolean).join(" · "))}</div>
        <div>${escapeHtml(text)}</div></div>`;
    const plain = (text) => (text || "").trim().toLowerCase();
    const rows = (e.shadows || []).map((sh) => {
        if (sh.error) return line([sh.engine, t("rec.shadow_failed")], sh.error, true);
        const slower = sh.ms != null && e.transcript_ms != null ? sh.ms - e.transcript_ms : null;
        const same = plain(sh.transcript) === plain(e.transcript);
        return line([
            sh.engine, formatMs(sh.ms),
            slower !== null && t(slower >= 0 ? "rec.slower_by" : "rec.faster_by", { ms: formatMs(Math.abs(slower)) }),
            !same && t("rec.shadow_differs"),
        ], t("rec.quote", { text: sh.transcript || "" }), !same);
    });
    return `<div class="compare"><h3>${escapeHtml(t("rec.compare"))}</h3>
        ${e.transcript || !discarded.length ? line([tt.rescued_by || tt.main_engine, formatMs(e.transcript_ms), t("rec.answered")],
            t("rec.quote", { text: e.transcript || "" }), false) : ""}
        ${discarded.map((d) => line([d.engine, t("rec.discarded_" + d.reason)], t("rec.quote", { text: d.text }), true)).join("")}
        ${rows.join("")}</div>`;
}

// A stranger's command can become a voice sample, straight from the log.
function recAssign(e) {
    if (!e.unknown_sample_id) return "";
    const people = CACHED_SPEAKERS.map((s) => s.name);
    const options = people.map((name) =>
        `<option${name === e.matched_speaker ? " selected" : ""}>${escapeHtml(name)}</option>`).join("");
    return `<form class="assign" data-sample="${e.unknown_sample_id}">
        <label><span>${escapeHtml(t("rec.assign_who"))}</span>
            <select name="person">${options}<option value="">${escapeHtml(t("rec.assign_new"))}</option></select></label>
        <label${people.length ? " hidden" : ""}><span>${escapeHtml(t("speakers.name"))}</span>
            <input type="text" name="new_name" maxlength="60" autocomplete="off"></label>
        <button type="submit" class="secondary">${escapeHtml(t("rec.add_to_speaker"))}</button>
        <small class="meta">${escapeHtml(t("rec.assign_hint"))}</small>
    </form>`;
}

function recFacts(e, tt) {
    const has = (value) => value !== null && value !== undefined;
    const facts = [
        ["time", formatDateTime(e.created_at)],
        ["length", `${formatNumber(e.duration_sec, 1)}\u00a0s`],
        ["device", e.satellite_id],
        ["result", recLabel(e)],
        ["distance", has(e.distance) && t("rec.fact_distance_value", {
            d: formatNumber(e.distance, 3), th: has(e.threshold) ? formatNumber(e.threshold, 3) : "–" })],
        ["verify", formatMs(e.verify_ms)],
        ["whisper", has(e.whisper_score) && formatNumber(e.whisper_score, 2)],
        ["service", tt.rescued_by || tt.main_engine],
        ["main_failed", (tt.failed || tt.main_error)
            && [tt.main_engine, t("rec.failed_" + (tt.failed || "error"))].filter(Boolean).join(": ")],
        ["transcribe", formatMs(e.transcript_ms)],
        // Time to the first byte holds the upload, the queue and the decoding.
        // The rest is a few hundred bytes: if it takes long, it is the network.
        ["request", [
            has(tt.ttfb_ms) && t("rec.fact_first_byte", { time: formatMs(tt.ttfb_ms) }),
            has(tt.body_ms) && t("rec.fact_body", { time: formatMs(tt.body_ms) }),
            tt.sent_bytes && t("rec.fact_sent", { kb: Math.round(tt.sent_bytes / 1024) }),
        ].filter(Boolean).join(", ")],
        ["silence", tt.trimmed_ms > 0 && formatMs(tt.trimmed_ms)],
        ["trim", (tt.trim_other_ms > 0 || tt.trim_pause_ms > 0) && t(
            tt.trim_applied ? "rec.trim_applied" : "rec.trim_observed",
            { other: formatMs(tt.trim_other_ms || 0), pause: formatMs(tt.trim_pause_ms || 0) })],
        ["gate", formatMs(tt.gate_ms)],
        ["answer", formatMs(tt.answer_ms)],
        ["delivery", has(tt.delivery_pct) && [
            t("rec.delivery", { pct: Math.round(tt.delivery_pct) }),
            has(tt.max_gap_ms) && t("rec.delivery_gap", { ms: formatMs(tt.max_gap_ms) }),
            has(tt.loop_lag_ms) && t("rec.delivery_lag", { ms: formatMs(tt.loop_lag_ms) }),
        ].filter(Boolean).join(", ")],
    ].filter(([, value]) => value);
    return `<details class="rec-details"><summary>${escapeHtml(t("rec.details"))}</summary>
        <dl class="facts">${facts.map(([key, value]) =>
            `<dt>${escapeHtml(t("rec.fact_" + key))}</dt><dd>${escapeHtml(value)}</dd>`).join("")}</dl></details>`;
}

function renderRecognitionDetail(e) {
    const tt = e.transcript_timing || {};
    return `<p>${escapeHtml(recReason(e))}</p>
        ${recLateAudio(tt)}${recPlayers(e)}${recComparison(e, tt)}${recAssign(e)}${recFacts(e, tt)}`;
}

// #history, #history/<group>, #history/<group>/<person> or #history/<entry>.
function loadHistory(part = "", person = "") {
    const option = (value, label) => `<option value="${escapeHtml(value)}">${escapeHtml(label)}</option>`;
    const outcome = $("#rec-filter-outcome");
    outcome.innerHTML = option("", t("rec.all"))
        + Object.keys(REC_GROUPS).map((g) => option(g, t("rec.group_" + g))).join("");
    outcome.value = REC_GROUPS[part] ? part : "";
    const who = $("#rec-filter-person");
    const names = CACHED_SPEAKERS.map((s) => s.name);
    if (person && !names.includes(person)) names.push(person);
    who.innerHTML = option("", t("rec.everyone")) + names.map((n) => option(n, n)).join("");
    who.value = person;
    recLimit = REC_PAGE;
    loadRecognition(/^\d+$/.test(part) ? part : null);
}

async function loadRecognition(openId = null) {
    const list = $("#rec-list");
    if (!list.children.length) list.innerHTML = `<p class="empty">${escapeHtml(t("generic.loading"))}</p>`;
    const person = $("#rec-filter-person").value;
    // An unknown voice carries the name it came closest to. Asked for one
    // person's commands, only the recognised ones are theirs.
    const group = REC_GROUPS[$("#rec-filter-outcome").value] || (person && REC_GROUPS.match);
    const query = new URLSearchParams({ limit: recLimit });
    if (group) query.set("outcome", group.join(","));
    if (person) query.set("speaker", person);
    const asked = ++recAsked;
    try {
        const { events } = await api("/api/recognition?" + query);
        if (asked !== recAsked) return;     // the filter has changed since
        const open = new Set([...list.querySelectorAll(".rec[open]")].map((el) => el.dataset.rec));
        if (openId) open.add(openId);
        recEvents = new Map(events.map((e) => [String(e.id), e]));
        const days = new Map();
        events.forEach((e) => {
            const day = formatDay(e.created_at);
            days.set(day, (days.get(day) || "") + renderRecognitionRow(e));
        });
        list.innerHTML = [...days].map(([day, rows]) =>
            `<section class="day"><h2>${escapeHtml(day)}</h2><div class="card flush">${rows}</div></section>`).join("")
            || `<p class="empty">${escapeHtml(t(query.has("outcome") || query.has("speaker") ? "rec.no_match" : "rec.no_events"))}</p>`;
        $("#rec-older").hidden = events.length < recLimit || recLimit >= REC_MAX;
        open.forEach((id) => {
            const row = list.querySelector(`[data-rec="${id}"]`);
            if (row) openRecognition(row);
        });
        const target = openId && list.querySelector(`[data-rec="${openId}"]`);
        if (target) target.scrollIntoView({ block: "center" });
    } catch (err) {
        list.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

function openRecognition(row) {
    const body = row.querySelector(".rec-body");
    if (!body.children.length) body.innerHTML = renderRecognitionDetail(recEvents.get(row.dataset.rec));
    row.open = true;
}

// "toggle" does not bubble, hence the capture.
$("#rec-list").addEventListener("toggle", (ev) => {
    if (ev.target.matches(".rec") && ev.target.open) openRecognition(ev.target);
}, true);

$("#rec-list").addEventListener("change", (ev) => {
    if (ev.target.name !== "person") return;
    ev.target.form.new_name.closest("label").hidden = ev.target.value !== "";
});

$("#rec-list").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const form = ev.target;
    const name = form.person.value || form.new_name.value.trim();
    if (!name) {
        form.new_name.focus();
        return;
    }
    const btn = form.querySelector("button");
    btn.disabled = true;
    try {
        const res = await api(`/api/unknown/${form.dataset.sample}/assign`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ speaker_name: name, create_if_missing: true }),
        });
        setStatus(t("rec.assigned_ok", { name: res.speaker_name, samples: samplesText(res.total_samples) }), "ok");
        recEvents.get(form.closest(".rec").dataset.rec).unknown_sample_id = null;
        form.remove();
        loadSpeakers();
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        btn.disabled = false;
    }
});

// The filter lives in the address, so going back finds it again.
function recFilterChanged() {
    const parts = [$("#rec-filter-outcome").value, $("#rec-filter-person").value];
    const hash = parts[1] ? `history/${parts[0] || "all"}/${encodeURIComponent(parts[1])}`
        : parts[0] ? `history/${parts[0]}` : "history";
    history.replaceState(null, "", "#" + hash);
    route.hash = hash;
    recLimit = REC_PAGE;
    loadRecognition();
}

$("#rec-filter-outcome").addEventListener("change", recFilterChanged);
$("#rec-filter-person").addEventListener("change", recFilterChanged);
$("#refresh-rec").addEventListener("click", () => loadRecognition());
$("#rec-older").addEventListener("click", () => {
    recLimit = Math.min(REC_MAX, recLimit + REC_PAGE);
    loadRecognition();
});

// What the history has gathered, and emptying it: a settings page.
async function loadRecStats() {
    const box = $("#rec-stats");
    try {
        const stats = await api("/api/recognition/stats?hours=24");
        const facts = (entries) => `<dl class="facts">${entries.sort((a, b) => b[1] - a[1])
            .map(([name, n]) => `<dt>${escapeHtml(name)}</dt><dd>${n}</dd>`).join("")}</dl>`;
        const outcomes = Object.entries(stats.per_outcome || {}).map(([outcome, n]) => [recLabel({ outcome }), n]);
        const people = Object.entries(stats.per_speaker || {});
        box.innerHTML = outcomes.length
            ? facts(outcomes) + (people.length ? `<h3>${escapeHtml(t("nav.people"))}</h3>${facts(people)}` : "")
            : `<p class="meta">${escapeHtml(t("rec.no_events_window"))}</p>`;
    } catch (err) {
        box.innerHTML = `<p class="feedback err">${escapeHtml(err.message)}</p>`;
    }
}

$("#clear-rec").addEventListener("click", async () => {
    if (!confirm(t("rec.confirm_clear"))) return;
    try {
        const res = await api("/api/recognition", { method: "DELETE" });
        setStatus(t("rec.cleared", { n: res.deleted }), "ok");
        loadRecStats();
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
});
$("#test-rec").addEventListener("click", async () => {
    try {
        const res = await api("/api/recognition/test", { method: "POST" });
        setStatus(res.ok ? t("rec.test_inserted") : I18N.serverText(res.message), res.ok ? "ok" : "err");
        loadRecStats();
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
});

// --- Quality weight form handlers -----------------------------------------

const qualityForm = $("#quality-form");
if (qualityForm) {
    qualityForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const weights = {};
        for (const k of ["speech_ratio", "snr", "liveness", "consistency", "centroid_distance"]) {
            const v = parseFloat(qualityForm[k].value);
            weights[k] = isNaN(v) ? 0 : v;
        }
        const total = Object.values(weights).reduce((a, b) => a + b, 0);
        if (total <= 0) {
            $("#quality-feedback").className = "meta feedback err";
            $("#quality-feedback").textContent = t("quality.err_zero");
            return;
        }
        try {
            $("#quality-feedback").className = "meta";
            $("#quality-feedback").textContent = t("quality.saving");
            const s = await api("/api/settings", {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ quality_weights: weights }),
            });
            // Repopulate (server normalizes)
            for (const k of ["speech_ratio", "snr", "liveness", "consistency", "centroid_distance"]) {
                qualityForm[k].value = (s.quality_weights[k] ?? 0).toFixed(3);
            }
            const info = $("#quality-weights-info");
            if (info) {
                info.textContent = s.quality_weights_source === "override"
                    ? t("quality.source_override")
                    : t("quality.source_default");
            }
            $("#quality-feedback").className = "meta feedback ok";
            $("#quality-feedback").textContent = t("quality.saved");
        } catch (err) {
            $("#quality-feedback").className = "meta feedback err";
            $("#quality-feedback").textContent = t("generic.error", { err: err.message });
        }
    });
}

const qualityResetBtn = $("#quality-reset-btn");
if (qualityResetBtn) {
    qualityResetBtn.addEventListener("click", async () => {
        if (!confirm(t("quality.confirm_reset"))) return;
        try {
            const s = await api("/api/settings", {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ quality_weights: {} }),
            });
            const form = $("#quality-form");
            for (const k of ["speech_ratio", "snr", "liveness", "consistency", "centroid_distance"]) {
                form[k].value = (s.quality_weights[k] ?? 0).toFixed(3);
            }
            const info = $("#quality-weights-info");
            if (info) info.textContent = t("quality.source_default");
            $("#quality-feedback").className = "meta feedback ok";
            $("#quality-feedback").textContent = t("quality.reset_ok");
        } catch (err) {
            $("#quality-feedback").className = "meta feedback err";
            $("#quality-feedback").textContent = t("generic.error", { err: err.message });
        }
    });
}

const qualityRescoreBtn = $("#quality-rescore-btn");
if (qualityRescoreBtn) {
    qualityRescoreBtn.addEventListener("click", async () => {
        if (!confirm(t("quality.confirm_rescore_all"))) return;
        const fb = $("#quality-feedback");
        try {
            qualityRescoreBtn.disabled = true;
            fb.className = "meta";
            fb.textContent = t("quality.rescoring_all");
            const results = await api("/api/speakers/rescore-all", {
                method: "POST",
            });
            const total = results.reduce((a, r) => a + r.rescored, 0);
            fb.className = "meta feedback ok";
            fb.textContent = t("quality.rescore_all_done", {
                n: total, s: results.length,
            });
        } catch (err) {
            fb.className = "meta feedback err";
            fb.textContent = t("generic.error", { err: err.message });
        } finally {
            qualityRescoreBtn.disabled = false;
        }
    });
}

// --- Wake word check --------------------------------------------------------
//
// Per wake word an ordered list of stages, edited as a draft and saved
// whole (PUT /api/wake/cascade/{word}). Models are uploaded once and can
// then be put into any wake word's cascade.

const WAKE_ROLES = ["required", "fallback", "advisory", "off"];
let wakeStatus = null;
const wakeDrafts = {};
// The rows someone unfolded: they stay open when the page is drawn again.
const wakeOpen = new Set();

function wakeModels() {
    const out = {};
    ((wakeStatus && wakeStatus.models) || []).forEach((m) => { out[m.id] = m; });
    return out;
}

function wakeKindLabel(kind) {
    return kind === "vsww" ? "vsWakeWord" : kind === "oww" ? "openWakeWord" : kind;
}

// A wake word as people write it.
function wakePhrase(id) {
    const word = ((wakeStatus && wakeStatus.words) || []).find((w) => w.id === id);
    return (word && word.phrase) || String(id || "?").replace(/_/g, " ");
}

function wakeFold(key, content, { cls = "fold", attributes = "", open = false } = {}) {
    return `<details class="${cls}" data-wake-fold="${escapeHtml(key)}" ${attributes}${open || wakeOpen.has(key) ? " open" : ""}>${content}</details>`;
}

// A row that says what it is and how it stands. The rest shows when tapped.
function wakeRow(key, title, facts, body, options) {
    return wakeFold(key, `<summary><span class="entry">
            <span class="entry-main"><span class="entry-title">${escapeHtml(title)}</span>
                <span class="entry-sub">${facts.filter(Boolean).join(" · ")}</span></span>
            <span class="entry-trail">${icon("down")}</span>
        </span></summary>
        <div class="fold-body">${body}</div>`, options);
}

function wakeStageLabel(stage) {
    if (stage.kind === "model") {
        const m = wakeModels()[stage.model];
        return m ? `${m.name} · ${wakeKindLabel(m.kind)}` : stage.model;
    }
    if (stage.kind === "remote") return t("wake.stage_remote", { source: (stage.source || "").toUpperCase() });
    return t("wake.stage_voice");
}

function wakeDraftFor(word) {
    if (!wakeDrafts[word]) {
        const cfg = ((wakeStatus && wakeStatus.words) || []).find((w) => w.id === word);
        wakeDrafts[word] = cfg
            ? { id: cfg.id, phrase: cfg.phrase, enabled: cfg.enabled !== false, tail_ms: cfg.tail_ms ?? 300,
                rule: cfg.rule || "all",
                collect: !!cfg.collect, source: cfg.source, listed: cfg.listed,
                checked: cfg.checked !== undefined ? cfg.checked : cfg.listed,
                stages: cfg.stages.map(({ kind, role, model, source, threshold, frames, usable }) =>
                    ({ kind, role, model, source, threshold, frames, usable })) }
            : { id: word, phrase: word.replace(/_/g, " "), enabled: true, tail_ms: 300, rule: "all",
                collect: false, source: "new", listed: false, checked: false, stages: [] };
    }
    return wakeDrafts[word];
}

function wakeAddOptions(draft) {
    const have = new Set(draft.stages.map((s) => s.kind === "model" ? "model:" + s.model
        : s.kind === "remote" ? "remote:" + s.source : "voice"));
    const opts = [];
    Object.values(wakeModels()).forEach((m) => {
        if (!have.has("model:" + m.id)) opts.push([`model:${m.id}`, `${m.name} · ${wakeKindLabel(m.kind)}`]);
    });
    const remote = (wakeStatus && wakeStatus.remote) || {};
    ["en", "de"].forEach((s) => {
        if (remote[s] && remote[s].url && !have.has("remote:" + s)) opts.push([`remote:${s}`, t("wake.stage_remote", { source: s.toUpperCase() })]);
    });
    if (!have.has("voice")) opts.push(["voice", t("wake.stage_voice")]);
    return opts;
}

const wakeField = (label, input) => `<label><span>${escapeHtml(label)}</span>${input}</label>`;

// One check of a wake word: what it is, and what it may do.
function renderWakeStage(draft, s, i) {
    const button = (action, symbol, label) =>
        `<button type="button" class="icon-btn" data-wake-${action} title="${escapeHtml(label)}" aria-label="${escapeHtml(label)}">${icon(symbol)}</button>`;
    const roles = WAKE_ROLES.map((r) =>
        `<option value="${r}"${r === s.role ? " selected" : ""}>${escapeHtml(t("wake.role_" + r))}</option>`).join("");
    const unusable = s.usable === false && s.role !== "off"
        ? `<span class="badge warn">${escapeHtml(t("wake.unusable"))}</span>` : "";
    return `<div class="stage" data-idx="${i}">
        <div class="stage-head"><div><strong>${escapeHtml(wakeStageLabel(s))}</strong> ${unusable}</div>
            ${wakeStandInBefore(draft, i) >= 0 ? button("up", "up", t("wake.move_up")) : ""}${button("del", "close", t("wake.remove_stage"))}</div>
        <select class="stage-role" data-wake-role aria-label="${escapeHtml(t("wake.col_role"))}">${roles}</select>
    </div>`;
}

// The order matters only among the checks that stand in: the first that can
// judge does. Which one comes before this one, or -1.
function wakeStandInBefore(draft, i) {
    if (draft.stages[i].role !== "fallback") return -1;
    return draft.stages.slice(0, i).map((s) => s.role).lastIndexOf("fallback");
}

// What hardly anyone needs to touch.
function renderWakeFine(draft) {
    const models = draft.stages.map((s, i) => {
        if (s.kind !== "model") return "";
        const m = wakeModels()[s.model] || {};
        const usual = (value) => value == null ? "" : escapeHtml(value.toLocaleString(I18N.locale()));
        return `<div class="stage" data-fine="${i}">
            <div class="stage-head"><div><strong>${escapeHtml(wakeStageLabel(s))}</strong></div></div>
            ${wakeField(t("wake.col_threshold"), `<input type="number" step="0.01" data-wake-thr value="${s.threshold ?? ""}" placeholder="${usual(m.threshold)}">`)}
            ${wakeField(t("wake.col_frames"), `<input type="number" min="1" max="10" data-wake-frames value="${s.frames ?? ""}" placeholder="${usual(m.frames)}">`)}
        </div>`;
    }).join("");
    return wakeFold("fine:" + draft.id, `<summary>${escapeHtml(t("wake.fine"))}</summary>
        ${models}
        ${wakeField(t("wake.phrase"), `<input type="text" data-wake-phrase value="${escapeHtml(draft.phrase || "")}" maxlength="60">`)}
        ${wakeField(t("wake.tail"), `<input type="number" min="0" max="1000" step="50" data-wake-tail value="${draft.tail_ms}">`)}
        <label class="switch"><input type="checkbox" data-wake-collect${draft.collect ? " checked" : ""}><span>${escapeHtml(t("wake.collect"))}</span>
            <small class="meta">${escapeHtml(t("wake.collect_hint"))}</small></label>`, { cls: "advanced" });
}

// How a word stands, as saved, and how many checks it has.
function wakeWordFacts(draft) {
    const [cls, state] = draft.source === "new" ? ["warn", "wake.source_new"]
        : draft.checked ? ["ok", "wake.listed"]
            : draft.listed ? ["", "wake.collected"] : ["warn", "wake.not_listed"];
    const n = draft.stages.filter((s) => s.role !== "off").length;
    return [
        `<span class="${cls}">${escapeHtml(t(state))}</span>`,
        n && escapeHtml(n === 1 ? t("wake.check_one") : t("wake.check_count", { n })),
        draft.source === "auto" && escapeHtml(t("wake.source_auto")),
    ];
}

function renderWakeWord(draft) {
    const options = wakeAddOptions(draft).map(([v, l]) => `<option value="${escapeHtml(v)}">${escapeHtml(l)}</option>`).join("");
    const several = draft.stages.filter((s) => s.role === "required").length > 1;
    const rules = ["all", "any"].map((rule) =>
        `<option value="${rule}"${rule === draft.rule ? " selected" : ""}>${escapeHtml(t("wake.rule_" + rule))}</option>`).join("");
    const button = (action, label, cls = "") =>
        `<button type="button"${cls ? ` class="${cls}"` : ""} data-wake-${action}>${escapeHtml(label)}</button>`;
    return wakeRow("word:" + draft.id, draft.phrase || draft.id, wakeWordFacts(draft), `
        <label class="switch"><input type="checkbox" data-wake-enabled${draft.enabled ? " checked" : ""}><span>${escapeHtml(t("wake.enabled"))}</span></label>
        <div>${draft.stages.map((s, i) => renderWakeStage(draft, s, i)).join("")}</div>
        <p class="meta">${escapeHtml(t(draft.stages.length ? "wake.roles_hint" : "wake.no_stages"))}</p>
        <label${several ? "" : " hidden"}><span>${escapeHtml(t("wake.rule"))}</span><select data-wake-rule>${rules}</select>
            <small class="meta">${escapeHtml(t("wake.rule_hint"))}</small></label>
        ${options ? `<div class="row"><select class="roomy" data-wake-add aria-label="${escapeHtml(t("wake.add_stage"))}">${options}</select>
            ${button("add-btn", t("wake.add_stage"), "secondary")}</div>` : ""}
        ${renderWakeFine(draft)}
        <div class="row">
            ${button("save", t("generic.save"))}
            ${draft.stages.length ? button("eval", t("wake.evaluate"), "secondary") : ""}
            ${draft.source === "configured" ? button("reset", t("wake.reset"), "secondary") : ""}
        </div>
        <div class="feedback" data-wake-fb></div>`, { attributes: `data-wake-word="${escapeHtml(draft.id)}"` });
}

function redrawWakeWord(item, draft) {
    item.outerHTML = renderWakeWord(draft);
    return $(`[data-wake-word="${CSS.escape(draft.id)}"]`);
}

function wakeSyncDraft(item) {
    const draft = wakeDraftFor(item.dataset.wakeWord);
    draft.phrase = item.querySelector("[data-wake-phrase]").value.trim();
    draft.tail_ms = parseInt(item.querySelector("[data-wake-tail]").value, 10) || 0;
    draft.rule = item.querySelector("[data-wake-rule]").value;
    draft.enabled = item.querySelector("[data-wake-enabled]").checked;
    draft.collect = item.querySelector("[data-wake-collect]").checked;
    item.querySelectorAll("[data-idx]").forEach((row) => {
        draft.stages[row.dataset.idx].role = row.querySelector("[data-wake-role]").value;
    });
    item.querySelectorAll("[data-fine]").forEach((row) => {
        const s = draft.stages[row.dataset.fine];
        const thr = row.querySelector("[data-wake-thr]").value;
        const frames = row.querySelector("[data-wake-frames]").value;
        s.threshold = thr === "" ? null : parseFloat(thr);
        s.frames = frames === "" ? null : parseInt(frames, 10);
    });
    return draft;
}

// The checks of a draft as the API takes them.
function wakeStagesOut(draft) {
    return draft.stages.map(({ kind, role, model, source, threshold, frames }) => {
        const s = { kind, role };
        if (model) s.model = model;
        if (source) s.source = source;
        if (threshold != null && !Number.isNaN(threshold)) s.threshold = threshold;
        if (frames != null && !Number.isNaN(frames)) s.frames = frames;
        return s;
    });
}

// What a test on the stored recordings showed, one finding per line.
function wakeEvalText(result) {
    const summary = result.summary || {};
    const lines = ["wake", "false", "unlabelled"].filter((label) => summary[label]).map((label) =>
        t("wake.eval_line", { label: t("wake.label_" + label), ...summary[label] }));
    if (!lines.length) return t("wake.eval_empty");
    if (!summary.wake && !summary.false) lines.push(t("wake.eval_rate"));
    const thresholds = Object.entries(result.thresholds || {});
    thresholds.forEach(([id, th]) => {
        const score = (value) => value.toLocaleString(I18N.locale());
        const parts = [];
        if (th.keeps_every_wake != null) {
            parts.push(t("wake.eval_threshold", { score: score(th.keeps_every_wake), caught: th.false_caught_there, of: th.false_labelled }));
        } else if (th.wake_unmatched) {
            parts.push(t("wake.eval_unmatched", { n: th.wake_unmatched }));
        }
        if (th.highest_false != null) parts.push(t("wake.eval_highest_false", { score: score(th.highest_false) }));
        if (!parts.length) return;
        const name = thresholds.length > 1
            ? wakeStageLabel({ kind: "model", model: id.replace(/^model:/, "") }) + ": " : "";
        lines.push(name + parts.join(" "));
    });
    return lines.join("\n");
}

// One uploaded model, with a way to put it to work where it is not yet.
function renderWakeModel(m) {
    const word = wakeDrafts[m.wake_word] || wakeStatus.words.find((w) => w.id === m.wake_word);
    const used = word && word.stages.some((s) => s.kind === "model" && s.model === m.id);
    const facts = [
        ["wake.fact_threshold", m.threshold == null ? "" : m.threshold.toLocaleString(I18N.locale())],
        ["wake.col_frames", m.frames],
        ["wake.fact_sounds", (m.phonemes || []).map((p) => p.join("")).join(", ")],
        ["wake.fact_error", m.loaded ? "" : I18N.serverText(m.error)],
        ["wake.fact_id", m.id],
    ].filter(([, value]) => value).map(([key, value]) =>
        `<dt>${escapeHtml(t(key))}</dt><dd>${escapeHtml(value)}</dd>`).join("");
    return wakeRow("model:" + m.id, m.name, [
        escapeHtml(wakeKindLabel(m.kind)),
        escapeHtml(t("wake.model_meta", { word: wakePhrase(m.wake_word) })),
        !m.loaded && `<span class="err">${escapeHtml(t("wake.unusable"))}</span>`,
    ], `<dl class="facts">${facts}</dl>
        <div class="row">
            ${used ? "" : `<button type="button" data-wake-model-use>${escapeHtml(t("wake.use_for", { word: wakePhrase(m.wake_word) }))}</button>`}
            <button type="button" class="secondary" data-wake-model-eval>${escapeHtml(t("wake.evaluate"))}</button>
            <button type="button" class="danger" data-wake-model-del>${escapeHtml(t("wake.delete"))}</button>
        </div>
        <div class="feedback" data-wake-fb></div>`, { attributes: `data-wake-model="${escapeHtml(m.id)}"` });
}

function renderWake() {
    const words = $("#wake-words");
    const ids = ((wakeStatus && wakeStatus.words) || []).map((w) => w.id);
    Object.keys(wakeDrafts).forEach((id) => { if (!ids.includes(id)) ids.push(id); });
    words.innerHTML = ids.map((id) => renderWakeWord(wakeDraftFor(id))).join("") ||
        `<p class="meta">${escapeHtml(t("wake.no_words"))}</p>`;

    const models = (wakeStatus && wakeStatus.models) || [];
    $("#wake-models").innerHTML = models.map(renderWakeModel).join("") ||
        `<p class="meta">${escapeHtml(t("wake.no_models"))}</p>`;

    const front = $("#wake-frontend");
    const needs = models.some((m) => m.kind === "oww") && wakeStatus.frontend && !wakeStatus.frontend.ready;
    front.hidden = !needs;
    if (needs) {
        const why = wakeStatus.frontend.error;
        front.textContent = t("wake.frontend_missing", { err: why ? ` (${why})` : "" });
    }
}

async function loadWake() {
    const absent = $("#wake-absent");
    const body = $("#wake-body");
    if (!absent || !body) return;
    try {
        wakeStatus = await api("/api/wake/cascade");
    } catch (err) {
        absent.querySelector("p").textContent = err.message;
        absent.hidden = false;
        body.hidden = true;
        return;
    }
    absent.hidden = true;
    body.hidden = false;
    Object.keys(wakeDrafts).forEach((k) => delete wakeDrafts[k]);
    renderWake();
    loadWakeTraining();
    loadWakeSenders();
}

// --- Satellites that send their wake word themselves (/api/wake/senders) -----

async function loadWakeSenders() {
    const list = $("#wake-senders");
    if (!list) return;
    let data;
    try {
        data = await api("/api/wake/senders");
    } catch (err) {
        wakeFeedback($("#wake-senders-feedback"), "err", t("generic.error", { err: err.message }));
        return;
    }
    $("#wake-senders-port").textContent = t("wake.senders_port", { port: data.port });
    const form = $("#wake-senders-form");
    form.hidden = !data.satellites.length;
    form.querySelector("select").innerHTML = data.satellites
        .map((s) => `<option value="${escapeHtml(s)}">${escapeHtml(roomName(s))}</option>`).join("");
    list.innerHTML = data.senders.map((s) => wakeRow("sender:" + s.satellite_id, roomName(s.satellite_id), [
        s.last_at
            ? escapeHtml(t("wake.senders_last", { word: s.last_word, ago: formatAgo(s.last_at) }))
            : `<span class="warn">${escapeHtml(t("wake.senders_never"))}</span>`,
        s.refuse && escapeHtml(t("wake.senders_refusing")),
    ], `<label class="switch"><input type="checkbox" data-sender-refuse${s.refuse ? " checked" : ""}><span>${escapeHtml(t("wake.senders_refuse"))}</span></label>
        <small class="meta">${escapeHtml(t("wake.senders_refuse_hint"))}</small>
        <div class="row">
            <button type="button" class="secondary" data-sender-key>${escapeHtml(t("wake.senders_new_key"))}</button>
            <button type="button" class="danger" data-sender-remove>${escapeHtml(t("wake.delete"))}</button>
        </div>`, { attributes: `data-sender="${escapeHtml(s.satellite_id)}"` })).join("");
}

async function createSenderKey(satelliteId) {
    const made = await api("/api/wake/senders", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ satellite_id: satelliteId }),
    });
    const box = $("#wake-senders-key");
    $("#wake-senders-key-for").textContent = t("wake.senders_key_for", { name: roomName(made.satellite_id) });
    box.querySelector("input").value = made.key;
    box.hidden = false;
    box.scrollIntoView({ block: "nearest" });
    await loadWakeSenders();
}

// --- Learning a voice at a satellite -------------------------------------------
//
// A satellite asks somebody questions (/api/voice-training). What they said is
// then cut into samples, which wait here for somebody to listen and choose.

let voices = null;                  // null: this Murdock cannot do it
let voicesTimer = null;
let voicesShown = "";
const voiceChosen = new Map();      // by training: the clips chosen, once touched
const voicePlayer = new Audio();
const VOICE_PROFILE_SAMPLES = 3;    // as many make a profile for that satellite

async function loadVoices() {
    voices = await api("/api/voice-training").catch(() => null);
    showVoices();
    const busy = ((voices && voices.sessions) || []).some((s) => s.active || s.state === "cutting" || s.state === "saving");
    clearTimeout(voicesTimer);
    if (busy && route.page === "people") voicesTimer = setTimeout(loadVoices, 1000);
}

function openVoiceForm(speakerId = "") {
    if (!voices || !voices.available) {
        openEnrollCard();
        return;
    }
    const form = $("#voice-form"), card = $("#voice-card");
    const options = (list, chosen) => list.map(([value, text]) =>
        `<option value="${escapeHtml(value)}"${value === chosen ? " selected" : ""}>${escapeHtml(text)}</option>`).join("");
    form.existing.innerHTML = options([["", t("speakers.new_speaker")],
        ...CACHED_SPEAKERS.map((s) => [String(s.id), s.name])], String(speakerId));
    form.satellite_id.innerHTML = options(voices.satellites.length
        ? voices.satellites.map((s) => [s, roomName(s)])
        : [["", t("wake.training_no_satellites")]], form.satellite_id.value);
    form.word.innerHTML = options(voices.words.map((w) => [w, w]), form.word.value);
    $("#voice-wake").hidden = !voices.words.length;
    wakeFeedback($("#voice-feedback"), "", "");
    fitVoiceForm();
    card.hidden = false;
    card.scrollIntoView({ behavior: "smooth", block: "start" });
}

function fitVoiceForm() {
    const form = $("#voice-form");
    $("#voice-name").hidden = !!form.existing.value;
    form.speaker.required = !form.existing.value;
    form.word.closest("label").hidden = !form.wake.checked;
}

function voiceClipWhy(clip) {
    if (clip.why === "known_voice") return t("voice.why_known", { name: clip.sounds_like });
    if (clip.why === "two_voices") return t("voice.why_mixed");
    return clip.why ? t("voice.why_other") : "";
}

function voiceChoice(session) {
    return voiceChosen.get(session.id)
        || new Set(session.clips.filter((c) => c.ok).map((c) => c.name));
}

function voiceAsking(s) {
    const enough = voices.enough_seconds;
    const text = s.state === "cutting" || s.state === "saving" ? t("voice.cutting")
        : s.stopping ? t("voice.stopping")
        : s.question ? t(s.listening ? "voice.listening" : "voice.asking", { n: s.question, sec: formatNumber(s.speech_seconds), enough: formatNumber(enough) })
        : t("voice.starting");
    return `<progress max="${enough}" value="${Math.min(enough, s.speech_seconds)}" aria-label="${escapeHtml(t("voice.progress"))}"></progress>
        <p class="meta" role="status">${escapeHtml(text)}</p>
        ${s.active && !s.stopping ? `<button type="button" class="secondary" data-voice-stop>${escapeHtml(t("voice.stop"))}</button>` : ""}`;
}

function voiceSamples(s) {
    const chosen = voiceChoice(s);
    const notes = [
        s.sounds_like && t("voice.sounds_like", { name: s.sounds_like }),
        s.unlike_profile && t("voice.unlike", { name: s.speaker }),
    ].filter(Boolean);
    return `<p class="meta">${escapeHtml(t("voice.choose"))}</p>
        ${notes.map((n) => `<p class="feedback warn">${escapeHtml(n)}</p>`).join("")}
        <div class="entries">${s.clips.map((c, i) => `<div class="voice-clip">
            <button type="button" class="icon-btn" data-voice-play="${escapeHtml(c.name)}" aria-label="${escapeHtml(t("voice.play", { n: i + 1 }))}">${icon("play")}</button>
            <label class="checkbox">
                <input type="checkbox" data-voice-clip="${escapeHtml(c.name)}"${chosen.has(c.name) ? " checked" : ""}>
                <span>${escapeHtml(t("voice.clip", { n: i + 1, sec: formatNumber(c.seconds) }))}</span>
                ${c.why ? `<small class="feedback warn">${escapeHtml(voiceClipWhy(c))}</small>` : ""}
            </label>
        </div>`).join("")}</div>
        <p class="meta" data-voice-few></p>
        <div class="row">
            <button type="button" data-voice-save></button>
            <button type="button" class="danger" data-voice-drop>${escapeHtml(t("voice.discard"))}</button>
        </div>`;
}

function showVoiceChoice(card, session) {
    const n = voiceChoice(session).size;
    const save = card.querySelector("[data-voice-save]");
    save.textContent = n === 1 ? t("voice.save_one") : t("voice.save", { n });
    save.disabled = !n;
    card.querySelector("[data-voice-few]").textContent =
        n && n < VOICE_PROFILE_SAMPLES ? t("voice.few", { n: VOICE_PROFILE_SAMPLES }) : "";
}

function showVoices() {
    const list = $("#voice-sessions");
    const sessions = (voices && voices.sessions) || [];
    // Drawn again only when something changed: samples may be playing.
    const shown = JSON.stringify([I18N.locale(), sessions.map((s) => [s.id, s.state, s.question,
        s.speech_seconds, s.listening, s.stopping, s.error, s.clips.length, roomName(s.satellite_id)])]);
    if (shown === voicesShown) return;
    voicesShown = shown;
    voicePlayer.pause();
    list.innerHTML = sessions.map((s) => {
        const body = s.state === "ready" ? voiceSamples(s)
            : s.active || s.state === "cutting" || s.state === "saving" ? voiceAsking(s)
            : `<p class="feedback err">${escapeHtml(s.error ? I18N.serverText(s.error) : t("wake.training_state_error"))}</p>
                <div class="row"><button type="button" class="secondary" data-voice-drop>${escapeHtml(t("voice.remove"))}</button></div>`;
        return `<div class="card" data-voice="${escapeHtml(s.id)}">
            <h2>${escapeHtml(t("voice.of", { name: s.speaker, room: roomName(s.satellite_id) }))}</h2>${body}</div>`;
    }).join("");
    sessions.filter((s) => s.state === "ready").forEach((s) =>
        showVoiceChoice(list.querySelector(`[data-voice="${CSS.escape(s.id)}"]`), s));
}

function showVoicePlaying() {
    $$("[data-voice-play]").forEach((btn) => {
        const playing = !voicePlayer.paused && voicePlayer.dataset.clip === btn.dataset.voicePlay;
        btn.innerHTML = icon(playing ? "pause" : "play");
    });
}
["play", "pause", "ended"].forEach((type) => voicePlayer.addEventListener(type, showVoicePlaying));

$("#voice-form").addEventListener("change", fitVoiceForm);
$("#voice-close").addEventListener("click", () => { $("#voice-card").hidden = true; });
$("#voice-other").addEventListener("click", () => {
    $("#voice-card").hidden = true;
    openEnrollCard();
});

$("#voice-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const form = ev.target, button = form.querySelector("[type=submit]");
    const known = CACHED_SPEAKERS.find((s) => String(s.id) === form.existing.value);
    button.disabled = true;
    try {
        await api("/api/voice-training", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                satellite_id: form.satellite_id.value,
                speaker: known ? known.name : form.speaker.value.trim(),
                word: form.wake.checked && voices.words.length ? form.word.value : null,
                language: I18N.locale() === "de" ? "de" : "en",
            }),
        });
        form.reset();
        $("#voice-card").hidden = true;
        await loadVoices();
        $("#voice-sessions").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
        wakeFeedback($("#voice-feedback"), "err", t("generic.error", { err: err.message }));
    } finally {
        button.disabled = false;
    }
});

$("#voice-sessions").addEventListener("change", (ev) => {
    const name = ev.target.dataset.voiceClip;
    if (!name) return;
    const card = ev.target.closest("[data-voice]");
    const session = voices.sessions.find((s) => s.id === card.dataset.voice);
    const chosen = new Set(voiceChoice(session));
    if (ev.target.checked) chosen.add(name);
    else chosen.delete(name);
    voiceChosen.set(session.id, chosen);
    showVoiceChoice(card, session);
});

$("#voice-sessions").addEventListener("click", async (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    const session = voices.sessions.find((s) => s.id === btn.closest("[data-voice]").dataset.voice);
    const url = `/api/voice-training/${encodeURIComponent(session.id)}`;
    if (btn.dataset.voicePlay) {
        const clip = btn.dataset.voicePlay;
        if (!voicePlayer.paused && voicePlayer.dataset.clip === clip) {
            voicePlayer.pause();
            return;
        }
        voicePlayer.dataset.clip = clip;
        voicePlayer.src = apiUrl(`${url}/audio/${encodeURIComponent(clip)}`);
        voicePlayer.play().catch(() => {});
        return;
    }
    btn.disabled = true;
    try {
        if (btn.matches("[data-voice-stop]")) {
            await api(`${url}/stop`, { method: "POST" });
        } else if (btn.matches("[data-voice-save]")) {
            voicePlayer.pause();
            btn.textContent = t("speakers.saving");
            const saved = await api(`${url}/save`, {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ clips: [...voiceChoice(session)] }),
            });
            voiceChosen.delete(session.id);
            setStatus(t("speakers.enrolled_ok", { name: saved.speaker_name, samples: samplesText(saved.total_samples) }), "ok");
            loadSpeakers();
            loadCoach();
        } else {
            if (session.state === "ready" && !confirm(t("voice.confirm_discard"))) return;
            await api(url, { method: "DELETE" });
            voiceChosen.delete(session.id);
        }
        await loadVoices();
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        voicesShown = "";
        await loadVoices();
    } finally {
        btn.disabled = false;
    }
});

// --- Wake word training -----------------------------------------------------
//
// A satellite says a prompt and listens; its runs meanwhile are recordings
// (GET/POST/DELETE /api/wake/training). Polled while one is going on.

let wakeTraining = null;
let wakeTrainingTimer = null;

function renderWakeTrainingForm() {
    const form = $("#wake-training-form");
    if (!form || !wakeTraining) return;
    $("#wake-training-unavailable").hidden = !!wakeTraining.available;
    form.querySelector("button[type=submit]").disabled = !wakeTraining.available;
    const sel = form.querySelector("[name=satellite_id]");
    const current = sel.value;
    const sats = wakeTraining.satellites || [];
    sel.innerHTML = sats.map((s) => `<option value="${escapeHtml(s)}"${s === current ? " selected" : ""}>${escapeHtml(roomName(s))}</option>`).join("")
        || `<option value="">${escapeHtml(t("wake.training_no_satellites"))}</option>`;
    $("#wake-training-words").innerHTML = (wakeTraining.words || [])
        .map((w) => `<option value="${escapeHtml(w)}"></option>`).join("");
    const word = form.querySelector("[name=word]");
    if (!word.value && (wakeTraining.words || []).length) word.value = wakeTraining.words[0];
    fitWakeTrainingForm();
}

// Only what the chosen kind of recording needs.
function fitWakeTrainingForm() {
    const form = $("#wake-training-form");
    const kind = form.querySelector("[name=kind]").value;
    form.querySelector("[name=word]").closest("label").hidden = kind === "background";
    form.querySelector("[name=count]").closest("label").hidden = kind !== "wake";
}

function renderWakeTrainingRun(session, run) {
    const facts = [
        run.at && formatClock(Date.parse(run.at) / 1000),
        run.role === "detected"
            ? t("wake.training_run_detected", { word: run.wake_word || "?" }) : t("wake.training_run_open"),
        run.verdict === "accepted" && t("wake.run_accepted"),
        run.verdict === "rejected" && t("wake.run_rejected"),
        formatMs(run.audio_ms, 1),
        (run.segments || []).length && t("wake.training_speech", { n: run.segments.length }),
    ].filter(Boolean).join(" · ");
    const audio = run.audio
        ? `<audio controls preload="none" src="${apiUrl(`/api/wake/training/${encodeURIComponent(session.id)}/audio/${encodeURIComponent(run.audio)}`)}"></audio>` : "";
    return `<div class="rec-audio"><p class="meta">${escapeHtml(facts)}</p>${audio}</div>`;
}

function renderWakeTrainingSession(s) {
    const cls = s.state === "error" ? "err" : s.active ? "ok" : "";
    const state = s.state === "done" ? ""
        : `<span class="${cls}">${escapeHtml(t("wake.training_state_" + s.state))}</span>`;
    const left = s.active && `<span data-wake-left>${escapeHtml(t("wake.training_left", { s: s.seconds_left }))}</span>`;
    const runs = s.runs || [];
    // Open while it is going on, for the button that ends it.
    return wakeRow("training:" + s.id, t("wake.training_title_" + s.kind, { word: s.word || "?", n: s.count }), [
        state, left, escapeHtml(roomName(s.satellite_id)), escapeHtml(formatAgo(s.started)),
        escapeHtml(t("wake.training_runs", { n: runs.length })),
    ], `${s.error ? `<p class="feedback err">${escapeHtml(t("generic.error", { err: I18N.serverText(s.error) }))}</p>` : ""}
        ${runs.slice().reverse().map((r) => renderWakeTrainingRun(s, r)).join("")}
        ${s.active
            ? `<button type="button" class="secondary" data-wake-training-stop>${escapeHtml(t("wake.training_stop"))}</button>`
            : `<button type="button" class="danger" data-wake-training-del>${escapeHtml(t("wake.delete"))}</button>`}`,
    { open: s.active, attributes: `data-wake-training="${escapeHtml(s.id)}" data-satellite="${escapeHtml(s.satellite_id)}"` });
}

let wakeTrainingShown = null;

function renderWakeTraining() {
    const list = $("#wake-training");
    if (!list || !wakeTraining) return;
    const sessions = wakeTraining.sessions || [];
    // Polled every 2 s: drawn again only when something changed, so a
    // recording being listened to keeps playing.
    const shown = JSON.stringify(sessions.map((s) => [s.id, s.state, (s.runs || []).length, s.error]));
    if (shown === wakeTrainingShown) {
        sessions.forEach((s) => {
            const el = list.querySelector(`[data-wake-training="${CSS.escape(s.id)}"] [data-wake-left]`);
            if (el) el.textContent = t("wake.training_left", { s: s.seconds_left });
        });
        return;
    }
    wakeTrainingShown = shown;
    list.innerHTML = sessions.map(renderWakeTrainingSession).join("") ||
        `<p class="meta">${escapeHtml(t("wake.training_none"))}</p>`;
}

async function loadWakeTraining({ form = true } = {}) {
    if (!$("#wake-training")) return;
    try {
        wakeTraining = await api("/api/wake/training");
    } catch (err) {
        return;
    }
    if (form) {
        renderWakeTrainingForm();
        wakeTrainingShown = null;
    }
    renderWakeTraining();
    const active = (wakeTraining.sessions || []).some((s) => s.active);
    if (active && !wakeTrainingTimer) {
        wakeTrainingTimer = setInterval(() => {
            // Nobody is looking: the page is closed, or the card folded.
            if (!$("#wake-training").offsetParent) return;
            loadWakeTraining({ form: false });
        }, 2000);
    } else if (!active && wakeTrainingTimer) {
        clearInterval(wakeTrainingTimer);
        wakeTrainingTimer = null;
    }
}

function wakeFeedback(el, kind, text) {
    if (!el) return;
    el.className = "feedback " + kind;
    el.textContent = text;
}

if ($("#wake-card")) {
    // "toggle" does not bubble, hence the capture.
    $("#wake-body").addEventListener("toggle", (ev) => {
        const key = ev.target.dataset.wakeFold;
        if (!key) return;
        if (ev.target.open) wakeOpen.add(key);
        else wakeOpen.delete(key);
    }, true);

    // The rule and the order show only where the roles make them matter.
    $("#wake-words").addEventListener("change", (ev) => {
        if (!ev.target.matches("[data-wake-role]")) return;
        const item = ev.target.closest("[data-wake-word]");
        const i = ev.target.closest("[data-idx]").dataset.idx;
        redrawWakeWord(item, wakeSyncDraft(item))
            .querySelector(`[data-idx="${i}"] [data-wake-role]`).focus({ preventScroll: true });
    });

    $("#wake-words").addEventListener("click", async (ev) => {
        // The button, also when its symbol was hit.
        const btn = ev.target.closest("button");
        if (!btn) return;
        const item = btn.closest("[data-wake-word]");
        const word = item.dataset.wakeWord;
        const fb = item.querySelector("[data-wake-fb]");
        const row = btn.closest("[data-idx]");
        if (btn.matches("[data-wake-add-btn]")) {
            const draft = wakeSyncDraft(item);
            const value = item.querySelector("[data-wake-add]").value;
            const [kind, ref] = value.includes(":") ? value.split(/:(.*)/s) : [value, null];
            const stage = { kind, role: kind === "model" ? "advisory" : "required", usable: true };
            if (kind === "model") stage.model = ref;
            if (kind === "remote") stage.source = ref;
            if (kind === "voice") stage.role = "advisory";
            draft.stages.push(stage);
            redrawWakeWord(item, draft);
        } else if (btn.matches("[data-wake-del]")) {
            const draft = wakeSyncDraft(item);
            draft.stages.splice(row.dataset.idx, 1);
            redrawWakeWord(item, draft);
        } else if (btn.matches("[data-wake-up]")) {
            const draft = wakeSyncDraft(item);
            const i = Number(row.dataset.idx);
            const before = wakeStandInBefore(draft, i);
            [draft.stages[before], draft.stages[i]] = [draft.stages[i], draft.stages[before]];
            redrawWakeWord(item, draft);
        } else if (btn.matches("[data-wake-save]")) {
            const draft = wakeSyncDraft(item);
            const body = {
                phrase: draft.phrase || null, enabled: draft.enabled, collect: draft.collect,
                tail_ms: draft.tail_ms, rule: draft.rule, stages: wakeStagesOut(draft),
            };
            try {
                await api(`/api/wake/cascade/${encodeURIComponent(word)}`, {
                    method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
                });
                await loadWake();
                wakeFeedback($(`[data-wake-word="${CSS.escape(word)}"] [data-wake-fb]`), "ok", t("wake.saved"));
            } catch (err) {
                wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
            }
        } else if (btn.matches("[data-wake-reset]")) {
            try {
                await api(`/api/wake/cascade/${encodeURIComponent(word)}`, { method: "DELETE" });
                await loadWake();
            } catch (err) {
                wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
            }
        } else if (btn.matches("[data-wake-eval]")) {
            // What the page shows is what is tested, saved or not.
            const draft = wakeSyncDraft(item);
            wakeFeedback(fb, "", t("wake.evaluating"));
            try {
                const result = await api("/api/wake/evaluate", {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        wake_word: word, cascade: true, stages: wakeStagesOut(draft), tail_ms: draft.tail_ms, rule: draft.rule,
                    }),
                });
                wakeFeedback(fb, "ok", wakeEvalText(result));
            } catch (err) {
                wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
            }
        }
    });

    $("#wake-models").addEventListener("click", async (ev) => {
        const item = ev.target.closest("[data-wake-model]");
        if (!item) return;
        const id = item.dataset.wakeModel;
        const model = wakeModels()[id];
        const fb = item.querySelector("[data-wake-fb]");
        if (ev.target.matches("[data-wake-model-use]")) {
            // Into the wake word's cascade as advisory: it watches real wake
            // words until it is trusted to decide.
            const draft = wakeDraftFor(model.wake_word);
            if (!draft.stages.some((s) => s.kind === "model" && s.model === id)) {
                draft.stages.push({ kind: "model", model: id, role: "advisory", usable: true });
            }
            wakeOpen.add("word:" + draft.id);
            renderWake();
            const target = $(`[data-wake-word="${CSS.escape(model.wake_word)}"]`);
            if (target) {
                setFolded(target.closest(".card"), false);
                wakeFeedback(target.querySelector("[data-wake-fb]"), "warn", t("wake.added_unsaved"));
                target.scrollIntoView({ behavior: "smooth", block: "start" });
            }
        } else if (ev.target.matches("[data-wake-model-eval]")) {
            wakeFeedback(fb, "", t("wake.evaluating"));
            try {
                const result = await api("/api/wake/evaluate", {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ model: id }),
                });
                wakeFeedback(fb, "ok", wakeEvalText(result));
            } catch (err) {
                wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
            }
        } else if (ev.target.matches("[data-wake-model-del]")) {
            if (!confirm(t("wake.confirm_delete", { name: model ? model.name : id }))) return;
            try {
                await api(`/api/wake/models/${encodeURIComponent(id)}`, { method: "DELETE" });
                await loadWake();
            } catch (err) {
                wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
            }
        }
    });

    $("#wake-training-form").addEventListener("change", fitWakeTrainingForm);

    $("#wake-training-form").addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const form = ev.target;
        const fb = $("#wake-training-feedback");
        const value = (name) => form.querySelector(`[name=${name}]`).value.trim();
        const body = {
            satellite_id: value("satellite_id"),
            kind: value("kind"),
            word: (value("kind") !== "background" && value("word")) || null,
            count: parseInt(value("count"), 10) || 5,
            language: I18N.locale() === "de" ? "de" : "en",
        };
        const seconds = parseFloat(value("seconds"));
        if (!Number.isNaN(seconds)) body.seconds = seconds;
        try {
            await api("/api/wake/training", {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
            });
            wakeFeedback(fb, "ok", t("wake.training_started"));
            await loadWakeTraining({ form: false });
        } catch (err) {
            wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
        }
    });

    $("#wake-training").addEventListener("click", async (ev) => {
        const item = ev.target.closest("[data-wake-training]");
        if (!item) return;
        const id = item.dataset.wakeTraining;
        const fb = $("#wake-training-feedback");
        try {
            if (ev.target.matches("[data-wake-training-stop]")) {
                await api(`/api/wake/training?satellite_id=${encodeURIComponent(item.dataset.satellite)}`, { method: "DELETE" });
            } else if (ev.target.matches("[data-wake-training-del]")) {
                if (!confirm(t("wake.training_confirm_delete"))) return;
                await api(`/api/wake/training/${encodeURIComponent(id)}`, { method: "DELETE" });
            } else {
                return;
            }
            await loadWakeTraining({ form: false });
        } catch (err) {
            wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
        }
    });

    const senderFailed = (err) =>
        wakeFeedback($("#wake-senders-feedback"), "err", t("generic.error", { err: err.message }));

    $("#wake-senders-form").addEventListener("submit", (ev) => {
        ev.preventDefault();
        createSenderKey(ev.target.querySelector("select").value).catch(senderFailed);
    });

    $("#wake-senders-key button").addEventListener("click", () => {
        copyText($("#wake-senders-key input").value, $("#wake-senders-feedback"));
    });

    $("#wake-senders").addEventListener("change", async (ev) => {
        if (!ev.target.matches("[data-sender-refuse]")) return;
        const id = ev.target.closest("[data-sender]").dataset.sender;
        try {
            await api(`/api/wake/senders/${encodeURIComponent(id)}`, {
                method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ refuse: ev.target.checked }),
            });
        } catch (err) {
            senderFailed(err);
        }
        loadWakeSenders();
    });

    $("#wake-senders").addEventListener("click", async (ev) => {
        const item = ev.target.closest("[data-sender]");
        const id = item && item.dataset.sender;
        try {
            if (ev.target.matches("[data-sender-key]")) {
                if (confirm(t("wake.senders_confirm_key"))) await createSenderKey(id);
            } else if (ev.target.matches("[data-sender-remove]")) {
                if (!confirm(t("wake.senders_confirm_remove", { name: roomName(id) }))) return;
                await api(`/api/wake/senders/${encodeURIComponent(id)}`, { method: "DELETE" });
                $("#wake-senders-key").hidden = true;
                await loadWakeSenders();
            }
        } catch (err) {
            senderFailed(err);
        }
    });

    $("#wake-new-btn").addEventListener("click", () => {
        const raw = $("#wake-new-id").value.trim();
        const id = raw.toLowerCase().replace(/[-\s]+/g, "_").replace(/[^a-z0-9_]/g, "");
        if (!id) return;
        const draft = wakeDraftFor(id);
        if (draft.source === "new" && raw) draft.phrase = raw;
        wakeOpen.add("word:" + id);
        $("#wake-new-id").value = "";
        renderWake();
    });

    $("#wake-upload-form").addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const form = ev.target;
        const fb = $("#wake-feedback");
        const files = form.querySelector("input[type=file]").files;
        if (!files.length) return;
        const data = new FormData();
        [...files].forEach((f) => data.append("files", f, f.name));
        const word = form.querySelector("[name=wake_word]").value.trim();
        if (word) data.append("wake_word", word);
        wakeFeedback(fb, "", t("wake.uploading"));
        try {
            const result = await api("/api/wake/models", { method: "POST", body: data });
            form.reset();
            if (result.id) wakeOpen.add("model:" + result.id);
            await loadWake();
            wakeFeedback($("#wake-feedback"), "ok", result.frontend
                ? t("wake.frontend_uploaded", { name: result.frontend })
                : t("wake.uploaded", { name: result.name, word: wakePhrase(result.wake_word) }));
        } catch (err) {
            wakeFeedback(fb, "err", t("generic.error", { err: err.message }));
        }
    });
}

// --- Utilities ------------------------------------------------------------

function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
    }[c]));
}

// --- Folding cards ----------------------------------------------------------
//
// Cards in a [data-fold] block fold to their heading. The first one starts
// open, unless the block says "closed". Each remembers how it was left. What
// is folded away is still filled in by loadSettings().

function setFolded(card, folded) {
    card.classList.toggle("folded", folded);
    card.querySelector("h2").setAttribute("aria-expanded", String(!folded));
}

function initFolding() {
    $$("[data-fold]").forEach((block) => {
        const cards = [...block.children].filter((el) => el.classList.contains("card"));
        cards.forEach((card, i) => {
            const h2 = card.querySelector("h2");
            const key = "murdock.collapse." + h2.dataset.i18n;
            const stored = localStorage.getItem(key);
            card.classList.add("foldable");
            h2.tabIndex = 0;
            h2.setAttribute("role", "button");
            setFolded(card, stored === null ? i > 0 || block.dataset.fold === "closed" : stored === "1");
            const toggle = () => {
                setFolded(card, !card.classList.contains("folded"));
                localStorage.setItem(key, card.classList.contains("folded") ? "1" : "0");
            };
            h2.addEventListener("click", toggle);
            h2.addEventListener("keydown", (ev) => {
                if (ev.key !== "Enter" && ev.key !== " ") return;
                ev.preventDefault();
                toggle();
            });
        });
    });
}

function openEnrollCard() {
    const card = $("#enroll-card");
    setFolded(card, false);
    card.scrollIntoView({ behavior: "smooth", block: "start" });
}

$("#people-enroll-btn").addEventListener("click", () => openVoiceForm());

// -- Bias-prompt vocabulary editor ---------------------------------
//
// Two kinds of chip: your own terms (always sent) and mirrored ones from
// Home Assistant, which are toggleable. Only the first N mirrored terms
// reach the engine, so choosing *which* N matters more than seeing them.
let VOCAB_STATE = null;

async function loadVocabularyMirror() {
    const box = $("#vocab-mirror");
    if (!box) return;
    try {
        VOCAB_STATE = await api("/api/vocabulary");
    } catch (err) {
        box.hidden = true;
        return;
    }
    renderVocabularyPanel();
}

function renderVocabularyPanel() {
    const data = VOCAB_STATE;
    const box = $("#vocab-mirror");
    if (!box || !data) return;
    const own = data.manual_terms || [];
    const mirrored = data.terms || [];
    if (!mirrored.length && !own.length) {
        box.hidden = true;
        return;
    }
    box.hidden = false;

    const selected = new Set((data.selected || []).map((x) => x.toLowerCase()));
    const isManual = data.selection !== null && data.selection !== undefined;

    const meta = $("#vocab-mirror-meta");
    if (meta) {
        meta.textContent = data.available
            ? t("vocab.mirror_meta", {
                  entities: data.entity_count,
                  terms: data.term_count,
                  cap: data.term_cap,
                  version: data.version || "?",
                  age: data.created_at ? formatDateTime(data.created_at) : "",
              })
            : t("vocab.mirror_none");
    }

    const list = $("#vocab-terms");
    if (list) {
        const ownChips = own.map(
            (term) =>
                '<span class="chip own" title="' +
                escapeHtml(t("vocab.chip_own")) +
                '">' +
                escapeHtml(term) +
                '<button type="button" class="chip-x" data-vocab-remove="' +
                escapeHtml(term) +
                '">&times;</button></span>'
        );
        const mirroredChips = mirrored.map((term) => {
            const on = selected.has(term.toLowerCase());
            return (
                '<button type="button" class="' +
                (on ? "chip" : "chip capped") +
                '" data-vocab-toggle="' +
                escapeHtml(term) +
                '" title="' +
                escapeHtml(on ? t("vocab.chip_sent") : t("vocab.chip_off")) +
                '">' +
                escapeHtml(term) +
                "</button>"
            );
        });
        list.innerHTML = ownChips.concat(mirroredChips).join("");
    }

    const count = $("#vocab-count");
    if (count) {
        count.textContent = t("vocab.count", {
            own: own.length,
            selected: selected.size,
            cap: data.term_cap,
            mode: isManual ? t("vocab.mode_manual") : t("vocab.mode_auto"),
        });
    }

    // Say so when the active backend throws the prompt away.
    const warn = $("#vocab-backend-warning");
    if (warn) {
        const ignored = data.effective_enabled && !data.backend_supports_prompt;
        warn.hidden = !ignored;
        if (ignored) warn.textContent = t("vocab.backend_ignores");
    }

    const eff = $("#vocab-effective");
    if (eff) {
        eff.textContent = data.effective_enabled
            ? data.effective_prompt || t("vocab.effective_empty")
            : t("vocab.effective_disabled");
    }
}

async function putVocabSelection(payload) {
    try {
        VOCAB_STATE = await api("/api/vocabulary/selection", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        renderVocabularyPanel();
        setStatus(t("vocab.saved"), "ok");
    } catch (err) {
        setStatus(err.message, "err");
    }
}

// Toggling freezes the currently sent set as an explicit selection —
// otherwise the first click would be undone by the automatic "first N"
// rule as soon as the next snapshot arrives.
function toggleMirroredTerm(term) {
    if (!VOCAB_STATE) return;
    const current = new Set(VOCAB_STATE.selected || []);
    if (current.has(term)) current.delete(term);
    else current.add(term);
    putVocabSelection({ terms: Array.from(current) });
}

async function saveOwnTerms(terms) {
    const value = terms.join(", ");
    const form = $("#stt-form");
    if (form && form.stt_vocabulary) form.stt_vocabulary.value = value;
    try {
        await api("/api/settings", {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ stt_vocabulary: value }),
        });
        await loadVocabularyMirror();
        setStatus(t("vocab.saved"), "ok");
    } catch (err) {
        setStatus(err.message, "err");
    }
}

const vocabTermsBox = $("#vocab-terms");
if (vocabTermsBox) {
    vocabTermsBox.addEventListener("click", (e) => {
        const remove = e.target.closest("[data-vocab-remove]");
        if (remove) {
            const term = remove.dataset.vocabRemove;
            const own = (VOCAB_STATE ? VOCAB_STATE.manual_terms || [] : [])
                .filter((x) => x !== term);
            saveOwnTerms(own);
            return;
        }
        const toggle = e.target.closest("[data-vocab-toggle]");
        if (toggle) toggleMirroredTerm(toggle.dataset.vocabToggle);
    });
}

function addOwnTermFromInput() {
    const input = $("#vocab-add-input");
    if (!input) return;
    const term = input.value.trim().replace(/,+$/, "");
    if (!term) return;
    const own = VOCAB_STATE ? VOCAB_STATE.manual_terms || [] : [];
    input.value = "";
    if (own.some((x) => x.toLowerCase() === term.toLowerCase())) return;
    saveOwnTerms(own.concat([term]));
}

const vocabAddBtn = $("#vocab-add-btn");
if (vocabAddBtn) vocabAddBtn.addEventListener("click", addOwnTermFromInput);

const vocabAddInput = $("#vocab-add-input");
if (vocabAddInput) {
    vocabAddInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            addOwnTermFromInput();
        }
    });
}

const vocabAutoBtn = $("#vocab-auto-btn");
if (vocabAutoBtn) {
    vocabAutoBtn.addEventListener("click", () => putVocabSelection({ auto: true }));
}

// -- Recurring canonicalizations, promotable to exact rules ---------
async function loadCanonicalizerHits() {
    const box = $("#canon-learned");
    const list = $("#canon-learned-list");
    if (!box || !list) return;
    let data;
    try {
        data = await api("/api/canonicalizer/hits?limit=15");
    } catch (err) {
        box.hidden = true;
        return;
    }
    const hits = data.hits || [];
    box.hidden = hits.length === 0;
    list.innerHTML = hits
        .map(
            (h) =>
                '<div class="list-item"><div class="row"><span><code>' +
                escapeHtml(h.original) +
                "</code> &rarr; <code>" +
                escapeHtml(h.replacement) +
                '</code> <span class="badge">' +
                h.count +
                '&times;</span></span><button type="button" class="secondary small"' +
                ' data-promote-original="' + escapeHtml(h.original) + '"' +
                ' data-promote-replacement="' + escapeHtml(h.replacement) + '">' +
                escapeHtml(t("canon.promote")) +
                "</button></div></div>"
        )
        .join("");
}

const canonList = $("#canon-learned-list");
if (canonList) {
    canonList.addEventListener("click", async (e) => {
        const btn = e.target.closest("[data-promote-original]");
        if (!btn) return;
        try {
            await api("/api/canonicalizer/promote", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    original: btn.dataset.promoteOriginal,
                    replacement: btn.dataset.promoteReplacement,
                }),
            });
            setStatus(t("canon.promoted"), "ok");
            await loadCanonicalizerHits();
            await loadSettings();
        } catch (err) {
            setStatus(err.message, "err");
        }
    });
}

const canonRefreshBtn = $("#canon-refresh-btn");
if (canonRefreshBtn) canonRefreshBtn.addEventListener("click", loadCanonicalizerHits);

const vocabRefreshBtn = $("#vocab-refresh-btn");
if (vocabRefreshBtn) vocabRefreshBtn.addEventListener("click", loadVocabularyMirror);

// ── Whisper detection (experimental) ───────────────────────────────
const whisperFormEl = $("#whisper-form");
if (whisperFormEl) {
    whisperFormEl.addEventListener("submit", async (e) => {
        e.preventDefault();
        const form = e.target;
        const fb = $("#whisper-feedback");
        const body = {
            enable_whisper_detection: form.enable_whisper_detection.checked,
        };
        if (form.whisper_threshold.value !== "") {
            body.whisper_threshold = parseFloat(form.whisper_threshold.value);
        }
        try {
            await api("/api/settings", {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });
            fb.className = "feedback ok";
            fb.textContent = t("whisper.saved");
            setStatus(t("whisper.saved"), "ok");
        } catch (err) {
            fb.className = "feedback err";
            fb.textContent = err.message;
        }
    });
}

// ── Enrollment coach ───────────────────────────────────────────────
// A tip in the language of the page. The server's own English is for one
// this page does not know yet.
function coachText(finding) {
    const d = finding.detail || {};
    const key = "coach." + finding.code;
    const number = (value) => value == null ? "?" : formatNumber(value, 3);
    const text = t(key, {
        ...d,
        room: roomName(d.satellite_id),
        quality: d.quality_mean == null ? "?" : formatPercent(d.quality_mean),
        distance: number(d.mean_distance), threshold: number(d.threshold),
        older: number(d.older_mean), recent: number(d.recent_mean),
    });
    return text === key ? finding.message : text;
}

async function loadCoach() {
    const list = $("#coach-list");
    if (!list) return;
    let data;
    try {
        data = await api("/api/speakers/coach");
    } catch (err) {
        list.innerHTML = "";
        return;
    }
    const findings = data.findings || [];
    if (!findings.length) {
        list.innerHTML = `<p class="meta">${escapeHtml(
            data.speakers_checked
                ? t("coach.all_good", { n: data.speakers_checked })
                : t("coach.no_speakers")
        )}</p>`;
        return;
    }
    list.innerHTML = findings
        .map((f) => {
            const cls = f.severity === "warn" ? "badge warn" : "badge";
            const label = f.severity === "warn"
                ? t("coach.warn") : t("coach.info");
            return `<div class="list-item"><div class="row">
                <span class="${cls}">${escapeHtml(label)}</span>
                <strong>${escapeHtml(f.speaker)}</strong>
            </div><div class="meta">${escapeHtml(coachText(f))}</div></div>`;
        })
        .join("");
}

const coachRefreshBtn = $("#coach-refresh-btn");
if (coachRefreshBtn) coachRefreshBtn.addEventListener("click", loadCoach);

// ── Enrollment style (normal vs whispered) ─────────────────────────
function updateEnrollStyleHint() {
    const sel = $("#enroll-style");
    const hint = $("#enroll-style-hint");
    if (!sel || !hint) return;
    hint.textContent = sel.value === "whisper"
        ? t("speakers.whisper_hint", { min: 2 })
        : "";
}

const enrollStyleSel = $("#enroll-style");
if (enrollStyleSel) {
    enrollStyleSel.addEventListener("change", updateEnrollStyleHint);
    updateEnrollStyleHint();
}


const recAudioForm = $("#rec-audio-form");
if (recAudioForm) {
    recAudioForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fb = $("#rec-audio-feedback");
        try {
            await api("/api/settings", {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    enable_event_audio: recAudioForm.enable_event_audio.checked,
                    event_audio_keep: parseInt(recAudioForm.event_audio_keep.value || "0", 10),
                }),
            });
            fb.className = "feedback ok";
            fb.textContent = t("settings.saved");
            setTimeout(() => { fb.textContent = ""; fb.className = "feedback"; }, 2500);
        } catch (err) {
            fb.className = "feedback err";
            fb.textContent = err.message;
        }
    });
}

// ── Memory: what the assistants remember ───────────────────────────
//
// Every switch saves at once. `mem.view` says whose entries are listed:
// home, skills, person:3 or agent:conversation.one.

// Of 100 commands two seconds long, how many open the notes: the person's own
// and a stranger's. Measured, see trust_of in murdock/core/memory.py.
const STRICT_RATES = [[84, 36], [62, 7], [41, 1], [22, 1], [9, 0.3]];

const mem = { data: null, choices: null, view: "home", open: null };

const memJson = (method, body) => ({
    method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

async function loadMemory() {
    try {
        mem.data = await api("/api/memory");
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        return;
    }
    renderMemory();
    await loadMemoryChoices();
    renderAccounts();
}

// Only Home Assistant knows these, and it may take a moment.
async function loadMemoryChoices() {
    if (!mem.choices) mem.choices = await api("/api/memory/choices").catch(() => null);
}

// Runs a change, then shows what Murdock made of it.
async function changeMemory(path, options, done = "") {
    try {
        await api("/api/memory" + path, options);
        if (done) setStatus(done, "ok");
        return true;
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        return false;
    } finally {
        await loadMemory();
    }
}

function renderMemory() {
    const { settings, people, learning } = mem.data;
    $("#mem-enabled").checked = settings.enabled;
    $$(".mem-on").forEach((el) => { el.hidden = !settings.enabled; });
    $("#mem-people").innerHTML = people.length
        ? people.map((p) => `<label class="switch">
            <input type="checkbox" data-mem-person="${p.id}"${p.enabled ? " checked" : ""}>
            <span>${escapeHtml(t("mem.person", { name: p.name }))}</span>
        </label>`).join("")
        : `<p class="meta">${escapeHtml(t("mem.no_people"))}</p>`;
    $("#mem-strict").value = settings.strictness;
    renderStrictness();
    $("#mem-thread").checked = settings.thread;
    $("#mem-learning").value = settings.learning;
    $("#mem-learn-more").hidden = settings.learning === "off";
    $("#mem-care").value = settings.care_times;
    const { source, model } = mem.data.ai;
    $("#mem-ai").textContent = source === "homeassistant" ? t("mem.ai_ha")
        : model ? t("mem.ai_api", { model }) : t("mem.ai_unset");
    $("#mem-learn-now").disabled = !(learning.waiting || learning.untidy) || learning.running;
    $("#mem-learn-status").textContent = learnStatus(learning);
    $("#mem-size").value = settings.size;
    renderAccounts();
    renderSuggestions();
    renderMemoryView();
    renderDeleted();
}

function renderStrictness() {
    const step = $("#mem-strict").value;
    $("#mem-strict-name").textContent = t("mem.strict_" + step);
    $("#mem-strict-hint").textContent = t("mem.strict_hint_" + step);
    const [own, strangers] = STRICT_RATES[step];
    $("#mem-strict-rates").textContent = t("mem.strict_rates", {
        own, strangers: strangers < 1 ? t("mem.less_than_one") : strangers,
    });
}

function learnStatus({ waiting, last, untidy }) {
    const parts = [waiting ? t("mem.waiting", { n: waiting }) : t("mem.waiting_none")];
    if (last && last.error) {
        parts.push(t("mem.last_failed", { when: formatAgo(last.at), err: I18N.serverText(last.error) }));
    } else if (last) {
        const n = Object.values(last.changes || {}).reduce((a, b) => a + b, 0);
        parts.push(t(n ? "mem.last" : "mem.last_none", { when: formatAgo(last.at), n }));
        if (untidy && !waiting) parts.push(t("mem.untidy"));
    }
    return parts.join(" ");
}

function renderTasks() {
    const chosen = mem.data.settings.ai_task;
    const tasks = mem.choices ? mem.choices.tasks : [];
    const listed = tasks.some((task) => task.id === chosen) || !chosen
        ? tasks : [...tasks, { id: chosen, name: chosen }];
    $("#mem-task").innerHTML = [{ id: "", name: t("mem.task_default") }, ...listed]
        .map((task) => `<option value="${escapeHtml(task.id)}">${escapeHtml(task.name)}</option>`).join("");
    $("#mem-task").value = chosen;
    const hint = $("#mem-task-hint");
    const missing = mem.choices && mem.choices.reachable && !tasks.length;
    hint.className = missing ? "meta warn" : "meta";
    hint.textContent = t(missing ? "mem.task_missing" : "mem.task_hint");
}

function renderAccounts() {
    const users = mem.choices ? mem.choices.users : [];
    $("#mem-accounts").innerHTML = users.length && CACHED_SPEAKERS.length ? `
        <h3>${escapeHtml(t("mem.accounts"))}</h3>
        <p class="meta">${escapeHtml(t("mem.accounts_hint"))}</p>
        ${CACHED_SPEAKERS.map((s) => `<label class="mem-account">
            <span>${escapeHtml(s.name)}</span>
            <select data-mem-account="${s.id}">
                <option value="">${escapeHtml(t("mem.account_none"))}</option>
                ${[...users, ...(s.ha_user_id && !users.some((u) => u.id === s.ha_user_id)
                    ? [{ id: s.ha_user_id, name: s.ha_user_id }] : [])]
                    .map((u) => `<option value="${escapeHtml(u.id)}"${u.id === s.ha_user_id ? " selected" : ""}>${escapeHtml(u.name)}</option>`).join("")}
            </select>
        </label>`).join("")}` : "";
}

// Who or what an entry is about, in words.
function memOwner(e) {
    if (e.kind === "skill") return t("mem.skills");
    if (e.kind === "character") {
        const agent = mem.data.agents.find((a) => a.id === e.agent);
        return t("mem.character_of", { name: agent ? agent.name : e.agent });
    }
    const person = mem.data.people.find((p) => p.id === e.speaker_id);
    if (!person) return t("mem.household");
    return e.kind === "style" ? t("mem.style_of", { name: person.name }) : person.name;
}

function memText(e) {
    return e.title ? `<b>${escapeHtml(e.title)}</b>${e.cue ? ": " + escapeHtml(e.cue) : ""}` : escapeHtml(e.text);
}

function memIn(view, e) {
    const [kind, id] = [view.split(":")[0], view.slice(view.indexOf(":") + 1)];
    if (kind === "person") return String(e.speaker_id) === id;
    if (kind === "agent") return e.kind === "character" && e.agent === id;
    if (kind === "skills") return e.kind === "skill";
    return e.kind === "note" && e.speaker_id === null;
}

function renderMemoryView() {
    const { people, agents, entries, limits } = mem.data;
    const options = [["home", t("mem.household")],
        ...people.map((p) => ["person:" + p.id, p.name]),
        ["skills", t("mem.skills")],
        ...agents.map((a) => ["agent:" + a.id, t("mem.character_of", { name: a.name })])];
    if (!options.some(([id]) => id === mem.view)) mem.view = "home";
    $("#mem-view").innerHTML = options.map(([id, name]) => {
        const n = entries.filter((e) => memIn(id, e)).length;
        return `<option value="${escapeHtml(id)}">${escapeHtml(name)}${n ? ` (${n})` : ""}</option>`;
    }).join("");
    $("#mem-view").value = mem.view;

    const wanted = $("#mem-search").value.trim().toLocaleLowerCase();
    const shown = entries.filter((e) => wanted
        ? `${e.title || ""} ${e.cue || ""} ${e.text}`.toLocaleLowerCase().includes(wanted)
        : memIn(mem.view, e));
    shown.sort((a, b) => b.pinned - a.pinned || b.updated_at - a.updated_at);
    $("#mem-list").innerHTML = shown.length
        ? shown.map((e) => renderMemoryEntry(e, Boolean(wanted))).join("")
        : `<p class="empty">${escapeHtml(t(wanted ? "mem.not_found" : "mem.empty"))}</p>`;
    const kind = memKinds(mem.view)[0];
    const many = entries.filter((e) => memIn(mem.view, e) && e.kind === kind).length;
    $("#mem-count").textContent = wanted ? "" : t("mem.count_" + kind, { n: many, max: limits.entries[kind] });
    $("#mem-tools").hidden = Boolean(wanted);
    const others = agents.filter((a) => "agent:" + a.id !== mem.view);
    $("#mem-move").hidden = Boolean(wanted) || !mem.view.startsWith("agent:") || !shown.length || !others.length;
    $("#mem-move-to").innerHTML = others
        .map((a) => `<option value="${escapeHtml(a.id)}">${escapeHtml(t("mem.move_to", { name: a.name }))}</option>`).join("");
}

// What can be added in a view; the first one is what the count is about.
function memKinds(view) {
    if (view.startsWith("person:")) return ["note", "style"];
    if (view.startsWith("agent:")) return ["character"];
    return [view === "skills" ? "skill" : "note"];
}

// The day as a date field wants it, in local time.
function isoDay(unixSec) {
    const d = new Date(unixSec * 1000);
    return [d.getFullYear(), d.getMonth() + 1, d.getDate()].map((n) => String(n).padStart(2, "0")).join("-");
}

function formatLastDay(unixSec) {
    return new Date(unixSec * 1000).toLocaleDateString(I18N.locale(), { day: "numeric", month: "long" });
}

function renderMemoryEntry(e, withOwner) {
    const facts = [
        withOwner || e.kind === "style" ? memOwner(e) : "",
        e.pinned ? t("mem.pinned") : "",
        e.expires_at ? t("mem.until_day", { day: formatLastDay(e.expires_at) }) : "",
        t("mem.source_" + e.source),
        formatAgo(e.updated_at),
        e.uses ? t("mem.uses", { n: e.uses }) : "",
    ].filter(Boolean).join(" · ");
    return `<details class="fold" data-mem-entry="${e.id}"${mem.open === e.id ? " open" : ""}>
        <summary><div class="entry">
            <span class="entry-main">
                <span class="entry-title">${memText(e)}</span>
                <span class="entry-sub">${escapeHtml(facts)}</span>
            </span>
            <span class="entry-trail">${icon("down")}</span>
        </div></summary>
        <form class="fold-body" data-mem-edit="${e.id}">
            ${memFields(e.kind, e)}
            <div class="row">
                <button type="submit">${escapeHtml(t("generic.save"))}</button>
                <button type="button" class="secondary" data-mem-pin="${e.id}">${escapeHtml(t(e.pinned ? "mem.unpin" : "mem.pin"))}</button>
                <button type="button" class="danger" data-mem-delete="${e.id}">${escapeHtml(t("mem.delete"))}</button>
            </div>
        </form>
    </details>`;
}

function memFields(kind, e = {}) {
    const { limits } = mem.data;
    const text = `<textarea name="text" required rows="${kind === "skill" ? 5 : 2}" maxlength="${limits.text[kind]}">${escapeHtml(e.text || "")}</textarea>`;
    if (kind !== "skill") {
        return `<label><span>${escapeHtml(t("mem.text_" + kind))}</span>${text}</label>${kind === "note"
            ? `<label><span>${escapeHtml(t("mem.until"))}</span>
                <input type="date" name="until" value="${e.expires_at ? isoDay(e.expires_at) : ""}"></label>` : ""}`;
    }
    return `<label><span>${escapeHtml(t("mem.skill_name"))}</span>
            <input type="text" name="title" required maxlength="${limits.title}" value="${escapeHtml(e.title || "")}"></label>
        <label><span>${escapeHtml(t("mem.skill_cue"))}</span>
            <input type="text" name="cue" maxlength="${limits.cue}" value="${escapeHtml(e.cue || "")}"></label>
        <label><span>${escapeHtml(t("mem.text_skill"))}</span>${text}</label>`;
}

function showMemoryForm(kind = "") {
    const kinds = memKinds(mem.view);
    const chosen = kinds.includes(kind) ? kind : kinds[0];
    const form = $("#mem-add");
    form.innerHTML = `
        ${kinds.length > 1 ? `<label><span>${escapeHtml(t("mem.kind"))}</span><select name="kind">
            ${kinds.map((k) => `<option value="${k}"${k === chosen ? " selected" : ""}>${escapeHtml(t("mem.kind_" + k))}</option>`).join("")}
        </select></label>` : `<input type="hidden" name="kind" value="${chosen}">`}
        ${memFields(chosen)}
        <div class="row">
            <button type="submit">${escapeHtml(t("generic.save"))}</button>
            <button type="button" class="secondary" data-mem-cancel>${escapeHtml(t("speakers.cancel"))}</button>
        </div>`;
    form.hidden = false;
}

function hideMemoryForm() {
    $("#mem-add").hidden = true;
    $("#mem-add").innerHTML = "";
}

function renderSuggestions() {
    const { suggestions, entries } = mem.data;
    $("#mem-suggestions").hidden = !suggestions.length || !mem.data.settings.enabled;
    $("#mem-suggestion-list").innerHTML = suggestions.map((s) => {
        const old = entries.find((e) => e.id === s.replaces);
        return `<div class="fold-body">
            <p><span class="entry-title">${memText(s)}</span>
            <span class="entry-sub">${escapeHtml(memOwner(s))}${s.expires_at
                ? " · " + escapeHtml(t("mem.until_day", { day: formatLastDay(s.expires_at) })) : ""}${old
                ? " · " + escapeHtml(t("mem.instead_of", { text: old.title || old.text })) : ""}</span></p>
            ${s.title ? `<p class="meta mem-steps">${escapeHtml(s.text)}</p>` : ""}
            <div class="row">
                <button type="button" class="small" data-mem-accept="${s.id}">${escapeHtml(t("mem.accept"))}</button>
                <button type="button" class="secondary small" data-mem-refuse="${s.id}">${escapeHtml(t("mem.refuse"))}</button>
            </div>
        </div>`;
    }).join("");
}

function renderDeleted() {
    const { deleted } = mem.data;
    $("#mem-deleted").innerHTML = deleted.length ? `
        <h3>${escapeHtml(t("mem.deleted"))}</h3>
        <p class="meta">${escapeHtml(t("mem.deleted_hint"))}</p>
        ${deleted.map((e) => `<div class="mem-deleted">
            <span>${memText(e)}<br><small class="meta">${escapeHtml(memOwner(e))} · ${escapeHtml(formatAgo(e.deleted_at))}</small></span>
            <button type="button" class="icon-btn" data-mem-restore="${e.id}" aria-label="${escapeHtml(t("mem.restore"))}" title="${escapeHtml(t("mem.restore"))}">${icon("undo")}</button>
            <button type="button" class="icon-btn" data-mem-erase="${e.id}" aria-label="${escapeHtml(t("mem.erase"))}" title="${escapeHtml(t("mem.erase"))}">${icon("trash")}</button>
        </div>`).join("")}` : "";
}

const saveMemorySetting = (body) => changeMemory("/settings", memJson("PATCH", body));

$("#mem-enabled").addEventListener("change", (ev) => saveMemorySetting({ enabled: ev.target.checked }));
$("#mem-strict").addEventListener("input", renderStrictness);
$("#mem-strict").addEventListener("change", (ev) => saveMemorySetting({ strictness: Number(ev.target.value) }));
$("#mem-thread").addEventListener("change", (ev) => saveMemorySetting({ thread: ev.target.checked }));
$("#mem-learning").addEventListener("change", (ev) => saveMemorySetting({ learning: ev.target.value }));
$("#mem-care").addEventListener("change", (ev) => saveMemorySetting({ care_times: Number(ev.target.value) }));
$("#mem-size").addEventListener("change", (ev) => saveMemorySetting({ size: ev.target.value }));
$("#mem-search").addEventListener("input", renderMemoryView);
$("#mem-view").addEventListener("change", (ev) => {
    mem.view = ev.target.value;
    $("#mem-search").value = "";
    hideMemoryForm();
    renderMemoryView();
});
$("#mem-add-btn").addEventListener("click", () => showMemoryForm());
$("#mem-learn-now").addEventListener("click", async (ev) => {
    ev.target.disabled = true;
    $("#mem-learn-status").textContent = t("mem.learning");
    await changeMemory("/learn", { method: "POST" });
});
$("#mem-move-btn").addEventListener("click", () => {
    const target = $("#mem-move-to").value;
    const source = mem.view.slice("agent:".length);
    mem.view = "agent:" + target;
    changeMemory("/character/move", memJson("POST", { source, target }), t("mem.moved"));
});

$("#memory").addEventListener("change", async (ev) => {
    const { memPerson, memAccount } = ev.target.dataset;
    if (memPerson) await changeMemory("/people/" + memPerson, memJson("PUT", { enabled: ev.target.checked }));
    if (memAccount) {
        const user = ev.target.value;
        try {
            await api("/api/speakers/" + memAccount, memJson("PATCH",
                user ? { ha_user_id: user } : { clear_ha_user_id: true }));
        } catch (err) {
            setStatus(t("generic.error", { err: err.message }), "err");
        }
        await loadSpeakers();
        renderAccounts();
    }
    if (ev.target.name === "kind") showMemoryForm(ev.target.value);
});

$("#memory").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    const d = btn.dataset;
    if ("memCancel" in d) hideMemoryForm();
    if (d.memPin) {
        const entry = mem.data.entries.find((e) => String(e.id) === d.memPin);
        changeMemory("/entries/" + d.memPin, memJson("PATCH", { pinned: !entry.pinned }));
    }
    if (d.memDelete) changeMemory("/entries/" + d.memDelete, { method: "DELETE" }, t("mem.deleted_toast"));
    if (d.memRefuse) changeMemory("/entries/" + d.memRefuse + "/refuse", { method: "POST" });
    if (d.memErase && confirm(t("mem.erase_confirm"))) {
        changeMemory("/entries/" + d.memErase + "?erase=true", { method: "DELETE" });
    }
    if (d.memRestore) changeMemory("/entries/" + d.memRestore + "/restore", { method: "POST" }, t("mem.restored"));
    if (d.memAccept) changeMemory("/entries/" + d.memAccept + "/accept", { method: "POST" });
});

// Which row is open survives a reload of the list.
$("#mem-list").addEventListener("toggle", (ev) => {
    const id = Number(ev.target.dataset.memEntry);
    if (ev.target.open) mem.open = id;
    else if (mem.open === id) mem.open = null;
}, true);

$("#memory").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const form = ev.target;
    const body = Object.fromEntries(new FormData(form));
    if (form.dataset.memEdit) {
        mem.open = null;
        await changeMemory("/entries/" + form.dataset.memEdit, memJson("PATCH", body), t("mem.saved"));
        return;
    }
    const [what, id] = [mem.view.split(":")[0], mem.view.slice(mem.view.indexOf(":") + 1)];
    if (what === "person") body.speaker_id = Number(id);
    if (what === "agent") body.agent = id;
    if (await changeMemory("/entries", memJson("POST", body), t("mem.saved"))) hideMemoryForm();
});

// ── Murdock's own AI ───────────────────────────────────────────────

const AI_SERVICES = {
    OpenRouter: "https://openrouter.ai/api/v1",
    OpenAI: "https://api.openai.com/v1",
    "Google Gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    Anthropic: "https://api.anthropic.com/v1",
    Ollama: "http://homeassistant.local:11434/v1",
};
const AI_PURPOSES = {
    "Gedächtnis": "memory", Briefing: "briefing", "Hörfehler": "hearing",
    Gesundheitscheck: "check", Test: "test",
};

async function loadAi() {
    try {
        const [status, memory] = await Promise.all([api("/api/ai"), api("/api/memory")]);
        mem.data = memory;
        renderAi(status);
        fillAiForm(status);
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        return;
    }
    renderTasks();
    await loadMemoryChoices();
    renderTasks();
}

function renderAi(status) {
    const direct = status.source === "api";
    $("#ai-source").value = status.source;
    $("#ai-ha").hidden = direct;
    $("#ai-test-row").hidden = direct;
    $("#ai-api").hidden = !direct;
    $("#ai-key-hint").textContent = t(status.key_set ? "ai.key_set" : "ai.key_none");
    $("#ai-key-clear").hidden = !status.key_set;
    $("#ai-limit").value = status.daily_tokens;
    $("#ai-used").textContent = t("ai.used", {
        tokens: formatNumber(status.tokens_24h), n: status.calls_24h });
    const last = status.last;
    const purpose = last && AI_PURPOSES[last.purpose];
    $("#ai-last").textContent = last ? t(last.error ? "ai.last_failed" : "ai.last", {
        purpose: purpose ? t("ai.purpose_" + purpose) : last.purpose,
        when: formatAgo(last.created_at), err: I18N.serverText(last.error),
    }) : "";
}

// Only when the page opens and after saving: not over what is being typed.
function fillAiForm(status) {
    const form = $("#ai-api");
    const known = Object.entries(AI_SERVICES).find(([, url]) => url === status.base_url);
    $("#ai-provider").innerHTML = [...Object.keys(AI_SERVICES), ""]
        .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name || t("ai.other"))}</option>`).join("");
    $("#ai-provider").value = known ? known[0] : status.base_url ? "" : "OpenRouter";
    form.base_url.value = status.base_url || AI_SERVICES.OpenRouter;
    form.model.value = status.model || "";
    form.api_key.value = "";
}

async function saveAi(body) {
    try {
        const status = await api("/api/ai/settings", memJson("PATCH", body));
        renderAi(status);
        return status;
    } catch (err) {
        showAiResult(err.message, "err");
        return null;
    }
}

function showAiResult(text, kind = "") {
    $("#ai-feedback").className = kind ? "feedback " + kind : "meta";
    $("#ai-feedback").textContent = text;
}

async function testAi() {
    showAiResult(t("ai.testing"));
    try {
        const status = await api("/api/ai/test", { method: "POST" });
        renderAi(status);
        showAiResult(t("ai.works", { time: formatMs(status.last.ms, 1) }), "ok");
    } catch (err) {
        showAiResult(err.message, "err");
        api("/api/ai").then(renderAi).catch(() => {});
    }
}

$("#ai-source").addEventListener("change", (ev) => {
    showAiResult("");
    saveAi({ source: ev.target.value });
});
$("#ai-provider").addEventListener("change", (ev) => {
    const field = $("#ai-api").base_url;
    field.value = AI_SERVICES[ev.target.value] || "";
    if (!field.value) field.focus();
});
$("#ai-limit").addEventListener("change", (ev) => {
    if (ev.target.value !== "") saveAi({ daily_tokens: Number(ev.target.value) });
});
$("#ai-key-clear").addEventListener("click", () => saveAi({ clear_key: true }));
$("#ai-test").addEventListener("click", testAi);
$("#ai-api").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const status = await saveAi(Object.fromEntries(new FormData(ev.target)));
    if (!status) return;
    fillAiForm(status);
    await testAi();
});
$("#mem-task").addEventListener("change", async (ev) => {
    showAiResult("");
    try {
        await api("/api/memory/settings", memJson("PATCH", { ai_task: ev.target.value }));
    } catch (err) {
        showAiResult(err.message, "err");
    }
});

// ── The daily health check ─────────────────────────────────────────

async function loadCheckup() {
    try {
        renderCheckup(await api("/api/checkup"));
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
}

function renderCheckup({ mode, reports }) {
    const [latest, ...older] = reports;
    $("#check-mode").value = mode;
    $("#check-latest").innerHTML = latest ? renderReport(latest)
        : `<p class="empty">${escapeHtml(t("check.never"))}</p>`;
    $("#check-older").hidden = !older.length;
    $("#check-older-list").innerHTML = older.map(renderReport).join("");
}

function findingText(f) {
    const inMs = typeof f.ms === "number";
    const text = t("health." + f.key, {
        ...f, ms: formatMs(f.ms, 1), error: I18N.serverText(f.error),
    });
    if (!f.usual) return text;
    return text + " " + t(inMs ? "health.usual_ms" : "health.usual_n", {
        usual: inMs ? formatMs(f.usual, 1) : formatNumber(f.usual, f.usual < 10 ? 1 : 0),
    });
}

function renderReport(r) {
    const { today, before } = r;
    const share = (part) => part.commands ? formatPercent(part.recognised / part.commands) : "–";
    const both = (now, usual) => usual ? t("check.usual", { now, usual }) : now;
    const wait = (part) => part.answer_ms.p50 === null ? "" : formatMs(part.answer_ms.p50, 1);
    const rows = [
        [t("check.commands"), String(today.commands)],
        [t("check.recognised"), both(share(today), before.commands ? share(before) : "")],
        [t("check.nothing_said"), String(today.nothing_said)],
        ...(wait(today) ? [[t("check.answer"), both(wait(today), wait(before))]] : []),
        ...Object.entries(today.wake_words).map(([word, n]) =>
            [t("check.word", { word }), t("check.word_sub", n)]),
    ];
    const findings = r.findings.map((f) => `<li>
        <span class="state ${f.level === "warn" ? "warn" : ""}"></span>
        <span>${escapeHtml(findingText(f))}</span></li>`).join("");
    return `<div class="report">
        <h2>${escapeHtml(t("check.title", { when: formatDateTime(r.at) }))}</h2>
        ${r.summary ? `<p class="mem-steps">${escapeHtml(r.summary)}</p>` : ""}
        ${r.summary_error ? `<p class="meta">${escapeHtml(t("check.no_words", { err: I18N.serverText(r.summary_error) }))}</p>` : ""}
        ${findings ? `<ul class="findings">${findings}</ul>`
            : r.summary ? "" : `<p>${escapeHtml(t("check.fine"))}</p>`}
        <dl class="facts">${rows.map(([name, value]) =>
            `<dt>${escapeHtml(name)}</dt><dd>${escapeHtml(value)}</dd>`).join("")}</dl>
    </div>`;
}

async function changeCheckup(path, options) {
    try {
        renderCheckup(await api("/api/checkup" + path, options));
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
}

$("#check-mode").addEventListener("change", (ev) =>
    changeCheckup("/settings", memJson("PATCH", { mode: ev.target.value })));
$("#check-now").addEventListener("click", async (ev) => {
    ev.target.disabled = true;
    $("#check-status").textContent = t("check.running");
    await changeCheckup("/run", { method: "POST" });
    $("#check-status").textContent = "";
    ev.target.disabled = false;
});

// ── Hearing mistakes ───────────────────────────────────────────────

async function changeHearing(path = "", options = undefined) {
    try {
        renderHearing(await api("/api/hearing" + path, options));
        return true;
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        renderHearing(await api("/api/hearing").catch(() => null));
        return false;
    }
}

const loadHearing = () => changeHearing();

function renderHearing(data) {
    if (!data) return;
    const { last, suggestions } = data;
    $("#hear-weekly").checked = data.weekly;
    $("#hear-run").disabled = data.running;
    $("#hear-status").textContent = data.running ? t("hear.running")
        : !last ? "" : last.error
            ? t("mem.last_failed", { when: formatAgo(last.at), err: I18N.serverText(last.error) })
            : t(last.found ? "hear.last" : "hear.last_nothing", { when: formatAgo(last.at), n: last.commands });
    // What waits for an answer is not left folded away.
    if (suggestions.length) setFolded($("#hear-card"), false);
    $("#hear-list").innerHTML = suggestions.map((s) => `<div class="fold-body wraps">
        <p><span class="entry-title">${escapeHtml(t("hear.rule", { wrong: s.wrong, right: s.right }))}</span>
        <span class="entry-sub">${escapeHtml(t(s.count > 1 ? "hear.count" : "hear.count_one", { n: s.count }))}</span></p>
        ${s.examples.map((e) => `<p class="meta">${escapeHtml(e.before)}<br>→ ${escapeHtml(e.after)}</p>`).join("")}
        <div class="row">
            <button type="button" class="small" data-hear-accept="${s.id}">${escapeHtml(t("mem.accept"))}</button>
            <button type="button" class="secondary small" data-hear-refuse="${s.id}">${escapeHtml(t("mem.refuse"))}</button>
        </div>
    </div>`).join("");
}

$("#hear-weekly").addEventListener("change", (ev) =>
    changeHearing("/settings", memJson("PATCH", { weekly: ev.target.checked })));
$("#hear-run").addEventListener("click", async () => {
    $("#hear-run").disabled = true;
    $("#hear-status").textContent = t("hear.running");
    await changeHearing("/run", { method: "POST" });
});
$("#hear-list").addEventListener("click", async (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    const { hearAccept, hearRefuse } = btn.dataset;
    if (hearRefuse) await changeHearing(`/suggestions/${hearRefuse}/refuse`, { method: "POST" });
    if (hearAccept && await changeHearing(`/suggestions/${hearAccept}/accept`, { method: "POST" })) {
        setStatus(t("hear.accepted"), "ok");
        // The form above shows the list, and would save the old one.
        await loadSettings();
    }
});

// ── The briefing ───────────────────────────────────────────────────

const brief = { data: null, choices: null };
const BRIEF_KINDS = ["calendar", "todo", "person", "weather"];

async function loadBriefing() {
    try {
        renderBriefing(await api("/api/briefing"));
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        return;
    }
    await loadBriefingChoices();
}

// Names come from Home Assistant, which may take a moment.
async function loadBriefingChoices() {
    brief.choices = await api("/api/briefing/choices").catch(() => brief.choices);
    renderBriefingSources();
}

async function changeBriefing(path, options) {
    try {
        renderBriefing(await api("/api/briefing" + path, options));
        return true;
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        renderBriefing(await api("/api/briefing").catch(() => brief.data));
        return false;
    }
}

const briefAudiences = () => [["home", t("brief.for_home")], ["all", t("brief.for_all")],
    ...CACHED_SPEAKERS.map((s) => [String(s.id), t("brief.for_person", { name: s.name })])];

function renderBriefing(data) {
    brief.data = data;
    $("#brief-room").checked = data.room;
    $("#brief-enabled").checked = data.enabled;
    $$(".brief-on").forEach((el) => { el.hidden = !data.enabled; });
    $("#brief-times").value = data.times;
    $("#brief-hours").textContent = t("brief.hours", { hours: data.hours.join(", ") });
    if (document.activeElement !== $("#brief-wish")) $("#brief-wish").value = data.wish;
    $("#brief-history").checked = data.history;
    renderBriefingSources();

    const names = Object.fromEntries(briefAudiences());
    $("#brief-lines").innerHTML = data.lines.map((line) => `<div class="mem-deleted">
        <span>${escapeHtml(line.text)}<br><small class="meta">${escapeHtml([
            names[line.audience], t("brief.until", { when: formatUntil(line.until) })].filter(Boolean).join(" · "))}</small></span>
        <button type="button" class="icon-btn" data-brief-line="${line.id}" aria-label="${escapeHtml(t("mem.delete"))}" title="${escapeHtml(t("mem.delete"))}">${icon("trash")}</button>
    </div>`).join("") || `<p class="empty">${escapeHtml(t("brief.none"))}</p>`;
    $("#brief-run").disabled = data.running;
    $("#brief-status").textContent = data.running ? t("brief.running")
        : !data.last ? "" : data.last.error
            ? t("mem.last_failed", { when: formatAgo(data.last.at), err: I18N.serverText(data.last.error) })
            : t("brief.last", { when: formatAgo(data.last.at), n: data.last.facts });
}

function formatUntil(unixSec) {
    const sameDay = new Date(unixSec * 1000).toDateString() === new Date().toDateString();
    return sameDay ? formatClock(unixSec) : new Date(unixSec * 1000).toLocaleString(I18N.locale(), {
        weekday: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
}

function renderBriefingSources() {
    if (!brief.data) return;
    const { sources, last } = brief.data;
    const { choices = [], others = [], reachable = true } = brief.choices || {};
    const names = Object.fromEntries([...choices, ...others].map((c) => [c.id, c.name]));
    const missing = (last && last.missing) || [];
    const audiences = briefAudiences();
    $("#brief-sources").innerHTML = Object.entries(sources).map(([id, audience]) => `<div class="brief-source">
        <span>${escapeHtml(names[id] || id)}${missing.includes(id)
            ? `<br><small class="meta warn">${escapeHtml(t("brief.missing"))}</small>`
            : BRIEF_KINDS.includes(id.split(".")[0])
                ? ` <small class="meta">${escapeHtml(t("brief.kind_" + id.split(".")[0]))}</small>` : ""}</span>
        <select data-brief-source="${escapeHtml(id)}" aria-label="${escapeHtml(t("brief.for", { name: names[id] || id }))}">
            ${audiences.map(([value, name]) => `<option value="${value}"${value === audience ? " selected" : ""}>${escapeHtml(name)}</option>`).join("")}
        </select>
        <button type="button" class="icon-btn" data-brief-remove="${escapeHtml(id)}" aria-label="${escapeHtml(t("brief.remove", { name: names[id] || id }))}" title="${escapeHtml(t("brief.remove", { name: names[id] || id }))}">${icon("close")}</button>
    </div>`).join("");

    const groups = BRIEF_KINDS.map((domain) => [domain,
        choices.filter((c) => c.id.startsWith(domain + ".") && !(c.id in sources))]);
    $("#brief-add").innerHTML = `<option value="">${escapeHtml(t(reachable ? "brief.add" : "brief.unreachable"))}</option>`
        + groups.filter(([, found]) => found.length).map(([domain, found]) =>
            `<optgroup label="${escapeHtml(t("brief.group_" + domain))}">${found.map((c) =>
                `<option value="${escapeHtml(c.id)}">${escapeHtml(c.name)}</option>`).join("")}</optgroup>`).join("");
}

// New things are for those who live here until somebody says otherwise.
async function addBriefingSource(id) {
    if (await changeBriefing("/source", memJson("PUT", { entity_id: id, audience: "home" }))) {
        await loadBriefingChoices();
    }
}

let briefSearch = 0;
async function findForBriefing() {
    const wanted = $("#brief-find").value.trim();
    const mine = ++briefSearch;
    if (wanted.length < 2) {
        $("#brief-found").innerHTML = "";
        return;
    }
    await new Promise((done) => { setTimeout(done, 300); });
    if (mine !== briefSearch) return;
    const answer = await api("/api/briefing/find?q=" + encodeURIComponent(wanted)).catch(() => ({ found: [] }));
    if (mine !== briefSearch) return;
    const found = answer.found.filter((f) => !(f.id in brief.data.sources)).slice(0, 8);
    $("#brief-found").innerHTML = found.map((f) => `<button type="button" class="secondary small" data-brief-add="${escapeHtml(f.id)}" title="${escapeHtml(f.id)}">${icon("plus")}<span>${escapeHtml(f.name)}</span></button>`).join("")
        || `<span class="meta">${escapeHtml(t("mem.not_found"))}</span>`;
}

const saveBriefing = (body) => changeBriefing("/settings", memJson("PATCH", body));

async function runBriefing() {
    $("#brief-run").disabled = true;
    $("#brief-status").textContent = t("brief.running");
    await changeBriefing("/run", { method: "POST" });
}

$("#brief-room").addEventListener("change", (ev) => saveBriefing({ room: ev.target.checked }));
$("#brief-enabled").addEventListener("change", (ev) => saveBriefing({ enabled: ev.target.checked }));
$("#brief-times").addEventListener("change", (ev) => saveBriefing({ times: Number(ev.target.value) }));
$("#brief-wish").addEventListener("change", (ev) => saveBriefing({ wish: ev.target.value }));
$("#brief-history").addEventListener("change", (ev) => saveBriefing({ history: ev.target.checked }));
$("#brief-run").addEventListener("click", runBriefing);
$("#brief-find").addEventListener("input", findForBriefing);
$("#brief-add").addEventListener("change", (ev) => { if (ev.target.value) addBriefingSource(ev.target.value); });
$("#brief-sources").addEventListener("change", (ev) => {
    const id = ev.target.dataset.briefSource;
    if (id) changeBriefing("/source", memJson("PUT", { entity_id: id, audience: ev.target.value }));
});
$("#briefing").addEventListener("click", async (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    const { briefAdd, briefRemove, briefLine } = btn.dataset;
    if (briefAdd) {
        await addBriefingSource(briefAdd);
        $("#brief-find").value = "";
        findForBriefing();
    }
    if (briefRemove) changeBriefing("/source", memJson("PUT", { entity_id: briefRemove }));
    if (briefLine) changeBriefing("/lines/" + briefLine, { method: "DELETE" });
});

// ── The message board ──────────────────────────────────────────────

async function loadBoard() {
    try {
        renderBoard(await api("/api/board"));
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
    }
}

function renderBoard({ enabled, maintainer, names, messages }) {
    const texts = new Map(messages.map((m) => [m.id, m.text]));
    const nameOf = (id) => id === "user" ? t("board.you") : names[id] || id;
    const line = (m) => [
        t("board.from_to", { from: m.sender === "user" ? t("board.you_from") : nameOf(m.sender), to: nameOf(m.recipient) }),
        m.reply_to && texts.has(m.reply_to) ? t("board.reply_to", { text: texts.get(m.reply_to) }) : "",
        m.speaker ? t("board.only", { name: m.speaker }) : "",
        formatAgo(m.created_at),
    ].filter(Boolean).join(" · ");
    const open = messages.filter((m) => !m.closed_at);
    const closed = messages.filter((m) => m.closed_at);

    $("#board-enabled").checked = enabled;
    $("#board-maintainer").value = maintainer;
    $$(".board-on").forEach((el) => { el.hidden = !enabled; });
    $("#board-open").innerHTML = open.map((m) => `<details class="fold">
        <summary><div class="entry">
            <span class="entry-main">
                <span class="entry-title">${escapeHtml(m.text)}</span>
                <span class="entry-sub">${escapeHtml(line(m))}</span>
            </span>
            <span class="entry-trail">${icon("down")}</span>
        </div></summary>
        <form class="fold-body" data-board-close="${m.id}">
            <label><span>${escapeHtml(t("board.answer"))}</span>
                <textarea name="answer" rows="2" maxlength="400"></textarea></label>
            <div class="row">
                <button type="submit">${escapeHtml(t("board.close"))}</button>
                <button type="button" class="danger" data-board-delete="${m.id}">${escapeHtml(t("board.delete"))}</button>
            </div>
        </form>
    </details>`).join("") || `<p class="empty">${escapeHtml(t("board.none"))}</p>`;
    $("#board-done").hidden = !closed.length;
    $("#board-closed").innerHTML = closed.map((m) => `<div class="mem-deleted">
        <span>${escapeHtml(m.text)}<br><small class="meta">${escapeHtml(line(m))}</small></span>
        <button type="button" class="icon-btn" data-board-delete="${m.id}" aria-label="${escapeHtml(t("board.delete"))}" title="${escapeHtml(t("board.delete"))}">${icon("trash")}</button>
    </div>`).join("");

    const form = $("#board-write");
    const options = (pairs, chosen) => pairs.map(([id, name]) =>
        `<option value="${escapeHtml(id)}"${String(id) === chosen ? " selected" : ""}>${escapeHtml(name)}</option>`).join("");
    form.recipient.innerHTML = options(
        Object.entries(names).filter(([id]) => !["user", "murdock", "default"].includes(id)), form.recipient.value);
    form.speaker_id.innerHTML = options(
        [["", t("board.everybody")], ...CACHED_SPEAKERS.map((s) => [s.id, t("board.only", { name: s.name })])],
        form.speaker_id.value);
}

async function changeBoard(path, options, done = "") {
    try {
        await api("/api/board" + path, options);
        if (done) setStatus(done, "ok");
        return true;
    } catch (err) {
        setStatus(t("generic.error", { err: err.message }), "err");
        return false;
    } finally {
        await loadBoard();
    }
}

$("#board-enabled").addEventListener("change", (ev) =>
    changeBoard("/settings", memJson("PATCH", { enabled: ev.target.checked })));
$("#board-maintainer").addEventListener("change", (ev) => {
    const maintainer = ev.target.value.trim();
    if (maintainer) changeBoard("/settings", memJson("PATCH", { maintainer }));
    else loadBoard();
});
$("#board").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-board-delete]");
    if (btn) changeBoard("/" + btn.dataset.boardDelete, { method: "DELETE" });
});
$("#board").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const form = ev.target;
    const body = Object.fromEntries(new FormData(form));
    if (form.dataset.boardClose) {
        await changeBoard(`/${form.dataset.boardClose}/close`, memJson("POST", {
            answer: body.answer.trim() || null, by: "user" }));
        return;
    }
    const left = await changeBoard("", memJson("POST", {
        ...body, sender: "user", speaker_id: body.speaker_id ? Number(body.speaker_id) : null,
    }), t("board.left"));
    if (left) form.text.value = "";
});

// --- Start ------------------------------------------------------------------
//
// Last in the file: everything the pages use is defined by now.

initMicAvailability();
initFolding();
// People and rooms first: every page draws their names.
Promise.all([loadSpeakers(), loadSatelliteNames()]).finally(showPage);
loadReviewCount();
api("/api/health")
    .then((h) => $$("[data-app-version]").forEach((el) => { el.textContent = "Murdock " + h.version; }))
    .catch((err) => setStatus(t("health.failed", { err: err.message }), "err"));
