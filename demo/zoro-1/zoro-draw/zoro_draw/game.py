"""Room state machine. No networking here: server.py feeds it messages and timer expiries.

Phases: lobby -> drawing -> (decoys, decoy mode only) -> judging -> reveal -> drawing ... -> final

Modes
  classic  everyone draws the same word; Zoro-1 chooses among the word + 6 card decoys (shown to the drawers).
           Points = 100 x P(word). Highest P in the round gets a bonus.
  decoy    everyone draws a different secret word. Then everyone sees the others' drawings and writes one
           decoy word per drawing, trying to steal Zoro-1's guess. Zoro-1 chooses among word + 3 card decoys +
           player decoys. Drawer gets 100 x P(word); each decoy author gets 100 x P(their decoy); writing the
           real word earns a "sharp eye" bonus instead (it is not added as an option).
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import math
import random
import re
import secrets
import struct
import time
from dataclasses import asdict, dataclass, field

from .cards import DECKS, decoys as card_decoys, gloss
from .judge import TOO_SLOW, Judge, Verdict

CLASSIC, DECOY = "classic", "decoy"
LOBBY, DRAWING, DECOYS, JUDGING, REVEAL, FINAL = "lobby", "drawing", "decoys", "judging", "reveal", "final"

MAX_PLAYERS = 8
MAX_IMAGE_CHARS = 600_000      # a 448x336 PNG data URL is far below this
MAX_IMAGE_SIDE = 448           # the model's image cap is 448x448; the page sends 448x336
PNG_PREFIX = "data:image/png;base64,"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TEXT_VOID = 0.85               # P(the answer is written out) above this voids the drawer's points
WIN_BONUS = 20
SHARP_EYE = 30
MAX_OPTIONS = 12
CLASSIC_DECOYS, DECOY_MODE_CARD_DECOYS = 6, 3


def card_glosses(options: list[dict]) -> dict:
    """English descriptions for the card options only. A player's decoy that happens to spell a card is still the
    player's words: Zoro-1 judges it as written, without the card's description."""
    return {o["word"]: gloss(o["word"]) for o in options if o["kind"] in ("truth", "card") and gloss(o["word"])}


class GameError(Exception):
    """Raised when a player action is not allowed; the message is shown to the player."""
    pass


@dataclass
class Player:
    """One player in a room, with their score and secret reconnect token."""
    id: str      # public: every player in the room sees it
    name: str
    score: int = 0
    connected: bool = True
    # secret: sent only to this player (in "welcome"); presenting it is the only way to take the seat back
    token: str = field(default_factory=lambda: secrets.token_urlsafe(16), repr=False)


@dataclass
class Settings:
    """Room settings chosen by the host: mode, deck, rounds and phase timers."""
    mode: str = CLASSIC
    rounds: int = 3
    draw_secs: int = 60
    decoy_secs: int = 45
    deck: str = "words"       # cards.DECKS key, or "mix"


def clean_name(name) -> str:
    """Trim a player name, collapse its whitespace and cap its length."""
    name = re.sub(r"\s+", " ", str(name or "")).strip()[:16]
    if not name:
        raise GameError("Pick a name.")
    return name


MAX_WORD = 40   # long enough for the longest 속담 card


def clean_word(word) -> str:
    """Normalise a decoy word: trim it, collapse whitespace and lowercase it."""
    word = re.sub(r"\s+", " ", str(word or "")).strip().lower()[:MAX_WORD]
    if not word:
        raise GameError("Write a word.")
    return word


def match_key(word: str) -> str:
    """What two answers must share to count as the same: case, spaces and punctuation are ignored, so "snow man",
    "Snowman!" and "snowman" match, and a 속담 typed with different spacing still matches its card."""
    return re.sub(r"[\W_]+", "", str(word or "").casefold())


def clean_int(value, lo: int, hi: int) -> int:
    """A client number clamped to [lo, hi]. JSON allows NaN and Infinity, which int() can't take."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GameError("Settings must be numbers.")
    return max(lo, min(hi, int(value)))


def check_png(image) -> None:
    """A drawing must be a real PNG no bigger than the model's image cap. Checked from the header, without decoding
    the pixels: a tiny file can declare huge dimensions, and the model server decodes before it resizes."""
    if not isinstance(image, str) or not image.startswith(PNG_PREFIX):
        raise GameError("The drawing must be a PNG data URL.")
    if len(image) > MAX_IMAGE_CHARS:
        raise GameError("The drawing is too large.")
    try:
        raw = base64.b64decode(image[len(PNG_PREFIX):], validate=True)
    except (binascii.Error, ValueError):
        raise GameError("The drawing must be a PNG data URL.") from None
    # signature, then the IHDR chunk: length (4) + b"IHDR" (4) + width (4) + height (4)
    if len(raw) < 24 or raw[:8] != PNG_SIGNATURE or raw[12:16] != b"IHDR":
        raise GameError("The drawing must be a PNG data URL.")
    width, height = struct.unpack(">II", raw[16:24])
    if not (0 < width <= MAX_IMAGE_SIDE and 0 < height <= MAX_IMAGE_SIDE):
        raise GameError(f"The drawing must be at most {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} pixels.")


class BaseRoom:
    """What every game's room shares: players, host, timers. server.py talks to rooms only through:
    join / leave / handle(pid, msg) / advance() / expire() / grace() / needs_work() / run_work(zoro) / view(pid)."""
    kind = "base"

    def __init__(self, code: str, rng: random.Random | None = None):
        """Create a room with this code, using rng for randomness when given."""
        self.code = code
        self.rng = rng or random.Random()
        self.players: dict[str, Player] = {}
        self.host: str | None = None
        self.phase = LOBBY
        self.round = 0
        self.game_no = 0    # counts games in this room, so pages can tell "round 1 of a new game" from the last one
        self.deadline: float | None = None
        self.last_active = time.time()
        self.notify = None  # async callable set by the server; background tasks call it after changing state

    def join(self, name, token: str | None = None) -> Player:
        """A new player, or the player whose secret `token` this is (a reload or a reconnect). The public id is
        never enough: every player sees every id."""
        name = clean_name(name)
        p = self._by_token(token)
        if p is not None:
            p.connected, p.name = True, name
        else:
            if len(self.players) >= MAX_PLAYERS:
                raise GameError(f"Room {self.code} is full ({MAX_PLAYERS} players).")
            p = Player(id=secrets.token_urlsafe(9), name=name)
            self.players[p.id] = p
        if self.host is None or not self.players[self.host].connected:
            self.host = p.id
        self.touch()
        return p

    def _by_token(self, token) -> Player | None:
        """Return the player holding this reconnect token, or None."""
        if not isinstance(token, str) or not token:
            return None
        return next((p for p in self.players.values() if secrets.compare_digest(p.token, token)), None)

    def abandoned(self) -> bool:
        """No one connected and no game ever started: the server can drop the room right away."""
        return self.round == 0 and not any(p.connected for p in self.players.values())

    def leave(self, pid: str):
        """Mark a player disconnected, handing the host role on if needed."""
        if pid in self.players:
            self.players[pid].connected = False
            if self.host == pid:
                self.host = next((q.id for q in self.players.values() if q.connected), pid)
        self.touch()

    def touch(self):
        """Record activity in the room so idle rooms can be cleaned up."""
        self.last_active = time.time()

    def _host_only(self, pid):
        """Raise GameError unless this player is the host."""
        if pid != self.host:
            raise GameError("Only the host can do that.")

    def _active(self, ids):
        """The players who are currently connected."""
        return [i for i in ids if self.players[i].connected]

    # defaults for the server interface
    def advance(self):
        """Move the room on when the current phase is complete."""
        pass

    def expire(self):
        """Handle the phase timer running out."""
        pass

    def grace(self) -> float:
        """Seconds to wait after the deadline before expiring the phase."""
        return 1.5

    def needs_work(self) -> bool:
        """Whether the room has background work for the server to run."""
        return False

    async def run_work(self, zoro):
        """Run the room's background work with the judge."""
        pass


class Room(BaseRoom):
    """Zoro Draw."""
    kind = "draw"

    def __init__(self, code: str, rng: random.Random | None = None):
        """Create a room with this code, using rng for randomness when given."""
        super().__init__(code, rng)
        self.settings = Settings()
        self.used: set[str] = set()
        self.participants: list[str] = []
        self.topics: dict[str, str] = {}             # drawer -> word
        self.candidates: list[str] = []              # classic: shared, shuffled once per round
        self.drawings: dict[str, str] = {}           # drawer -> PNG data URL
        self.decoys: dict[str, dict[str, str]] = {}  # author -> {drawer: word}
        self.results: list[dict] = []
        self.round_points: dict[str, int] = {}

    # ---- server interface ---------------------------------------------------------------------------------
    def handle(self, pid, msg: dict):
        """Handle one message from a player, dispatching on its type."""
        t = msg.get("t")
        if t == "settings":
            self.configure(pid, **{k: msg.get(k) for k in ("mode", "rounds", "draw_secs", "decoy_secs", "deck")})
        elif t == "start":
            self.start(pid)
        elif t == "drawing":
            self.submit_drawing(pid, msg.get("image"))
        elif t == "decoy":
            self.submit_decoy(pid, msg.get("drawer"), msg.get("word"))
        elif t == "next":
            self.next(pid)
        else:
            raise GameError("Unknown message.")  # the server broadcasts only after a message changed something

    def advance(self):
        """Move the room on when the current phase is complete."""
        if self.phase == DRAWING and self.drawing_done():
            self.end_drawing()
        if self.phase == DECOYS and self.decoys_done():
            self.end_decoys()

    def expire(self):
        """Handle the phase timer running out."""
        self.end_drawing() if self.phase == DRAWING else self.end_decoys()

    def grace(self) -> float:
        """Seconds to wait after the deadline before expiring the phase."""
        return 2.5 if self.phase == DRAWING else 1.5

    def needs_work(self) -> bool:
        """Whether the room has background work for the server to run."""
        return self.phase == JUDGING

    async def run_work(self, zoro):
        """Run the room's background work with the judge."""
        await self.run_judging(zoro)

    # ---- lobby --------------------------------------------------------------------------------------------
    def configure(self, pid, mode=None, rounds=None, draw_secs=None, decoy_secs=None, deck=None):
        """Apply the host's room settings from a configure message."""
        self._host_only(pid)
        if self.phase not in (LOBBY, FINAL):
            raise GameError("Settings can only change between games.")
        s = self.settings
        if mode is not None:
            if mode not in (CLASSIC, DECOY):
                raise GameError("Unknown mode.")
            s.mode = mode
        if rounds is not None:
            s.rounds = clean_int(rounds, 1, 10)
        if draw_secs is not None:
            s.draw_secs = clean_int(draw_secs, 15, 180)
        if decoy_secs is not None:
            s.decoy_secs = clean_int(decoy_secs, 15, 120)
        if deck is not None:
            if deck != "mix" and deck not in DECKS:
                raise GameError("Unknown deck.")
            s.deck = deck

    def start(self, pid):
        """Start the game from the lobby, resetting scores and round state."""
        self._host_only(pid)
        if self.phase not in (LOBBY, FINAL):
            raise GameError("The game is already running.")
        for p in self.players.values():
            p.score = 0
        self.round = 0
        self.game_no += 1
        self.start_round()

    def _pick(self, n: int) -> list[str]:
        """Pick count words from the deck without repeating words from this game."""
        deck = self.settings.deck
        if deck == "mix":   # one deck per round, so a round's cards and decoys come from the same deck
            deck = self.rng.choice(list(DECKS))
        pool = list(DECKS[deck]["cards"])
        free = [w for w in pool if w not in self.used]
        if len(free) < n:
            self.used -= set(pool)
            free = pool
        words = self.rng.sample(free, n)
        self.used.update(words)
        return words

    def start_round(self):
        """Begin the next round: choose the words and open the drawing phase."""
        self.round += 1
        self.participants = self._active(self.players)
        self.drawings, self.decoys, self.results, self.round_points = {}, {}, [], {}
        if self.settings.mode == CLASSIC:
            word = self._pick(1)[0]
            self.topics = {pid: word for pid in self.participants}
            self.candidates = [word, *card_decoys(word, CLASSIC_DECOYS, self.rng)]
            self.rng.shuffle(self.candidates)
        else:
            words = self._pick(len(self.participants))
            self.topics = dict(zip(self.participants, words))
            self.candidates = []
        self.phase = DRAWING
        self.deadline = time.time() + self.settings.draw_secs

    # ---- drawing ------------------------------------------------------------------------------------------
    def submit_drawing(self, pid, image):
        """Store a player's drawing after checking it is a valid PNG data URL."""
        if self.phase != DRAWING:
            raise GameError("Drawing time is over.")
        if pid not in self.participants:
            raise GameError("You join from the next round.")
        check_png(image)
        self.drawings[pid] = image
        self.touch()

    def drawing_done(self) -> bool:
        """Whether every active player has submitted a drawing."""
        return all(p in self.drawings for p in self._active(self.participants))

    def end_drawing(self):
        """Close the drawing phase and move to decoys or judging."""
        if self.phase != DRAWING:
            return
        if self.settings.mode == DECOY and len(self.drawings) >= 1 and len(self.participants) >= 2:
            self.phase = DECOYS
            self.deadline = time.time() + self.settings.decoy_secs
        else:
            self.phase, self.deadline = JUDGING, None

    # ---- decoys -------------------------------------------------------------------------------------------
    def submit_decoy(self, pid, drawer, word):
        """Record a player's decoy word for another player's drawing."""
        if self.phase != DECOYS:
            raise GameError("Decoy time is over.")
        if pid not in self.participants:
            raise GameError("You join from the next round.")
        if drawer == pid or drawer not in self.drawings:
            raise GameError("Not a drawing you can write a decoy for.")
        self.decoys.setdefault(pid, {})[drawer] = clean_word(word)
        self.touch()

    def decoys_done(self) -> bool:
        """Whether every active player has written all their decoys."""
        for pid in self._active(self.participants):
            mine = self.decoys.get(pid, {})
            if any(d not in mine for d in self.drawings if d != pid):
                return False
        return True

    def end_decoys(self):
        """Close the decoys phase and start judging."""
        if self.phase == DECOYS:
            self.phase, self.deadline = JUDGING, None

    # ---- judging ------------------------------------------------------------------------------------------
    def jobs(self) -> list[dict]:
        """One model call per drawing: {drawer, truth, options: [{word, kind, authors}], sharp: [pid]}."""
        out = []
        for drawer, image in self.drawings.items():
            truth = self.topics[drawer]
            if self.settings.mode == CLASSIC:
                options = [{"word": w, "kind": "truth" if w == truth else "card", "authors": []}
                           for w in self.candidates]
                out.append({"drawer": drawer, "image": image, "truth": truth, "options": options, "sharp": []})
                continue
            options = [{"word": truth, "kind": "truth", "authors": []}]
            options += [{"word": w, "kind": "card", "authors": []} for w in card_decoys(truth, DECOY_MODE_CARD_DECOYS, self.rng)]
            by_key = {match_key(o["word"]): o for o in options}
            sharp = []
            for author, words in self.decoys.items():
                w = words.get(drawer)
                if not w or not match_key(w):
                    continue
                k = match_key(w)
                if k == match_key(truth):
                    sharp.append(author)
                elif k in by_key:
                    by_key[k]["authors"].append(author)
                elif len(options) < MAX_OPTIONS:
                    by_key[k] = {"word": w, "kind": "player", "authors": [author]}
                    options.append(by_key[k])
            self.rng.shuffle(options)
            out.append({"drawer": drawer, "image": image, "truth": truth, "options": options, "sharp": sharp})
        return out

    async def run_judging(self, judge: Judge):
        """One model call per drawing. The round always reaches the reveal: drawings the model hasn't judged within
        `judge.timeout` seconds (counting time queued behind other rooms) are shown as not judged."""
        jobs = self.jobs()
        tasks = [asyncio.ensure_future(judge.guess(
            j["image"], [o["word"] for o in j["options"]], truth=j["truth"],
            glosses=card_glosses(j["options"]))) for j in jobs]
        if tasks:
            await asyncio.wait(tasks, timeout=getattr(judge, "timeout", None))
        verdicts = []
        for t in tasks:
            if t.done():
                verdicts.append(t.result())
            else:
                t.cancel()
                verdicts.append(Verdict(error=TOO_SLOW))
        self.apply(jobs, verdicts)

    def apply(self, jobs: list[dict], verdicts: list[Verdict]):
        """Score one drawing from its verdict and record the reveal entry."""
        points: dict[str, int] = {}

        def add(pid, n):
            """Add points to a player and note the reason in their breakdown."""
            points[pid] = points.get(pid, 0) + n

        results = []
        for job, v in zip(jobs, verdicts):
            voided = not v.error and v.text_p > TEXT_VOID
            opts = [{**o, "p": v.probs.get(o["word"], 0.0)} for o in job["options"]]
            opts.sort(key=lambda o: -o["p"])
            p_truth = v.probs.get(job["truth"], 0.0)
            r = {"drawer": job["drawer"], "image": job["image"], "truth": job["truth"], "options": opts,
                 "p_truth": p_truth, "top": opts[0]["word"] if opts and not v.error else None,
                 "text_p": v.text_p, "voided": voided, "error": v.error, "ms": v.ms,
                 "sharp": job["sharp"], "points": {}, "bonus": False}
            if not v.error:
                r["points"][job["drawer"]] = 0 if voided else round(100 * p_truth)
                for o in opts:
                    for a in o["authors"]:
                        r["points"][a] = r["points"].get(a, 0) + round(100 * o["p"])
            for a in job["sharp"]:
                r["points"][a] = r["points"].get(a, 0) + SHARP_EYE
            results.append(r)

        if self.settings.mode == CLASSIC:
            ok = [r for r in results if not r["error"] and not r["voided"]]
            if ok:
                best = max(r["p_truth"] for r in ok)
                for r in ok:
                    if r["p_truth"] >= best - 1e-9:
                        r["bonus"] = True
                        r["points"][r["drawer"]] += WIN_BONUS

        for r in results:
            for pid, n in r["points"].items():
                add(pid, n)
        for pid, n in points.items():
            if pid in self.players:
                self.players[pid].score += n
        results.sort(key=lambda r: -r["p_truth"])
        self.results, self.round_points = results, points
        self.phase, self.deadline = REVEAL, None

    def next(self, pid):
        """Move from the reveal to the next round or the final standings."""
        self._host_only(pid)
        if self.phase != REVEAL:
            raise GameError("Nothing to advance.")
        if self.round >= self.settings.rounds:
            self.phase = FINAL
        else:
            self.start_round()

    # ---- what one player may see --------------------------------------------------------------------------
    def view(self, pid: str) -> dict:
        def done(q):
            if self.phase == DRAWING:
                return q in self.drawings
            if self.phase == DECOYS:
                mine = self.decoys.get(q, {})
                return all(d in mine for d in self.drawings if d != q)
            return False

        v = {
            "game": self.kind, "code": self.code, "phase": self.phase, "round": self.round, "game_no": self.game_no,
            "me": pid, "host": self.host,
            "deadline": self.deadline, "now": time.time(), "settings": asdict(self.settings),
            "decks": [{"id": k, "label": d["label"]} for k, d in DECKS.items()],
            "players": [{"id": q.id, "name": q.name, "score": q.score, "connected": q.connected,
                         "playing": q.id in self.participants, "done": done(q.id)}
                        for q in self.players.values()],
        }
        if self.phase == DRAWING and pid in self.participants:
            v["topic"] = self.topics[pid]
            v["topic_gloss"] = gloss(self.topics[pid])
            v["candidates"] = self.candidates  # classic only; empty in decoy mode
            v["submitted"] = pid in self.drawings
        if self.phase == DECOYS and pid in self.participants:
            mine = self.decoys.get(pid, {})
            v["tasks"] = [{"drawer": d, "image": img, "word": mine.get(d)}
                          for d, img in self.drawings.items() if d != pid]
            v["topic"] = self.topics[pid]
        if self.phase == JUDGING:
            v["judging"] = len(self.drawings)
        if self.phase in (REVEAL, FINAL):
            v["results"] = self.results
            v["round_points"] = self.round_points
        return v
