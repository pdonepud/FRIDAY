"""Find the place a commute question names, with Geoapify (#151).

One lookup is one forward-geocoding request. Mapbox still works out the
travel time: its terms allow business results only together with a Mapbox
map, and FRIDAY has none.

## When a result is trusted

``rank.confidence`` decides, never ``match_type``: a house number that
doesn't exist comes back as a "full_match" with confidence 0.5. The reverse
happens too, and a correct airport can score 0. So a result is accepted only
with a high confidence *and* the right name or address, city included if one
was given. Anything else is a question for the user, and no travel time is
worked out.

The last list of candidates is kept, in this process only, so that the
user's choice can be used without a search that would score it low again.

## The request URL is private

It holds the key, the place text and the coordinates of home, work or
campus. The commute tool's logging filter hides all of it. Geoapify's own
messages are never passed on.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Final

import httpx

from agent.tools._errors import (
    ToolError,
    ToolInputError,
    ToolRateLimitError,
    ToolTransportError,
    ToolUpstreamError,
)

__all__ = ["ATTRIBUTION", "KEY_ENV", "Location", "Place", "PlaceError", "PlaceFinder"]

_log = logging.getLogger("agent.tools.commute")

KEY_ENV: Final[str] = "GEOAPIFY_API_KEY"
ATTRIBUTION: Final[str] = "Powered by Geoapify. © OpenStreetMap contributors"

_SERVICE: Final[str] = "Geoapify"
_SEARCH_URL: Final[str] = "https://api.geoapify.com/v1/geocode/search"
#: Leaves most of the call's deadline to the travel-time requests.
_SEARCH_TIMEOUT_S: Final[float] = 4.0
_MAX_QUERY_CHARS: Final[int] = 100
_MAX_LABEL_CHARS: Final[int] = 160
#: A correct place can come after several states and cities.
_RESULTS: Final[int] = 20
_MAX_CANDIDATES: Final[int] = 5

#: Exact addresses and real branches score 1, an invented house number 0.5.
_MIN_CONFIDENCE: Final[float] = 0.95
#: 50 miles. With a match this close, farther ones aren't what was meant.
_NEARBY_M: Final[float] = 80_467.0
#: Two results this close are one place, such as a shop and its building.
_SAME_PLACE_M: Final[float] = 100.0
_REMEMBER: Final[timedelta] = timedelta(minutes=10)

#: What someone can travel to. The rest are areas: cities, states, postcodes.
_KINDS: Final[frozenset[str]] = frozenset({"amenity", "building", "street"})

_RELATIVE = re.compile(
    r"\b(?:near|nearby|around|close to|closest to|nearest to|next to) "
    r"(?:me|here|home|work|campus|my \w+|the office)\b"
)
#: Only before a number or one letter: Ste. Genevieve is a city.
_UNIT = re.compile(
    r"(?:\b(?:apt|apartment|suite|ste|unit)\b\.?\s*#?|#)\s*(?:[\w-]*\d[\w-]*|[a-z]\b)",
    re.IGNORECASE,
)
_APOSTROPHES = re.compile("['`\u00b4\u2018\u2019\u201b\u02bc\u2032]")
#: One spelling for each word that addresses shorten.
_SHORT: Final[dict[str, str]] = {
    "street": "st",
    "avenue": "ave",
    "boulevard": "blvd",
    "road": "rd",
    "drive": "dr",
    "lane": "ln",
    "court": "ct",
    "place": "pl",
    "parkway": "pkwy",
    "highway": "hwy",
    "expressway": "expy",
    "circle": "cir",
    "terrace": "ter",
    "square": "sq",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
    "first": "1st",
    "second": "2nd",
    "third": "3rd",
    "fourth": "4th",
    "fifth": "5th",
    "sixth": "6th",
    "seventh": "7th",
    "eighth": "8th",
    "ninth": "9th",
    "tenth": "10th",
}
_STREET_TYPES: Final[frozenset[str]] = frozenset(
    "st ave blvd rd dr ln ct pl pkwy hwy expy cir ter sq way".split()
)
#: May end an address. The longer one is tried first.
_COUNTRY: Final[tuple[list[str], ...]] = (
    ["united", "states", "of", "america"],
    ["united", "states"],
    ["usa"],
    ["us"],
)


class PlaceError(ToolError):
    """The lookup failed. ``str()`` is fixed text that is safe to show."""


@dataclass(frozen=True)
class Location:
    lat: float
    lon: float


@dataclass(frozen=True)
class Place:
    """One result. The text is untrusted, but is one clipped line."""

    #: Name and address, as shown to the user.
    label: str
    name: str
    number: str
    street: str
    #: Every normalised way to write its city, state and ZIP, each optional.
    areas: frozenset[str]
    kind: str
    confidence: float
    location: Location = field(repr=False)
    #: From the point the search was biased to.
    meters: float

    @property
    def quoted(self) -> str:
        return json.dumps(self.label, ensure_ascii=False)


# --- comparing text ------------------------------------------------------


def _words(text: str) -> list[str]:
    """Split ``text`` into words that compare equal however they are typed.

    Compatibility forms, case, accents, apostrophes and punctuation don't
    count, and neither does "Street" against "St".
    """
    text = unicodedata.normalize("NFKD", _APOSTROPHES.sub("", text))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    return [_SHORT.get(word, word) for word in re.findall(r"\w+", text)]


def _tokens(text: str) -> list[str]:
    """Split a question into words, with each unit such as "Ste 5" as one token.

    A unit token starts with "#". It may be part of a name (Fire Station #5),
    so only ``_after_address`` may ignore it.
    """
    tokens: list[str] = []
    end = 0
    for unit in _UNIT.finditer(text):
        tokens += [*_words(text[end : unit.start()]), "#" + " ".join(_words(unit[0]))]
        end = unit.end()
    return tokens + _words(text[end:])


def _clean(text: str) -> str:
    """Put untrusted text on one line, without control characters, clipped."""
    spaced = "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in text)
    text = " ".join(spaced.split())
    return text if len(text) <= _MAX_LABEL_CHARS else text[: _MAX_LABEL_CHARS - 1].rstrip() + "…"


def _after_address(query: list[str], place: Place) -> list[str] | None:
    """Return what follows the house number, street and unit of ``place``.

    ``None`` means ``query`` doesn't start with that number and street.
    """
    number, street = _words(place.number), _words(place.street)
    end = len(number) + len(street)
    if not number or not street or query[:end] != number + street:
        return None
    if query[end : end + 1] and query[end].startswith("#"):
        end += 1
    return query[end:]


def _is_there(where: list[str], place: Place) -> bool:
    """Whether ``where``, such as an address or only a city, fits ``place``.

    After the address, only its whole city, its state and its ZIP may follow,
    in that order: San Francisco isn't South San Francisco.
    """
    if where[:1] == ["at"]:
        where = where[1:]
    if (rest := _after_address(where, place)) is not None:
        where = rest
    for country in _COUNTRY:
        if where[-len(country) :] == country:
            where = where[: -len(country)]
            break
    # Before a ZIP, or on its own, "in" can only be Indiana.
    if len(where) > 1 and where[0] in ("in", "at") and not where[1].isdigit():
        where = where[1:]
    return " ".join(where) in place.areas


def _flat(tokens: Sequence[str]) -> list[str]:
    """Return the words of ``tokens``, those of the units included."""
    return " ".join(tokens).replace("#", "").split()


def _commas(text: str) -> set[int]:
    """Return how many words come before each comma."""
    return {len(_words(text[: comma.start()])) for comma in re.finditer("[,\uff0c]", text)}


def _is_named(text: str, place: Place) -> bool:
    """Whether ``text`` is the name of ``place``, perhaps with where it is."""
    query, name = _tokens(text), _words(place.name)
    if not name:
        return False
    commas, own = _commas(text), _commas(place.name)
    if query[:1] == ["the"]:
        query, commas = query[1:], {count - 1 for count in commas}
    if name[:1] == ["the"]:
        name, own = name[1:], {count - 1 for count in own}
    for end in range(1, len(query) + 1):
        # A number in the question must be in the name too.
        if _flat(query[:end]) == name:
            # "Target, San Francisco" names a city, even if a place in another
            # city is called "Target San Francisco".
            inside = [count for count in commas - own if 0 < count < len(name)]
            if inside and not _is_there(_flat(query)[min(inside) :], place):
                return False
            return _is_there(query[end:], place)
    return False


def _has_street(words: Sequence[str]) -> bool:
    """Whether ``words``, which start with a number, go on like a street."""
    return not _STREET_TYPES.isdisjoint(words[2:6])


def _in_name(query: list[str], i: int, place: Place) -> bool:
    """Whether the number at ``i`` is part of the name of ``place``.

    The question may give only the start of the name: "99 Ranch" is enough for
    99 Ranch Market, but "99 Oak St" isn't.
    """
    name, before = _words(place.name), _flat(query[: i + 1])
    given = _flat(query[: i + 2])[: len(name)]
    if len(name) < len(before) or name[: len(given)] != given:
        return False
    return not _has_street(name[len(before) - 1 :])


def _address_at(text: str, places: Sequence[Place]) -> int | None:
    """Return the token where ``text`` gives a house number and street, if it does.

    The address can follow a name, as in "Target at 500 Oak St". Numbers that
    belong to a name (7-Eleven, Fire Station 5) and ZIPs don't count.
    """
    query, commas = _tokens(text), _commas(text)
    for i, token in enumerate(query):
        if not re.fullmatch(r"\d+[a-z]?", token):
            continue
        if any(_after_address(query[i:], place) is not None for place in places):
            return i
        if any(_is_there(query[i + 1 :], place) for place in places):
            continue  # a ZIP, or a number that ends a name
        if any(_in_name(query, i, place) for place in places):
            continue
        introduced = i == 0 or query[i - 1] in ("at", "in", "on") or len(_flat(query[:i])) in commas
        if introduced or _has_street(query[i:]):
            return i
    return None


# --- choosing ------------------------------------------------------------


def _meters(a: Location, b: Location) -> float:
    """Great-circle distance."""
    lat_a, lat_b = math.radians(a.lat), math.radians(b.lat)
    half_lat, half_lon = (lat_b - lat_a) / 2, math.radians(b.lon - a.lon) / 2
    h = math.sin(half_lat) ** 2 + math.cos(lat_a) * math.cos(lat_b) * math.sin(half_lon) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(min(1.0, h)))


def _distinct(places: Sequence[Place], *, by_name: bool) -> list[Place]:
    """Keep the surest result for each place, nearest first.

    ``by_name`` keeps neighbours with different names.
    """
    kept: list[Place] = []
    for place in sorted(places, key=lambda place: -place.confidence):
        if not any(
            _meters(place.location, other.location) <= _SAME_PLACE_M
            and (not by_name or _words(place.name) == _words(other.name))
            for other in kept
        ):
            kept.append(place)
    return sorted(kept, key=lambda place: place.meters)


def _sure(places: Sequence[Place]) -> list[Place]:
    """Keep the real places. A street has no one point to travel to."""
    return [p for p in places if p.confidence >= _MIN_CONFIDENCE and p.kind != "street"]


def _choose(text: str, places: list[Place]) -> Place | tuple[Place, ...]:
    """Return the one place ``text`` means, or up to five to ask about."""
    query = _tokens(text)
    addressed = [place for place in places if _after_address(query, place) is not None]
    named = [place for place in places if _is_named(text, place)]
    there = [place for place in addressed if _is_there(query, place)]
    start = _address_at(text, places)
    if start is not None:
        named = _sure(named)  # an address that isn't confirmed is never offered
    # A branch with a low score may still be the one that was meant.
    venues = [place for place in named if place.kind != "street"]
    for matches, by_name in ((_sure(there), False), (venues, True)):
        fits = _distinct(matches, by_name=by_name)
        fits = [place for place in fits if place.meters <= _NEARBY_M] or fits
        if len(fits) == 1 and _sure(fits):
            return fits[0]
        if fits:
            return tuple(fits[:_MAX_CANDIDATES])
    if start is not None:
        real = [p for p in _sure(places) if _after_address(query[start:], p) is not None]
        if real:
            # The address exists, but not under the name or city that was
            # given. Datasets disagree about both, so the user decides.
            return tuple(_distinct(real, by_name=False)[:_MAX_CANDIDATES])
    first = next((token for token in query if not token.startswith("#")), "")
    partly = [place for place in places if first in query[:1] and _in_name(query, 0, place)]
    if start is not None or (first[:1].isdigit() and not named and not partly):
        # Offering the nearest guesses would repeat an invented house number.
        raise PlaceError(
            "Geoapify couldn't confirm that address, so there is no leave-by time. "
            "Ask the user to check the house number, street and city."
        )
    if not places:
        raise PlaceError(
            "Geoapify found no place like that in the US, so there is no leave-by time. "
            "Ask the user for the full name with its city, or the street address."
        )
    numbered = partly if first[:1].isdigit() else []
    return tuple(_distinct(named or numbered or places, by_name=True)[:_MAX_CANDIDATES])


# --- reading the reply ---------------------------------------------------


def _number(value: object, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    if not low <= value <= high:  # also refuses nan
        raise ValueError("out of range")
    return float(value)


def _text(result: dict[str, Any], key: str) -> str:
    value = result.get(key)
    return value if isinstance(value, str) else ""


def _to_place(result: dict[str, Any], near: Location) -> Place:
    address = _text(result, "formatted").removesuffix(", United States of America")
    label = _clean(address.replace('"', "'"))
    if not label:
        raise ValueError("no address")
    location = Location(_number(result["lat"], -90, 90), _number(result["lon"], -180, 180))
    kind = _text(result, "result_type")
    areas = itertools.product(
        ("", _text(result, "city")),
        ("", _text(result, "state"), _text(result, "state_code")),
        ("", _text(result, "postcode")),
    )
    return Place(
        label=label,
        name=_text(result, "name") or (_text(result, "street") if kind == "street" else ""),
        number=_text(result, "housenumber"),
        street=_text(result, "street"),
        areas=frozenset(" ".join(_words(" ".join(area))) for area in areas),
        kind=kind,
        confidence=_number(result["rank"].get("confidence", 0), 0, 1),
        location=location,
        meters=_meters(near, location),
    )


def _parse(response: httpx.Response, near: Location) -> list[Place]:
    """Return the places in the US that someone could travel to."""
    code = response.status_code
    if code == 429:
        raise ToolRateLimitError(_SERVICE)
    if code in (401, 403):
        raise ToolUpstreamError(
            _SERVICE,
            code,
            f"it refused the key. The user needs to check {KEY_ENV} in .env, then restart",
        )
    if code != 200:
        raise ToolUpstreamError(_SERVICE, code, "it didn't serve the search")
    try:
        # A result that can't be read fails the whole reply: it could be the
        # second branch that makes the first one ambiguous.
        return [
            _to_place(result, near)
            for result in response.json()["results"]
            if result.get("country_code") == "us" and result.get("result_type") in _KINDS
        ]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise PlaceError("Geoapify sent a reply that couldn't be read.") from None


# --- the finder ----------------------------------------------------------


class PlaceFinder:
    """Looks places up, and lets the last candidates be chosen for ten minutes.

    ``client`` returns the commute tool's HTTP client, which that tool
    closes. Nothing here is written to disk.
    """

    def __init__(self, key: str, client: Callable[[], httpx.AsyncClient]) -> None:
        self._key = key
        self._client = client
        self._candidates: tuple[Place, ...] = ()
        self._expires: datetime | None = None

    async def find(
        self, text: str, near: Location, now: datetime, deadline: float
    ) -> Place | tuple[Place, ...]:
        """Return the place ``text`` names, or the candidates to ask about.

        ``now`` must be in UTC. ``deadline`` is on the event loop's clock.
        """
        if (chosen := self._recall(text, now)) is not None:
            return chosen
        if not _words(text):
            raise ToolInputError("destination", "must be a place name or an address")
        if len(text) > _MAX_QUERY_CHARS:
            raise ToolInputError(
                "destination", f"must be at most {_MAX_QUERY_CHARS} characters. Shorten it"
            )
        if _RELATIVE.search(" ".join(_words(text))):
            raise ToolInputError(
                "destination",
                "must be only the place name. Put home, work or campus in near instead",
            )
        self._candidates, self._expires = (), None
        found = _choose(text, _parse(await self._search(text, near, deadline), near))
        if isinstance(found, tuple):
            self._candidates, self._expires = found, now + _REMEMBER
        return found

    def _recall(self, text: str, now: datetime) -> Place | None:
        """Return the candidate that ``text`` repeats, if the list is fresh."""
        if self._expires is None or now >= self._expires:
            self._candidates, self._expires = (), None
            return None
        words = _words(text)
        chosen = [place for place in self._candidates if _words(place.label) == words]
        return chosen[0] if len(chosen) == 1 else None

    async def _search(self, text: str, near: Location, deadline: float) -> httpx.Response:
        params = {
            "text": text,
            "filter": "countrycode:us",
            # Without a bias, Geoapify guesses the country from the IP address.
            "bias": f"proximity:{near.lon:.6f},{near.lat:.6f}",
            "limit": str(_RESULTS),
            "format": "json",
            "apiKey": self._key,
        }
        limit = min(deadline, asyncio.get_running_loop().time() + _SEARCH_TIMEOUT_S)
        try:
            async with asyncio.timeout_at(limit):
                return await self._client().get(_SEARCH_URL, params=params)
        except (TimeoutError, httpx.TimeoutException) as exc:
            _log.debug("geoapify timed out: %s", type(exc).__name__)
            raise PlaceError("Geoapify took too long to answer.") from None
        except httpx.RequestError as exc:
            # The class name only: the message can quote the request.
            raise ToolTransportError(_SERVICE, type(exc).__name__) from None
