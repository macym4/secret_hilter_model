"""

Each listener maintains a seperate credibility rating
for each speaker.

"""

from hashlib import sha256
from itertools import combinations
from functools import lru_cache
import json

# these starting counts are assumptions you can change, not evidence anyone actually saw
INITIAL_CREDIBILITY = 0.60
PRIOR_REPORT_COUNT = 5.0
CLAIM_FIELDS = ('drawn', 'passed', 'received', 'target', 'party', 'cards')


def rating(accurate=0, inaccurate=0):
    return (INITIAL_CREDIBILITY * PRIOR_REPORT_COUNT + accurate) / (PRIOR_REPORT_COUNT + accurate + inaccurate)


def claim_id(speaker, report):
    # identify WHAT was claimed, not how many times it was said
    # RB and BR are the same hand, but peek order matters
    contents = {k: report[k] for k in CLAIM_FIELDS if k in report}
    for field in ('drawn', 'passed', 'received'):
        if field in contents:
            contents[field] = ''.join(sorted(contents[field]))
    text = json.dumps([speaker, report['source'], report['intent'], contents], sort_keys=True)
    return 'claim-' + sha256(text.encode('utf-8')).hexdigest()[:20]


class CredibilityRow:
    # one listener can access only their own row, not everyone else's actual ratings
    def __init__(self, listener):
        self.listener = listener
        self.counts = {}
        self.checked = {}

    def rating(self, speaker):
        return rating(*self.counts.get(speaker, (0, 0)))

    def record(self, speaker, identity, accurate):
        if self.listener is None or speaker == self.listener or identity in self.checked:
            return False
        counts = self.counts.setdefault(speaker, [0, 0])
        counts[0 if accurate else 1] += 1
        self.checked[identity] = dict(speaker=speaker, accurate=bool(accurate))
        return True

    def snapshot(self):
        return dict(listener=self.listener,
                    counts={str(s): list(c) for s, c in self.counts.items()},
                    checked=dict(self.checked))


class CredibilityStore:
    # the game runner owns this single matrix. agents receive just their own row
    def __init__(self, players):
        self.rows = {s: CredibilityRow(s) for s in range(players)}

    def row(self, listener):
        return self.rows[listener]

    def snapshot(self):
        return {str(s): row.snapshot() for s, row in self.rows.items()}


@lru_cache(maxsize=32)
def _decks(red, blue):
    # each bit says whether a position is red. these are possibilities, not the real deck
    return tuple(sum(1 << i for i in positions) for positions in combinations(range(red+blue), red))


def _red_count(deck, position, size):
    return ((deck >> position) & ((1 << size)-1)).bit_count()


@lru_cache(maxsize=256)
def _possible_decks(red, blue, constraints):
    return tuple(d for d in _decks(red, blue)
                 if all(low <= _red_count(d, pos, size) <= high for pos, size, low, high in constraints))


def deck_evidence(view, epoch):
    # use only public draw sizes/outcomes and THIS listener's firsthand cards
    red, blue = 11, 6
    constraints = []
    records = {}
    for event in view['events']:
        data = event['data']
        if event['kind'] == 'reshuffled' and data['epoch'] == epoch:
            red, blue = 11-data['policies']['R'], 6-data['policies']['B']
        if event['kind'] == 'draw_started' and data['context']['deck_epoch'] == epoch:
            records[data['source']] = data
        if event['kind'] == 'policy' and data.get('source') in records:
            record = records[data['source']]
            size, pos = record['size'], record['context']['draw_position']
            constraints.append((pos, size, 1 if data['card'] == 'R' else 0,
                                size if data['card'] == 'R' else size-1))
    for source, observation in view.get('private', {}).get('observations', {}).items():
        if observation.get('epoch') != epoch:
            continue
        pos = observation['position']
        if observation['kind'] == 'peek':
            for offset, card in enumerate(observation['cards']):
                constraints.append((pos+offset, 1, int(card == 'R'), int(card == 'R')))
        elif source in records:
            pos = records[source]['context']['draw_position']
            if 'drawn' in observation:
                count = observation['drawn'].count('R')
                constraints.append((pos, 3, count, count))
            hand = observation.get('passed', observation.get('received'))
            if hand is not None:
                # seeing RB means the original three had at least one of each color
                count = hand.count('R')
                constraints.append((pos, 3, count, count+1))
    return _possible_decks(red, blue, tuple(sorted(set(constraints)))), records


@lru_cache(maxsize=256)
def _deck_red_counts(decks, position, size):
    # Pure cache: identical authorized deck possibilities imply identical counts.
    return frozenset(_red_count(deck, position, size) for deck in decks)


@lru_cache(maxsize=256)
def _matching_decks(decks, position, size, count):
    return frozenset(d for d in decks if _red_count(d, position, size) == count)


def verify_claim(view, speaker, report):
    # return True/False only when evidence establishes accuracy/inaccuracy; None means unknown
    if speaker == view.get('seat'):
        return None
    own = view.get('private', {}).get('observations', {}).get(report['source'], {})
    if report['intent'] == 'hand_report':
        comparisons = []
        fields = [k for k in ('drawn', 'passed', 'received') if k in report]
        for field in fields:
            actual = own.get('drawn') if field == 'drawn' else own.get('passed', own.get('received'))
            if actual is not None:
                comparisons.append(sorted(actual) == sorted(report[field]))
        if False in comparisons:
            return False
        if len(comparisons) == len(fields):
            return True
    elif report['intent'] == 'investigation_claim':
        party = view.get('private', {}).get('investigations', {}).get(report['target'])
        known_role = view.get('known_roles', {}).get(report['target'])
        if party is None and known_role is not None:
            party = 'L' if known_role == 'L' else 'F'
        return None if party is None else party == report['party']
    # later cards can DISPROVE an old report only when no compatible deck remains
    source_record = next((e['data'] for e in view['events']
                          if e['kind'] in ('draw_started', 'peeked')
                          and e['data'].get('source') == report['source']), None)
    if source_record is None:
        return None
    context = source_record['context']
    decks, _ = deck_evidence(view, context['deck_epoch'])
    if not decks:
        raise ValueError('Firsthand card evidence is inconsistent.')
    pos = context['draw_position']
    if report['intent'] == 'peek_claim':
        matches = [all(_red_count(d, pos+i, 1) == int(c == 'R') for i, c in enumerate(report['cards'])) for d in decks]
        return True if all(matches) else False if not any(matches) else None
    if report['intent'] == 'hand_report':
        counts = _deck_red_counts(decks, pos, 3)
        if 'drawn' in report and report['drawn'].count('R') not in counts:
            return False
        hand = report.get('passed', report.get('received'))
        if hand is not None and not any(hand.count('R') <= n <= hand.count('R')+1 for n in counts):
            return False
    return None


def inconsistent_groups(view, reports):
    # sometimes the cards prove that SOME earlier report was false, without showing which one
    # keep this as a joint contradiction; do not mark every speaker as a verified liar
    by_epoch = {}
    for event in view['events']:
        if event['kind'] != 'draw_started':
            continue
        record = event['data']
        for (source, speaker), report in reports.items():
            if source == record['source'] and 'drawn' in report:
                by_epoch.setdefault(record['context']['deck_epoch'], []).append(
                    (speaker, report, record['context']['draw_position']))
    groups = []
    for epoch, claims in by_epoch.items():
        if len(claims) < 2:
            continue
        decks, _ = deck_evidence(view, epoch)
        universe = set(decks)
        entries = []
        for speaker, report, pos in claims:
            compatible = _matching_decks(decks, pos, 3, report['drawn'].count('R'))
            if compatible:
                entries.append((claim_id(speaker, report), speaker, compatible))
        def possible(items):
            candidates = universe.copy()
            for _, _, compatible in items:
                candidates.intersection_update(compatible)
            return bool(candidates)
        if len(entries) < 2 or possible(entries):
            continue
        # remove unnecessary claims so we blame only a group that is actually inconsistent
        for entry in list(entries):
            smaller = [e for e in entries if e is not entry]
            if smaller and not possible(smaller):
                entries = smaller
        groups.append(tuple(sorted((identity, speaker) for identity, speaker, _ in entries)))
    return groups

