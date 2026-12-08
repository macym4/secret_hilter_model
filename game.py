"""Authoritative rules only, no opinions or personality traits or anything

R = fascist policy, B = liberal policy. L/F/H = secret roles. The first
element of the deck is its top. Commands are selected from legal_actions;
the projection is the ONLY input the orchestrator passes to an agent.
"""
from collections import Counter
from copy import deepcopy
import random
from itertools import product
from credibility import claim_id
from players import PLAYERS

# each person can speak repeatedly; this is the total limit for one discussion window
MAX_DISCUSSION_DIALOGUES = 20

# for each player count, store (number of liberals, ordinary fascists, Hitlers)
# Hitler is counted separately here, even though he belongs to the fascist team
ROLE_COUNTS = {n: (n - (n-3)//2 - 1, (n-3)//2, 1) for n in range(5, 11)}
# the outer keys mean 5-6, 7-8, or 9-10 players
# the inner keys are red policy counts that give the president a power
POWERS = {
    5: {3: 'peek', 4: 'execute', 5: 'execute'},
    7: {2: 'investigate', 3: 'special', 4: 'execute', 5: 'execute'},
    9: {1: 'investigate', 2: 'investigate', 3: 'special', 4: 'execute', 5: 'execute'},
}

class Game:
    # create the actual game state, including secrets that players cannot all see
    # a seat is a player's position in the roster, starting at 0
    def __init__(self, players=6, seed=0, roles=None, deck=None, president=None, rng_state=None, seat_to_player=None, contextual_silence=False):
        # only player counts from 5 through 10 have a supported role distribution
        if type(players) is not int or players not in ROLE_COUNTS:
            raise ValueError('Player count must be an integer from 5 to 10.')
        self.n, self.seed = players, seed
        # rng means random number generator; the seed lets us repeat the same setup
        self.rng = random.Random(seed)
        roster = list(PLAYERS[:players]) + [f'Player {i+1}' for i in range(len(PLAYERS), players)]
        if seat_to_player is None:
            # seating has its own seeded stream, so it doesn't secretly change role/deck draws
            random.Random(f'seating:{seed}').shuffle(roster)
        else:
            roster = list(seat_to_player)
        if len(roster) != players or len(set(roster)) != players or not all(isinstance(n, str) for n in roster):
            raise ValueError('Seating must contain one distinct player name per seat.')
        self.seat_to_player = roster
        l, f, _ = ROLE_COUNTS[players]
        expected = ['L']*l + ['F']*f + ['H']
        self.roles = list(roles) if roles is not None else expected
        # supplied roles can change who gets each role, but not how many there are
        if Counter(self.roles) != Counter(expected):
            raise ValueError('Forced roles must match the official role counts.')
        # shuffle only when we have not supplied a specific seat-by-seat assignment
        if roles is None:
            self.rng.shuffle(self.roles)
        self.deck = list(deck) if deck is not None else ['R']*11 + ['B']*6
        # a supplied deck still needs all 17 cards, with the correct color counts
        if Counter(self.deck) != Counter({'R': 11, 'B': 6}):
            raise ValueError('Forced deck must contain exactly 11 R and 6 B.')
        # keep a supplied deck's order; otherwise start with a shuffled deck
        if deck is None:
            self.rng.shuffle(self.deck)
        self.president = self.rng.randrange(players) if president is None else president
        if type(self.president) is not int or self.president not in range(players):
            raise ValueError('Invalid starting president.')
        # restore the generator's exact position when replaying a saved setup
        if rng_state is not None:
            self.rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
        self.initial = dict(players=players, seed=seed, roles=list(self.roles),
                            deck=list(self.deck), president=self.president,
                            rng_state=self.rng.getstate(), seat_to_player=list(self.seat_to_player), contextual_silence=contextual_silence)
        # everyone starts alive; hand holds the cards currently being legislated
        self.alive = list(range(players))
        self.discards, self.hand = [], []
        self.policies = {'B': 0, 'R': 0}
        # tracker counts failed elections or accepted vetoes since the last policy
        self.phase, self.round, self.tracker = 'nominate', 1, 0
        self.chancellor = self.last_president = self.last_chancellor = None
        # after a special election, resume the normal order after this president
        # selecting the next regular president consumes that turn rather than repeating it
        self.return_anchor = None
        self.votes, self.private = {}, {i: {} for i in range(players)}
        self.investigated, self.not_hitler = set(), set()
        # commands record chosen actions; events record what happened as a result
        self.events, self.commands = [], []
        self.winner = self.reason = self.power = None
        self.veto_refused = False
        self.hitler_check = None
        self.recommendations = []
        self.discussion_queue = []
        self.discussion_count = 0
        # keep track of WHO has gone silent, so one person can't end discussion for everyone
        self.silent_seats = set()
        # these are (speaker, observation) pairs that must be reported before normal discussion
        self.contextual_silence = contextual_silence
        self.declined_reports = set()
        self.pending_questions = {}
        self.required_reports = []
        self.pending_accusations = {}
        self.report_disputes = set()
        # count every nomination, including ones that fail. only election 1 gets auto approval
        self.election_number = 0
        # count times each player actually reached a legislative session
        self.tested = dict.fromkeys(range(players), 0)
        # epoch counts shuffles; position counts cards drawn since the latest shuffle
        # together they tell us whether a peek still describes the top of the deck
        self.deck_epoch = self.draw_position = 0
        self.emit('started', players=players, president=self.president, seat_to_player=list(self.seat_to_player))

    def public_context(self):
        # save the situation when an observation happens, so later inference uses
        # the alternatives and board that were actually available at that time
        return dict(players=self.n, alive=list(self.alive), policies=dict(self.policies),
                    president=self.president, chancellor=self.chancellor, tracker=self.tracker,
                    last_president=self.last_president, last_chancellor=self.last_chancellor,
                    return_anchor=self.return_anchor, tested=dict(self.tested),
                    election_number=self.election_number, eligible=self.eligible(),
                    deck_epoch=self.deck_epoch, draw_position=self.draw_position)

    def emit(self, kind, actors=(), visibility='public', **payload):
        # add an event to the history; visibility can limit it to particular seats
        self.events.append(dict(id=len(self.events)+1, time=len(self.events)+1,
                                round=self.round, phase=self.phase, kind=kind,
                                actors=list(actors), actor_names=[self.seat_to_player[s] for s in actors],
                                visibility=visibility, data=payload))

    def known_roles(self, seat):
        # everyone knows their own role. ordinary fascists also know their teammates
        # Hitler knows the other fascists only in games with 5 or 6 players
        known = {seat: self.roles[seat]}
        if self.roles[seat] == 'F' or (self.roles[seat] == 'H' and self.n <= 6):
            known.update({i: r for i, r in enumerate(self.roles) if r != 'L'})
        return known

    def eligible(self, president=None):
        # who can be nominated chancellor? not the current president or last chancellor
        excluded = {self.president if president is None else president, self.last_chancellor}
        # with more than five survivors, the last elected president is also excluded
        if len(self.alive) > 5:
            excluded.add(self.last_president)
        return [i for i in self.alive if i not in excluded]

    def actors(self):
        # return the seats allowed to act right now, not every player in the game
        if self.winner:
            return []
        if self.phase == 'hitler_check':
            # even an executed player must answer this last mandatory question
            return [self.hitler_check['target']]
        if self.phase == 'vote':
            # everyone alive gets one vote; leave out people who already submitted it
            return [i for i in self.alive if i not in self.votes]
        if self.phase in ('nominate', 'president_discard', 'veto_response', 'power'):
            return [self.president]
        if self.phase == 'chancellor_policy':
            return [self.chancellor]
        if self.phase == 'discussion':
            # a new private result is reported first. otherwise anyone alive can speak
            # speaking does not use up a player's right to speak again
            if self.required_reports:
                return [self.required_reports[0][0]]
            return list(self.alive)
        return []

    def legal_actions(self, seat):
        # list what this player is allowed to choose, not what they SHOULD choose
        if seat not in self.actors():
            # its not this player's turn, or the game has already ended
            return []
        if self.phase == 'hitler_check':
            # the engine knows the role and exposes exactly one truthful response to this player
            return [dict(type='answer_hitler', hitler=self.roles[seat] == 'H')]
        if self.phase == 'nominate':
            return [dict(type='nominate', target=i) for i in self.eligible()]
        if self.phase == 'vote':
            return [dict(type='vote', yes=b) for b in (False, True)]
        if self.phase == 'president_discard':
            # choose a color actually in hand; duplicate cards need only one option
            return [dict(type='discard', card=c) for c in sorted(set(self.hand))]
        if self.phase == 'chancellor_policy':
            actions = [dict(type='enact', card=c) for c in sorted(set(self.hand))]
            if self.policies['R'] >= 5 and not self.veto_refused:
                # after five red policies, the chancellor can ask to discard both cards
                # they cannot ask again if the president already refused this round
                actions.append(dict(type='veto'))
            return actions
        if self.phase == 'veto_response':
            # the president chooses whether to agree to the chancellor's veto request
            return [dict(type='consent', yes=b) for b in (False, True)]
        if self.phase == 'power':
            if self.power == 'peek':
                # looking at the top three cards does not require choosing a player
                return [dict(type='peek')]
            targets = [i for i in self.alive if i != seat]
            if self.power == 'special':
                actions = []
                for president in targets:
                    actions.append(dict(type='special', target=president))
                    actions.extend(dict(type='special', target=president, recommend=c)
                                   for c in self.eligible(president))
                return actions
            if self.power == 'investigate':
                # a player cannot be investigated twice, even by different presidents
                targets = [i for i in targets if i not in self.investigated]
            return [dict(type=self.power, target=i) for i in targets]
        # reports describe an observation by its source, not by the wording used
        if self.phase == 'discussion':
            actions = [dict(type='say', intent='silence')]
            info = self.private[seat]
            for source, observation in info.get('observations', {}).items():
                if (seat, source) in getattr(self, 'declined_reports', set()):
                    continue
                kind = observation['kind']
                if kind == 'president_hand':
                    # offer every possible CLAIM about three drawn cards and two passed cards
                    # the claim can be a lie, but the claimed pass must fit the claimed draw
                    for draw in range(4):
                        for passed in range(3):
                            if passed <= draw and 2-passed <= 3-draw:
                                actions.append(dict(type='say', intent='hand_report', source=source,
                                                    drawn='R'*draw+'B'*(3-draw),
                                                    passed='R'*passed+'B'*(2-passed)))
                elif kind == 'chancellor_hand':
                    # the chancellor can claim BB, RB, or RR
                    actions += [dict(type='say', intent='hand_report', source=source,
                                     received='R'*r+'B'*(2-r)) for r in range(3)]
                elif kind == 'investigation':
                    # let the investigator announce either party, even if it wasn't what they saw
                    actions += [dict(type='say', intent='investigation_claim', source=source,
                                     target=observation['target'], party=p) for p in ('L', 'F')]
                elif kind == 'peek':
                    # offer all eight ordered red/blue sequences the player could claim to have seen
                    actions += [dict(type='say', intent='peek_claim', source=source,
                                     cards=''.join(cards)) for cards in product('RB', repeat=3)]
            if self.required_reports:
                # this player must report the new evidence now, so silence isn't an option
                source = self.required_reports[0][1]
                options = [a for a in actions if a.get('source') == source]
                if getattr(self, 'contextual_silence', False):
                    options.append(dict(type='say', intent='silence', source=source))
                return options
            public_events = [e for e in self.events if e['visibility'] == 'public']
            evidence = [public_id for public_id, event in enumerate(public_events, 1)
                        if event['kind'] in ('nominated', 'policy', 'dialogue', 'votes')][-1:]
            ballots = [i for i, e in enumerate(public_events, 1) if e['kind'] == 'votes'][-1:]
            # a question about voting points to the last completed ballot, not a private vote
            for target in self.alive:
                if target != seat:
                    actions += [dict(type='say', intent=intent, target=target,
                                     evidence=ballots if intent == 'request' else evidence)
                                for intent in ('accusation', 'defense', 'proposal', 'request',
                                               'agreement', 'humor', 'mockery', 'counteraccusation')]
            actions += [dict(type='say', intent='statistical_explanation', evidence=evidence)]
            return actions
        return []

    def project(self, seat=None):
        """
        Fresh allow-listed view; spectator has no private state or legal moves.

        Hidden vote submissions do not create public events. Event sequence IDs
        are remapped for each view so private-event gaps cannot be counted.
        """
        # project means build the view this person is allowed to see
        # seat=None is a spectator: public information only
        if seat is not None and (type(seat) is not int or seat not in range(self.n)):
            raise ValueError('Invalid observer seat.')
        # copy the events so changing a player's view cannot change the real history
        visible = [deepcopy(e) for e in self.events
                   if e['visibility'] == 'public' or
                   (seat is not None and seat in e['visibility'])]
        # Stable public IDs are needed by dialogue references; private event IDs
        # are opaque strings rather than indicating how many private events exist.
        public_ids = {e['id']: k+1 for k,e in enumerate(e for e in self.events if e['visibility']=='public')}
        for e in visible:
            e['id'] = public_ids.get(e['id'], f"private-{e['kind']}-{e['round']}")
            e['time'] = e['id']
            if 'evidence' in e['data']:
                e['data']['evidence'] = [public_ids[x] for x in e['data']['evidence'] if x in public_ids]
            e.pop('visibility')
        result = dict(players=self.n, alive=list(self.alive), president=self.president,
                      seat_to_player=list(self.seat_to_player),
                      chancellor=self.chancellor, phase=self.phase, round=self.round,
                      policies=dict(self.policies), tracker=self.tracker, power=self.power,
                      last_president=self.last_president, last_chancellor=self.last_chancellor,
                      eligible=self.eligible(), deck_size=len(self.deck), discard_size=len(self.discards),
                      not_hitler=sorted(self.not_hitler), investigated=sorted(self.investigated),
                      winner=self.winner, reason=self.reason, events=visible,
                      tested=dict(self.tested), election_number=self.election_number,
                      return_anchor=self.return_anchor, deck_epoch=self.deck_epoch,
                      draw_position=self.draw_position, discussion_count=self.discussion_count,
                      discussion_after=getattr(self, 'after_discussion', None),
                      declined_reports=[source for who,source in getattr(self,'declined_reports',set()) if who==seat],
                      hitler_check=deepcopy(self.hitler_check), recommendations=deepcopy(self.recommendations),
                      legal_actions=self.legal_actions(seat) if seat is not None else [], seat=seat)
        if seat is not None:
            # add this player's own secrets, without exposing everyone else's
            result.update(role=self.roles[seat], known_roles=self.known_roles(seat),
                          private=deepcopy(self.private[seat]))
            if (self.phase == 'president_discard' and seat == self.president) or (
                    self.phase in ('chancellor_policy', 'veto_response') and seat == self.chancellor):
                # only the official currently holding these cards sees the current hand
                result['hand'] = list(self.hand)
        return result

    def _ask_hitler(self, target, reason):
        # log the public question before offering the mandatory truthful answer
        self.phase = 'hitler_check'
        self.hitler_check = dict(target=target, reason=reason)
        self.emit('dialogue', actors=[self.president], intent='hitler_question', target=target,
                  wording=f'{self.seat_to_player[target]}, are you Hitler?', reason=reason)

    def _begin_legislation(self):
        # only draw after a required Hitler check has finished
        source = f'R{self.round}-hand'
        self.emit('draw_started', size=3, source=source, context=self.public_context())
        self.hand, self.deck = self.deck[:3], self.deck[3:]
        for official in (self.president, self.chancellor):
            self.tested[official] += 1
        self._observe_private(self.president, source, kind='president_hand', drawn=list(self.hand))
        self.draw_position += 3
        self._expire_peeks()
        self.private[self.president]['cards'] = list(self.hand)
        self.private[self.president]['cards_round'] = self.round
        self.private[self.chancellor].pop('cards', None)
        self.veto_refused, self.phase = False, 'president_discard'
        self.emit('draw', actors=[self.president], visibility=[self.president], cards=list(self.hand))

    def _reshuffle(self):
        # fewer than three cards means we cannot draw a full presidential hand
        # mix in the discards; enacted policies stay on the board
        if len(self.deck) < 3:
            self.deck.extend(self.discards)
            self.discards.clear()
            self.rng.shuffle(self.deck)
            self.deck_epoch += 1
            self.draw_position = 0
            self._expire_peeks()
            self.emit('reshuffled', size=len(self.deck), epoch=self.deck_epoch,
                      policies=dict(self.policies))

    def _expire_peeks(self):
        # keep the historical observation for inference, but it no longer predicts the next draw
        for info in self.private.values():
            if 'peek' in info:
                info['peek_valid'] = False

    def _observe_private(self, seat, source, **observation):
        # save what this person really saw, even if they later tell the table something else
        # source identifies the observation, for example R2-hand is round 2's legislative hand
        self.private[seat].setdefault('observations', {})[source] = dict(
            observation, round=self.round, epoch=self.deck_epoch, position=self.draw_position)

    def _next_alive(self, anchor):
        # move around the table from anchor, skipping dead players and wrapping to seat 0
        return next((anchor+k) % self.n for k in range(1, self.n+1)
                    if (anchor+k) % self.n in self.alive)

    def _next_round(self):
        # use the saved rotation anchor after a special election. when the special
        # president was next anyway, the anchor is their seat so they do not serve twice
        anchor = self.return_anchor if self.return_anchor is not None else self.president
        self.president = self._next_alive(anchor)
        self.return_anchor = None
        self.recommendations = []
        self.chancellor, self.power = None, None
        self.round += 1
        self.phase = 'nominate'
        self.emit('presidency', actors=[self.president], president=self.president)

    def _win(self, team, reason):
        # record who won and why, then stop offering further turns
        self.winner, self.reason, self.phase = team, reason, 'finished'
        self.emit('victory', team=team, reason=reason)

    def _enact(self, card, chaos=False):
        # put a policy on the board and reset the failed-election counter
        # chaos means the tracker forced the top card into law without a government
        context = self.public_context()
        self.policies[card] += 1
        self.tracker = 0
        self.emit('policy', actors=[] if chaos else [self.president, self.chancellor],
                  card=card, chaos=chaos, totals=dict(self.policies), context=context,
                  source=f'R{self.round}-chaos' if chaos else f'R{self.round}-hand')
        self._reshuffle()
        if self.policies['B'] == 5:
            # five blue policies win for the liberals
            self._win('L', 'five_blue')
        elif self.policies['R'] == 6:
            # six red policies win for the fascists
            self._win('F', 'six_red')
        elif chaos:
            # a forced top-card policy does not grant a presidential power
            self._next_round()
        else:
            # use the board for the starting player count, even if people have died
            # only red policies can grant powers; discuss before using the power
            board = 5 if self.n <= 6 else 7 if self.n <= 8 else 9
            self.power = POWERS[board].get(self.policies['R']) if card == 'R' else None
            # private legislation stays private until it ends, then both officials report
            self._discuss('power' if self.power else 'next',
                          [(self.president, f'R{self.round}-hand'),
                           (self.chancellor, f'R{self.round}-hand')])

    def _inactive(self):
        # called when a government is rejected or both officials agree to a veto
        self.tracker += 1
        self.emit('tracker', value=self.tracker)
        # A consented veto completes a legislative session; its discarded cards
        # must be available before a tracker-triggered top-deck policy.
        self._reshuffle()
        if self.tracker == 3:
            # after three failures, enact the top card and clear office term limits
            self.last_president = self.last_chancellor = None
            self.emit('draw_started', size=1, source=f'R{self.round}-chaos', context=self.public_context())
            self.draw_position += 1
            self._expire_peeks()
            self._enact(self.deck.pop(0), chaos=True)
        else:
            self._reshuffle()
            self._next_round()

    def _discuss(self, after, required=()):
        # start a new discussion with a fresh 20-dialogue allowance for the whole table
        # after tells us whether to vote, use a power, or move to the next presidency
        self.phase, self.after_discussion = 'discussion', after
        self.discussion_count = 0
        self.silent_seats = set()
        self.declined_reports = set()
        self.pending_questions = {}
        self.required_reports = list(required)
        self.pending_accusations = {}

    def _finish_discussion(self):
        if self.after_discussion == 'vote':
            # this was the discussion of a nominated government. now everyone votes
            self.phase = 'vote'
        elif self.after_discussion == 'power':
            # this was after legislation. the president still needs to use their power
            self.phase = 'power'
        else:
            # the government's actions are finished, so move on to the next president
            self._next_round()

    def apply(self, seat, action):
        """Reject before mutation (of data construction); matching a complete legal command prevents extra fields."""
        # carry out one chosen action and update the actual game state
        # check legality first so an invalid choice cannot partly change the game
        if action not in self.legal_actions(seat):
            raise ValueError(f'Illegal action for seat {seat} in phase {self.phase}.')
        self.commands.append(dict(seat=seat, action=deepcopy(action)))
        kind = action['type']
        if kind == 'nominate':
            # this is only a candidate for chancellor until the government wins a vote
            self.chancellor = action['target']
            self.election_number += 1
            self.votes = {}
            self.emit('nominated', actors=[seat, self.chancellor], president=seat,
                      target=self.chancellor, context=self.public_context())
            self._discuss('vote')
        elif kind == 'vote':
            # hold votes privately until everyone alive has voted
            self.votes[seat] = action['yes']
            if len(self.votes) == len(self.alive):
                # more than half must vote yes; a tie means the government fails
                passed = sum(self.votes.values()) > len(self.alive)/2
                self.emit('votes', actors=self.alive, votes=dict(self.votes), passed=passed,
                          context=self.public_context())
                if not passed:
                    # no cards are drawn; increase the tracker and move to the next round
                    self._inactive()
                else:
                    self.last_president, self.last_chancellor = self.president, self.chancellor
                    if self.policies['R'] >= 3:
                        self._ask_hitler(self.chancellor, 'election')
                    else:
                        self._begin_legislation()
        elif kind == 'answer_hitler':
            check = self.hitler_check
            # legal_actions already checked this is the actual answer, not a player's chosen lie
            self.emit('dialogue', actors=[seat], intent='hitler_answer', target=seat,
                      hitler=action['hitler'], reason=check['reason'],
                      wording='Yes, I am Hitler.' if action['hitler'] else 'No, I am not Hitler.')
            self.hitler_check = None
            if action['hitler']:
                self._win('F' if check['reason'] == 'election' else 'L',
                          'hitler_elected' if check['reason'] == 'election' else 'hitler_executed')
            else:
                self.not_hitler.add(seat)
                self.emit('not_hitler', actors=[seat], target=seat)
                if check['reason'] == 'election':
                    self._begin_legislation()
                else:
                    self._next_round()
        elif kind == 'discard':
            # remove the president's chosen card and pass the remaining two to the chancellor
            self.hand.remove(action['card']); self.discards.append(action['card'])
            self.private[self.chancellor]['cards'] = list(self.hand)
            self.private[self.chancellor]['cards_round'] = self.round
            source = f'R{self.round}-hand'
            self.private[self.president]['observations'][source]['passed'] = list(self.hand)
            # remember both sides of the same hand: what the president passed and chancellor got
            self._observe_private(self.chancellor, source, kind='chancellor_hand', received=list(self.hand))
            self.phase = 'chancellor_policy'
            self.emit('receive', actors=[self.chancellor], visibility=[self.chancellor], cards=list(self.hand))
        elif kind == 'enact':
            # enact the chosen card and discard the other card left in hand
            self.hand.remove(action['card']); self.discards.extend(self.hand); self.hand = []
            self._enact(action['card'])
        elif kind == 'veto':
            # a request alone does not discard anything; the president must agree
            self.phase = 'veto_response'
            self.emit('veto_requested', actors=[seat])
        elif kind == 'consent':
            self.emit('veto_response', actors=[seat], consent=action['yes'])
            if action['yes']:
                # both officials agreed: discard both cards and increase the tracker
                self.discards.extend(self.hand); self.hand = []
                self._inactive()
            else:
                # the president refused: the chancellor must now enact one of the two cards
                self.veto_refused, self.phase = True, 'chancellor_policy'
        elif kind == 'peek':
            # privately show the president the top three cards without removing them
            self.private[seat]['peek'] = list(self.deck[:3])
            self.private[seat]['peek_valid'] = True
            source = f'R{self.round}-peek'
            self._observe_private(seat, source, kind='peek', cards=list(self.deck[:3]))
            self.emit('peeked', actors=[seat], source=source, context=self.public_context())
            self.emit('peek_result', actors=[seat], visibility=[seat], cards=list(self.deck[:3]))
            # the president reports immediately, though their public report may be dishonest
            self._discuss('next', [(seat, source)])
        elif kind == 'investigate':
            # reveal party membership to the president, not the exact secret role
            # Hitler shows up as fascist, just like an ordinary fascist
            target = action['target']; self.investigated.add(target)
            party = 'L' if self.roles[target] == 'L' else 'F'
            self.private[seat].setdefault('investigations', {})[target] = party
            self.private[seat]['investigation'] = dict(target=target, party=party)
            source = f'R{self.round}-investigation'
            self._observe_private(seat, source, kind='investigation', target=target, party=party)
            self.emit('investigated', actors=[seat, target], target=target, source=source)
            self.emit('investigation_result', actors=[seat], visibility=[seat], target=target, party=party)
            # only the president saw the real party card. everyone else hears their report next
            self._discuss('next', [(seat, source)])
        elif kind == 'execute':
            # remove the target from future turns and votes
            target = action['target']; self.alive.remove(target)
            self.emit('executed', actors=[seat, target], target=target)
            self._ask_hitler(target, 'execution')
        elif kind == 'special':
            # if the chosen player was next anyway, continue AFTER that player next time
            original = self.president
            special = action['target']
            self.return_anchor = special if special == self._next_alive(original) else original
            self.president, self.chancellor = special, None
            self.phase, self.power = 'nominate', None
            self.round += 1
            self.recommendations = []
            self.emit('special_election', actors=[seat, special], president=special,
                      return_anchor=self.return_anchor)
            if 'recommend' in action:
                # this is advice, not a party claim. the incoming president still chooses
                recommendation = dict(speaker=seat, president=special, target=action['recommend'],
                                      id=f'R{self.round}-recommendation-{seat}')
                self.recommendations.append(recommendation)
                self.emit('dialogue', actors=[seat], intent='recommendation', **recommendation,
                          wording=f"I recommend that {self.seat_to_player[special]} nominate "
                                  f"{self.seat_to_player[action['recommend']]}." )
        elif kind == 'say':
            # record the statement; making a claim does not change anyone's actual role
            payload = {key: value for key, value in action.items() if key != 'type'}
            # claim IDs describe the source, speaker, and contents, so repetitions keep one ID
            if action.get('source') and action['intent']!='silence':
                payload['claim_id'] = claim_id(seat, action)
            if getattr(self,'contextual_silence',False):
                question=self.pending_questions.pop(seat,None)
                if action['intent']=='silence':
                    declining=bool(self.required_reports and self.required_reports[0]==(seat,action.get('source')))
                    payload['silence_kind']='report_decline' if declining else 'question_dodge' if question is not None or seat in self.pending_accusations else 'conversational_pass'
                    if question is not None:payload['unanswered_question']=question
                    if declining:self.declined_reports.add((seat,action['source']))
                if action['intent']=='request':
                    self.pending_questions[action['target']]=len(self.events)+1
            if action['intent'] == 'silence':
                accusation = self.pending_accusations.pop(seat, None)
                if accusation is not None:
                    payload['unanswered_accusation'] = accusation
            else:
                self.pending_accusations.pop(seat, None)
            if action['intent'] in ('accusation', 'counteraccusation'):
                # use public sequence numbers so hidden events cannot leak through this label
                accusation = 'accusation-' + str(1 + sum(e['visibility'] == 'public' for e in self.events))
                payload['accusation_id'] = accusation
                payload['accusation_target'] = action['target']
                self.pending_accusations[action['target']] = accusation
            elif action['intent'] == 'hand_report':
                # contradicting the other official's version is also a concrete accusation
                other = next((e for e in reversed(self.events) if e['kind'] == 'dialogue'
                              and e['actors'] != [seat] and e['data'].get('source') == action['source']
                              and e['data'].get('intent') == 'hand_report'), None)
                if other:
                    their = other['data'].get('passed', other['data'].get('received'))
                    ours = action.get('passed', action.get('received'))
                    dispute = (payload['claim_id'], other['data']['claim_id'])
                    if sorted(their) != sorted(ours) and dispute not in self.report_disputes:
                        self.report_disputes.add(dispute)
                        accusation = 'accusation-' + str(1 + sum(e['visibility'] == 'public' for e in self.events))
                        payload['accusation_id'] = accusation
                        payload['accusation_target'] = other['actors'][0]
                        self.pending_accusations[other['actors'][0]] = accusation
            if 'evidence' in payload:
                # translate the player's public event references back to internal event IDs
                public_events = [e for e in self.events if e['visibility'] == 'public']
                payload['evidence'] = [public_events[ref - 1]['id'] for ref in payload['evidence']]
            self.emit('dialogue', actors=[seat], **payload,
                      wording=self._wording(seat, action))
            if self.required_reports and action.get('source') == self.required_reports[0][1]:
                # that required report is done; let the next required speaker go, if there is one
                self.required_reports.pop(0)
            self.discussion_count += 1
            if action['intent'] == 'silence':
                self.silent_seats.add(seat)
            else:
                # someone added a statement, so ask everyone again whether they have more to say
                self.silent_seats.clear()
            if self.discussion_count >= MAX_DISCUSSION_DIALOGUES or self.silent_seats.issuperset(self.alive):
                # stop at 20 total dialogues, or earlier if EVERY living player has gone silent
                # there is no separate limit on how many times one person may speak
                self._finish_discussion()
        self.assert_conservation()

    def _wording(self, seat, action):
        # wording describes only the submitted claim, never the engine's secret truth
        intent = action['intent']
        if intent == 'hand_report':
            # look for this speaker's earlier version of this particular hand
            previous = next((e['data'] for e in reversed(self.events)
                             if e['kind'] == 'dialogue' and e['actors'] == [seat]
                             and e['data'].get('source') == action['source']), None)
            correction = ('I need to correct my earlier report. ' if previous and any(
                previous.get(k) != action.get(k) for k in ('drawn', 'passed', 'received')) else '')
            if 'drawn' in action:
                # presidents describe both the draw and pass; chancellors describe only receipt
                return correction + f"I drew {action['drawn']} and passed {action['passed']}."
            return correction + f"I received {action['received']}."
        if intent == 'investigation_claim':
            return f"I investigated {self.seat_to_player[action['target']]}; the party card was {action['party']}."
        if intent == 'peek_claim':
            return f"I saw the next three cards in this order: {action['cards']}."
        if intent == 'silence':
            return 'I decline to report this hand during this discussion.' if action.get('source') else 'I have nothing new to add.'
        target = self.seat_to_player[action.get('target', seat)]
        if intent == 'request':
            return f"{target}, can you explain your vote in public event {action['evidence']}?"
        if intent == 'defense':
            return f"{target}, my vote reflects the proposed government and election tracker; my card reports are on the record."
        if intent == 'agreement':
            return f"I support {target}'s explanation. A red policy alone does not prove they chose red over blue."
        if intent in ('accusation', 'counteraccusation'):
            return f"{target}, your explanation does not resolve the evidence in {action['evidence']}."
        return f"{intent.replace('_', ' ')} about seat {action.get('target', seat)}; evidence {action.get('evidence', [])}."

    def assert_conservation(self):
        # check that no cards were created or lost while carrying out an action
        # deck + discards + current hand + enacted policies must still total 11 red and 6 blue
        pool = Counter(self.deck+self.discards+self.hand)
        pool.update(self.policies)
        assert pool == Counter({'R': 11, 'B': 6}), pool

    def research_snapshot(self):
        """Explicit spoilers for local research ONLY; never passed to an agent."""
        # this includes everyone's secrets and the deck order, unlike a player's view
        return deepcopy(dict(roles=self.roles, deck=self.deck, discards=self.discards,
                             private=self.private, events=self.events, initial=self.initial,
                             commands=self.commands))
