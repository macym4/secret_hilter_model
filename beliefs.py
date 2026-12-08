"""

Exact role beliefs from the facts an individual player can see.

"""


from itertools import combinations
from itertools import product
from copy import deepcopy
from math import exp, isfinite

from game import ROLE_COUNTS
import models
import credibility

# adjustable inference assumptions; actual report credibility lives in credibility.py
# increasing this makes public actions and claims change opinions more strongly
SOFT_EVIDENCE_STRENGTH = 1.0
# allow some nominations to be random rather than perfectly following our strategy model
NOMINATION_UNIFORM_SHARE = 0.65
# even an unexpected vote can happen. don't rule out a role just because of one vote
BALLOT_NOISE_FLOOR = 0.15
# a disagreement between officials gives extra weight to them being on opposite teams
OPPOSITE_TEAM_DISPUTE_BONUS = 0.25
# leave a small chance that someone chose differently than our strategy predicted
MODEL_ERROR_FLOOR = 0.001
# these describe perceived PUBLIC suspicion, separately from actual role beliefs
TABLE_NOMINATION_SIGNAL = 0.10
TABLE_YES_SIGNAL = 0.04
TABLE_NO_SIGNAL = 0.12
TABLE_TRACKER_DISCOUNT = 0.50
TABLE_OPINION_MIN = 0.0
TABLE_OPINION_MAX = 1.0
# multiply fascist-versus-liberal odds by this same amount when someone ignores an accusation
ACCUSED_SILENCE_ODDS = 1.5
ACCUSED_SILENCE_TABLE_SIGNAL = 0.10
# a proved inaccurate report favors fascist explanations, without proving someone's role
VERIFIED_LIE_ODDS = 2.0
DEFINITE_DISPUTE_ODDS = 2.0
# Hitler may read a false liberal clearance of themselves as a possible team signal
# this remains uncertain and uses only the public report plus Hitler's own known role
HITLER_SIGNAL_TEAM_ODDS = 1.5

# Silence is soft evidence: retain a tiny alternative mass rather than manufacture
# an irreversible role fact. This rounds to 100% but is below the exposure threshold.
SILENCE_CERTAINTY_EPSILON = 1e-9
# Performance only; tests compare cached and uncached continuations exactly.
CACHE_HAND_LIKELIHOODS = True


def silence_likelihoods(posterior, speaker, increment):
    """Preserve within-team role ratios while raising the speaker's marginal by increment.

    Verified zero/one marginals stay fixed. Called once per actual silence and by
    Memo with identical settings. The returned factors are persisted by BeliefState.
    """
    team = sum(w for r,w in posterior.items() if r[speaker] != 'L')
    liberal = sum(w for r,w in posterior.items() if r[speaker] == 'L')
    if not 0 <= increment <= 1:
        raise ValueError('Silence increment must be between zero and one.')
    if increment == 0 or team <= 0 or liberal <= 0:
        return 1.0, 1.0
    p = team/(team+liberal)
    if p >= 1-SILENCE_CERTAINTY_EPSILON:
        return 1.0, 1.0
    target = min(1-SILENCE_CERTAINTY_EPSILON, p+increment)
    return target/p, (1-target)/(1-p)


def silence_posterior(posterior, speaker, increment):
    team_factor, liberal_factor = silence_likelihoods(posterior, speaker, increment)
    return _normalize({r: w*(team_factor if r[speaker] != 'L' else liberal_factor)
                       for r,w in posterior.items()})


# one possible set of roles for the whole table, in seat order
# for example, ('L', 'F', 'L', 'H', 'L', 'L') assigns Hitler to seat 3
RoleAssignment = tuple[str, ...]
# each possible assignment is a dictionary key; its value is its probability
RoleBeliefs = dict[RoleAssignment, float]


def role_beliefs(view: dict) -> RoleBeliefs:
    """Start uniformly and retain only assignments compatible with this view."""
    # work out every possible role assignment that fits what this player knows
    # start uniformly means give every possible assignment the same probability
    # these beliefs use verified facts, not suspicions from votes or public claims
    player_count = view["players"]
    # this count is ordinary fascists only; Hitler gets a separate seat below
    # the underscores mean we do not need the liberal or Hitler counts here
    _, fascist_count, _ = ROLE_COUNTS[player_count]
    seats = range(player_count)
    # known_roles includes this player's own role and any teammates they can see
    known_roles = view["known_roles"]
    # being confirmed not Hitler does not necessarily mean someone is liberal
    not_hitler = set(view["not_hitler"])
    # use this player's private investigation results, or an empty dictionary if none
    investigations = view["private"].get("investigations", {})
    # a world means one possible assignment of roles, not a separate simulated game
    worlds = []

    # try each seat as Hitler, then try every way to place the ordinary fascists
    for hitler_seat in seats:
        if hitler_seat in not_hitler:
            # we already know this person isn't Hitler, so skip this possibility
            continue
        other_seats = [seat for seat in seats if seat != hitler_seat]
        # combinations picks groups of the required size without counting a group twice
        for fascist_seats in combinations(other_seats, fascist_count):
            # assign H to the chosen Hitler, F to the chosen fascists, and L to everyone else
            roles = tuple(
                "H" if seat == hitler_seat else "F" if seat in fascist_seats else "L"
                for seat in seats
            )
            if any(roles[seat] != role for seat, role in known_roles.items()):
                # if even one known role disagrees, this whole assignment is impossible
                continue
            if any(
                ("L" if roles[seat] == "L" else "F") != party
                for seat, party in investigations.items()
            ):
                # investigations reveal party, not whether someone is specifically Hitler
                # both F and H must match a fascist result; only L matches a liberal result
                # skip the assignment if any result disagrees
                continue
            # nothing contradicted the player's facts, so keep this possible world
            worlds.append(roles)

    if not worlds:
        # the facts contradict each other; do not silently replace them with guesses
        raise ValueError("No role assignments fit the player's verified information.")

    # split probability equally among the remaining worlds so the total is 1
    # for example, four possible worlds each get probability 0.25
    weight = 1 / len(worlds)
    return dict.fromkeys(worlds, weight)


def probability_fascist_team(beliefs: RoleBeliefs, seat: int) -> float:
    # add the probabilities of every world where this player is F or H
    # the result is the chance they belong to the fascist team, including Hitler
    return sum(weight for roles, weight in beliefs.items() if roles[seat] != "L")


def probability_hitler(beliefs: RoleBeliefs, seat: int) -> float:
    # add only worlds where this player is Hitler, not an ordinary fascist
    return sum(weight for roles, weight in beliefs.items() if roles[seat] == "H")


def probability_both_fascist(beliefs: RoleBeliefs, first: int, second: int) -> float:
    # count worlds where BOTH players belong to the fascist team at the same time
    # this includes Hitler and does not mean the chance that at least one is fascist
    # use the shared worlds because the players' roles are not independent:
    # assigning a fascist role to one seat leaves fewer available for other seats
    return sum(
        weight for roles, weight in beliefs.items()
        if roles[first] != "L" and roles[second] != "L"
    )


def _normalize(weights):
    total = sum(weights.values())
    if total <= 0 or not isfinite(total):
        raise ValueError('The observations leave no supported role assignment.')
    return {roles: value/total for roles, value in weights.items()}


class BeliefState:
    """Remember evidence across rounds, using only this listener's view."""

    def __init__(self, view, settings, credibility_row=None):
        self.seat = view['seat']
        # initial holds the starting possibilities. posterior holds the current beliefs
        # both describe complete role assignments, not separate independent guesses per person
        self.initial = role_beliefs(view)
        self.posterior = dict(self.initial)
        self.settings = settings
        self.seen = set()
        self.credibility = credibility_row if credibility_row is not None else credibility.CredibilityRow(self.seat)
        # freeze a claim's weight when first heard; it must not improve its own credibility
        self.report_weights = {}
        self.claim_history = {}
        # factors stores how much each nomination or vote supports each possible assignment
        # draws, peeks, and reports keep the evidence needed to reconsider old hands later
        self.factors = {}
        self.admissions = set()
        self.draws = {}
        self.peeks = {}
        self.reports = {}
        self.private_observations = {}
        # an epoch means the part of the game between shuffles
        # the first deck starts with 11 reds and 6 blues
        self.epochs = {0: (11, 6)}
        # row i is what this listener estimates voter i thinks about each player
        # this uses expressed public choices, never another agent's private state
        prior = sum(role != 'L' for role in next(iter(self.initial))) / view['players']
        self.table_opinions = [[prior]*view['players'] for _ in range(view['players'])]
        self.update(view, settings)

    def table_suspicion(self, target, alive=None):
        # average how suspicious we think the other voters find this person
        # this can differ from how suspicious WE personally find them
        voters = list(range(len(self.table_opinions))) if alive is None else alive
        return sum(self.table_opinions[v][target] for v in voters)/len(voters)

    def _table_signal(self, voter, target, amount):
        # move our estimate of this voter's opinion, keeping it between the allowed limits
        self.table_opinions[voter][target] = max(TABLE_OPINION_MIN, min(
            TABLE_OPINION_MAX, self.table_opinions[voter][target] + amount))

    def update(self, view, settings=None):
        if settings is not None:
            self.settings = settings
        observations = view.get('private', {}).get('observations', {})
        private_changed = observations != self.private_observations
        self.private_observations = deepcopy(observations)
        changed = private_changed
        for event in view['events']:
            if event['id'] in self.seen:
                # we already processed this event. seeing the history again is not new evidence
                continue
            self.seen.add(event['id'])
            kind, data = event['kind'], event['data']
            context = data.get('context', view)
            # use the board and available choices from WHEN the action happened
            if kind == 'nominated':
                # choosing someone suggests the president wants the table to accept them
                # it changes perceived suspicion, but does not count as testing their cards
                self._association(data['president'], data['target'], view)
                self._nomination(event, context)
                self._table_signal(data['president'], data['target'], -TABLE_NOMINATION_SIGNAL)
                changed = True
            elif kind == 'votes':
                if context.get('election_number', 1) > 1:
                    for voter, yes in data['votes'].items():
                        if yes:
                            for target in (context['president'], context['chancellor']):
                                self._association(int(voter), target, view, strength=.25 * TABLE_TRACKER_DISCOUNT ** context['tracker'])
                self._ballots(event, context)
                for voter, yes in data['votes'].items():
                    # yes suggests less suspicion of the pair; no suggests more suspicion
                    amount = -TABLE_YES_SIGNAL if yes else TABLE_NO_SIGNAL
                    amount *= TABLE_TRACKER_DISCOUNT ** context['tracker']
                    # discount this signal near chaos because someone may vote yes just to avoid it
                    for target in (context['president'], context['chancellor']):
                        self._table_signal(int(voter), target, amount)
                changed = True
            elif kind == 'draw_started':
                # remember that cards were drawn, without pretending we saw their colors
                self.draws[data['source']] = dict(data, order=event['id'], policy=None)
            elif kind == 'policy':
                # attach the enacted color to the hand that produced it
                source = data['source']
                self.draws[source]['policy'] = data['card']
                changed = True
            elif kind == 'peeked':
                self.peeks[data['source']] = dict(data, order=event['id'], actor=event['actors'][0])
            elif kind == 'reshuffled':
                # enacted cards stay out of the deck. all other cards return to the shuffled pool
                self.epochs[data['epoch']] = (11-data['policies']['R'], 6-data['policies']['B'])
                changed = True
            elif kind == 'dialogue' and data.get('intent') in ('agreement', 'recommendation', 'proposal'):
                self._association(event['actors'][0], data['target'], view)
                changed = True
            elif kind == 'dialogue' and data.get('source') and data.get('intent') != 'silence':
                # changing a report replaces its earlier version instead of multiplying
                # the same observation again. an identical repetition does nothing
                key = (data['source'], event['actors'][0])
                report = {k: v for k, v in data.items() if k != 'wording'}
                speaker = event['actors'][0]
                identity = credibility.claim_id(speaker, report)
                self.report_weights.setdefault(identity, self.credibility.rating(speaker))
                self.claim_history[identity] = (speaker, report)
                record = self.draws.get(data['source'], {})
                if (self.settings.get('exposure_model') and report.get('received') == 'RB'
                        and record.get('policy') == 'R'
                        and record.get('context', {}).get('chancellor') == speaker):
                    self.admissions.add(speaker)
                if (report['intent'] == 'investigation_claim' and report['target'] == self.seat
                        and report['party'] == 'L' and view.get('known_roles', {}).get(self.seat) == 'H'
                        and speaker not in view.get('known_roles', {})):
                    self.factors[('team_signal', identity)] = {
                        r: HITLER_SIGNAL_TEAM_ODDS if r[speaker] != 'L' else 1.0 for r in self.initial}
                if self.reports.get(key) != report:
                    self.reports[key] = report
                    changed = True
            elif (kind == 'dialogue' and data.get('intent') == 'silence'
                  and self.settings.get('silence_suspicion_increment', 0) > 0
                  and (not self.settings.get('contextual_silence',False) or data.get('silence_kind') in ('report_decline','question_dodge'))):
                speaker = event['actors'][0]
                # Reconcile earlier evidence first; the new silence alone adds 20 pp.
                self._recompute(view)
                increment = self.settings['silence_suspicion_increment']
                team_factor, liberal_factor = silence_likelihoods(self.posterior, speaker, increment)
                self.factors[('uniform_silence', event['id'])] = {
                    r: team_factor if r[speaker] != 'L' else liberal_factor for r in self.initial}
                for voter in view['alive']:
                    if voter != speaker:
                        self._table_signal(voter, speaker, increment)
                # This replaces, rather than stacks with, the accused-silence rule.
                # The seen-event set makes observing/replaying this event idempotent.
                changed = True
            elif kind == 'dialogue' and data.get('unanswered_accusation'):

                speaker = event['actors'][0]
                identity = data['unanswered_accusation']
                if ('silence', identity) not in self.factors:
                    # this is suspicion, NOT a verified lie or a credibility penalty
                    self.factors[('silence', identity)] = {
                        r: ACCUSED_SILENCE_ODDS if r[speaker] != 'L' else 1.0 for r in self.initial}
                    for voter in view['alive']:
                        self._table_signal(voter, speaker, ACCUSED_SILENCE_TABLE_SIGNAL)
                    changed = True
            elif kind in ('not_hitler', 'executed', 'investigation_result', 'veto_response'):
                changed = True
                if kind == 'veto_response' and data['consent']:
                    # these cards left the deck, but neither color was enacted from this hand
                    source = f"R{event['round']}-hand"
                    if source in self.draws:
                        self.draws[source]['policy'] = 'veto'
        if changed:
            for identity, (speaker, report) in self.claim_history.items():
                if identity in self.credibility.checked:
                    continue
                verified = credibility.verify_claim(view, speaker, report)
                if verified is not None and self.credibility.record(speaker, identity, verified):
                    if not verified:
                        self.factors[('verified_lie', identity)] = {
                            r: VERIFIED_LIE_ODDS if r[speaker] != 'L' else 1.0 for r in self.initial}
            for group in credibility.inconsistent_groups(view, self.reports):
                self.factors[('definite_dispute', group)] = {
                    r: DEFINITE_DISPUTE_ODDS if any(r[s] != 'L' for _, s in group) else 1.0
                    for r in self.initial}
            # combine the remembered evidence only when something relevant has changed
            self._recompute(view)
        return self.posterior

    def _association(self, speaker, target, view=None, strength=1.0):
        if view is not None and self.settings.get('exposure_model'):
            self._recompute(view)
        if (not self.settings.get('exposure_model') or speaker == self.seat or speaker == target
                or not models.exposed(self.posterior, speaker)):
            return
        # One bounded signal per directed pair, shared across nomination and endorsement.
        # Repetition never multiplies guilt by association; private facts still dominate.
        key = ('association', speaker, target)
        odds = self.settings['association_odds'] ** strength
        previous = self.factors.get(key, {})
        self.factors[key] = {r: max(previous.get(r, 1.0), odds if r[target] != 'L' else 1.0) for r in self.initial}

    def report_weight(self, speaker, report):
        identity = credibility.claim_id(speaker, report)
        return self.report_weights.get(identity, credibility.INITIAL_CREDIBILITY)

    def _nomination(self, event, view):
        p, target = view['president'], view['chancellor']
        if p == self.seat:
            # our own nomination isn't new information about someone else's secret role
            return
        candidates = view['eligible']
        # the listener approximates the nominator's incentives; it does not read their mind
        scores = models.nomination_scores(view,self.posterior,self.settings,candidates=candidates)
        lib = models.normalized_scores([scores[s] for s in candidates])
        index = candidates.index(target)
        likelihoods = {}
        for roles in self.initial:
            if roles[p] == 'L':
                # in this possible world, estimate how a liberal would choose among the nominees
                probability = lib[index]
            else:
                # in a fascist world, include cover and the chance to get Hitler elected
                scores = [-self.settings['nomination_cover_weight']*float(roles[s] != 'L')
                          + (self.settings['late_hitler_bonus'] if roles[p] == 'F' and
                             roles[s] == 'H' and view['policies']['R'] >= 3 else 0)
                          for s in candidates]
                probability = models.normalized_scores(scores)[index]
            likelihoods[roles] = (NOMINATION_UNIFORM_SHARE/len(candidates) +
                                  (1-NOMINATION_UNIFORM_SHARE)*probability)
        self.factors[('nomination', event['id'])] = likelihoods

    def _ballots(self, event, view):
        if view.get('election_number') == 1:
            # everyone is supposed to approve the first election, so it tells us little about roles
            return
        liberal_yes = {}
        for voter in event['data']['votes']:
            voter = int(voter)
            possible = {r: w for r, w in self.posterior.items() if r[voter] == 'L'}
            # if this listener already knows the voter is fascist, this liberal branch
            # is irrelevant to their surviving worlds
            liberal_yes[voter] = (models.liberal_approval(view, _normalize(possible), self.settings)
                                  if sum(possible.values()) else False)
        likelihoods = {}
        for roles in self.initial:
            value = 1.0
            for voter, yes in event['data']['votes'].items():
                voter = int(voter)
                if voter == self.seat:
                    # don't treat our own vote as independent evidence confirming our beliefs
                    continue
                expectation = (float(liberal_yes[voter]) if roles[voter] == 'L' else
                               models.fascist_approval(view, {roles: 1.0}, self.settings))
                probability = BALLOT_NOISE_FLOOR + (1-2*BALLOT_NOISE_FLOOR)*expectation
                value *= probability if yes else 1-probability
                # a no vote uses the chance of NOT approving under this possible role assignment
            likelihoods[roles] = value
        self.factors[('ballots', event['id'])] = likelihoods

    def _hand_emission(self, roles, source, record, red_drawn):
        # ask how well this possible draw and role assignment explain the policy and reports
        # this is one explanation to weigh, not a claim that we know the hidden hand
        context, outcome = record['context'], record['policy']
        if record['size'] == 1:
            # chaos enacts the drawn card directly, so its color must match the policy
            return float(red_drawn == (outcome == 'R'))
        if outcome is None:
            # there is no policy result to explain yet
            return 1.0
        p, c, board = context['president'], context['chancellor'], context['policies']
        passed = models.passed_red(red_drawn, roles[p], roles[c], board, self.settings)
        private = self.private_observations.get(source, {})
        if 'drawn' in private and private['drawn'].count('R') != red_drawn:
            # the president saw the draw firsthand. a different draw is impossible for them
            return 0.0
        actual_pass = private.get('passed', private.get('received'))
        if actual_pass is not None and actual_pass.count('R') != passed:
            # keep a small action-model error, but never contradict the observed hand
            passed = actual_pass.count('R')
            if passed > red_drawn or 2-passed > 3-red_drawn:
                # the two passed cards cannot contain more of a color than the original draw
                return 0.0
            choice_error = MODEL_ERROR_FLOOR
        else:
            choice_error = 1.0
        if outcome == 'veto':
            # with no enacted policy, only the card handling needs to be explained here
            value = choice_error
        else:
            red_chance = (1.0 if passed == 2 else 0.0 if passed == 0 else
                          models.red_choice(roles[c], board, self.settings))
            # a forced hand cannot enact the opposite color. an unexpected choice
            # from a mixed hand remains possible under a small behavior-error model
            if passed == 1 and not (self.settings.get('exposure_model') and roles[c] == 'L'):
                red_chance = max(MODEL_ERROR_FLOOR, min(1-MODEL_ERROR_FLOOR, red_chance))
            value = choice_error * (red_chance if outcome == 'R' else 1-red_chance)
        reports = []
        for speaker in (p, c):
            report = self.reports.get((source, speaker))
            if not report or speaker == self.seat:
                # use our actual private evidence rather than believing our own public claim
                continue
            accurate = (report['drawn'].count('R') == red_drawn and report['passed'].count('R') == passed
                        if 'drawn' in report else report['received'].count('R') == passed)
            trust = self.report_weight(speaker, report)
            value *= trust if accurate else 1-trust
            reports.append(report)
        pr, cr = self.reports.get((source, p)), self.reports.get((source, c))
        if pr and cr and self.seat not in (p, c) and pr.get('passed') != cr.get('received'):
            # an outsider hears two incompatible versions of the SAME two cards
            # this favors opposite-team explanations without deciding who must be lying
            if (roles[p] == 'L') != (roles[c] == 'L'):
                value *= 1+OPPOSITE_TEAM_DISPUTE_BONUS
        return value

    def _epoch_likelihood(self, roles, epoch):
        # move forward through possible decks. a later peek can guide a FUTURE draw,
        # but it doesn't softly reweight an earlier government's report anymore
        # definite contradictions are checked separately in credibility.py
        red, blue = self.epochs[epoch]
        states = {(red, blue, ''): 1.0}
        likelihood = 1.0
        events = [(r['order'], 'draw', s, r) for s, r in self.draws.items()
                  if r['context']['deck_epoch'] == epoch and r['policy'] is not None]
        events += [(r['order'], 'peek', s, r) for s, r in self.peeks.items()
                   if r['context']['deck_epoch'] == epoch]
        for _, kind, source, record in sorted(events):
            next_states = {}
            emission = mass = 0.0
            own = self.private_observations.get(source, {})
            if kind == 'peek' and not own:
                # hearing a peek report affects top-card forecasts, but is not firsthand evidence
                continue
            for (r, b, prefix), weight in states.items():
                if kind == 'peek':
                    cards = ''.join(own['cards'])
                    if prefix and not cards.startswith(prefix):
                        continue
                    rr, bb, chance = r, b, 1.0
                    for j, card in enumerate(cards):
                        if j >= len(prefix):
                            chance *= (rr if card == 'R' else bb)/(rr+bb) if rr+bb else 0
                        rr -= card == 'R'
                        bb -= card == 'B'
                    if chance and min(rr, bb) >= 0:
                        key = (r, b, cards)
                        next_states[key] = next_states.get(key, 0) + weight*chance
                else:
                    size = record['size']
                    known = prefix[:size]
                    kr, kb = known.count('R'), known.count('B')
                    for unknown_red in range(size-len(known)+1):
                        count = kr+unknown_red
                        chance = models.draw_probability(r-kr, b-kb, size-len(known), unknown_red)
                        if 'drawn' in own and own['drawn'].count('R') != count:
                            continue
                        hand = own.get('passed', own.get('received'))
                        if hand is not None and not hand.count('R') <= count <= hand.count('R')+1:
                            continue
                        outcome = record['policy']
                        if (outcome == 'R' and count == 0) or (outcome == 'B' and count == size):
                            continue
                        probability = weight*chance
                        mass += probability
                        emission += probability*self._hand_emission(roles, source, record, count)
                        key = (r-count, b-(size-count), prefix[size:])
                        next_states[key] = next_states.get(key, 0) + probability
            total = sum(next_states.values())
            if total <= 0:
                raise ValueError('No deck fits the firsthand observations.')
            # normalize the physical deck possibilities WITHOUT carrying role/report weights
            # into later hands. otherwise later cards would softly change old suspicions again
            states = {k: v/total for k, v in next_states.items() if v}
            if kind == 'draw':
                likelihood *= emission/mass if mass else 0
        return likelihood

    def _recompute(self, view):
        # start from the original possibilities and apply ALL remembered evidence
        # starting here does not erase bias: earlier observations are included again too
        allowed = role_beliefs(view)
        # Votes/silence/associations alter role factors but do not change card likelihoods.
        # Include every input used by _epoch_likelihood/_hand_emission; no other mind is read.
        signature = repr((self.seat, self.epochs, self.draws, self.peeks,
                          self.private_observations, self.reports, self.report_weights,
                          self.settings, MODEL_ERROR_FLOOR, OPPOSITE_TEAM_DISPUTE_BONUS,
                          credibility.INITIAL_CREDIBILITY)) if CACHE_HAND_LIKELIHOODS else None
        if not CACHE_HAND_LIKELIHOODS or signature != getattr(self, '_hand_signature', None):
            self._hand_signature, self._hand_likelihoods = signature, {}
        weights = {}
        for roles, prior in self.initial.items():
            if roles not in allowed:
                # verified facts can rule out a whole assignment regardless of old suspicions
                weights[roles] = 0.0
                continue
            value = prior
            for key, factor in self.factors.items():
                strength = 1.0 if key[0] in ('silence', 'uniform_silence', 'verified_lie', 'definite_dispute') else SOFT_EVIDENCE_STRENGTH
                value *= factor[roles] ** strength
            for epoch in self.epochs:
                cache_key = (roles, epoch)
                if cache_key not in self._hand_likelihoods:
                    self._hand_likelihoods[cache_key] = self._epoch_likelihood(roles, epoch)
                value *= self._hand_likelihoods[cache_key] ** SOFT_EVIDENCE_STRENGTH
            for (source, speaker), report in self.reports.items():
                if report['intent'] == 'investigation_claim' and speaker != self.seat:
                    # hearing a party claim is softer evidence than seeing the party card yourself
                    matches = (roles[report['target']] == 'L') == (report['party'] == 'L')
                    trust = self.report_weight(speaker, report)
                    value *= (trust if matches else 1-trust) ** SOFT_EVIDENCE_STRENGTH
            weights[roles] = value
        if self.settings.get('exposure_model'):
            for source, record in self.draws.items():
                if record['policy'] != 'R' or record['size'] != 3:
                    continue
                c = record['context']['chancellor']
                report = self.reports.get((source, c), {})
                own = self.private_observations.get(source, {})
                hand = own.get('received', own.get('passed', []))
                # Self-report RB + public red is an admission, even without firsthand access.
                # Keep admissions after corrections; never alter verified-report counts here.
                if sorted(report.get('received', '')) == ['B', 'R'] or sorted(hand) == ['B', 'R']:
                    self.admissions.add(c)
            for speaker in sorted(self.admissions):
                restricted = {r: w if r[speaker] != 'L' else 0.0 for r,w in weights.items()}
                # An inconsistent admission cannot override private role facts or destroy all worlds.
                if sum(restricted.values()):
                    weights = restricted
        self.posterior = _normalize(weights)
        # normalization makes the remaining probabilities add up to 1

    def valid_peek(self, view):
        # only return a peek as a prediction if the deck hasn't moved or shuffled since then
        private = view.get('private', {})
        return ''.join(private['peek']) if private.get('peek_valid') else None

    def top_red(self, view):
        own = self.valid_peek(view)
        if own:
            # we saw the top card ourselves, so its chance of being red is either 0 or 1
            return float(own[0] == 'R')
        p = models.public_red_rate(view['policies'])
        for source, peek in reversed(list(self.peeks.items())):
            context = peek['context']
            if context['deck_epoch'] != view['deck_epoch'] or context['draw_position'] != view['draw_position']:
                # this report describes an older deck position, not the current top card
                continue
            claim = self.reports.get((source, peek['actor']))
            if claim:
                # someone else's claim shifts the estimate but does not make us certain
                trust = self.report_weight(peek['actor'], claim)
                a = trust if claim['cards'][0] == 'R' else 1-trust
                b = 1-trust if claim['cards'][0] == 'R' else trust
                return p*a/(p*a+(1-p)*b)
        return p

    def public_view(self, view):
        # useful for forecasting an audience: remove this agent's firsthand information
        public = {k: v for k, v in view.items() if k not in ('role', 'hand', 'legal_actions')}
        return dict(public, seat=None, known_roles={}, private={}, legal_actions=[], not_hitler=view['not_hitler'],
                    events=[e for e in view['events'] if isinstance(e['id'], int)])
