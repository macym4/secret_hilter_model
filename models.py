"""Shared strategy math. All adjustable behavior settings come from agents.py."""

from math import comb, exp
from functools import lru_cache


@lru_cache(maxsize=4096)
def draw_probability(red, blue, size, red_drawn):
    if min(red, blue, red_drawn, size - red_drawn) < 0 or red + blue < size:
        return 0.0
    if red_drawn > red or size - red_drawn > blue:
        return 0.0
    return comb(red, red_drawn) * comb(blue, size - red_drawn) / comb(red + blue, size)


def red_choice(role, board, settings):
    # a mixed hand gives a real choice. a one-color hand is handled separately
    if role == 'L':
        return 0.0
    if settings.get('outcome_cards'):
        # Cheap bounded action prior for inference/ticket forecasts; actual card
        # decisions use card_strategy with reports, elections and execution risk.
        difference=enactment_win(board,'R')-enactment_win(board,'B')
        return 1/(1+exp(-difference/settings.get('card_forecast_temperature',.10)))
    if board['R'] >= settings['urgent_red'] or board['B'] >= settings['urgent_blue']:
        return 1.0
    return settings['red_choices'][role][int(board['R'] >= 3)]


def passed_red(red_drawn, president_role, chancellor_role, board, settings):
    # return how many reds the president leaves in the two-card hand
    if red_drawn == 0:
        return 0
    if red_drawn == 3:
        return 2
    if president_role == 'L':
        # forcing blue takes priority. this cannot overlap the user's testing conditions
        force_blue = board['R'] - board['B'] >= settings['force_blue_lead']
        test = (board['R'] <= settings['test_red_max'] or
                (board['R'] == settings['test_red_exact'] and
                 board['B'] >= settings['test_blue_min']))
        return 0 if red_drawn == 1 and (force_blue or not test) else 1
    if settings.get('outcome_cards'):
        # One-step expected outcome prior, never the real agent's final decision.
        return 2 if red_drawn==2 else 1
    urgent = board['R'] >= settings['urgent_red'] or board['B'] >= settings['urgent_blue']
    losing_race = president_role == 'F' and board['B'] - board['R'] >= settings['force_red_lead']
    opening_allies = board['R'] == board['B'] == 0 and chancellor_role != 'L'
    return 2 if red_drawn == 2 and (urgent or losing_race or opening_allies) else 1


def policy_red_probability(roles, president, chancellor, board, settings, red, blue):
    total = 0.0
    for count in range(4):
        passed = passed_red(count, roles[president], roles[chancellor], board, settings)
        choice = 1.0 if passed == 2 else 0.0 if passed == 0 else red_choice(roles[chancellor], board, settings)
        total += draw_probability(red, blue, 3, count) * choice
    return total


@lru_cache(maxsize=4096)
def race_win(red_policies, blue_policies, red_probability):
    # approximate the remaining policy race using the same red chance each time
    if red_policies >= 6:
        return 1.0
    if blue_policies >= 5:
        return 0.0
    reds_needed, blues_needed = 6 - red_policies, 5 - blue_policies
    draws = reds_needed + blues_needed - 1
    return sum(comb(draws, k) * red_probability**k * (1-red_probability)**(draws-k)
               for k in range(reds_needed, draws + 1))


def public_red_rate(board):
    # this is an estimate over unenacted cards, not access to the actual deck
    return (11 - board['R']) / (17 - board['R'] - board['B'])


def ticket_win(beliefs, president, chancellor, board, settings, peek=None):
    red_rate = public_red_rate(board)
    after_red = race_win(board['R'] + 1, board['B'], red_rate)
    after_blue = race_win(board['R'], board['B'] + 1, red_rate)
    value = 0.0
    for roles, weight in beliefs.items():
        if board['R'] >= 3 and roles[chancellor] == 'H':
            value += weight
            continue
        if peek:
            passed = passed_red(peek.count('R'), roles[president], roles[chancellor], board, settings)
            p_red = 1.0 if passed == 2 else 0.0 if passed == 0 else red_choice(roles[chancellor], board, settings)
        else:
            p_red = policy_red_probability(roles, president, chancellor, board, settings,
                                           11-board['R'], 6-board['B'])
        value += weight * (after_blue + (after_red-after_blue)*p_red)
    return value


def chaos_win(board, red_rate):
    base_rate = public_red_rate(board)
    return (red_rate * race_win(board['R']+1, board['B'], base_rate) +
            (1-red_rate) * race_win(board['R'], board['B']+1, base_rate))


def marginal(beliefs, seat, role=None):
    return sum(w for roles, w in beliefs.items()
               if (roles[seat] != 'L' if role is None else roles[seat] == role))


def both(beliefs, first, second):
    return sum(w for roles, w in beliefs.items() if roles[first] != 'L' and roles[second] != 'L')


def next_presidents(view, count):
    # a special election may need to return to the original rotation anchor
    anchor = view.get('return_anchor')
    if anchor is None:
        anchor = view['president']
    order = [(anchor+k) % view['players'] for k in range(1, view['players']+1)]
    return [seat for seat in order if seat in view['alive']][:count]


def exposed(beliefs, seat):
    return marginal(beliefs, seat) >= 1 - 1e-10


def office_access(beliefs, seat):
    """Relative liberal willingness to give power, not an election probability."""
    return 0.0 if exposed(beliefs, seat) else (1-marginal(beliefs, seat))**2


def association_posterior(beliefs, speaker, target, odds):
    """Soft evidence from an exposed speaker's support; no hidden role access."""
    if speaker == target or not exposed(beliefs, speaker):
        return dict(beliefs)
    weights = {r: w*(odds if r[target] != 'L' else 1.0) for r,w in beliefs.items()}
    total = sum(weights.values())
    return {r: w/total for r,w in weights.items()}


def legal_nominees(view):
    excluded = {view['president'], view.get('last_chancellor')}
    if len(view['alive']) > 5:
        excluded.add(view.get('last_president'))
    return [s for s in view['alive'] if s not in excluded]


def information_bonus(view, seat, settings):
    return (min(.005, settings.get('information_bonus', .005))
            if view['policies']['R'] < 3 and view.get('tested', {}).get(seat, 0) == 0
            and seat not in next_presidents(view, settings['testing_horizon']) else 0.0)


def _distribution_key(distribution):
    return tuple(sorted(distribution.items()))


class ElectionForecast:
    """Bounded election tree. Every imagined liberal uses the actual comparison.

    The audience distribution is the caller's estimate, not other agents' minds.
    Conditional own-role beliefs and configurable vote noise retain uncertainty.
    A failed election changes tracker/rotation, never the last elected officials.
    """
    def __init__(self, settings, audience, top_red=None, peek=None, learning_state=None):
        self.settings, self.audience = settings, audience
        self.top_red, self.peek = top_red, peek
        self.pass_cache, self.reject_cache, self.approval_cache, self.nomination_cache = {}, {}, {}, {}
        self.conditionals = {}
        # Opt-in one-election prototype: caller-owned minds, never other agents.
        self.learning_state = learning_state

    def state_key(self, view):
        return (view['president'], view.get('chancellor'), view['tracker'],
                view.get('last_president'), view.get('last_chancellor'), view.get('return_anchor'),
                view.get('election_number', 1), tuple(view['alive']),
                view['policies']['R'], view['policies']['B'], view.get('deck_size', 3),
                tuple((r['speaker'],r['president'],r['target']) for r in view.get('recommendations',[])))

    def conditional(self, seat, role):
        key = seat, role
        if key not in self.conditionals:
            dist = {r:w for r,w in self.audience.items() if r[seat] == role}
            mass = sum(dist.values())
            self.conditionals[key] = mass, {r:w/mass for r,w in dist.items()} if mass else {}
        return self.conditionals[key]

    def passing(self, view, beliefs):
        key = (view['president'], view['chancellor'], view['policies']['R'], view['policies']['B'],
               view.get('deck_size', 3), _distribution_key(beliefs))
        if key not in self.pass_cache:
            peek = self.peek if view.get('deck_size', 3) >= 3 else None
            self.pass_cache[key] = ticket_win(beliefs, view['president'], view['chancellor'],
                                               view['policies'], self.settings, peek)
        return self.pass_cache[key]

    def rejection(self, view, beliefs, depth, trace=None):
        if self.learning_state is not None and view["tracker"] < 2:
            from ballot_learning import learned_rejection
            return learned_rejection(self, view, beliefs, depth, trace)
        tracker = view['tracker'] + 1
        board = view['policies']
        top_red = (public_red_rate(board) if self.top_red is None or view.get('deck_size', 3) < 3
                   else self.top_red)
        if tracker >= 3:
            value = chaos_win(board, top_red)
            if trace is not None:
                trace.update(kind='chaos', tracker_after_rejection=tracker, top_red_probability=top_red)
            return value
        # Finish the current election-failure sequence even at the horizon.
        # Tracker 2 has a known rejection outcome (chaos), not a generic cutoff.
        # Every recursive rejection increments the tracker, so this is bounded.
        depth = max(depth, 2 - view['tracker'])
        key = self.state_key(dict(view, chancellor=None)), _distribution_key(beliefs), depth
        if key not in self.reject_cache or trace is not None:
            future = dict(view, president=next_presidents(view, 1)[0], chancellor=None,
                          return_anchor=None, tracker=tracker, recommendations=[],
                          election_number=view.get('election_number', 1)+1)
            tickets = self.nominations(future, depth-1)
            records, value = [], 0.0
            for ticket, chance in tickets:
                approve = self.approval(ticket, depth-1)
                passed = self.passing(ticket, beliefs)
                rejected = self.rejection(ticket, beliefs, depth-1)
                value += chance*(approve*passed+(1-approve)*rejected)
                if trace is not None:
                    records.append(dict(president=ticket['president'], chancellor=ticket['chancellor'],
                        nomination_probability=chance, passing_probability=approve,
                        win_if_pass=passed, win_if_reject=rejected, tracker=ticket['tracker']))
            if not tickets:
                value = race_win(board['R'], board['B'], public_red_rate(board))
            self.reject_cache[key] = value
            if trace is not None:
                trace.update(kind='next_legal_election', tracker_after_rejection=tracker,
                    next_president=future['president'], last_elected_president=future.get('last_president'),
                    last_elected_chancellor=future.get('last_chancellor'), tickets=records,
                    remaining_future_elections=depth, cutoff='chaos at third failed election; policy-race value after enactment',
                    audience_assumption='Caller-estimated audience, conditioned on each imagined own role',
                    vote_noise=self.settings['veto_vote_noise'])
        return self.reject_cache[key]

    def individual_approval(self, view, depth):
        votes = []
        noise = self.settings['veto_vote_noise']
        for voter in view['alive']:
            mass, liberal = self.conditional(voter, 'L')
            liberal_yes = (float(self.passing(view, liberal) <= self.rejection(view, liberal, depth)
                                 + self.settings['comparison_tolerance']) if mass else 0.0)
            fascist_yes = sum(w*fascist_approval(view, {r:1.0}, self.settings,
                               self.top_red, self.peek) for r,w in self.audience.items() if r[voter] != 'L')
            votes.append(noise+(1-2*noise)*(mass*liberal_yes+fascist_yes))
        return votes

    def approval(self, view, depth):
        key = self.state_key(view), depth
        if key not in self.approval_cache:
            self.approval_cache[key] = majority_probability(self.individual_approval(view, depth))
        return self.approval_cache[key]

    def prospect(self, view, beliefs, depth):
        approve = self.approval(view, depth)
        passed = self.passing(view, beliefs)
        rejected = self.rejection(view, beliefs, depth)
        return dict(passing_probability=approve, win_if_pass=passed, win_if_reject=rejected,
                    expected_fascist_win=approve*passed+(1-approve)*rejected)

    def nominations(self, view, depth):
        key = self.state_key(dict(view, chancellor=None)), depth
        if key not in self.nomination_cache:
            candidates = legal_nominees(view)
            probabilities = dict.fromkeys(candidates, 0.0)
            for role in ('L','F','H'):
                mass, own = self.conditional(view['president'], role)
                if not mass:
                    continue
                scores = {}
                for candidate in candidates:
                    ticket = dict(view, chancellor=candidate)
                    value = self.prospect(ticket, own, depth)['expected_fascist_win']
                    scores[candidate] = (1-value if role=='L' else value) + (
                        information_bonus(view, candidate, self.settings) if role=='L' else 0.0) + recommendation_bonus(
                        dict(view,role=role),own,candidate,lambda speaker:.6,self.settings)
                if scores:
                    best = max(scores.values())
                    tied = [s for s in candidates if abs(scores[s]-best) <= self.settings['comparison_tolerance']]
                    for candidate in tied:
                        probabilities[candidate] += mass/len(tied)
            self.nomination_cache[key] = [(dict(view, chancellor=s),p) for s,p in probabilities.items() if p > 0]
        return self.nomination_cache[key]


def liberal_approval(view, beliefs, settings, top_red=None, peek=None, trace=None, audience=None):
    forecast = ElectionForecast(settings, beliefs if audience is None else audience, top_red, peek)
    passing = forecast.passing(view, beliefs)
    assumptions = {} if trace is not None else None
    rejecting = forecast.rejection(view, beliefs, settings.get('election_forecast_depth', 1), assumptions)
    if trace is not None:
        trace.update(reason='Compare expected fascist wins if this ticket passes versus rejection.',
                     passing_fascist_win=passing, rejecting_fascist_win=rejecting,
                     tracker=view['tracker'], rejection_assumptions=assumptions)
    return passing <= rejecting + settings['comparison_tolerance']


def nomination_scores(view, beliefs, settings, audience=None, candidates=None):
    forecast = ElectionForecast(settings, beliefs if audience is None else audience)
    candidates = legal_nominees(view) if candidates is None else candidates
    return {s: 1-forecast.prospect(dict(view,chancellor=s), beliefs,
                settings.get('election_forecast_depth',1))['expected_fascist_win']
                + information_bonus(view,s,settings) for s in candidates}


def liberal_nomination_score(view, beliefs, seat, settings):
    return nomination_scores(view, beliefs, settings, candidates=[seat])[seat]


def forecast_next_ticket(view, beliefs, settings):
    tickets = future_tickets(view, beliefs, settings)
    if not tickets:
        return None
    ticket = max(tickets, key=lambda item:item[1])[0]
    return ticket['president'], ticket['chancellor']


def fascist_approval(view, beliefs, settings, top_red=None, peek=None, trace=None):
    if view.get('election_number', 1) == 1:
        if trace is not None:
            trace.update(reason='First election automatically approved.')
        return 1.0
    p, c, board = view['president'], view['chancellor'], view['policies']
    if view['tracker'] == 2:
        passing = ticket_win(beliefs, p, c, board, settings, peek)
        rejecting = chaos_win(board, public_red_rate(board) if top_red is None else top_red)
        if trace is not None:
            trace.update(reason='Compare this government with chaos.', passing_fascist_win=passing,
                         rejecting_fascist_win=rejecting, tracker=view['tracker'])
        return float(passing + settings['comparison_tolerance'] >= rejecting)
    if board['R'] >= 3 and marginal(beliefs, c, 'H') >= 1-settings['comparison_tolerance']:
        if trace is not None:
            trace.update(reason='Electing the known Hitler wins immediately.')
        return 1.0
    if board['B'] >= 4 and marginal(beliefs, c) < settings['known_teammate_threshold']:
        if trace is not None:
            trace.update(reason='Reduce approval when a liberal policy could win and the chancellor is not a known ally.')
        return settings['fascist_yes_blue_threat']
    if board['R'] >= 3 and max(marginal(beliefs, p), marginal(beliefs, c)) < settings['known_teammate_threshold']:
        if trace is not None:
            trace.update(reason='Late-government approval probability without a known ally.')
        return settings['fascist_yes_no_ally']
    if trace is not None:
        trace.update(reason='Default fascist approval rule.')
    return 1.0


def majority_probability(probabilities):
    # Exact Poisson-binomial majority under independent individual ballots.
    masses = [1.0]
    for probability in probabilities:
        following = [0.0] * (len(masses)+1)
        for yes, mass in enumerate(masses):
            following[yes] += mass*(1-probability)
            following[yes+1] += mass*probability
        masses = following
    return sum(masses[len(probabilities)//2+1:])


def normalized_scores(scores):
    largest = max(scores)
    weights = [exp(score-largest) for score in scores]
    return [w/sum(weights) for w in weights]


def recommendation_bonus(view, beliefs, target, trust, settings):
    # Advice is bounded and weighted by credibility and inferred shared alignment.
    # It cannot ban a nominee or overrule materially worse expected outcomes.
    own_team = (float(view['role'] != 'L') if 'role' in view else marginal(beliefs,view['president']))
    bonuses = [min(.005, settings['recommendation_max_bonus']) * trust(r['speaker']) *
               (own_team*marginal(beliefs,r['speaker']) + (1-own_team)*(1-marginal(beliefs,r['speaker'])))
               for r in view.get('recommendations', [])
               if r['president']==view['president'] and r['target']==target]
    return max(bonuses, default=0.0)


def enactment_win(board, card):
    # return fascist win probability after this card, including immediate policy wins
    return race_win(board['R'] + (card == 'R'), board['B'] + (card == 'B'), public_red_rate(board))


def ticket_approval(view, audience, settings):
    return ElectionForecast(settings,audience).approval(view,settings.get('election_forecast_depth',1))


def future_tickets(view, beliefs, settings):
    future = dict(view, president=next_presidents(view,1)[0], chancellor=None,
                  return_anchor=None, recommendations=[],
                  election_number=view.get('election_number',1)+1)
    return ElectionForecast(settings,beliefs).nominations(future,settings.get('election_forecast_depth',1))


def veto_win(view, beliefs, audience, settings, top_red=None, peek=None):
    # the veto itself consumes one tracker step. every later rejection consumes another
    # the forecast stops at the first passed government or forced top-card policy
    board = view['policies']
    if view.get('deck_size', 3) < 3:
        # the engine reshuffles before chaos/another hand, so an old peek cannot survive
        peek, top_red = None, public_red_rate(board)
    top_red = public_red_rate(board) if top_red is None else top_red
    def rejected(state, remaining):
        tracker = state['tracker'] + 1
        if tracker >= 3:
            return chaos_win(board, top_red)
        if remaining <= 0:
            return race_win(board['R'], board['B'], public_red_rate(board))
        pending = dict(state, tracker=tracker)
        tickets = future_tickets(pending, beliefs, settings)
        if not tickets:
            return chaos_win(board, top_red)
        result = 0.0
        for ticket, nomination_probability in tickets:
            passing = ticket_approval(ticket, audience, settings)
            win_if_pass = ticket_win(beliefs, ticket['president'], ticket['chancellor'], board, settings, peek)
            win_if_fail = rejected(ticket, remaining-1)
            result += nomination_probability*(passing*win_if_pass + (1-passing)*win_if_fail)
        return result
    return rejected(view, settings['veto_depth'])


def expected_hand_win(hand, chancellor_beliefs, chancellor, board, settings):
    # a president can use the cards they passed, but not the chancellor's hidden role
    if len(set(hand)) == 1:
        return enactment_win(board, hand[0])
    red = sum(w*red_choice(r[chancellor], board, settings) for r, w in chancellor_beliefs.items())
    return red*enactment_win(board, 'R') + (1-red)*enactment_win(board, 'B')
