"""

Simple policies that use only an acting player's projected view.
Therefore it uses no hidden information.

Contains the class BaselineAgent which each are one of the players and 
contains direct if/else behaviors that dictate optimal strategy.

"""

# THE COMMANDS STOP HERE, BELOW ARE NOTES FOR MYSELF

# The president should not always refuse a veto. 
# implemented: liberals compare outcomes; fascist presidents still refuse under this strategy

# INCORRECT AND NEED TO FIX; FACISTS NEED TO CHOOSE THE PLAYER 
# THAT OTHER LIBERALS THAT ARE ALSO SUSPECT TO KEEP THEMSELVES 
# UNDER THE RADAR

from random import Random
from copy import deepcopy

from beliefs import BeliefState, role_beliefs, probability_hitler, probability_fascist_team
import beliefs as inference
import models
import credibility
import memo_models

# adjustable strategy settings. these are assumptions you can change, not game rules
# before three reds, reject if the chance BOTH officials are fascist reaches this number
EARLY_NO_THRESHOLD = 0.70
# after three reds, this is how much risk of electing Hitler a liberal accepts
LATE_HITLER_RISK_ALLOWED = 0.0
# don't prioritize testing someone who will be president within this many turns
TESTING_HORIZON = 2
# larger bonuses make testing and avoiding Hitler matter more than ordinary suspicion
UNTESTED_NOMINATION_BONUS = 100.0
HITLER_NOMINATION_WEIGHT = 100.0
# cover means how innocent someone appears to the table
NOMINATION_COVER_WEIGHT = 2.0
LATE_HITLER_NOMINATION_BONUS = 2.5
EARLY_HITLER_NOMINATION_BONUS = 0.35
EARLY_HITLER_COVER_CUTOFF = 0.50
LATE_HITLER_COVER_CUTOFF = 0.70
HITLER_PARTNER_BONUS = 0.45
HITLER_LIBERAL_PARTNER_BONUS = 0.20
LIBERAL_FORCE_BLUE_LEAD = 2
REGULAR_FASCIST_FORCE_RED_LEAD = 2
# these counts are policies on the board, NOT cards in the president's hand
TEST_WITH_AT_MOST_REDS = 1
TEST_WITH_EXACTLY_REDS = 2
TEST_WITH_AT_LEAST_BLUES = 3
HITLER_RED_EARLY = 0.15
HITLER_RED_LATE = 0.40
FASCIST_RED_EARLY = 0.65
FASCIST_RED_LATE = 0.85
# at these board counts, a fascist with a choice always chooses red
FORCE_RED_AT_RED_POLICIES = 5
FORCE_RED_AT_BLUE_POLICIES = 4
FASCIST_YES_BLUE_THREAT = 0.15
FASCIST_YES_NO_ALLY_LATE = 0.55
KNOWN_TEAMMATE_THRESHOLD = 0.999999
COMPARISON_TOLERANCE = 1e-10
# subtract these costs when comparing reports. a larger lie cost makes lying less attractive
TRUTH_COST = 0.002
LIE_COST = 0.006
# when deciding whether to lie about a hand, 80% is about looking innocent yourself
# the other 20% is about making the president look fascist
HAND_COVER_WEIGHT = 0.80
HAND_BLAME_WEIGHT = 0.20
# how much an expected credibility gain/loss matters when choosing a hand report
REPUTATION_WEIGHT = 0.20
AUDIENCE_YES_MIN = 0.12
AUDIENCE_YES_MAX = 0.88
AUDIENCE_YES_MIDPOINT = 0.50
AUDIENCE_RISK_SENSITIVITY = 1.20
AUDIENCE_CHAOS_SENSITIVITY = 0.30
AUDIENCE_FASCIST_YES = 0.85
AUDIENCE_FASCIST_NO = 0.15
DISCUSSION_CUTOFF_DISTANCE = 0.10
# scheduling priorities decide who gets the next opportunity, not who may speak at all
REPORT_PRIORITY = 4
CHALLENGE_PRIORITY = 3
REPLY_PRIORITY = 2
QUESTION_PRIORITY = 1
# short veto forecast: each rejected government consumes another step toward chaos
VETO_FORECAST_GOVERNMENTS = 3
VETO_TICKET_CANDIDATES = 3
VETO_VOTE_NOISE = 0.10
VETO_CONSENT_ESTIMATE = 0.75
VETO_COVER_WEIGHT = 0.04
VETO_COVER_SUSPICION_CUTOFF = 0.70
VETO_MIN_ADVANTAGE = 0.001
FORECAST_HITLER_NOMINATION_BONUS = 6.0
# advice can break a close nomination decision, but has a bounded influence
RECOMMENDATION_MAX_BONUS = 0.35
# similar party uncertainty lets practical usefulness break an investigation tie
INVESTIGATION_UNCERTAINTY_TOLERANCE = 0.05
INVESTIGATION_RELEVANCE_WEIGHT = 0.15
INVESTIGATION_DECISION_WEIGHT = 1.0
INVESTIGATION_RAPPORT_WEIGHT = 0.08
INVESTIGATION_TEAM_EXPOSURE_COST = 0.20
INVESTIGATION_HITLER_SIGNAL_WEIGHT = 0.06
INVESTIGATION_DISTANCE_WEIGHT = 0.04
INVESTIGATION_EXECUTION_WEIGHT = 0.30
INVESTIGATION_EXECUTION_SENSITIVITY = 5.0


# Exposure is separate from factual report credibility. Legacy experiments opt out.
EXPOSURE_MODEL = True
# Every deliberate silence raises uncertain listeners by 20 percentage points.
SILENCE_SUSPICION_INCREMENT = 0.20
ASSOCIATION_ODDS = 3.0
OFFICE_ACCESS_WEIGHT = 0.8
TEAM_ASSOCIATION_WEIGHT = 0.6
FUTURE_ALIGNMENT_PROBABILITY = 0.5
OUTCOME_CARDS = False
ALL_RED_COVER_THRESHOLD = 0.40
CARD_FORECAST_TEMPERATURE = 0.10
CONTEXTUAL_SILENCE = False
ELECTION_FORECAST_DEPTH = 1
INFORMATION_BONUS = 0.005


def policy_parameters():
    # take a fresh copy so editing a global changes the next decision
    return dict(outcome_cards=OUTCOME_CARDS, all_red_cover_threshold=ALL_RED_COVER_THRESHOLD, card_forecast_temperature=CARD_FORECAST_TEMPERATURE, veto_consent_estimate=VETO_CONSENT_ESTIMATE, contextual_silence=CONTEXTUAL_SILENCE, election_forecast_depth=ELECTION_FORECAST_DEPTH, information_bonus=INFORMATION_BONUS, exposure_model=EXPOSURE_MODEL, silence_suspicion_increment=SILENCE_SUSPICION_INCREMENT, association_odds=ASSOCIATION_ODDS,
                office_access_weight=OFFICE_ACCESS_WEIGHT, team_association_weight=TEAM_ASSOCIATION_WEIGHT,
                future_alignment_probability=FUTURE_ALIGNMENT_PROBABILITY,
                early_no_threshold=EARLY_NO_THRESHOLD, late_hitler_risk=LATE_HITLER_RISK_ALLOWED,
                testing_horizon=TESTING_HORIZON, untested_bonus=UNTESTED_NOMINATION_BONUS,
                hitler_nomination_weight=HITLER_NOMINATION_WEIGHT,
                nomination_cover_weight=NOMINATION_COVER_WEIGHT,
                late_hitler_bonus=LATE_HITLER_NOMINATION_BONUS,
                force_blue_lead=LIBERAL_FORCE_BLUE_LEAD, force_red_lead=REGULAR_FASCIST_FORCE_RED_LEAD,
                test_red_max=TEST_WITH_AT_MOST_REDS, test_red_exact=TEST_WITH_EXACTLY_REDS,
                test_blue_min=TEST_WITH_AT_LEAST_BLUES,
                urgent_red=FORCE_RED_AT_RED_POLICIES, urgent_blue=FORCE_RED_AT_BLUE_POLICIES,
                red_choices={'H': (HITLER_RED_EARLY, HITLER_RED_LATE),
                             'F': (FASCIST_RED_EARLY, FASCIST_RED_LATE)},
                fascist_yes_blue_threat=FASCIST_YES_BLUE_THREAT,
                fascist_yes_no_ally=FASCIST_YES_NO_ALLY_LATE,
                known_teammate_threshold=KNOWN_TEAMMATE_THRESHOLD,
                comparison_tolerance=COMPARISON_TOLERANCE,
                veto_depth=VETO_FORECAST_GOVERNMENTS, veto_candidates=VETO_TICKET_CANDIDATES,
                veto_vote_noise=VETO_VOTE_NOISE,
                forecast_hitler_bonus=FORECAST_HITLER_NOMINATION_BONUS,
                recommendation_max_bonus=RECOMMENDATION_MAX_BONUS,
                investigation_execution_weight=INVESTIGATION_EXECUTION_WEIGHT,
                investigation_execution_sensitivity=INVESTIGATION_EXECUTION_SENSITIVITY)


class BaselineAgent:
    # rng means random number generator. each agent also owns their own remembered beliefs
    def __init__(self, seed: int, credibility_row=None, memo_assumptions=None, trace_decisions=False):
        self.trace_decisions = trace_decisions
        if trace_decisions:
            from decision_trace import TraceRandom
            self.rng = TraceRandom(seed)
        else:
            self.rng = Random(seed)
        self.decision_trace = None
        # mind is this player's own beliefs, including what they privately saw
        # public_mind estimates what someone could think using only public evidence
        self.mind = None
        self.public_mind = None
        self.spoken = set()
        self.credibility_row = credibility_row
        # optional inputs indexed by listener; these are the speaker's estimates, not actual ratings
        self.memo_assumptions = deepcopy(memo_assumptions or {})
        self.last_forecasts = []
        self.planned_investigations = {}
        self.last_veto = None
        self.last_investigation_scores = []

    def observe(self, view):
        settings = policy_parameters()
        if self.mind is None:
            # the first observation creates the player's starting beliefs
            self.mind = BeliefState(view, settings, self.credibility_row)
            self.public_mind = BeliefState(self.mind.public_view(view), settings)
        else:
            # later observations update those beliefs instead of starting over each round
            self.mind.update(view, settings)
            self.public_mind.update(self.mind.public_view(view), settings)

    def choose(self, view: dict) -> dict:
        """choose one legal action for this phase: a nominee, vote, card, or statement"""
        if self.trace_decisions:
            self.decision_trace = dict(rule=view['phase'], options=[], details={}, randomness=[])
            self.rng.draws = []
            self.rng.recording = True
        try:
            action = self._choose(view)
            if self.trace_decisions:
                self.decision_trace['chosen'] = deepcopy(action)
                self.decision_trace['randomness'] = deepcopy(self.rng.draws)
                if not self.decision_trace['options']:
                    # rule-based choices have no numeric score. do not invent one for the dashboard
                    self.decision_trace['options'] = [dict(action=deepcopy(action), score=None)]
                for option in self.decision_trace['options']:
                    option['selected'] = option['action'] == action
            return action
        finally:
            if self.trace_decisions:
                self.rng.recording = False

    def _trace(self, rule=None, options=None, **details):
        if self.trace_decisions:
            if rule:
                self.decision_trace['rule'] = rule
            if options is not None:
                self.decision_trace['options'] = deepcopy(options)
            self.decision_trace['details'].update(deepcopy(details))

    def _choose(self, view):
        self.observe(view)
        actions, phase = view['legal_actions'], view['phase']
        settings, beliefs = policy_parameters(), self.mind.posterior
        liberal = view['role'] == 'L'
        if phase == 'hitler_check':
            self._trace('Mandatory truthful Hitler answer; the engine allows only one response.')
            return actions[0]
        if phase == 'nominate':
            forecast = models.ElectionForecast(settings,self.public_mind.posterior,
                                               self.mind.top_red(view),self.mind.valid_peek(view))
            options=[]
            for action in actions:
                result=forecast.prospect(dict(view,chancellor=action['target']),beliefs,ELECTION_FORECAST_DEPTH)
                bonus=models.information_bonus(view,action['target'],settings) if liberal else 0.0
                advice=models.recommendation_bonus(view,beliefs,action['target'],self.mind.credibility.rating,settings)
                value=result['expected_fascist_win']
                options.append(dict(action=action,score=(1-value if liberal else value)+bonus+advice,
                                    information_bonus=bonus,recommendation_bonus=advice,**result))
            self._trace('Rank legal nominations by expected team outcome and chance of passing.',options)
            return max(options,key=lambda row:row['score'])['action']
        if phase == 'vote':
            # use a still-current peek when comparing this government to rejecting it
            # a probability of 1 always votes yes; .55 votes yes about 55% of the time
            peek, top = self.mind.valid_peek(view), self.mind.top_red(view)
            diagnostics = {}
            probability = (float(models.liberal_approval(view, beliefs, settings, top, peek, diagnostics, audience=self.public_mind.posterior)) if liberal else
                           models.fascist_approval(view, beliefs, settings, top, peek, diagnostics))
            self.last_vote = diagnostics
            draw = self.rng.random()
            self._trace('Vote Ja when the sampled number is below approval probability.',
                        [dict(action=a, probability=probability if a['yes'] else 1-probability, score=None) for a in actions],
                        approval_probability=probability, random_draw=draw, vote_model=diagnostics,
                        estimated_top_red=top, current_private_peek=peek)
            return self._match(actions, 'vote', yes=draw < probability)
        if OUTCOME_CARDS and not liberal and phase in ('president_discard','chancellor_policy'):
            import card_strategy
            return card_strategy.choose(self,view,settings)
        if phase == 'president_discard':
            # infer partner role only from authorized beliefs; never read game.roles
            red_drawn = view['hand'].count('R')
            partner_team = probability_fascist_team(beliefs, view['chancellor'])
            partner = 'F' if partner_team >= KNOWN_TEAMMATE_THRESHOLD else 'L'
            # leave is the number of reds we want in the TWO cards sent to the chancellor
            # if that is fewer reds than we drew, discard red; otherwise discard blue
            leave = models.passed_red(red_drawn, view['role'], partner, view['policies'], settings)
            self._trace('Discard according to the role/board card-passing rule.',
                        red_drawn=red_drawn, partner_team_probability=partner_team,
                        assumed_partner=partner, reds_to_pass=leave)
            return self._match(actions, 'discard', card='R' if leave < red_drawn else 'B')
        if phase == 'chancellor_policy':
            enactments = [a for a in actions if a['type'] == 'enact']
            if liberal and settings['exposure_model'] and any(a.get('card') == 'B' for a in enactments):
                return self._match(enactments, 'enact', card='B')
            if any(a['type'] == 'veto' for a in actions):
                return self._veto_decision(view)
            if len(enactments) == 1:
                # both cards have the same color, so the chancellor has no policy choice
                self._trace('Both cards have the same color; no policy choice.')
                return enactments[0]
            p_red = models.red_choice(view['role'], view['policies'], settings)
            # with one red and one blue, use this role's current chance of choosing red
            draw = self.rng.random()
            self._trace('Sample the policy using this role and board state.',
                        [dict(action=a, score=None, probability=p_red if a['card'] == 'R' else 1-p_red) for a in enactments],
                        red_probability=p_red, random_draw=draw)
            return self._match(enactments, 'enact', card='R' if draw < p_red else 'B')
        if phase == 'discussion':
            return self._discussion(view)
        if phase == 'veto_response':
            return self._veto_decision(view)
        if phase == 'power' and view['power'] == 'investigate':
            return self._investigation_target(view)
        if phase == 'power' and view['power'] == 'special':
            return self._special_election(view)
        if phase == 'power' and view['power'] == 'execute':
            if liberal:
                return self._prefer(actions, lambda a: probability_hitler(beliefs, a['target']))
            return self._prefer(actions, lambda a: -probability_fascist_team(beliefs, a['target']))
        self._trace('Uniform choice among legal actions.',
                    [dict(action=a, score=None, probability=1/len(actions)) for a in actions])
        return self.rng.choice(actions)

    def _unreported(self, view):
        # find private observations this player has not yet told the table about
        # a president's report must wait until they have chosen which cards to pass
        spoken = {(e['data'].get('source'), e['actors'][0]) for e in view['events']
                  if e['kind'] == 'dialogue' and e['data'].get('source')}
        return [(s, o) for s, o in view['private'].get('observations', {}).items()
                if (s, view['seat']) not in spoken and
                (o['kind'] != 'president_hand' or 'passed' in o)]

    def _veto_decision(self, view):
        settings, beliefs = policy_parameters(), self.mind.posterior
        liberal = view['role'] == 'L'
        team_value = (lambda f: 1-f) if liberal else (lambda f: f)
        after_veto = models.veto_win(view, beliefs, self.public_mind.posterior, settings,
                                     self.mind.top_red(view), self.mind.valid_peek(view))
        if view['phase'] == 'veto_response':
            # the president remembers what they passed, but does not see a new hidden hand
            hand = view['private']['observations'][f"R{view['round']}-hand"]['passed']
            enact = models.expected_hand_win(hand, beliefs, view['chancellor'], view['policies'], settings)
            consent = liberal and after_veto + VETO_MIN_ADVANTAGE < enact
            self.last_veto = dict(veto_fascist_win=after_veto, enact_fascist_win=enact, consent=consent)
            self._trace('Liberal presidents consent only to an improvement; fascist presidents refuse.',
                        [dict(action=a, score=team_value(after_veto if a['yes'] else enact)) for a in view['legal_actions']],
                        veto=self.last_veto, score_unit='Acting team win probability')
            return self._match(view['legal_actions'], 'consent', yes=consent)
        enactments = [a for a in view['legal_actions'] if a['type'] == 'enact']
        scored = [dict(action=a, score=team_value(models.enactment_win(view['policies'], a['card']))) for a in enactments]
        best = max(scored, key=lambda row: row['score'])['action']
        enact = models.enactment_win(view['policies'], best['card'])
        # no cover reward can justify giving up an available immediate win
        if team_value(enact) >= 1-settings['comparison_tolerance']:
            self._trace('Take an available immediate team win; ignore cover benefits.', scored,
                        veto=dict(veto_fascist_win=after_veto, enact_fascist_win=enact),
                        score_unit='Acting team win probability')
            return best
        # imagine a liberal president deciding independently. known fascists always refuse
        pres_liberal = 1-models.marginal(beliefs, view['president'])
        possible = {r: w for r, w in self.public_mind.posterior.items() if r[view['president']] == 'L'}
        mass = sum(possible.values())
        consent = 0.0
        if mass and pres_liberal:
            # the president knows the passed hand, but may not know that this chancellor is fascist
            estimated_president = {r: w/mass for r, w in possible.items()}
            president_enact = models.expected_hand_win(view['hand'], estimated_president,
                                                       view['chancellor'], view['policies'], settings)
            president_veto = models.veto_win(view, estimated_president, self.public_mind.posterior, settings)
            if president_veto + VETO_MIN_ADVANTAGE < president_enact:
                consent = pres_liberal*VETO_CONSENT_ESTIMATE
        request = consent*team_value(after_veto) + (1-consent)*team_value(enact)
        cover = 0.0
        if not liberal and after_veto > settings['comparison_tolerance']:
            suspicion = self.mind.table_suspicion(view['seat'], view['alive'])
            cover = VETO_COVER_WEIGHT*max(0.0, 1-suspicion/VETO_COVER_SUSPICION_CUTOFF)
        # avoid requesting an agreed veto that would immediately hand the opponents a win
        losing_veto = consent > 0 and team_value(after_veto) <= settings['comparison_tolerance']
        choose_veto = not losing_veto and request+cover > team_value(enact)+VETO_MIN_ADVANTAGE
        self.last_veto = dict(veto_fascist_win=after_veto, enact_fascist_win=enact,
                             predicted_consent=consent, cover=cover, request=choose_veto)
        self._trace('Compare enactment with the expected result of requesting a veto plus cover.',
                    scored + [dict(action=dict(type='veto'), score=request+cover,
                                   contributions=dict(expected_team_win=request, cover=cover))],
                    veto=self.last_veto, losing_veto=losing_veto, minimum_advantage=VETO_MIN_ADVANTAGE,
                    score_unit='Acting team win probability plus cover')
        return self._match(view['legal_actions'], 'veto') if choose_veto else best

    def _special_election(self, view):
        settings=policy_parameters()
        forecast=models.ElectionForecast(settings,self.public_mind.posterior,
                                           self.mind.top_red(view),self.mind.valid_peek(view))
        liberal=view['role']=='L'
        options=[]
        for action in view['legal_actions']:
            target=action['target']
            regular=models.next_presidents(view,1)[0]
            special=dict(view,president=target,chancellor=action.get('recommend'),
                         return_anchor=target if target==regular else view['president'],
                         election_number=view.get('election_number',1)+1,
                         recommendations=([dict(speaker=view['president'],president=target,target=action['recommend'])] if 'recommend' in action else []))
            # The appointment controls president, not the future nomination. Model the
            # appointee's choice; a recommendation is only a bounded influence.
            distribution=forecast.nominations(special,ELECTION_FORECAST_DEPTH)
            values=[(ticket,p,forecast.prospect(ticket,self.mind.posterior,ELECTION_FORECAST_DEPTH))
                    for ticket,p in distribution]
            value=sum(p*r['expected_fascist_win'] for _,p,r in values)
            if not values:
                value=models.race_win(view['policies']['R'],view['policies']['B'],models.public_red_rate(view['policies']))
            # Prefer recommending the best legal ticket, without assuming the appointee obeys.
            advice=0.0
            if 'recommend' in action:
                candidate=forecast.prospect(special,self.mind.posterior,ELECTION_FORECAST_DEPTH)['expected_fascist_win']
                advice=.005*(1-candidate if liberal else candidate)
            options.append(dict(action=action,score=(1-value if liberal else value)+advice,
                                expected_fascist_win=value,recommendation_tiebreak=advice,
                                passing_probability=sum(p*r['passing_probability'] for _,p,r in values)))
        self._trace("Rank appointments by expected outcomes of the appointee's legal nominations.",options)
        return max(options,key=lambda row:row['score'])['action']

    def _investigation_relevance(self, view, target):
        next_presidents = models.next_presidents(view, 2)
        imminent_president = next_presidents[0]
        excluded = {imminent_president, view.get('last_chancellor')}
        if len(view['alive']) > 5:
            excluded.add(view.get('last_president'))
        # a person who could soon hold office or be executed is more useful to learn about
        return (float(target in next_presidents) + float(target not in excluded) +
                float(view['policies']['R'] >= 3)*models.marginal(self.mind.posterior, target, 'H'))

    def _investigation_report_score(self, view, target, party, source):
        # Memo predicts each listener separately from public evidence and the speaker's estimates
        changes, acceptance, predictions = [], [], []
        for listener in view['alive']:
            if listener == view['seat']:
                continue
            assumptions = self.memo_assumptions.get(listener, self.memo_assumptions.get(str(listener), {}))
            prediction = memo_models.forecast_investigation(
                self.public_mind, self.public_mind.public_view(view), view['seat'], target, party,
                source, assumptions.get('trust_in_speaker', credibility.INITIAL_CREDIBILITY),
                listener, policy_parameters(), self.mind.posterior)
            changes.append(prediction['fascist_win_change'])
            acceptance.append(prediction['target_suspicion_change'])
            predictions.append(prediction)
        actual_team = models.marginal(self.mind.posterior, target)
        hitler = models.marginal(self.mind.posterior, target, 'H')
        relevance = self._investigation_relevance(view, target)
        change = sum(changes)/len(changes)
        truth_chance = actual_team if party == 'F' else 1-actual_team
        score = INVESTIGATION_DECISION_WEIGHT*change - (TRUTH_COST*truth_chance + LIE_COST*(1-truth_chance))
        if party == 'L':
            score += INVESTIGATION_RAPPORT_WEIGHT*(1-actual_team)*relevance
            # clearing a liberal can also distinguish this speaker from suspicious teammates
            score += INVESTIGATION_DISTANCE_WEIGHT*(1-actual_team)*self.mind.table_suspicion(view['seat'], view['alive'])
            # Hitler's team knowledge is determined by player count, not read from Hitler's mind
            if view['players'] > 6:
                score += INVESTIGATION_HITLER_SIGNAL_WEIGHT*hitler
        else:
            score -= INVESTIGATION_TEAM_EXPOSURE_COST*actual_team*relevance
        # the size of the predicted belief change measures whether anyone would listen at all
        score += INVESTIGATION_RELEVANCE_WEIGHT*relevance*abs(sum(acceptance)/len(acceptance))
        if self.trace_decisions:
            self.decision_trace.setdefault('evaluations', []).append(dict(
                model='investigation', target=target, party=party, score=score, listeners=predictions,
                source=source, player_belief=dict(target_team=actual_team, target_hitler=hitler),
                relevance=relevance, truth_chance=truth_chance, expected_win_change=change))
        return score

    def _investigation_target(self, view):
        actions = view['legal_actions']
        if view['role'] == 'L':
            uncertainty = {a['target']: 4*(p := models.marginal(self.mind.posterior, a['target']))*(1-p)
                           for a in actions}
            most = max(uncertainty.values())
            self._trace(uncertainty=uncertainty, uncertainty_tolerance=INVESTIGATION_UNCERTAINTY_TOLERANCE)
            close = [a for a in actions if uncertainty[a['target']] >= most-INVESTIGATION_UNCERTAINTY_TOLERANCE]
            return self._prefer(close, lambda a: self._investigation_relevance(view, a['target']))
        source = f"R{view['round']}-investigation"
        self.last_investigation_scores = [dict(target=a['target'], party=party,
            score=self._investigation_report_score(view, a['target'], party, source))
            for a in actions for party in ('L', 'F')]
        best = max(self.last_investigation_scores, key=lambda x: x['score'])
        self._trace('Jointly score the investigation target and potential report.',
                    [dict(action=dict(type='investigate', target=s['target']), score=s['score'],
                          planned_report=s['party']) for s in self.last_investigation_scores],
                    selected_plan=best)
        self.planned_investigations[source] = best
        return self._match(actions, 'investigate', target=best['target'])

    def _latest_question(self, view):
        # look backward for the newest question or accusation directed at this player
        # only answer each one once, even though the player may speak again
        for event in reversed(view['events']):
            if event['kind'] == 'dialogue' and event['round'] == view['round']:
                data = event['data']
                if event['actors'] == [view['seat']]:
                    # this player already took their response opportunity, even if they stayed silent
                    return None
                if data.get('accusation_target') == view['seat'] and ('reply', event['id']) not in self.spoken:
                    return event
                if data.get('target') == view['seat'] and data['intent'] in ('request', 'accusation', 'counteraccusation'):
                    if ('reply', event['id']) not in self.spoken:
                        return event
        return None

    def _challenge(self, view):
        # compare the other official's claim with the cards this player actually saw
        for event in reversed(view['events']):
            data = event['data']
            if event['kind'] != 'dialogue' or data.get('intent') != 'hand_report' or event['actors'][0] == view['seat']:
                continue
            source = data['source']
            if source in view.get('declined_reports', []):
                continue
            own = view['private'].get('observations', {}).get(source)
            if own and ('challenge', source) not in self.spoken:
                hand = own.get('passed', own.get('received'))
                claim = data.get('received', data.get('passed'))
                if hand is not None and sorted(hand) != sorted(claim):
                    # RB and BR mean the same hand. RR and RB are a real disagreement
                    return source
        return None

    def _teammate_question(self, view):
        # a fascist may defend a known teammate who is being questioned. this is
        # just a public statement, not another card observation or proof of their role
        if view['role'] == 'L':
            return None
        for event in reversed(view['events']):
            data = event['data']
            if (event['kind'] == 'dialogue' and event['round'] == view['round']
                    and data.get('intent') in ('request', 'accusation', 'counteraccusation')
                    and data.get('target') != view['seat']
                    and view['known_roles'].get(data.get('target')) in ('F', 'H')
                    and ('support', event['id']) not in self.spoken):
                return event
        return None

    def discussion_priority(self, view):
        self.observe(view)
        if self._unreported(view):
            return REPORT_PRIORITY
        if self._challenge(view):
            return CHALLENGE_PRIORITY
        if self._latest_question(view) or self._teammate_question(view):
            return REPLY_PRIORITY
        key = ('question', view['election_number'])
        if view.get('discussion_after') == 'vote' and key not in self.spoken:
            # ask about a previous vote when this player's decision is close to their cutoff
            # early risk concerns BOTH officials; late risk concerns the chancellor being Hitler
            risk = (probability_hitler(self.mind.posterior, view['chancellor']) if view['policies']['R'] >= 3
                    else models.both(self.mind.posterior, view['president'], view['chancellor']))
            cutoff = LATE_HITLER_RISK_ALLOWED if view['policies']['R'] >= 3 else EARLY_NO_THRESHOLD
            if abs(risk-cutoff) <= DISCUSSION_CUTOFF_DISTANCE and any(e['kind'] == 'votes' for e in view['events']):
                return QUESTION_PRIORITY
        return 0

    def _truth(self, observation, action):
        # compare a proposed statement with this speaker's private evidence
        # hand order doesn't matter, but peek order does because chaos draws the TOP card
        kind = observation['kind']
        if kind == 'president_hand':
            return sorted(action.get('drawn', '')) == sorted(observation['drawn']) and sorted(action.get('passed', '')) == sorted(observation['passed'])
        if kind == 'chancellor_hand':
            return sorted(action.get('received', '')) == sorted(observation['received'])
        if kind == 'investigation':
            return action.get('party') == observation['party']
        return action.get('cards') == ''.join(observation['cards'])

    def _audience_after(self, view, action):
        # forecast from public possibilities, not anyone else's private beliefs
        audience = deepcopy(self.public_mind)
        # try the statement on a copy so merely considering a lie doesn't change real beliefs
        audience.reports[(action['source'], view['seat'])] = {k: v for k, v in action.items() if k != 'type'}
        public = audience.public_view(view)
        audience._recompute(public)
        return audience

    def _election_forecast(self, view, audience):
        return models.ticket_approval(view,audience.posterior,policy_parameters())

    def _disclosure_score(self, view, action, truth):
        audience = self._audience_after(view, action)
        settings = policy_parameters()
        # an immediate executive report happens before the next nomination. use the
        # next plausible ticket for this forecast instead of delaying the disclosure
        ticket_view = dict(view)
        if view.get('discussion_after') != 'vote':
            ticket = models.forecast_next_ticket(view, audience.posterior, settings)
            if ticket:
                ticket_view.update(president=ticket[0], chancellor=ticket[1])
        passing = self._election_forecast(ticket_view, audience)
        win_pass = models.ticket_win(self.mind.posterior, ticket_view['president'], ticket_view['chancellor'],
                                    view['policies'], settings, self.mind.valid_peek(view))
        win_reject = models.ElectionForecast(settings,audience.posterior,audience.top_red(view),
                                             self.mind.valid_peek(view)).rejection(
            ticket_view,self.mind.posterior,ELECTION_FORECAST_DEPTH)
        # win here means a FASCIST win. weight the two outcomes by whether the vote passes
        # then subtract the cost of making this truthful or dishonest report
        score = passing*win_pass + (1-passing)*win_reject - (TRUTH_COST if truth else LIE_COST)
        if self.trace_decisions:
            self.decision_trace.setdefault('evaluations', []).append(dict(model='disclosure', action=action,
                score=score, passing_probability=passing, win_if_pass=win_pass, win_if_reject=win_reject,
                speaking_cost=TRUTH_COST if truth else LIE_COST))
        return score

    def _report(self, view, source, observation):
        options = [a for a in view['legal_actions'] if a.get('source') == source and a.get('intent') != 'silence']
        truthful = next(a for a in options if self._truth(observation, a))
        if view['role'] == 'L':
            # liberals report what they actually saw
            self._trace('Liberals report their firsthand evidence truthfully.')
            return truthful
        if observation['kind'] == 'investigation':
            # target and report were planned together; after seeing the result, compare reports again
            # private evidence stays true even when the selected public statement is false
            scored = [dict(action=a, score=self._investigation_report_score(view, observation['target'], a['party'], source))
                      for a in options]
            self._trace('Choose the investigation report by its predicted strategic consequences.', scored)
            return max(scored, key=lambda row: row['score'])['action']
        if observation['kind'] in ('investigation', 'peek'):
            # no silence option: the user's immediate-disclosure rule overrides #33/#37
            # prefer truth on an exact tie, then use stable legal-action order
            scored = [dict(action=a, score=self._disclosure_score(view, a, self._truth(observation, a)))
                      for a in [truthful]+[a for a in options if a != truthful]]
            self._trace('Choose the report with highest expected fascist win probability minus speaking cost.', scored)
            return max(scored, key=lambda row: row['score'])['action']
        record = self.mind.draws.get(source)
        if not record or record['policy'] is None:
            return truthful
        context = record['context']
        if OUTCOME_CARDS:
            import card_strategy
            plan=getattr(self,'card_report_plans',{}).get(source)
            if plan and plan['policy']==record['policy'] and view['seat'] in plan['reports']:
                report=dict(type='say',**plan['reports'][view['seat']])
                if report in options:return report
            # Preserve the pre-decision cover estimate; do not change the plan
            # using credibility evidence that arrived after enacting the card.
            cover=plan['cover_probability'] if plan else card_strategy.cover_probability(view,source,self.public_mind)
            if record['policy']=='R' and card_strategy.mutual_allies(dict(view,president=context['president'],chancellor=context['chancellor'])) and cover+1e-12>=ALL_RED_COVER_THRESHOLD:
                return next(a for a in options if (a.get('drawn')=='RRR' and a.get('passed')=='RR') or a.get('received')=='RR')
        if observation['kind'] == 'president_hand':
            opening = context['policies']['R'] == context['policies']['B'] == 0
            teammate = view['known_roles'].get(context['chancellor']) in ('F', 'H')
            if not OUTCOME_CARDS and opening and teammate and observation['passed'].count('R') == 2:
                # on the opening board, two fascist officials can claim there was no choice
                # the president says RRR even if they actually discarded a blue
                self._trace('Opening allied government claims it had no blue option.')
                return next(a for a in options if a['drawn'] == 'RRR' and a['passed'] == 'RR')
            return truthful
        president = context['president']
        if record['policy'] in ('R', 'B') and observation['received'].count('R') == 1 and (EXPOSURE_MODEL or
                (record['policy'] == 'R' and view['known_roles'].get(president) not in ('F', 'H'))):
            # this chancellor chose red from RB. claiming RR would blame the president
            # compare that lie with admitting they had a blue available
            lie = next(a for a in options if a['received'] == record['policy']*2)
            return self._memo_response(view, source, observation, [truthful, lie])
        return truthful

    def _memo_response(self, view, source, observation, options):
        # forecast this particular hand dispute separately for each living listener
        record = self.mind.draws[source]
        context = record['context']
        p, c = context['president'], context['chancellor']
        public = self.public_mind.public_view(view)
        self.last_forecasts = []
        for action in options:
            claim = ('silence' if action.get('intent') == 'silence' else
                     'truth' if self._truth(observation, action) else 'lie')
            forecasts = []
            for listener in view['alive']:
                if listener == view['seat']:
                    continue
                assumptions = self.memo_assumptions.get(listener, self.memo_assumptions.get(str(listener), {}))
                forecast = memo_models.forecast_claim(
                    claim, assumptions.get('trust_in_president', credibility.INITIAL_CREDIBILITY),
                    assumptions.get('trust_in_speaker', credibility.INITIAL_CREDIBILITY),
                    assumptions.get('chance_saw_hand', float(listener == p)),
                    dict(view=public, public_model=self.public_mind, settings=policy_parameters(),
                         president=p, chancellor=c, listener=listener, source=source,
                         epoch=context['deck_epoch'], position=context['draw_position'],
                         actual_received=observation['received'],
                         lie_received=action.get('received', 'RR'),
                         teammate_probabilities={s: models.marginal(self.mind.posterior, s)
                             for s in view['alive'] if s != c},
                         accused=c in view.get('pending_accusations', {}),
                         already_verified=any(e['kind'] == 'dialogue' and e['actors'] == [c]
                             and e['data'].get('source') == source and
                             e['data'].get('received') == action.get('received') for e in view['events'])))
                forecast['listener'] = listener
                forecast['assumptions'] = dict(
                    trust_in_president=assumptions.get('trust_in_president', credibility.INITIAL_CREDIBILITY),
                    trust_in_speaker=assumptions.get('trust_in_speaker', credibility.INITIAL_CREDIBILITY),
                    chance_saw_hand=assumptions.get('chance_saw_hand', float(listener == p)))
                forecasts.append(forecast)
            cost = 0 if claim == 'silence' else TRUTH_COST if claim == 'truth' else LIE_COST
            score = sum(HAND_COVER_WEIGHT*(1-f['suspicion_jerry']) +
                        HAND_BLAME_WEIGHT*f['suspicion_daniel'] +
                        REPUTATION_WEIGHT*f['credibility_change'] +
                        OFFICE_ACCESS_WEIGHT*f.get('office_access', 0) -
                        TEAM_ASSOCIATION_WEIGHT*f.get('team_association_damage', 0)
                        for f in forecasts)/len(forecasts)-cost
            contributions = dict(
                cover=sum(HAND_COVER_WEIGHT*(1-f['suspicion_jerry']) for f in forecasts)/len(forecasts),
                blame=sum(HAND_BLAME_WEIGHT*f['suspicion_daniel'] for f in forecasts)/len(forecasts),
                reputation=sum(REPUTATION_WEIGHT*f['credibility_change'] for f in forecasts)/len(forecasts),
                office_access=sum(OFFICE_ACCESS_WEIGHT*f.get('office_access', 0) for f in forecasts)/len(forecasts),
                team_association=-sum(TEAM_ASSOCIATION_WEIGHT*f.get('team_association_damage', 0) for f in forecasts)/len(forecasts),
                speaking_cost=-cost)
            self.last_forecasts.append(dict(claim=claim, action=action, score=score, listeners=forecasts,
                                           contributions=contributions))
        self._trace('Choose the Memo response using cover, blame, credibility, office access, and teammate association damage.',
                    self.last_forecasts, memo_pair=[p, c], source=source,
                    weights=dict(cover=HAND_COVER_WEIGHT, blame=HAND_BLAME_WEIGHT, reputation=REPUTATION_WEIGHT))
        return max(self.last_forecasts, key=lambda f: f['score'])['action']

    def _discussion(self, view):
        missing = self._unreported(view)
        if missing:
            source, observation = missing[-1]
            # required reports can restrict which source can be reported right now
            available = {a.get('source') for a in view['legal_actions']}
            for source, observation in reversed(missing):
                if source in available:
                    return self._report(view, source, observation)
        source = self._challenge(view)
        if source:
            # challenge a conflicting hand report by stating the cards we actually saw
            self.spoken.add(('challenge', source))
            observation = view['private']['observations'][source]
            record = self.mind.draws.get(source)
            if (view['role'] != 'L' and observation['kind'] == 'chancellor_hand'
                    and observation['received'].count('R') == 1 and record and record['policy'] == 'R'
                    and view['known_roles'].get(record['context']['president']) not in ('F', 'H')):
                # after the required report, a challenged chancellor can answer or go silent
                options = [a for a in view['legal_actions'] if
                           (a.get('source') == source and a.get('received') in ('RB', 'RR'))
                           or a.get('intent') == 'silence']
                return self._memo_response(view, source, observation, options)
            return next(a for a in view['legal_actions'] if a.get('source') == source and self._truth(observation, a))
        question = self._latest_question(view)
        if question:
            self.spoken.add(('reply', question['id']))
            source = question['data'].get('source')
            observation = view['private'].get('observations', {}).get(source, {})
            record = self.mind.draws.get(source)
            if (view['role'] != 'L' and observation.get('kind') == 'chancellor_hand'
                    and observation['received'].count('R') == 1 and record and record['policy'] == 'R'
                    and view['known_roles'].get(record['context']['president']) not in ('F', 'H')):
                options = [a for a in view['legal_actions'] if
                           (a.get('source') == source and a.get('received') in ('RB', 'RR'))
                           or a.get('intent') == 'silence']
                return self._memo_response(view, source, observation, options)
            candidates = [a for a in view['legal_actions'] if a.get('intent') == 'defense' and a.get('target') == question['actors'][0]]
            if candidates:
                return candidates[0]
        teammate_question = self._teammate_question(view)
        if teammate_question:
            # a known teammate is being questioned, so offer a public defense of them
            self.spoken.add(('support', teammate_question['id']))
            return next(a for a in view['legal_actions'] if a.get('intent') == 'agreement'
                        and a.get('target') == teammate_question['data']['target'])
        if self.discussion_priority(view) == QUESTION_PRIORITY:
            self.spoken.add(('question', view['election_number']))
            # cite the public ballot being revisited. no new role evidence is created
            for event in reversed(view['events']):
                if event['kind'] == 'votes':
                    for a in view['legal_actions']:
                        if a.get('intent') == 'request' and a.get('target') == view['chancellor']:
                            return a
        return self._match(view['legal_actions'], 'say', intent='silence')

    def _prefer(self, actions, score):
        # choose the highest-scoring action, breaking exact ties randomly
        scores = [score(action) for action in actions]
        best = max(scores)
        ties = sum(value == best for value in scores)
        self._trace('Choose the highest strategy score; break exact ties randomly.',
                    [dict(action=a, score=s, probability=1/ties if s == best else 0) for a, s in zip(actions, scores)])
        return self.rng.choice([a for a, value in zip(actions, scores) if value == best])

    @staticmethod
    def _match(actions, kind, **fields):
        return next(a for a in actions if a == {'type': kind, **fields})
