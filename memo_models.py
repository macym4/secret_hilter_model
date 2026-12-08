'''

Yes, split it across three files. Keep actual credibility in credibility.py, put Jerry’s predictions in memo_models.py, and have agents.py use those predictions to choose what to say. You only need one stored credibility matrix.
File	What to implement
credibility.py	Store each listener’s verified accurate and inaccurate reports for each speaker. Compute credibility from those counts.
memo_models.py	Predict a listener’s reaction using the speaker’s estimate of that listener’s information and credibility ratings.
agents.py	Identify the legal responses, ask Memo to forecast each one, and choose the highest-scoring response.


1. Store the actual credibility ratings
Use (listener, speaker) as the key. In your example, (Daniel, Jerry) changes when Daniel verifies Jerry’s claim. (Kristof, Jerry) only changes if Kristof independently verifies it.
# credibility.pydef rating(accurate: int, inaccurate: int) -> float:    # v12 starts with 3 accurate and 2 inaccurate pseudo-counts.    return (3 + accurate) / (5 + accurate + inaccurate)


That gives 60% initially, 50% after one verified lie, and 66.7% after one verified truthful report. Store the counts and deduplicate checks by (listener, claim_id). A contradictory public statement alone shouldn’t count as verification.
2. Give Memo Jerry’s assumptions as inputs
Start with one speaker, one listener, and one dispute. For the experiment, pass in estimated_trust_in_daniel as a parameter. It represents what Jerry thinks Kristof’s rating is. You can automate how Jerry estimates it later.
# memo_models.py — interface for the Memo implementationforecast_claim(    claim,                         # "truth", "lie", or "silence"    estimated_trust_in_daniel,      # Jerry's estimate of Kristof's trust    estimated_trust_in_jerry,       # Jerry's estimate of Kristof's trust    estimated_chance_saw_hand,      # Jerry's estimate of Kristof's access    public_context,)# Returns predicted suspicion of Jerry and Daniel after the claim.


Inside Memo, model Kristof’s reaction in two cases: he has firsthand evidence, or he only heard the public reports. Weight those cases by Jerry’s estimated probability that Kristof saw the hand. In the second case, if Jerry thinks Kristof trusts Daniel less, Daniel’s account should generally carry less weight in Jerry’s forecast. Both accounts and the enacted red policy still matter.
3. Connect the forecast to the actual game
In agents.py, replace the baseline silence rule for this specific mixed-hand dispute with calls to forecast_claim for each legal response. Use the forecasts in your cover, blame, and reputation score. Then apply the selected response through the normal game loop. Kristof updates using his own evidence and ratings, and Daniel records a firsthand check if Jerry spoke.

One detail to check in game.py: Daniel’s private view needs to retain what he passed, so he can verify Jerry’s report later. Give the credibility update that private observation through game.project(Daniel). That keeps verification grounded in what Daniel saw and keeps the hidden game state out of the agent’s decision.

I’d build and test it in this order: Daniel catches the lie → Daniel’s rating changes while Kristof’s doesn’t → Memo forecasts the three responses → the agent chooses from those forecasts. That gives you a working experiment before you have to model the whole table.

'''
from copy import deepcopy
import credibility
import models
from beliefs import BeliefState, _normalize
import beliefs as inference

# estimated credibility is an input to a forecast, not a second stored actual matrix
ESTIMATED_REPORT_COUNT = 5.0


def forecast_claim(claim, estimated_trust_in_daniel, estimated_trust_in_jerry,
                   estimated_chance_saw_hand, public_context):
    """Forecast one listener's reaction to the mixed-hand dispute using explicit assumptions."""
    for value in (estimated_trust_in_daniel, estimated_trust_in_jerry, estimated_chance_saw_hand):
        if not 0 <= value <= 1:
            raise ValueError('Estimated trust and access probabilities must be between 0 and 1.')
    if claim not in ('truth', 'lie', 'silence'):
        raise ValueError('Choose truth, lie, or silence.')
    p, c = public_context['president'], public_context['chancellor']
    source = public_context['source']
    listener = public_context.get('listener')
    view = public_context['view']
    # the speaker supplies their public-only model. never pass another agent's actual mind
    base = public_context.get('public_model')
    if base is None:
        base = BeliefState(view, public_context['settings'])
    actual = ''.join(sorted(public_context['actual_received']))
    branches = {}
    for firsthand in (False, True):
        mind = deepcopy(base)
        mind.settings = public_context['settings']
        mind.seat = listener
        mind.credibility = credibility.CredibilityRow(None)
        observation = dict(kind='chancellor_hand', received=list(actual),
                           epoch=public_context['epoch'], position=public_context['position'])
        mind.private_observations = {source: observation} if firsthand else {}
        branch_view = dict(view, seat=listener, known_roles={}, private={}, legal_actions=[])
        if firsthand:
            branch_view['private'] = dict(observations={source: observation})
        if claim != 'silence':
            report = dict(intent='hand_report', source=source,
                          received=actual if claim == 'truth' else public_context.get('lie_received', 'RR'))
            mind.reports[(source, c)] = report
        # apply Jerry's estimates to both accounts in this dispute
        for speaker, trust in ((p, estimated_trust_in_daniel), (c, estimated_trust_in_jerry)):
            report = mind.reports.get((source, speaker))
            if report:
                mind.report_weights[credibility.claim_id(speaker, report)] = trust
        if firsthand and claim != 'silence' and claim == 'lie':
            identity = credibility.claim_id(c, mind.reports[(source, c)])
            mind.factors[('verified_lie', identity)] = {
                r: inference.VERIFIED_LIE_ODDS if r[c] != 'L' else 1.0 for r in mind.initial}
        mind._recompute(branch_view)
        if claim == 'silence' and mind.settings.get('silence_suspicion_increment', 0) > 0:
            mind.posterior = inference.silence_posterior(
                mind.posterior, c, mind.settings['silence_suspicion_increment'])
        elif claim == 'silence' and public_context.get('accused', False):
            # the same odds penalty applies to actual listeners and this imagined listener
            mind.posterior = _normalize({r: w*(inference.ACCUSED_SILENCE_ODDS if r[c] != 'L' else 1)
                                         for r, w in mind.posterior.items()})
        reputation = estimated_trust_in_jerry
        if firsthand and claim != 'silence' and not public_context.get('already_verified', False):
            # estimate the size of a future verified update without reading anyone's real counts
            reputation = (ESTIMATED_REPORT_COUNT*reputation + (claim == 'truth'))/(ESTIMATED_REPORT_COUNT+1)
        branches['firsthand' if firsthand else 'public_only'] = dict(
            suspicion_jerry=models.marginal(mind.posterior, c),
            suspicion_daniel=models.marginal(mind.posterior, p),
            exactly_one_fascist=sum(w for r, w in mind.posterior.items() if (r[p] != 'L') != (r[c] != 'L')),
            credibility_jerry=reputation)
        if mind.settings.get('exposure_model'):
            access = models.office_access(mind.posterior, c)
            damage = 0.0
            # Jerry supplies his own teammate probabilities, never another player's secret role.
            for target, probability in public_context.get('teammate_probabilities', {}).items():
                target = int(target)
                if target == c or ('association', c, target) in mind.factors:
                    continue
                associated = models.association_posterior(mind.posterior, c, target,
                                                          mind.settings['association_odds'])
                damage += probability * max(0.0, models.office_access(mind.posterior, target)
                                             - models.office_access(associated, target))
            branches['firsthand' if firsthand else 'public_only'].update(
                office_access=access,
                team_association_damage=mind.settings['future_alignment_probability']*damage)
    q = estimated_chance_saw_hand
    result = {key: q*branches['firsthand'][key] + (1-q)*branches['public_only'][key]
              for key in branches['firsthand']}
    result['credibility_change'] = result['credibility_jerry']-estimated_trust_in_jerry
    result['branches'] = branches
    return result


def forecast_investigation(public_model, view, speaker, target, party, source,
                           estimated_trust, listener, settings, outcome_beliefs):
    # imagine what this listener knows about their OWN role. the probabilities come
    # from the speaker's beliefs, never from the listener's actual private view
    if not 0 <= estimated_trust <= 1:
        raise ValueError('Estimated credibility must be between 0 and 1.')
    report = dict(intent='investigation_claim', source=source, target=target, party=party)
    def outcome(distribution):
        tickets = models.future_tickets(view, distribution, settings)
        fallback = models.chaos_win(view['policies'], models.public_red_rate(view['policies']))
        win = sum(weight*(
            (approval := models.ticket_approval(ticket, distribution, settings)) *
            models.ticket_win(outcome_beliefs, ticket['president'], ticket['chancellor'],
                              view['policies'], settings) + (1-approval)*fallback)
            for ticket, weight in tickets)
        # an upcoming liberal president may execute the person they think is Hitler
        # this is a short approximation of that extra risk, not a simulated future power
        if view['policies']['R'] in (3, 4):
            president = models.next_presidents(view, 1)[0]
            targets = [s for s in view['alive'] if s != president]
            weights = models.normalized_scores([settings['investigation_execution_sensitivity']*
                                                models.marginal(distribution, s, 'H') for s in targets])
            hitler_risk = sum(w*models.marginal(outcome_beliefs, s, 'H') for s, w in zip(targets, weights))
            liberal_president = 1-models.marginal(outcome_beliefs, president)
            win *= 1-settings['investigation_execution_weight']*liberal_president*hitler_risk
        return win
    change = suspicion_change = 0.0
    for role in ('L', 'F', 'H'):
        mass = models.marginal(outcome_beliefs, listener, role)
        if not mass:
            continue
        before = deepcopy(public_model)
        hypothetical = dict(view, seat=listener, known_roles={listener: role})
        before.seat = listener
        before._recompute(hypothetical)
        after = deepcopy(before)
        after.reports[(source, speaker)] = report
        identity = credibility.claim_id(speaker, report)
        after.report_weights[identity] = estimated_trust
        if listener == target and (role == 'L') != (party == 'L'):
            # this listener can personally recognize a false claim about their own party
            after.factors[('verified_lie', identity)] = {
                r: inference.VERIFIED_LIE_ODDS if r[speaker] != 'L' else 1.0 for r in after.initial}
        after._recompute(hypothetical)
        change += mass*(outcome(after.posterior)-outcome(before.posterior))
        suspicion_change += mass*(models.marginal(after.posterior, target)-models.marginal(before.posterior, target))
    return dict(fascist_win_change=change, target_suspicion_change=suspicion_change,
                listener=listener, estimated_trust=estimated_trust)
