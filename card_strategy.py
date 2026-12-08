"""Information-limited, bounded expected team-win comparisons for fascist card play.

Report reactions reuse BeliefState. Values use the next legal election, explicit
execution risk, then the existing policy-race cutoff. They are approximations,
not calibrated full-game probabilities. No Game object or hidden deck is an input.
"""
from copy import deepcopy
from functools import lru_cache
import credibility
import models
from game import POWERS


def normalized(dist):
    total=sum(dist.values())
    return {r:w/total for r,w in dist.items()} if total else {}


@lru_cache(maxsize=512)
def all_red_probability(decks,position,claims=()):
    numerator=denominator=0.0
    for deck in decks:
        weight=1.0
        for pos,low,high,trust in claims:
            weight*=trust if low<=credibility._red_count(deck,pos,3)<=high else 1-trust
        denominator+=weight
        if credibility._red_count(deck,position,3)==3:numerator+=weight
    return numerator/denominator if denominator else 0.0


def cover_probability(view,source,public_model=None):
    """Predict RRR BEFORE this draw, from public hard deck evidence only.

    Compatible ordered decks start equally weighted. Prior public reports
    contribute credibility-weighted count likelihoods, never hard constraints. This explicitly
    does not condition on the actor's just-observed hand or actual remaining deck.
    """
    event=next(e for e in view['events'] if e['kind']=='draw_started' and e['data']['source']==source)
    context=event['data']['context']
    public=dict(view,private={},known_roles={},events=[e for e in view['events'] if isinstance(e['id'],int) and e['id']<=event['id']])
    decks,records=credibility.deck_evidence(public,context['deck_epoch'])
    claims=[]
    if public_model is not None:
        for (s,who),report in public_model.reports.items():
            if s==source or s not in records:continue
            pos=records[s]['context']['draw_position']
            if pos>=context['draw_position']:continue
            if 'drawn' in report:low=high=report['drawn'].count('R')
            elif 'received' in report:low=report['received'].count('R');high=low+1
            else:continue
            claims.append((pos,low,high,public_model.report_weight(who,report)))
    return all_red_probability(decks,context['draw_position'],tuple(claims))


def mutual_allies(view):
    other=view['chancellor'] if view['seat']==view['president'] else view['president']
    known=view.get('known_roles',{}).get(other)
    # In 7+ players, a fascist knowing Hitler does not imply Hitler knows them.
    return view['role']!='L' and known in ('F','H') and (view['players']<=6 or known=='F' or view['role']=='H')


def source_for(view):
    return next(e['data']['source'] for e in reversed(view['events']) if e['kind']=='draw_started' and e['data']['size']==3)


def reaction(agent,view,source,card,reports,passed,settings,private_president=False):
    mind=deepcopy(agent.public_mind)
    mind.settings=settings
    p=view['president']
    mind.draws[source]['policy']=card
    for who,report in reports.items():
        mind.reports[source,who]=report
        mind.report_weights[credibility.claim_id(who,report)]=agent.mind.credibility.rating(who)
    branch=agent.public_mind.public_view(view)
    branch=dict(branch,policies=dict(view['policies']))
    branch['policies'][card]+=1
    if private_president:
        context=mind.draws[source]['context']
        observation=dict(kind='chancellor_hand',received=list(passed),epoch=context['deck_epoch'],position=context['draw_position'])
        if p in reports and 'drawn' in reports[p]:
            observation.update(kind='president_hand',drawn=list(reports[p]['drawn']),passed=list(passed))
        mind.seat=p
        mind.initial={r:w for r,w in mind.initial.items() if r[p]=='L'}
        mind.private_observations[source]=observation
        branch.update(seat=p,known_roles={p:'L'},private=dict(observations={source:observation}))
        # A liberal president knows the passed hand. A contradicted report is
        # inaccurate, independently of its value as an admission of alignment.
        for who,report in reports.items():
            if who!=p and report.get('received')!=passed:
                identity=credibility.claim_id(who,report)
                mind.report_weights[identity]=(5*agent.mind.credibility.rating(who))/6
    mind._recompute(branch)
    return mind.posterior


def future_value(view,own,audience,settings,private_president=None):
    """One next legal election; no executive-power bonus in arbitrary units."""
    if not own:return 0.0
    future=dict(view,president=models.next_presidents(view,1)[0],chancellor=None,return_anchor=None,
                tracker=0,election_number=view.get('election_number',1)+1,recommendations=[])
    forecast=models.ElectionForecast(settings,audience)
    if private_president:
        p,dist=private_president
        mass=sum(w for r,w in audience.items() if r[p]=='L')
        if dist:forecast.conditionals[p,'L']=(mass,dist)
    tickets=forecast.nominations(future,0)
    return sum(prob*forecast.prospect(ticket,own,0)['expected_fascist_win'] for ticket,prob in tickets) if tickets else models.race_win(view['policies']['R'],view['policies']['B'],models.public_red_rate(view['policies']))


def post_policy_value(view,own,audience,settings,private_president=None):
    board=view['policies']
    if board['R']>=6:return 1.0,[]
    if board['B']>=5:return 0.0,[]
    p=view['president']
    group=5 if view['players']<=6 else 7 if view['players']<=8 else 9
    if view.get('evaluated_card')!='R' or POWERS[group].get(board['R'])!='execute':
        return future_value(view,own,audience,settings,private_president),[]
    value=0.0;traces=[]
    for liberal in (True,False):
        worlds={r:w for r,w in own.items() if (r[p]=='L')==liberal};mass=sum(worlds.values())
        if not mass:continue
        actual=normalized(worlds)
        estimated=private_president[1] if liberal and private_president else normalized({r:w for r,w in audience.items() if (r[p]=='L')==liberal})
        if not estimated:estimated=actual
        candidates=[s for s in view['alive'] if s!=p]
        if liberal:
            top=max(models.marginal(estimated,s,'H') for s in candidates)
            targets=[s for s in candidates if abs(models.marginal(estimated,s,'H')-top)<1e-12]
            allocations=[(t,1/len(targets),actual) for t in targets]
        else:
            # A fascist knows Hitler. Integrate their legal non-team targets over
            # the deciding agent's worlds rather than accidentally predicting suicide.
            allocations=[]
            for roles,w in actual.items():
                targets=[s for s in candidates if roles[s]=='L']
                if not targets:targets=[s for s in candidates if roles[s]!='H']
                allocations.extend((t,w/len(targets),{roles:1.0}) for t in targets)
        for target,chance,dist in allocations:
            kill=models.marginal(dist,target,'H')
            surviving=normalized({r:w for r,w in dist.items() if r[target]!='H'})
            public=normalized({r:w for r,w in audience.items() if r[target]!='H'})
            after=dict(view,alive=[s for s in view['alive'] if s!=target])
            private=private_president
            if private:private=(p,normalized({r:w for r,w in private[1].items() if r[target]!='H'}))
            continuation=future_value(after,surviving,public or surviving,settings,private) if surviving else 0.0
            value+=mass*chance*(1-kill)*continuation
            traces.append(dict(shooter=p,shooter_liberal=liberal,target=target,branch_probability=mass*chance,hitler_kill_probability=kill))
    return value,traces


def choose(agent,view,settings):
    source=source_for(view);p,c=view['president'],view['chancellor'];actor=view['seat']
    hand=''.join(sorted(view['hand'],reverse=True))
    cover=cover_probability(view,source,agent.public_mind)
    allied=mutual_allies(view)
    permitted=allied and cover+1e-12>=settings['all_red_cover_threshold']
    before=view['policies'];plans={};records=[]
    def branch(card,passed,drawn,own):
        if (card=='R' and before['R']==5) or (card=='B' and before['B']==4):
            return dict(value=float(card=='R'),card=card,reports={},plan='terminal_policy',execution=[])
        chancellor_reports=[dict(intent='hand_report',source=source,received=passed)]
        if actor==c and passed=='RB':
            chancellor_reports.append(dict(intent='hand_report',source=source,received=card*2))
        if drawn is not None:
            hypotheses=[(drawn,1.0)]
        else:
            context=agent.mind.draws[source]['context']
            decks,_=credibility.deck_evidence(view,context['deck_epoch'])
            counts={k:sum(credibility._red_count(d,context['draw_position'],3)==k for d in decks) for k in range(4)}
            hypotheses=[('R'*k+'B'*(3-k),n/len(decks)) for k,n in counts.items() if n]
        variants=[('ordinary_report',report) for report in chancellor_reports]
        if card=='R' and permitted:
            variants=[('coordinated_all_red',dict(intent='hand_report',source=source,received='RR'))]
        values=[]
        for name,report in variants:
            total=0.0;execution=[]
            cases=hypotheses if name!='coordinated_all_red' else [('RRR',1.0)]
            for actual_draw,probability in cases:
                reports={c:report,p:dict(intent='hand_report',source=source,drawn=actual_draw,passed='RR' if name=='coordinated_all_red' else passed)}
                audience=reaction(agent,view,source,card,reports,passed,settings)
                private=None
                if any(r[p]=='L' and w for r,w in own.items()):
                    private=(p,reaction(agent,view,source,card,reports,passed,settings,True))
                state=dict(view,policies=dict(before),last_president=p,last_chancellor=c,tracker=0,evaluated_card=card)
                state['policies'][card]+=1
                score,shots=post_policy_value(state,own,audience,settings,private)
                total+=probability*score
                execution.extend(dict(shot,branch_probability=probability*shot['branch_probability']) for shot in shots)
            # Only the actor controls its own report; unknown presidential draws
            # were integrated out rather than selected optimistically.
            planned={actor:reports[actor]}
            values.append(dict(value=total,card=card,reports=planned,plan=name,execution=execution))
        return max(values,key=lambda r:r['value'])
    if view['phase']=='president_discard':
        for action in view['legal_actions']:
            remaining=list(hand);remaining.remove(action['card']);passed=''.join(sorted(remaining,reverse=True))
            if len(set(passed))==1:
                result=branch(passed[0],passed,hand,agent.mind.posterior);value=result['value']
            else:
                team={r:w for r,w in agent.mind.posterior.items() if r[c]!='L'};mass=sum(team.values())
                liberal={r:w for r,w in agent.mind.posterior.items() if r[c]=='L'}
                choices=[branch(card,passed,hand,normalized(team)) for card in ('R','B')] if mass else []
                result=max(choices,key=lambda r:r['value']) if choices else branch('B',passed,hand,normalized(liberal))
                blue=branch('B',passed,hand,normalized(liberal))['value'] if liberal else 0
                value=mass*result['value']+(1-mass)*blue
            records.append(dict(action=action,expected_fascist_win=value,passed=passed,predicted_policy=result['card'],report_plan=result['plan'],execution=result['execution']))
            plans[str(action)]=result
    else:
        for action in view['legal_actions']:
            if action['type']!='enact':continue
            result=branch(action['card'],hand,None,agent.mind.posterior)
            records.append(dict(action=action,expected_fascist_win=result['value'],passed=hand,predicted_policy=result['card'],report_plan=result['plan'],execution=result['execution']))
            plans[str(action)]=result
    veto=next((a for a in view['legal_actions'] if a['type']=='veto'),None)
    if veto is not None:
        fallback=max(r['expected_fascist_win'] for r in records)
        consent=(1-models.marginal(agent.mind.posterior,p))*settings.get('veto_consent_estimate',.75)
        accepted=models.veto_win(view,agent.mind.posterior,agent.public_mind.posterior,settings,agent.mind.top_red(view),agent.mind.valid_peek(view))
        records.append(dict(action=veto,expected_fascist_win=consent*accepted+(1-consent)*fallback,passed=hand,predicted_policy=None,report_plan='veto_request',execution=[]))
        plans[str(veto)]=dict(card=None,reports={},plan='veto_request')
    # With equally good outcomes and qualifying cover, prefer securing red.
    best=max(records,key=lambda r:(r['expected_fascist_win'],int(permitted and r['predicted_policy']=='R'),r['passed'].count('R') if permitted else 0))
    plan=plans[str(best['action'])]
    agent.card_report_plans=getattr(agent,'card_report_plans',{})
    agent.card_report_plans[source]=dict(policy=plan['card'],reports=plan['reports'],plan=plan['plan'],cover_probability=cover)
    agent.last_card_decision=dict(source=source,phase=view['phase'],all_red_cover_probability=cover,
        cover_threshold=settings['all_red_cover_threshold'],mutually_known_allies=allied,coordinated_cover_permitted=permitted,
        options=records,chosen=best['action'],forecast='One future election + explicit execution risk + policy-race cutoff; other power information effects not modeled.')
    agent._trace('Maximize bounded expected fascist-team win probability.',records,card_decision=agent.last_card_decision)
    return best['action']
