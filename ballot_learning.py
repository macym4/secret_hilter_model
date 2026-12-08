"""Opt-in, one-public-reveal election forecast. No Game or other agents accepted."""
from copy import deepcopy
from itertools import product
import models

def failed_patterns(seats, probabilities, deciding_no=None):
    """Independent ballots, conditioned on failure and optionally our own No."""
    rows=[]
    for bits in product((False,True),repeat=len(seats)):
        if sum(bits)>len(seats)//2 or (deciding_no is not None and bits[seats.index(deciding_no)]):continue
        weight=1.0
        for seat,yes,p in zip(seats,bits,probabilities):
            if seat!=deciding_no:weight*=p if yes else 1-p
        if weight:rows.append((dict(zip(seats,bits)),weight))
    total=sum(w for _,w in rows)
    if not total:raise ValueError('Failure has zero probability under supplied ballots.')
    return [(votes,w/total) for votes,w in rows],total

def reveal(own,audience,view,kind,data,actors):
    own,audience=deepcopy((own,audience));view=deepcopy(view)
    if kind=='nominated':
        view['eligible']=models.legal_nominees(view)
        assert data['target'] in view['eligible']
    context={k:v for k,v in own.public_view(view).items() if k not in ('events','legal_actions','private')}
    identity=max((e['id'] for e in view['events'] if isinstance(e['id'],int)),default=-1)+1
    event=dict(id=identity,kind=kind,actors=actors,visibility='public',round=view.get('round',0),data=dict(data,context=context))
    view['events']=view['events']+[event]
    own.update(view);audience.update(own.public_view(view))
    return own,audience,view

def learned_rejection(forecast,view,beliefs,depth,trace=None):
    state=forecast.learning_state
    # No recursive learning: ballot likelihoods and later decisions use the same
    # patched, exact-aggregation model, completing the remaining failure sequence.
    plain=models.ElectionForecast(forecast.settings,forecast.audience,forecast.top_red,forecast.peek)
    probabilities=plain.individual_approval(view,depth)
    patterns,failure_mass=failed_patterns(view['alive'],probabilities,state.get('deciding_no'))
    expected=0.;records=[];ticket_totals={}
    for votes,weight in patterns:
        own,audience,post=reveal(state['own'],state['audience'],view,'votes',dict(votes=votes,passed=False),list(view['alive']))
        future=dict(post,president=models.next_presidents(view,1)[0],chancellor=None,tracker=view['tracker']+1,return_anchor=None,recommendations=[],election_number=view.get('election_number',1)+1)
        updated=models.ElectionForecast(forecast.settings,audience.posterior,forecast.top_red,forecast.peek)
        value=0.;tickets=[]
        for ticket,chance in updated.nominations(future,max(0,depth-1)):
            # Nomination is also public information; use the same observer path.
            nm,na,nv=reveal(own,audience,ticket,'nominated',dict(president=ticket['president'],target=ticket['chancellor']),[ticket['president'],ticket['chancellor']])
            nf=models.ElectionForecast(forecast.settings,na.posterior,forecast.top_red,forecast.peek)
            p=nf.approval(nv,max(0,depth-1));win=nf.passing(nv,nm.posterior);reject=nf.rejection(nv,nm.posterior,max(0,depth-1))
            value+=chance*(p*win+(1-p)*reject)
            tickets.append(dict(chancellor=ticket['chancellor'],nomination_probability=chance,approval=p,win_if_pass=win,win_if_reject=reject))
            total=ticket_totals.setdefault(ticket['chancellor'],dict(nomination=0.,joint_pass=0.))
            total['nomination']+=weight*chance;total['joint_pass']+=weight*chance*p
        expected+=weight*value
        records.append(dict(votes=votes,conditional_weight=weight,rejection_value=value,tickets=tickets))
    if trace is not None:
        trace.update(kind='one_reveal_ballot_learning',deciding_no=state.get('deciding_no'),individual_yes=probabilities,failure_probability_given_deciding_ballot=failure_mass,patterns=records,tickets={k:dict(nomination_probability=v['nomination'],approval_given_nomination=v['joint_pass']/v['nomination']) for k,v in ticket_totals.items() if v['nomination']},learning_scope='One failed reveal and subsequent nomination; no recursive future ballot learning')
    return expected
