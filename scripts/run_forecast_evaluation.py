"""Compare three forecasts on identical saved historical voter states.

The baseline uses average-voter aggregation; the other methods use exact
aggregation, with and without one-election public-ballot learning.
Observed ballots are reserved for the separate validation check.
Running this script is optional and overwrites the copied ablation outputs.
"""
from pathlib import Path
import sys,json,pickle,importlib.util,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from copy import deepcopy
from unittest.mock import patch
import models,agents as am,beliefs
from replay import use_settings
from ballot_learning import reveal
# Keep historical inputs separate from the new continuation outcomes.
HERE=ROOT/'results/disputed_hand_2x3_experiment/frozen_red_pair/forecast_evaluation'
BASE=ROOT/'results/disputed_hand_2x3_experiment/outcome_card_selection'

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=module('old_aggregate',HERE/'models_before.py');historical=module('historical',BASE/'lookahead_boundary/models_before.py')
manifest=json.loads((BASE/'team_win_probability/manifest.json').read_text());records=[];validation=[]
with use_settings(manifest['settings']):
 settings=am.policy_parameters()
 # Reconstruct historical states without letting the new model alter evidence.
 for sample in [0,1,2]:
  for branch in ['lie','silence']:
   trial=json.loads((BASE/f'team_win_probability/trials/R_{branch}_{sample:04d}.json').read_text())
   g,agents,store=pickle.loads((BASE/f'experiment/checkpoints/R_{branch}.pkl').read_bytes());g.deck=list(trial['initial_remaining_deck']);g.rng.seed(f"{trial['sample_seed']}:deck")
   states=[];active=None
   for cmd in trial['continuation_commands']:
    seat,action=cmd['seat'],cmd['action']
    if action['type']=='vote' and active is None:active={}
    if action['type']=='vote':active[seat]=deepcopy((g,agents))
    offset=len(g.events);g.apply(seat,action)
    with patch.object(beliefs,'models',historical):
     for s,a in enumerate(agents):a.observe(g.project(s))
    for e in g.events[offset:]:
     if e['kind']=='votes':states.append((active,e));active=None
    if len(states)>=8:break
   for election in range(len(states)-1):
    state,event=states[election];nextstate,nextevent=states[election+1]
    if event['data']['passed'] or event['data']['context']['tracker']>=2:continue
    for voter in ([0,3,4] if sample==0 and election==0 else [3]):
     g,aa=state[voter];view=g.project(voter);agent=aa[voter];actual_next=nextevent['data'];target=actual_next['context']['chancellor']
     row=dict(sample=sample,seed=trial['sample_seed'],branch=branch,election=election,voter=voter,actual_next_chancellor=target,actual_next_passed=actual_next['passed'])
     future=dict(view,president=models.next_presidents(view,1)[0],chancellor=None,tracker=view['tracker']+1,return_anchor=None,recommendations=[],election_number=view['election_number']+1)
     # Only the forecast method varies; each method sees the same state.
     for label,mod in [('old',old),('exact',models),('learning',models)]:
      kw={} if label!='learning' else dict(learning_state=dict(own=agent.mind,audience=agent.public_mind,deciding_no=voter))
      f=mod.ElectionForecast(settings,agent.public_mind.posterior,agent.mind.top_red(view),agent.mind.valid_peek(view),**kw);trace={}
      reject=f.rejection(view,agent.mind.posterior,1,trace);passing=f.passing(view,agent.mind.posterior)
      if label=='learning':
       tickets=trace['tickets'];pred=tickets.get(target,{}).get('approval_given_nomination');nom=tickets.get(target,{}).get('nomination_probability',0)
       (HERE/f'patterns_{branch}_{sample}_{election}_{voter}.json').write_text(json.dumps(trace,indent=2))
      else:
       ns={t['chancellor']:p for t,p in f.nominations(future,0)};pred=f.approval(dict(future,chancellor=target),0);nom=ns.get(target,0)
      row[label]=dict(reject=reject,passing=passing,margin_pp=100*(passing-reject),yes=passing<=reject+settings['comparison_tolerance'],predicted_approval_actual_ticket=pred,nomination_probability_actual=nom,brier=None if pred is None else (pred-float(actual_next['passed']))**2)
     records.append(row);(HERE/'comparison.json').write_text(json.dumps(records,indent=2));print('completed',sample,branch,election,voter,flush=True)
     if sample==0 and election==0 and voter in [0,3]:
      # Validation only: recorded ballots are never passed to the prediction above.
      ballots=event['data']['votes'];nm,na,nv=reveal(agent.mind,agent.public_mind,view,'votes',dict(votes=ballots,passed=False),list(view['alive']))
      fixed=dict(future,chancellor=3)
      def decision(own,audience):
       f=models.ElectionForecast(settings,audience.posterior,agent.mind.top_red(view),agent.mind.valid_peek(view));p=f.passing(fixed,own.posterior);r=f.rejection(fixed,own.posterior,1);return dict(passing=p,rejecting=r,yes=p<=r+settings['comparison_tolerance'])
      # Independent actual observer path, same original state and patched logic.
      checked=deepcopy(agent);checked.observe(nv)
      assert checked.mind.posterior==nm.posterior and checked.public_mind.posterior==na.posterior
      validation.append(dict(branch=branch,voter=voter,before=decision(agent.mind,agent.public_mind),after=decision(nm,na),same_posteriors_as_actual_observe=True))
(HERE/'saved_ballot_validation.json').write_text(json.dumps(validation,indent=2))
# One Keegan forecast per event for scoring; extra callers are diagnostic only.
scored=[r for r in records if r['voter']==3]
summary={label:dict(n=len(scored),brier=sum(r[label]['brier'] for r in scored if r[label]['brier'] is not None)/sum(r[label]['brier'] is not None for r in scored),accuracy=sum((r[label]['predicted_approval_actual_ticket']>=.5)==r['actual_next_passed'] for r in scored if r[label]['predicted_approval_actual_ticket'] is not None)/len(scored)) for label in ['old','exact','learning']}
(HERE/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
