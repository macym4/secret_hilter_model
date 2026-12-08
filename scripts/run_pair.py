"""Reproduce the final paired continuations (running this overwrites copied outputs).

Both branches start from one post-Daniel-report checkpoint per configuration.
Decks and random seeds are matched; ballot learning is explicitly disabled.
The existing results are already included, so running this is optional.
"""
from pathlib import Path
import sys,json,pickle,csv,hashlib
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
# Load the frozen simulator modules copied to the submission root.
PROJECT=Path(__file__).resolve().parents[1]
HERE=PROJECT/'results/disputed_hand_2x3_experiment/frozen_red_pair'
sys.path.insert(0,str(PROJECT))
import experiment as ex,models,agents as am
from replay import use_settings,capture_settings
from team_win_experiment import continue_branch,paired_difference
N=['Daniel','Jerry','Ryan','Keegan','Kristof','Hanem']
def write(path,data):path.write_text(json.dumps(data,indent=2))
# Each worker runs one seed and branch, then audits its recorded actions.
def run(task):
 tag,branch,seed=task;folder=HERE/tag;settings=json.loads((folder/'resolved_settings.json').read_text())
 with use_settings(settings):
  cp=pickle.loads((folder/f'{branch}.pkl').read_bytes())
  original_init=models.ElectionForecast.__init__
  def guard(self,*args,**kwargs):
   assert kwargs.get('learning_state') is None and len(args)<=4,'Ballot learning must remain off'
   original_init(self,*args,**kwargs)
  models.ElectionForecast.__init__=guard
  result=continue_branch(cp,seed,shuffle_remaining=True)
  assert result['completed'] and result['error'] is None,result.get('error')
  result.update(configuration=tag,response=branch)
  assert branch!='silence' or not result['initial_report_followups']
  g=deepcopy(cp[0]);g.deck=list(result['initial_remaining_deck']);g.rng.seed(f'{seed}:deck');round0=g.round
  counts={name+'_'+metric:0 for name in ['jerry','ryan'] for metric in ['eligible_chancellor_opportunities','president_nomination_opportunities','chancellor_nominations','tickets_passed','tickets_failed']};tickets=[];first=None;combined={'either_tickets_passed':0,'either_tickets_failed':0};silent=0
  agents=deepcopy(cp[1]) if seed==20261206 else None;firsttraces=[];firststates={}
  for step,cmd in enumerate(result['continuation_commands']):
   seat,action=cmd['seat'],cmd['action'];offset=len(g.events)
   if agents is not None and first is None and action['type']=='vote':
    v=g.project(seat);a=agents[seat];firststates[seat]=deepcopy((g,agents));trace={}
    if v['role']=='L':
     yes=models.liberal_approval(v,a.mind.posterior,am.policy_parameters(),a.mind.top_red(v),a.mind.valid_peek(v),trace,audience=a.public_mind.posterior)
     assert yes==action['yes']
    firsttraces.append(dict(seat=seat,name=N[seat],ballot=action['yes'],**trace))
   if branch=='silence' and g.round==round0 and seat==1:
    assert not(action.get('intent')=='hand_report' and action.get('source')==ex.SOURCE)
   if action['type']=='nominate':
    eligible={a['target'] for a in g.legal_actions(seat) if a['type']=='nominate'}
    for target,name in [(1,'jerry'),(2,'ryan')]:
     counts[name+'_eligible_chancellor_opportunities']+=int(target in eligible)
     counts[name+'_president_nomination_opportunities']+=int(seat==target)
     counts[name+'_chancellor_nominations']+=int(action['target']==target)
   g.apply(seat,action)
   if agents is not None and first is None:
    for s,a in enumerate(agents):a.observe(g.project(s))
   for event in g.events[offset:]:
    if event['kind']=='votes':
     data=event['data'];ctx=data['context'];record=dict(president=ctx['president'],chancellor=ctx['chancellor'],board=ctx['policies'],tracker=ctx['tracker'],votes=data['votes'],passed=data['passed']);tickets.append(record)
     if first is None:first=record
     for target,name in [(1,'jerry'),(2,'ryan')]:
      if target in (ctx['president'],ctx['chancellor']):counts[name+('_tickets_passed' if data['passed'] else '_tickets_failed')]+=1
     if any(t in (ctx['president'],ctx['chancellor']) for t in [1,2]):combined['either_tickets_passed' if data['passed'] else 'either_tickets_failed']+=1
  assert g.winner==result['winner'] and g.reason==result['reason']
  result.update(first_election=first,later_tickets=tickets,opportunity_counts=counts,**combined)
  write(folder/'trials'/f'{branch}_{seed}.json',result)
  if seed==20261206:
   write(folder/f'{branch}_first_vote_trace.json',firsttraces);(folder/f'{branch}_first_vote_states.pkl').write_bytes(pickle.dumps(firststates))
  return dict(configuration=tag,seed=seed,response=branch,remaining_deck=result['initial_remaining_deck'],first_president=N[first['president']],first_chancellor=N[first['chancellor']],first_red=first['board']['R'],first_blue=first['board']['B'],first_tracker=first['tracker'],first_passed=first['passed'],**{'ballot_'+N[s]:first['votes'].get(s,first['votes'].get(str(s))) for s in range(6)},**counts,**combined,winner=result['winner'],win_reason=result['reason'],actions=result['actions'],opening_report_after_silence=len(result['initial_report_followups']) if branch=='silence' else None)
# Prepare the 20-point and zero-point settings before launching matched trials.
if __name__=='__main__':
 config=json.loads((HERE/'experiment_config.json').read_text());tasks=[]
 for tag,increment in [('silence_20pp',.2),('silence_0pp',0.)]:
  folder=HERE/tag;folder.mkdir(exist_ok=True);(folder/'trials').mkdir(exist_ok=True)
  cfg=dict(config,silence_suspicion_increment=increment)
  with use_settings({'agents':dict(EXPOSURE_MODEL=True,SILENCE_SUSPICION_INCREMENT=increment,CONTEXTUAL_SILENCE=True,OUTCOME_CARDS=True)}):
   settings=capture_settings();cp=ex.build_checkpoint(cfg);write(folder/'resolved_settings.json',settings);write(folder/'resolved_policy_parameters.json',am.policy_parameters());write(folder/'resolved_config.json',cfg)
   (folder/'post_daniel.pkl').write_bytes(pickle.dumps(cp));write(folder/'post_daniel.json',cp[0].research_snapshot())
   for branch in ['lie','silence']:
    after=deepcopy(cp);ex.run_scripted_response(after,branch,'R');(folder/f'{branch}.pkl').write_bytes(pickle.dumps(after));write(folder/f'{branch}.json',after[0].research_snapshot())
    tasks.extend((tag,branch,20261206+i) for i in range(32))
 rows=[]
 with ProcessPoolExecutor(max_workers=12) as pool:
  futures={pool.submit(run,t):t for t in tasks}
  for f in as_completed(futures):
   rows.append(f.result());print('completed',len(rows),'/',len(tasks),futures[f],flush=True)
   with (HERE/'paired_outcomes.csv').open('w',newline='') as out:w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(sorted(rows,key=lambda x:(x['configuration'],x['seed'],x['response'])))
 # Compare paired first elections and final winners after all trials finish.
 summary={}
 for tag in ['silence_20pp','silence_0pp']:
  rs=[r for r in rows if r['configuration']==tag];pairs=[]
  for seed in range(20261206,20261238):
   lie=next(r for r in rs if r['seed']==seed and r['response']=='lie');sil=next(r for r in rs if r['seed']==seed and r['response']=='silence');assert lie['remaining_deck']==sil['remaining_deck'];assert sil['opening_report_after_silence']==0
   pairs.append(dict(seed=seed,lie=lie,silence=sil,same_ticket=(lie['first_president'],lie['first_chancellor'])==(sil['first_president'],sil['first_chancellor'])))
  cases=dict(both_pass=0,both_fail=0,lie_only=0,silence_only=0)
  for p in pairs:
   a,b=p['lie']['first_passed'],p['silence']['first_passed'];cases['both_pass' if a and b else 'both_fail' if not a and not b else 'lie_only' if a else 'silence_only']+=1
  summary[tag]=dict(pairs=32,trials=64,first_election=cases,natural_ticket_differences=[p['seed'] for p in pairs if not p['same_ticket']],fascist_wins={b:sum(r['winner']=='F' for r in rs if r['response']==b) for b in ['lie','silence']},paired_win_difference=paired_difference([p['lie']['winner']=='F' for p in pairs],[p['silence']['winner']=='F' for p in pairs]),paired_decks_verified=True,sustained_silence_verified=True)
 write(HERE/'summary.json',summary);print(json.dumps(summary),flush=True)
